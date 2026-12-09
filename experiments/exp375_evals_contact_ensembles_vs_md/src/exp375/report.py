# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Pipeline: aggregate -> metrics -> bootstrap -> convergence -> plots -> summaries + REPORT.md."""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregate as ag
from . import convergence as cv
from . import metrics as mt
from . import plots
from .bootstrap import SCALARS, bin_ci, protein_bootstrap
from .config import UPSTREAM_DIR, Paths, config_hash, git_commit

HEAD_METRICS = [m for m in SCALARS]


def _md_table(df: pd.DataFrame, fmt="{:.4g}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def harvest_sidecars(paths: Paths, ids) -> dict:
    vals: dict[str, set] = {}
    for pid in ids:
        for f in sorted((paths.raw / pid).glob("batch_*.json"))[:3]:
            try:
                d = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):  # a sidecar that is half-written is not provenance
                continue
            for k, v in d.items():
                if isinstance(v, (str, int, float, bool)) and "sha" not in k and "time" not in k and "sec" not in k:
                    vals.setdefault(k, set()).add(str(v))
    return {k: sorted(v)[:10] for k, v in vals.items()}


def run_analysis(paths: Paths, split="pilot", n: int | None = None, B=2000, seed=0, ns=cv.DEFAULT_NS,
                 rollout_reps=100, verify=True, make_plots=True, protein_ids=None) -> dict:
    prot = pd.read_parquet(paths.proteins)
    if split:
        col = f"in_{split}"  # cumulative membership flags from dataset.py; `split` is the exclusive tier
        prot = prot[prot[col].astype(bool)] if col in prot.columns else prot[prot["split"] == split]
    if protein_ids is not None:
        prot = prot[prot.protein_id.isin(protein_ids)]
    fam = dict(zip(prot.protein_id, prot.get("fold_familiarity", pd.Series([None] * len(prot), index=prot.index))))
    excluded, raws = [], {}
    for pid in prot.protein_id:
        raw = ag.load_raw(paths.raw / pid, verify=verify)
        if raw is None:
            excluded.append((pid, "no valid raw batches")); continue
        raws[pid] = raw
    if not raws:
        raise RuntimeError("no proteins with raw samples")
    N = int(n) if n else int(min(1000, min(r.n for r in raws.values())))
    paths.pairs.mkdir(parents=True, exist_ok=True)

    ids, hists, records, roll, rawinfo = [], [], {}, [], []
    for pid, raw in raws.items():
        ref_f = paths.reference / f"{pid}.npz"
        if raw.n < N:
            excluded.append((pid, f"only {raw.n} < N={N} samples")); continue
        if not ref_f.exists():
            excluded.append((pid, "no reference")); continue
        ref = np.load(ref_f)
        L = len(ref["resolved"])
        iu, ju = ag.eligible_pairs(L, ref["resolved"])
        if len(iu) == 0:
            excluded.append((pid, "no eligible pairs")); continue
        y, n_ref_dropped = ag.labels_from_reference(ref["pairs"], iu, ju, L)
        sid, idx, n_dropped = ag.sample_pair_index(raw, L, iu, ju)
        U = len(iu)
        counts = ag.counts_upto(sid, idx, N, U)
        ag.write_pairs(paths.pairs / f"{pid}.parquet", ag.pairs_frame(iu, ju, counts, N, y))
        ids.append(pid); hists.append(ag.hist_from_counts(counts, y, N))
        records[pid] = cv.protein_convergence(sid, idx, y, U, N, ns)
        if rollout_reps:
            roll.append(cv.sample_bootstrap_brier(sid, idx, y, U, N, R=rollout_reps, seed=seed + len(ids)))
        sel = raw.n and slice(0, N)
        rawinfo.append(dict(protein_id=pid, L=L, n_universe=U, n_ref_contacts=int(y.sum()),
                            n_ref_dropped_outside_universe=n_ref_dropped, n_sampled_contacts_dropped=n_dropped,
                            n_samples_available=raw.n, finished_frac=float(raw.finished[sel].mean()),
                            mean_generated_tokens=float(raw.n_generated_tokens[sel].mean()),
                            incomplete_batches=len(raw.flags["incomplete_batches"]), gaps=raw.flags["gaps"],
                            duplicate_samples=raw.flags["duplicate_samples"]))
    if not ids:
        raise RuntimeError(f"no proteins usable at N={N}: {excluded}")
    hist = np.stack(hists); S = paths.summaries; S.mkdir(parents=True, exist_ok=True)

    # per-protein metrics
    pm = mt.per_protein_table(hist, N, ids)
    pm["fold_familiarity"] = [fam.get(p) for p in ids]
    pm = pm.merge(pd.DataFrame(rawinfo), on="protein_id")
    pm.to_parquet(S / "protein_metrics.parquet", index=False)
    mt.sharpness_table(hist, N).to_parquet(S / "sharpness.parquet", index=False)

    # headline + bins + replicates
    groups = {"all": np.ones(len(ids), bool)}
    for g in ("familiar", "unfamiliar"):
        msk = np.array([fam.get(p) == g for p in ids])
        if msk.sum() >= 2:
            groups[g] = msk
    head, binrows, repl = [], [], []
    for agg in ("per_protein", "pooled"):
        for g, msk in groups.items():
            h = hist[msk]
            bt = protein_bootstrap(h, N, agg, B=B, seed=seed, bca=len(h) >= 3)
            pe = {k: v[0] for k, v in mt.evaluate(h, N, None, agg, ("fixed10", "exact")).items()}
            for k in HEAD_METRICS:
                if k not in bt["point"]:
                    continue
                lo, hi = bt["ci"][k]
                bl, bh = bt.get("bca", {}).get(k, (np.nan, np.nan))
                head.append(dict(aggregation=agg, subgroup=g, metric=k, estimate=float(bt["point"][k]), lo=float(lo),
                                 hi=float(hi), bca_lo=float(bl), bca_hi=float(bh),
                                 se=float(np.nanstd(bt["reps"][k], ddof=1)), n_proteins=int(msk.sum()), B=B, seed=seed))
            rr = pd.DataFrame({k: bt["reps"][k] for k in SCALARS if k in bt["reps"]})
            rr.insert(0, "rep", np.arange(B)); rr.insert(0, "subgroup", g); rr.insert(0, "aggregation", agg)
            repl.append(rr)
            nraw = {s: mt.bin_features(h, N, mt.BinSpec(s, N)).sum(0)[:, 0] for s in mt.BIN_SPECS}
            for s in mt.BIN_SPECS:
                spec = mt.BinSpec(s, N); T = pe[f"T_{s}"]
                n_, mp, of = mt.reliability_curve(T, spec)
                if s == "fixed10":
                    olo_hi, mlo_hi = bin_ci(bt["reps"]["T_fixed10"])
                else:
                    olo_hi = mlo_hi = np.full((2, spec.nbins), np.nan)
                for b in range(spec.nbins):
                    binrows.append(dict(aggregation=agg, subgroup=g, spec=s, bin=b, label=spec.labels[b], lo=spec.lo[b],
                                        hi=spec.hi[b], n=T[b, 0], n_raw=nraw[s][b], sum_p=T[b, 1], sum_y=T[b, 2],
                                        sum_p2=T[b, 3], sum_py=T[b, 4], mean_p=mp[b], obs_freq=of[b],
                                        obs_lo=olo_hi[0][b], obs_hi=olo_hi[1][b], meanp_lo=mlo_hi[0][b], meanp_hi=mlo_hi[1][b]))
    head = pd.DataFrame(head); bins = pd.DataFrame(binrows)
    head.to_parquet(S / "headline_metrics.parquet", index=False)
    head.to_json(S / "headline_metrics.json", orient="records", indent=1)
    bins.to_parquet(S / "calibration_bins.parquet", index=False)
    pd.concat(repl).to_parquet(S / "bootstrap_replicates.parquet", index=False)

    # convergence
    conv = cv.convergence_table(records, ids, B=min(B, 500), seed=seed)
    conv.to_parquet(S / "convergence.parquet", index=False)
    pd.DataFrame([dict(protein_id=p, n=k, rmse_vs_max=v["rmse"], maxabs_vs_max=v["maxabs"]) for p in ids
                  for k, v in records[p].items()]).to_parquet(S / "convergence_protein.parquet", index=False)
    vc = cv.variance_components(np.stack(roll, 1), hist, N, B=B, seed=seed) if roll else {}

    cfg = dict(split=split, N=N, B=B, seed=seed, ns=list(ns), rollout_reps=rollout_reps, verify=verify,
               scheme_primary="per_protein", climatology_default="protein", bins=list(mt.BIN_SPECS))
    prov = dict(config=cfg, config_hash=config_hash(cfg), git_commit_project=git_commit(paths.root),
                git_commit_marinfold=git_commit(UPSTREAM_DIR),
                upstream_commit_file=(paths.configs / "UPSTREAM_COMMIT").read_text().strip() if (paths.configs / "UPSTREAM_COMMIT").exists() else None,
                raw_sidecar_values=harvest_sidecars(paths, ids), n_proteins=len(ids), excluded=excluded,
                variance_components=vc, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)
    (S / "analysis_config.json").write_text(json.dumps(cfg, indent=1))
    (S / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))

    if make_plots:
        F = paths.figures
        plots.reliability(bins, F, "A_reliability_per_protein", "per_protein", "fixed10")
        plots.reliability(bins, F, "A_reliability_pooled", "pooled", "fixed10")
        plots.sharpness(pd.read_parquet(S / "sharpness.parquet"), F)
        plots.brier_bars(head, F)
        plots.convergence(conv, F)
    write_report(S, cfg, prov, head, pm, conv, vc, excluded)
    return dict(summaries=S, N=N, ids=ids, excluded=excluded, headline=head, protein_metrics=pm, convergence=conv)


def write_report(S: Path, cfg, prov, head, pm, conv, vc, excluded):
    L = [f"# Experiment 375 calibration analysis (split={cfg['split']})", "",
         f"- proteins analysed: {prov['n_proteins']}; samples per protein N={cfg['N']}; bootstrap B={cfg['B']}, seed={cfg['seed']}",
         f"- config hash {prov['config_hash']}; project commit {prov['git_commit_project']}; MarinFold commit {prov['git_commit_marinfold']}",
         f"- excluded: {len(excluded)} {excluded[:10]}", "",
         "Primary scheme: per_protein (each protein weight 1). Pooled (each pair weight 1) shown for comparison. "
         "BSS uses per-protein climatology. 95% percentile protein-bootstrap CIs. See docs/ANALYSIS.md.", ""]
    for agg in ("per_protein", "pooled"):
        d = head[(head.aggregation == agg) & (head.subgroup == "all")]
        L += [f"## Headline ({agg}, all proteins)", "", _md_table(d[["metric", "estimate", "lo", "hi", "bca_lo", "bca_hi"]]), ""]
    sub = head[(head.subgroup != "all") & head.metric.isin(["brier", "bss", "auroc", "ap"]) & (head.aggregation == "per_protein")]
    if len(sub):
        L += ["## Familiar / unfamiliar (per_protein)", "", _md_table(sub[["subgroup", "metric", "estimate", "lo", "hi"]]), ""]
    L += ["## Convergence (per_protein)", "",
          _md_table(conv[conv.scheme == "per_protein"][["n", "mean_rmse_vs_max", "max_abs_vs_max", "brier", "brier_unbiased", "bss", "bss_unbiased", "rel_fixed10", "res_fixed10", "auroc", "ap"]]), ""]
    if vc:
        L += ["## Variance components (Brier, per-protein mean)", "", "```", json.dumps(vc, indent=1), "```", ""]
    L += ["## Per-protein metrics (first 30)", "", _md_table(pm[["protein_id", "n_pairs", "n_contacts", "brier", "bss", "auroc", "ap", "frac_p0"]].head(30)), ""]
    (S / "REPORT.md").write_text("\n".join(L))
