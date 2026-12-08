# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduction of the issue #375 comment: Brier table vs MD frames + original-style calibration plot.

Everything that the original did not specify is a *reconstruction* and is reported as such:
universe of scored pairs, confidence-split definition/threshold, climatology variant, aggregation,
bin edges, protein lists. See docs/TARGETS_375.md.

CLI: uv run python -m exp375.repro375 --split pilot30|table80 [--temperatures 0.7 1.0 1.3]
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregate as ag
from .bootstrap import bootstrap_weights, percentile_ci
from .config import DEFAULT_ROOT, Paths
import matplotlib
matplotlib.use("Agg")  # headless: the analysis writes files and opens no window
import matplotlib.pyplot as plt
from .plots import _save

# ------------------------------------------------------------------ targets (issue #375 comment)
ORIGINAL = pd.DataFrame([
    ("confident", 59, 0.083, 0.104, 0.152, 0.233), ("least_confident", 21, 0.165, 0.097, 0.138, 0.197),
    ("all", 80, 0.104, 0.102, 0.149, 0.224)],
    columns=["group", "n", "marinfold", "af2", "exp", "clim"])
ORIG_FRAC_LOW = 21 / 80
ORIG_X_T1 = [0.00, 0.01, 0.03, 0.07, 0.14, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.96]
# original-style bins: [0,.005) [.005,.02) [.02,.05) [.05,.1) [.1,.2) [.2,.3) ... [.8,.9) [.9,1.0]
DEFAULT_EDGES = (0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
UNIVERSES = ("all", "f_or_p", "f_or_ref", "md", "forecast_union", "union")
UNIVERSE_DOC = {
    "all": "every eligible pair (j-i>=6, resolved)",
    "f_or_p": "pairs with MD freq f>0 or MarinFold p>0",
    "f_or_ref": "pairs with f>0 or experimental contact",
    "md": "pairs with f>0 (any MD frame in contact)",
    "forecast_union": "pairs any forecaster calls a contact (p>0, AF2 or experimental contact)",
    "union": "f>0 or p>0 or AF2/experimental contact",
}


def brier_vs_frames(q, f):
    """Per-pair Brier averaged over MD frames, exact: mean_t (q - y_t)^2 = (q - f)^2 + f(1 - f)."""
    q, f = np.asarray(q, float), np.asarray(f, float)
    return (q - f) ** 2 + f * (1 - f)


def const_brier_sum(n, sum_f, c):
    """Sum over n pairs of brier_vs_frames(c, f) for a constant forecast c: n c^2 - 2 c sum_f + sum_f."""
    return n * c * c - 2 * c * sum_f + sum_f


# ------------------------------------------------------------------ per-protein data
@dataclass
class ProteinData:
    pid: str
    f: np.ndarray                 # MD contact frequency over the eligible universe
    exp: np.ndarray               # experimental-structure label
    af2: np.ndarray | None
    p: dict = field(default_factory=dict)       # temperature -> p over the universe
    n_samples: dict = field(default_factory=dict)
    jaccard: float = np.nan
    entropy: float = np.nan


def _freq_vector(md_pairs, freq, iu, ju, L):
    f = np.zeros(len(iu))
    # md_pairs can hold one pair in both orders; keep the maximum frequency per canonical (i<j) pair
    a = np.minimum(md_pairs[:, 0], md_pairs[:, 1]).astype(np.int64); b = np.maximum(md_pairs[:, 0], md_pairs[:, 1]).astype(np.int64)
    code = a * L + b; u = ag.pair_codes(iu, ju, L)
    idx = np.searchsorted(u, code); ok = (idx < len(u)) & (u[np.minimum(idx, len(u) - 1)] == code)
    np.maximum.at(f, idx[ok], np.asarray(freq, float)[ok])
    return f


def mean_pairwise_jaccard(sid, idx, n, U, max_samples=200):
    """Mean Jaccard similarity between rollout contact sets (first max_samples rollouts)."""
    n = min(n, max_samples)
    sel = sid < n
    M = ag.sample_matrix(sid[sel], idx[sel], n, U)
    inter = (M @ M.T).toarray().astype(float)
    a = np.asarray(M.sum(1)).ravel()
    union = a[:, None] + a[None, :] - inter
    iu = np.triu_indices(n, 1)
    un, it = union[iu], inter[iu]
    ok = un > 0
    return float(np.mean(it[ok] / un[ok])) if ok.any() else np.nan


def mean_entropy_bits(p):
    """Mean binary entropy (bits) of p_ij over pairs that were sampled at least once."""
    q = p[(p > 0) & (p < 1)]
    n_det = ((p == 1)).sum()
    h = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
    tot = len(q) + n_det
    return float(h.sum() / tot) if tot else 0.0


def load_protein(paths: Paths, pid, temps, primary_T, N=None, verify=True, jaccard_max_samples=200):
    ref = np.load(paths.reference / f"{pid}.npz"); L = len(ref["resolved"])
    iu, ju = ag.eligible_pairs(L, ref["resolved"])
    md = np.load(paths.reference_md / f"{pid}.npz")
    f = _freq_vector(md["pairs"], md["freq"], iu, ju, L)
    exp, _ = ag.labels_from_reference(ref["pairs"], iu, ju, L)
    af2 = None
    if (paths.reference_af2 / f"{pid}.npz").exists():
        af2, _ = ag.labels_from_reference(np.load(paths.reference_af2 / f"{pid}.npz")["pairs"], iu, ju, L)
    pdn = ProteinData(pid, f, exp, af2)
    for t in temps:
        raw = ag.load_raw(paths.with_temperature(t).raw / pid, verify=verify)
        if raw is None:
            continue
        n = min(raw.n, N) if N else raw.n
        sid, idx, _ = ag.sample_pair_index(raw, L, iu, ju)
        counts = ag.counts_upto(sid, idx, n, len(iu))
        pdn.p[t] = counts / n; pdn.n_samples[t] = n
        if t == primary_T:
            pdn.jaccard = mean_pairwise_jaccard(sid, idx, n, len(iu), jaccard_max_samples)
            pdn.entropy = mean_entropy_bits(pdn.p[t])
    return pdn


# ------------------------------------------------------------------ universes and Brier rows
def universe_mask(name, d: ProteinData, T):
    p = d.p[T]; U = len(p)
    one = np.ones(U, bool)
    fa = d.f > 0; pa = p > 0
    af = d.af2.astype(bool) if d.af2 is not None else np.zeros(U, bool)
    ex = d.exp.astype(bool)
    return {"all": one, "f_or_p": fa | pa, "f_or_ref": fa | ex, "md": fa, "forecast_union": pa | ex | af,
            "union": fa | pa | ex | af}[name]


def brier_rows(d: ProteinData, T, universes=UNIVERSES) -> list[dict]:
    rows = []
    for u in universes:
        m = universe_mask(u, d, T)
        f = d.f[m]; n = int(m.sum())
        r = dict(protein_id=d.pid, universe=u, n=n, sum_f=float(f.sum()), n_f_pos=int((f > 0).sum()),
                 sb_marinfold=float(brier_vs_frames(d.p[T][m], f).sum()),
                 sb_exp=float(brier_vs_frames(d.exp[m], f).sum()))
        r["sb_af2"] = float(brier_vs_frames(d.af2[m], f).sum()) if d.af2 is not None else np.nan
        for t, p in d.p.items():
            if t != T:
                r[f"sb_marinfold_T{t:.2f}"] = float(brier_vs_frames(p[m], f).sum())
        rows.append(r)
    return rows


# ------------------------------------------------------------------ confidence split
def split_confident(score, frac_low=ORIG_FRAC_LOW, threshold=None):
    """score: higher = more confident. Returns (is_confident bool[P], threshold).
    Default reconstruction: the round(frac_low * P) lowest-scoring proteins are 'least confident'
    (21/80 reproduces the original 59/21); threshold = midpoint between the highest 'least' and the
    lowest 'confident' score. Alternatively apply a fixed threshold (score >= threshold = confident)."""
    score = np.asarray(score, float)
    if threshold is not None:
        return score >= threshold, float(threshold)
    P = len(score); n_low = int(round(frac_low * P))
    order = np.argsort(score, kind="stable")
    conf = np.ones(P, bool); conf[order[:n_low]] = False
    thr = float(score[order[n_low - 1]] / 2 + score[order[n_low]] / 2) if 0 < n_low < P else float("nan")
    return conf, thr


def brier_tables(rows: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """rows: per (protein, universe) sums; groups: protein_id -> group in {'confident','least_confident'}.
    Output rows: universe, group, aggregation (per_protein|pooled), forecaster, value, n_proteins.
    Climatology: clim_protein = each protein's own mean f over the universe (Brier c(1-c));
    clim_pooled = one mean f over all pairs of the group's proteins."""
    out = []
    g = rows.merge(groups, on="protein_id")
    fcols = [c[3:] for c in g.columns if c.startswith("sb_")]
    for u, du in g.groupby("universe"):
        for grp, dg in list(du.groupby("group")) + [("all", du)]:
            n, sf = dg["n"].to_numpy(float), dg["sum_f"].to_numpy(float)
            ok = n > 0; dg, n, sf = dg[ok], n[ok], sf[ok]
            if len(dg) == 0:
                continue
            cp = sf / n
            sb = {c: dg[f"sb_{c}"].to_numpy(float) for c in fcols}
            sb["clim_protein"] = const_brier_sum(n, sf, cp)
            sb["clim_pooled"] = const_brier_sum(n, sf, sf.sum() / n.sum())
            for c, v in sb.items():
                for agg, val in (("per_protein", np.mean(v / n)), ("pooled", v.sum() / n.sum())):
                    out.append(dict(universe=u, group=grp, aggregation=agg, forecaster=c, value=float(val),
                                    n_proteins=len(dg), n_pairs=int(n.sum()), base_rate_pooled=float(sf.sum() / n.sum())))
    return pd.DataFrame(out)


def universe_diagnostic(tab: pd.DataFrame) -> pd.DataFrame:
    """For each universe x aggregation x climatology variant: climatology Brier for the 'all' group,
    distance to the original 0.224, and the total absolute error over the four 'All' targets."""
    tgt = ORIGINAL.set_index("group").loc["all"]
    rows = []
    a = tab[tab.group == "all"]
    for (u, agg), d in a.groupby(["universe", "aggregation"]):
        v = d.set_index("forecaster").value
        for cv in ("clim_protein", "clim_pooled"):
            err = sum(abs(v[k] - tgt[t]) for k, t in (("marinfold", "marinfold"), ("af2", "af2"), ("exp", "exp"), (cv, "clim"))
                      if k in v and np.isfinite(v[k]))
            rows.append(dict(universe=u, aggregation=agg, clim_variant=cv, base_rate=d.base_rate_pooled.iloc[0],
                             n_pairs=d.n_pairs.iloc[0], clim_brier=v[cv], clim_abs_err_vs_0224=abs(v[cv] - tgt["clim"]),
                             marinfold=v["marinfold"], af2=v.get("af2", np.nan), exp=v["exp"], total_abs_err_all_row=err))
    out = pd.DataFrame(rows).sort_values("total_abs_err_all_row").reset_index(drop=True)
    out["best_clim_match"] = out.clim_abs_err_vs_0224 == out.clim_abs_err_vs_0224.min()
    return out


# ------------------------------------------------------------------ calibration
def edge_bins(p, edges, tol=1e-12):
    e = np.array(edges, float).copy(); e[-1] = max(e[-1], 1.0) + 1e-9
    return np.clip(np.searchsorted(e, np.asarray(p) + tol, side="right") - 1, 0, len(e) - 2)


def calib_stats(p, f, exp, edges=DEFAULT_EDGES):
    """[nb, 7]: n, sum_p, sum_f, sum_exp, n(p=0), sum_f(p=0), sum_exp(p=0)."""
    nb = len(edges) - 1; b = edge_bins(p, edges); z = p == 0
    S = np.zeros((nb, 7))
    for c, w in enumerate((np.ones(len(p)), p, f, exp.astype(float))):
        S[:, c] = np.bincount(b, w, nb)
    for c, w in ((4, np.ones(len(p))), (5, f), (6, exp.astype(float))):
        S[:, c] = np.bincount(b[z], w[z], nb)
    return S


def calibration_curves(S, edges, B=1000, seed=0, alpha=0.05, include_zero=True, weighting="pooled") -> pd.DataFrame:
    """S [P, nb, 7]. Returns per-bin mean p, mean MD freq, mean exp label with protein-bootstrap CIs."""
    P = S.shape[0]
    S = S.copy()
    if not include_zero:
        for c, z in ((0, 4), (2, 5), (3, 6)):
            S[:, :, c] -= S[:, :, z]
    ntot = S[:, :, 0].sum(1) + (0 if include_zero else S[:, :, 4].sum(1))  # eligible pairs per protein
    w0 = np.ones(P) if weighting == "pooled" else 1.0 / np.maximum(ntot, 1)
    m = np.vstack([np.ones(P), bootstrap_weights(P, B, seed)])
    T = np.einsum("rp,pbc->rbc", m * w0, S)
    with np.errstate(invalid="ignore", divide="ignore"):
        x, yf, ye = T[..., 1] / T[..., 0], T[..., 2] / T[..., 0], T[..., 3] / T[..., 0]
    rows = []
    for b in range(S.shape[1]):
        r = dict(bin=b, lo=edges[b], hi=edges[b + 1], n_raw=float(S[:, b, 0].sum()), n_w=T[0, b, 0],
                 mean_p=x[0, b], y_md=yf[0, b], y_exp=ye[0, b])
        for name, arr in (("p", x), ("md", yf), ("exp", ye)):
            lo, hi = percentile_ci(arr[1:, b], alpha) if np.isfinite(arr[1:, b]).any() else (np.nan, np.nan)
            r[f"{name}_lo"], r[f"{name}_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def plot_calibration(curves, outdir, stem, y="md", weighting="pooled", include_zero=True, primary_T=1.0):
    d = curves[(curves.weighting == weighting) & (curves.include_zero == include_zero)]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], "--", color="0.3", lw=1)
    temps = sorted(d["T"].unique())
    shade = {0.7: "#8fb4e8", 1.0: "#1f6fd0", 1.3: "#a9c6ee"}
    for k, t in enumerate(temps):
        dt = d[(d["T"] == t) & (d.n_raw > 0)].sort_values("bin")
        c = shade.get(round(t, 2), f"C{k}"); prim = abs(t - primary_T) < 1e-9
        ax.errorbar(dt.mean_p, dt[f"y_{y}"], yerr=[(dt[f"y_{y}"] - dt[f"{y}_lo"]).clip(lower=0), (dt[f"{y}_hi"] - dt[f"y_{y}"]).clip(lower=0)],
                    fmt="-o", color=c, lw=2.5 if prim else 1.2, ms=4, capsize=2, label=f"T={t:g}" + (" (default)" if prim else ""))
        ax2.bar(dt.mean_p + 0.012 * (k - (len(temps) - 1) / 2), dt.n_raw, width=0.012, color=c)
    ax.set_ylabel("mean MD-frame frequency of contact" if y == "md" else "fraction experimental contacts")
    ax.set_title(f"Calibration vs {'MD frames' if y == 'md' else 'experimental structure'} "
                 f"({weighting.replace('_', '-')} weighting; p=0 {'included' if include_zero else 'excluded'}); 95% protein-bootstrap CI", fontsize=8)
    ax.legend(frameon=False); ax2.set_yscale("log"); ax2.set_ylabel("pairs per bin"); ax2.set_xlabel("mean MarinFold frequency p in bin")
    _save(fig, outdir, stem)


# ------------------------------------------------------------------ driver
def select_proteins(paths: Paths, split: str, primary_T: float, ids=None):
    prot = pd.read_parquet(paths.proteins)
    have = lambda pid: (paths.reference_md / f"{pid}.npz").exists() and (paths.reference / f"{pid}.npz").exists() \
        and (paths.with_temperature(primary_T).raw / pid).exists()
    if ids is None:
        if split not in ("pilot30", "table80"):
            raise ValueError(split)
        cap = 30 if split == "pilot30" else 80
        # dataset.py marks nested membership with cumulative in_<split> flags; `split` is the exclusive tier
        col = f"in_{split}"
        if col in prot.columns:
            sel = prot[prot[col].astype(bool)]
        elif split == "pilot30" and (prot.split == "pilot").any():
            sel = prot[prot.split == "pilot"]
        else:
            sel = prot
        ids = [p for p in sorted(sel.protein_id) if have(p)][:cap]
    return list(ids)


def run_repro(paths: Paths, split="pilot30", temps=(0.7, 1.0, 1.3), primary_T=1.0, N=None, B=1000, seed=0,
              conf_method="jaccard", conf_threshold=None, edges=DEFAULT_EDGES, ids=None, jaccard_max_samples=200,
              make_plots=True) -> dict:
    out = paths.root / "data" / "repro375"; out.mkdir(parents=True, exist_ok=True)
    fig = paths.root / "plots" / "repro375"
    ids = select_proteins(paths, split, primary_T, ids)
    if not ids:
        raise RuntimeError("no proteins with reference, MD reference and raw samples")
    data = [load_protein(paths, pid, temps, primary_T, N, jaccard_max_samples=jaccard_max_samples) for pid in ids]
    data = [d for d in data if primary_T in d.p]

    rows = pd.DataFrame([r for d in data for r in brier_rows(d, primary_T)])
    scores = pd.DataFrame({"protein_id": [d.pid for d in data], "jaccard": [d.jaccard for d in data],
                           "neg_entropy": [-d.entropy for d in data]})
    methods = {"jaccard": "jaccard", "entropy": "neg_entropy"}
    tabs, split_info = [], {}
    for name, col in methods.items():
        conf, thr = split_confident(scores[col], threshold=conf_threshold if name == conf_method else None)
        grp = pd.DataFrame({"protein_id": scores.protein_id, "group": np.where(conf, "confident", "least_confident")})
        t = brier_tables(rows, grp); t.insert(0, "split_method", name); tabs.append(t)
        split_info[name] = dict(threshold=thr, n_confident=int(conf.sum()), n_least_confident=int((~conf).sum()),
                                threshold_on="mean pairwise Jaccard (rollouts)" if name == "jaccard" else "negative mean entropy (bits)")
        scores[f"conf_{name}"] = conf
    tab = pd.concat(tabs); diag = universe_diagnostic(tab[tab.split_method == conf_method])

    # calibration
    curves = []
    for t in temps:
        dd = [d for d in data if t in d.p]
        if not dd:
            continue
        S = np.stack([calib_stats(d.p[t], d.f, d.exp, edges) for d in dd])
        for wt in ("pooled", "per_protein"):
            for iz in (True, False):
                c = calibration_curves(S, edges, B, seed, include_zero=iz, weighting=wt)
                c.insert(0, "T", t); c["weighting"] = wt; c["include_zero"] = iz; c["n_proteins"] = len(dd)
                curves.append(c)
    curves = pd.concat(curves)

    rows.to_parquet(out / "brier_rows.parquet", index=False)
    tab.to_parquet(out / "brier_table.parquet", index=False); diag.to_parquet(out / "universe_diagnostic.parquet", index=False)
    scores.to_parquet(out / "confidence_scores.parquet", index=False); curves.to_parquet(out / "calibration_curves.parquet", index=False)
    cfg = dict(split=split, temps=list(temps), primary_T=primary_T, N=N, B=B, seed=seed, conf_method=conf_method,
               conf_threshold=conf_threshold, edges=list(edges), n_proteins=len(data), protein_ids=[d.pid for d in data],
               split_info=split_info, af2_available=all(d.af2 is not None for d in data))
    (out / "repro375.json").write_text(json.dumps(cfg, indent=1, default=str))
    if make_plots:
        for y in ("md", "exp"):
            for wt in ("pooled", "per_protein"):
                plot_calibration(curves, fig, f"calibration_{y}_{wt}", y, wt, True, primary_T)
        plot_calibration(curves, fig, "calibration_md_pooled_nozero", "md", "pooled", False, primary_T)
    write_report(out, cfg, tab, diag, curves, conf_method)
    return dict(out=out, tab=tab, diag=diag, curves=curves, scores=scores, cfg=cfg)


def _md(df, fmt="{:.3f}"):
    cols = list(df.columns)
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(L)


def write_report(out: Path, cfg, tab, diag, curves, method):
    t = tab[tab.split_method == method]
    L = [f"# Issue #375 reproduction ({cfg['split']}, {cfg['n_proteins']} proteins, split by {method})", "",
         "All items below not specified by the original are RECONSTRUCTIONS (universe, split, climatology, aggregation, bins, protein list).",
         f"Confidence split: `{method}`; {json.dumps(cfg['split_info'][method])}; original was 59 confident / 21 least confident (frac 21/80 used).",
         f"AF2 available for all proteins: {cfg['af2_available']}. Bootstrap B={cfg['B']} seed={cfg['seed']}.", "",
         "## Universe diagnostic (which scored-pair universe reproduces climatology ~0.224?)", ""]
    L += [f"- `{k}`: {v}" for k, v in UNIVERSE_DOC.items()] + [""]
    L += [_md(diag.head(24)), ""]
    best = diag.sort_values("clim_abs_err_vs_0224").iloc[0]
    L += [f"Closest climatology match: universe `{best.universe}`, {best.aggregation}, {best.clim_variant}: {best.clim_brier:.3f} (base rate {best.base_rate:.3f}).",
          f"Best overall match to the 4 'All' numbers: `{diag.iloc[0].universe}` / {diag.iloc[0].aggregation} / {diag.iloc[0].clim_variant}.", ""]
    L += ["## Original vs reproduced (Brier vs MD frames)", ""]
    for uni in dict.fromkeys(["all", diag.iloc[0].universe, best.universe]):
        for agg in ("per_protein", "pooled"):
            rows = []
            for _, o in ORIGINAL.iterrows():
                d = t[(t.universe == uni) & (t.aggregation == agg) & (t.group == o.group)].set_index("forecaster").value
                if not len(d):
                    continue
                for k in ("marinfold", "af2", "exp"):
                    rows.append((o.group, k, o[k], d.get(k, np.nan)))
                rows += [(o.group, "clim (target)", o.clim, d["clim_protein"]), (o.group, "clim_pooled-variant", np.nan, d["clim_pooled"])]
            n = t[(t.universe == uni) & (t.group == "all")].n_proteins.iloc[0]
            L += [f"### universe `{uni}`, aggregation `{agg}` (n={n}; 'clim reproduced' column = per-protein-mean-f climatology)", "",
                  _md(pd.DataFrame(rows, columns=["group", "forecaster", "original", "reproduced"])), ""]
    c = curves[(curves["T"] == min(cfg["temps"], key=lambda x: abs(x - cfg["primary_T"]))) & (curves.weighting == "pooled") & curves.include_zero]
    L += ["## Calibration, T=1 (pooled, p=0 included)", "", f"Original bin-mean x for T=1 (read off figure): {ORIG_X_T1}", "",
          _md(c[["bin", "lo", "hi", "n_raw", "mean_p", "y_md", "md_lo", "md_hi", "y_exp"]], "{:.4g}"), ""]
    (out / "REPORT.md").write_text("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="pilot30", choices=["pilot30", "table80"])
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--temperatures", type=float, nargs="*", default=[0.7, 1.0, 1.3])
    ap.add_argument("--primary-temperature", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conf-method", default="jaccard", choices=["jaccard", "entropy"])
    ap.add_argument("--conf-threshold", type=float, default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    r = run_repro(Paths(Path(a.root)), a.split, tuple(a.temperatures), a.primary_temperature, a.n, a.B, a.seed,
                  a.conf_method, a.conf_threshold, make_plots=not a.no_plots)
    print(f"wrote {r['out']}/REPORT.md ({r['cfg']['n_proteins']} proteins)")


if __name__ == "__main__":
    main()
