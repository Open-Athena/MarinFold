# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Sanity checks on the sampling setup: (1) sample-count sufficiency, (2) fp32 vs bf16.

CLI: uv run python -m exp375.checks samplecount|fp32 [--B 2000]

samplecount: nested first-n prefixes of the T=1 rollouts. Compares per-pair p_ij, calibration curves,
  Brier metrics (vs MD frames and vs the experimental structure) and the Jaccard confidence score
  across n, always relative to the largest n (nested subsets share samples, so differences to the
  reference are biased LOW for n close to it; the binomial expectation sqrt(p(1-p)(1/n-1/N)) is exact
  for that nesting and is reported alongside).
fp32: float32 vs bfloat16 samples (same batch seeds) against a Monte-Carlo null built from disjoint
  256-sample subsets of the bf16 samples.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import aggregate as ag
from .bootstrap import bootstrap_weights
from .config import DEFAULT_ROOT, Paths
from .repro375 import (DEFAULT_EDGES, ORIG_FRAC_LOW, brier_vs_frames, calib_stats, calibration_curves,
                       _freq_vector, mean_pairwise_jaccard, split_confident)
import matplotlib
matplotlib.use("Agg")  # headless: the analysis writes files and opens no window
import matplotlib.pyplot as plt
from .plots import _save

PRIMARY_T = 1.0
NS_DEFAULT = (64, 128, 256, 512, 1000)


# ------------------------------------------------------------------ data
@dataclass
class PD:
    pid: str
    U: int
    f: np.ndarray
    exp: np.ndarray
    sid: np.ndarray
    idx: np.ndarray
    n: int
    finished: np.ndarray
    ntok: np.ndarray

    def counts(self, n, lo=0):
        sel = (self.sid >= lo) & (self.sid < lo + n)
        return np.bincount(self.idx[sel], minlength=self.U).astype(np.int64)

    def p(self, n, lo=0):
        return self.counts(n, lo) / n

    def subset_counts(self, rank_idx):
        """counts over an arbitrary set of sample ranks."""
        m = np.zeros(self.n, bool); m[np.asarray(rank_idx)] = True
        return np.bincount(self.idx[m[self.sid]], minlength=self.U).astype(np.int64)

    def per_sample_counts(self):
        return np.bincount(self.sid, minlength=self.n)


def load_pd(paths: Paths, pid: str, raw_dir: Path | None = None) -> PD:
    ref = np.load(paths.reference / f"{pid}.npz"); L = len(ref["resolved"])
    iu, ju = ag.eligible_pairs(L, ref["resolved"])
    md = np.load(paths.reference_md / f"{pid}.npz")
    f = _freq_vector(md["pairs"], md["freq"], iu, ju, L)
    exp, _ = ag.labels_from_reference(ref["pairs"], iu, ju, L)
    raw = ag.load_raw(raw_dir if raw_dir is not None else paths.with_temperature(PRIMARY_T).raw / pid)
    sid, idx, _ = ag.sample_pair_index(raw, L, iu, ju)
    return PD(pid, len(iu), f, exp.astype(float), sid, idx, raw.n, raw.finished, raw.n_generated_tokens)


def jaccard_block(d: PD, lo, hi):
    sel = (d.sid >= lo) & (d.sid < hi)
    return mean_pairwise_jaccard(d.sid[sel] - lo, d.idx[sel], hi - lo, d.U, max_samples=hi - lo)


# ------------------------------------------------------------------ per-protein metrics
def protein_metrics(p, n, f, y, edges=DEFAULT_EDGES) -> dict:
    """All per-protein scalars for forecast p (=counts/n). Plug-in and bias-corrected Brier;
    REL/RES/UNC use the original-style bins (plug-in)."""
    corr = float(np.mean(p * (1 - p)) / (n - 1))
    out = {}
    for tag, mask in (("all", np.ones(len(p), bool)), ("md", f > 0)):
        if not mask.any():
            continue
        pm, fm = p[mask], f[mask]
        b = float(brier_vs_frames(pm, fm).mean())
        cb = float(np.mean(p[mask] * (1 - p[mask])) / (n - 1))
        c = fm.mean()
        out[f"brier_md_{tag}"] = b
        out[f"brier_md_{tag}_unb"] = b - cb
        out[f"clim_md_{tag}"] = float(brier_vs_frames(c, fm).mean())
    b = float(np.mean((p - y) ** 2)); yb = y.mean()
    out["brier_exp"] = b; out["brier_exp_unb"] = b - corr; out["clim_exp"] = float(yb * (1 - yb))
    S = calib_stats(p, f, y, edges)
    ok = S[:, 0] > 0; nb = S[ok, 0]; W = nb.sum()
    pb = S[ok, 1] / nb
    for name, col, glob in (("exp", 3, y.mean()), ("md", 2, f.mean())):
        ob = S[ok, col] / nb
        out[f"rel_{name}"] = float((nb * (pb - ob) ** 2).sum() / W)
        out[f"res_{name}"] = float((nb * (ob - glob) ** 2).sum() / W)
        out[f"unc_{name}"] = float(glob * (1 - glob))
    return out


AGG_NAMES = ["brier_md_all", "brier_md_all_unb", "bss_md_all", "bss_md_all_unb",
             "brier_md_md", "brier_md_md_unb", "bss_md_md", "bss_md_md_unb",
             "brier_exp", "brier_exp_unb", "bss_exp", "bss_exp_unb",
             "rel_exp", "res_exp", "unc_exp", "rel_md", "res_md", "unc_md"]


def aggregate(V: dict, w=None) -> dict:
    """Per-protein-mean aggregation of per-protein vectors V[name] [P]; w [R,P] weights (rows sum to 1).
    Skill scores are 1 - mean(Brier)/mean(clim) (ratio of means). Returns name -> array [R]."""
    P = len(next(iter(V.values())))
    w = np.full((1, P), 1.0 / P) if w is None else np.asarray(w, float)
    m = lambda k: w @ np.asarray(V[k], float)
    out = {}
    for k in ("brier_md_all", "brier_md_all_unb", "brier_md_md", "brier_md_md_unb", "brier_exp", "brier_exp_unb",
              "rel_exp", "res_exp", "unc_exp", "rel_md", "res_md", "unc_md"):
        out[k] = m(k)
    for u in ("md_all", "md_md", "exp"):
        for s in ("", "_unb"):
            out[f"bss_{u}{s}"] = 1 - m(f"brier_{u}{s}") / m(f"clim_{u}")
    return {k: out[k] for k in AGG_NAMES}


def paired_diff(VA: dict, VB: dict, B=2000, seed=0, alpha=0.05) -> pd.DataFrame:
    """Protein-level paired bootstrap of aggregate(VA) - aggregate(VB)."""
    P = len(next(iter(VA.values())))
    w = bootstrap_weights(P, B, seed) / P
    a0, b0 = aggregate(VA), aggregate(VB)
    a, b = aggregate(VA, w), aggregate(VB, w)
    rows = []
    for k in AGG_NAMES:
        d = a[k] - b[k]; d = d[np.isfinite(d)]
        lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append(dict(metric=k, value_a=float(a0[k][0]), value_b=float(b0[k][0]), diff=float(a0[k][0] - b0[k][0]),
                         ci_lo=float(lo), ci_hi=float(hi), ci_halfwidth=float((hi - lo) / 2),
                         ci_excludes_0=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def protein_ci(V: dict, B=2000, seed=0, alpha=0.05) -> dict:
    """Percentile protein-bootstrap CI of each aggregate for one set of vectors."""
    P = len(next(iter(V.values())))
    a = aggregate(V, bootstrap_weights(P, B, seed) / P)
    return {k: tuple(np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])) for k, v in a.items()}


# ------------------------------------------------------------------ samplecount
def binom_expect_rmse(pN, n, N, mask=None):
    v = pN * (1 - pN) * (1.0 / n - 1.0 / N)
    if mask is not None:
        v = v[mask]
    return float(np.sqrt(v.mean())) if v.size else np.nan


def pair_deviation_table(data: list[PD], ns, ref_n) -> pd.DataFrame:
    rows = []
    for d in data:
        pN = d.p(ref_n)
        for n in ns:
            if n > ref_n:
                continue
            dev = d.p(n) - pN
            for tag, mask in (("all", np.ones(d.U, bool)), ("p>=0.05", pN >= 0.05)):
                if not mask.any():
                    continue
                rows.append(dict(protein_id=d.pid, n=n, ref_n=ref_n, subset=tag, n_pairs=int(mask.sum()),
                                 rmse=float(np.sqrt(np.mean(dev[mask] ** 2))), maxabs=float(np.abs(dev[mask]).max()),
                                 expected_rmse=binom_expect_rmse(pN, n, ref_n, mask),
                                 sd_p_ref=float(np.sqrt(np.mean(pN[mask] * (1 - pN[mask]))))))
    return pd.DataFrame(rows)


def calibration_by_n(data: list[PD], ns, ref_n, B=1000, seed=0, edges=DEFAULT_EDGES) -> pd.DataFrame:
    out = []
    for n in ns:
        if n > ref_n:
            continue
        S = np.stack([calib_stats(d.p(n), d.f, d.exp, edges) for d in data])
        for wt in ("pooled", "per_protein"):
            c = calibration_curves(S, edges, B, seed, weighting=wt)
            c.insert(0, "n", n); c["weighting"] = wt
            out.append(c)
    return pd.concat(out, ignore_index=True)


def calibration_deltas(cal: pd.DataFrame, ref_n) -> pd.DataFrame:
    """Per (n, weighting, bin): |change| vs ref_n in mean_p / y_md / y_exp next to the protein-bootstrap
    CI half-width at ref_n."""
    ref = cal[cal.n == ref_n].set_index(["weighting", "bin"])
    rows = []
    for (n, wt, b), r in cal[cal.n != ref_n].set_index(["n", "weighting", "bin"]).iterrows():
        q = ref.loc[(wt, b)]
        if q.n_raw < 1 or r.n_raw < 1:
            continue
        rows.append(dict(n=n, weighting=wt, bin=b, lo=r.lo, hi=r.hi, n_raw=r.n_raw, n_raw_ref=q.n_raw,
                         d_mean_p=abs(r.mean_p - q.mean_p), d_y_md=abs(r.y_md - q.y_md), d_y_exp=abs(r.y_exp - q.y_exp),
                         ci_hw_md_ref=(q.md_hi - q.md_lo) / 2, ci_hw_exp_ref=(q.exp_hi - q.exp_lo) / 2))
    df = pd.DataFrame(rows)
    df["ratio_md"] = df.d_y_md / df.ci_hw_md_ref
    df["ratio_exp"] = df.d_y_exp / df.ci_hw_exp_ref
    return df


def metric_vectors(data: list[PD], n) -> dict:
    rows = [protein_metrics(d.p(n), n, d.f, d.exp) for d in data]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def jaccard_table(data: list[PD], pilot_ids: set) -> pd.DataFrame:
    rows = []
    for d in data:
        r = dict(protein_id=d.pid, n_avail=d.n, in_pilot=d.pid in pilot_ids)
        r["J200"] = jaccard_block(d, 0, min(200, d.n))
        r["J256"] = jaccard_block(d, 0, 256)
        r["J512"] = jaccard_block(d, 0, 512)
        r["J1000"] = jaccard_block(d, 0, 1000) if d.n >= 1000 else np.nan
        # disjoint blocks for the noise floor
        r["J200_a"], r["J200_b"] = jaccard_block(d, 0, 200), jaccard_block(d, 200, 400)
        r["J256_a"], r["J256_b"] = jaccard_block(d, 0, 256), jaccard_block(d, 256, 512)
        rows.append(r)
    return pd.DataFrame(rows)


def split_agreement(a, b, frac_low=ORIG_FRAC_LOW) -> dict:
    ca, _ = split_confident(a, frac_low); cb, _ = split_confident(b, frac_low)
    return dict(n_switch=int((ca != cb).sum()), n=len(a), spearman=float(stats.spearmanr(a, b)[0]),
                pearson=float(stats.pearsonr(a, b)[0]), rmse=float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2))))


def jaccard_stability(jt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pil = jt[jt.in_pilot]
    for label, df, pairs in (
            ("all30", jt, [("J200", "J256"), ("J200", "J512"), ("J256", "J512"), ("J200_a", "J200_b"), ("J256_a", "J256_b")]),
            ("pilot10", pil, [("J200", "J256"), ("J200", "J512"), ("J200", "J1000"), ("J256", "J512"), ("J256", "J1000"),
                              ("J512", "J1000"), ("J200_a", "J200_b"), ("J256_a", "J256_b")])):
        for a, b in pairs:
            r = split_agreement(df[a].to_numpy(), df[b].to_numpy())
            r.update(set=label, a=a, b=b, frac_low=ORIG_FRAC_LOW,
                     n_low=int(round(ORIG_FRAC_LOW * len(df))))
            rows.append(r)
    return pd.DataFrame(rows)


def run_samplecount(paths: Paths, ns=NS_DEFAULT, B=2000, seed=0) -> dict:
    out = paths.root / "data" / "checks"; out.mkdir(parents=True, exist_ok=True)
    prot = pd.read_parquet(paths.proteins)
    ids30 = sorted(prot[prot.in_pilot30.astype(bool)].protein_id)
    pilot = set(prot[prot.in_pilot.astype(bool)].protein_id) & set(ids30)
    data = {pid: load_pd(paths, pid) for pid in ids30}
    d10 = [data[p] for p in ids30 if p in pilot and data[p].n >= 1000]
    d30 = [data[p] for p in ids30]
    assert len(d10) == 10, len(d10)
    res = {}
    # ---- a. per-pair
    dev10 = pair_deviation_table(d10, ns, 1000); dev10.insert(0, "set", "pilot10_ref1000")
    dev30 = pair_deviation_table(d30, (64, 128, 256), 512); dev30.insert(0, "set", "all30_ref512")
    dev = pd.concat([dev10, dev30], ignore_index=True); dev.to_parquet(out / "pair_deviation.parquet", index=False)
    # ---- b. calibration
    cal10 = calibration_by_n(d10, ns, 1000, seed=seed); cal10.insert(0, "set", "pilot10_ref1000")
    cal30 = calibration_by_n(d30, (64, 128, 256, 512), 512, seed=seed); cal30.insert(0, "set", "all30_ref512")
    cal = pd.concat([cal10, cal30], ignore_index=True); cal.to_parquet(out / "calibration_by_n.parquet", index=False)
    cdel = pd.concat([calibration_deltas(cal10, 1000).assign(set="pilot10_ref1000"),
                      calibration_deltas(cal30, 512).assign(set="all30_ref512")], ignore_index=True)
    cdel.to_parquet(out / "calibration_deltas.parquet", index=False)
    # ---- c. metrics
    V10 = {n: metric_vectors(d10, n) for n in ns}
    V30 = {n: metric_vectors(d30, n) for n in (64, 128, 256, 512)}
    pt = []
    for setname, V, ds in (("pilot10", V10, d10), ("all30", V30, d30)):
        for n, v in V.items():
            ci = protein_ci(v, B, seed); a = aggregate(v)
            for k in AGG_NAMES:
                pt.append(dict(set=setname, n=n, metric=k, value=float(a[k][0]), ci_lo=ci[k][0], ci_hi=ci[k][1]))
    metrics = pd.DataFrame(pt); metrics.to_parquet(out / "metrics_by_n.parquet", index=False)
    pd_rows = []
    for n in ns[:-1]:
        pd_rows.append(paired_diff(V10[n], V10[1000], B, seed).assign(set="pilot10", n_a=n, n_b=1000))
    for n_a, n_b in ((256, 512), (128, 512), (64, 512)):
        pd_rows.append(paired_diff(V30[n_a], V30[n_b], B, seed).assign(set="all30", n_a=n_a, n_b=n_b))
    pd_rows.append(paired_diff(V10[256], V10[512], B, seed).assign(set="pilot10", n_a=256, n_b=512))
    pdiff = pd.concat(pd_rows, ignore_index=True); pdiff.to_parquet(out / "metrics_paired_diff.parquet", index=False)
    perprot = pd.DataFrame([dict(protein_id=d.pid, n=n, **{k: v[k][i] for k in v}) for n, v in V30.items()
                            for i, d in enumerate(d30)])
    perprot.to_parquet(out / "metrics_per_protein.parquet", index=False)
    # ---- d. Jaccard
    jt = jaccard_table(d30, pilot); jt.to_parquet(out / "jaccard_scores.parquet", index=False)
    js = jaccard_stability(jt); js.to_parquet(out / "jaccard_stability.parquet", index=False)
    srt = np.sort(jt.J200.to_numpy())
    res["jaccard_summary"] = dict(sd_between_proteins=float(jt.J200.std()), n_low_all30=int(round(ORIG_FRAC_LOW * 30)),
                                  gap_at_boundary_J200=float(srt[int(round(ORIG_FRAC_LOW * 30))] - srt[int(round(ORIG_FRAC_LOW * 30)) - 1]),
                                  block_sd_J200=float(np.sqrt(0.5 * np.mean((jt.J200_a - jt.J200_b) ** 2))))
    # ---- figures
    make_samplecount_figures(paths, dev, cal, cdel, metrics, pdiff, ns)
    res["config"] = dict(ns=list(ns), B=B, seed=seed, pilot10=[d.pid for d in d10], all30=ids30, edges=list(DEFAULT_EDGES))
    (out / "samplecount.json").write_text(json.dumps(res, indent=1, default=str))
    return dict(dev=dev, cal=cal, cdel=cdel, metrics=metrics, pdiff=pdiff, jt=jt, js=js, res=res)


def make_samplecount_figures(paths, dev, cal, cdel, metrics, pdiff, ns):
    fig_dir = paths.root / "plots" / "checks"
    # RMSE vs n
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    d = dev[dev.set == "pilot10_ref1000"]
    for ax, sub in zip(axs, ("all", "p>=0.05")):
        ds = d[d["subset"] == sub]
        for pid, g in ds.groupby("protein_id"):
            ax.plot(g.n, g.rmse, color="0.75", lw=0.8)
        g = ds.groupby("n")[["rmse", "expected_rmse"]].mean()
        ax.plot(g.index, g.rmse, "o-", color="#1f6fd0", label="observed RMSE vs n=1000 (mean of 10)")
        ax.plot(g.index, g.expected_rmse, "s--", color="#c0602a", label="binomial expectation")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("n rollouts"); ax.set_title(f"pairs: {sub}", fontsize=9)
        ax.set_ylabel("RMSE of p_ij vs n=1000")
    axs[0].legend(frameon=False, fontsize=7)
    _save(fig, fig_dir, "convergence_pair_rmse")
    # metrics vs n with CI of diff
    show = [("brier_md_all", "Brier vs MD (all pairs)"), ("brier_md_md", "Brier vs MD (f>0 pairs)"),
            ("brier_exp", "Brier vs experimental"), ("rel_exp", "REL (exp)"), ("res_exp", "RES (exp)"), ("bss_md_md", "BSS vs MD (f>0)")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    m = metrics[metrics.set == "pilot10"]
    for ax, (k, title) in zip(axs.ravel(), show):
        g = m[m.metric == k].sort_values("n")
        ax.plot(g.n, g.value, "o-", color="#1f6fd0", label="plug-in")
        ku = k + "_unb"
        if ku in set(m.metric):
            gu = m[m.metric == ku].sort_values("n")
            ax.plot(gu.n, gu.value, "s-", color="#c0602a", label="bias-corrected")
        ref = g[g.n == 1000].iloc[0]
        ax.axhspan(ref.ci_lo, ref.ci_hi, color="0.85", label="protein-bootstrap 95% CI at n=1000")
        ax.set_xscale("log", base=2); ax.set_title(title, fontsize=9); ax.set_xlabel("n rollouts")
    axs[0, 0].legend(frameon=False, fontsize=7)
    _save(fig, fig_dir, "convergence_metrics")
    # calibration overlays per n
    for wt in ("pooled",):
        for y, lab in (("md", "mean MD-frame frequency"), ("exp", "fraction experimental contacts")):
            fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
            ax.plot([0, 1], [0, 1], "--", color="0.4", lw=1)
            c = cal[(cal.set == "pilot10_ref1000") & (cal.weighting == wt) & (cal.n_raw > 0)]
            cols = plt.cm.viridis(np.linspace(0, 0.9, len(ns)))
            for col, n in zip(cols, ns):
                g = c[c.n == n].sort_values("bin")
                ax.plot(g.mean_p, g[f"y_{y}"], "o-", ms=3, color=col, label=f"n={n}", lw=2 if n == 1000 else 1)
            g = c[c.n == 1000].sort_values("bin")
            ax.fill_between(g.mean_p, g[f"{y}_lo"], g[f"{y}_hi"], color="0.85", alpha=0.6, zorder=0, label="95% protein-bootstrap CI (n=1000)")
            ax.set_xlabel("mean p in bin"); ax.set_ylabel(lab); ax.legend(frameon=False, fontsize=7)
            ax.set_title(f"10 proteins, calibration vs {y}", fontsize=9)
            for n in ns[:-1]:
                g = c[c.n == n].sort_values("bin").set_index("bin"); r = c[c.n == 1000].set_index("bin")
                j = g.index.intersection(r.index)
                ax2.plot(r.loc[j, "mean_p"], g.loc[j, f"y_{y}"] - r.loc[j, f"y_{y}"], "o-", ms=3, label=f"n={n}")
            r = c[c.n == 1000].sort_values("bin")
            ax2.fill_between(r.mean_p, -(r[f"{y}_hi"] - r[f"{y}_lo"]) / 2, (r[f"{y}_hi"] - r[f"{y}_lo"]) / 2, color="0.85", zorder=0,
                             label="± CI half-width (n=1000)")
            ax2.axhline(0, color="k", lw=0.5); ax2.set_xlabel("mean p (n=1000) in bin"); ax2.set_ylabel(f"y_{y}(n) - y_{y}(1000)")
            ax2.legend(frameon=False, fontsize=7)
            _save(fig, fig_dir, f"calibration_by_n_{y}_{wt}")


# ------------------------------------------------------------------ fp32
def ks(a, b):
    r = stats.ks_2samp(a, b)
    return dict(ks_stat=float(r.statistic), ks_p=float(r.pvalue))


def z2_stat(c1, n1, c2, n2):
    """Mean chi-square (1 dof each) over pairs with any count: ~1 under identical Bernoulli p."""
    k = c1 + c2; m = k > 0
    pb = k[m] / (n1 + n2)
    var = pb * (1 - pb) * (1 / n1 + 1 / n2)
    z2 = ((c1[m] / n1 - c2[m] / n2) ** 2) / np.maximum(var, 1e-300)
    return float(z2.mean()), int(m.sum())


def two_set_stats(d1: PD, r1, d2: PD, r2, n) -> dict:
    """Pair-level + metric stats for sample-rank sets r1 (of d1), r2 (of d2); each of size n."""
    c1, c2 = d1.subset_counts(r1), d2.subset_counts(r2)
    p1, p2 = c1 / n, c2 / n
    pm = np.maximum(p1, p2)
    s = dict(rmse=float(np.sqrt(np.mean((p1 - p2) ** 2))),
             rmse_p05=float(np.sqrt(np.mean((p1 - p2)[pm >= 0.05] ** 2))) if (pm >= 0.05).any() else np.nan,
             maxabs=float(np.abs(p1 - p2).max()), mean_p_diff=float(p1.mean() - p2.mean()),
             sum_p_diff=float(p1.sum() - p2.sum()))
    s["z2"], s["z2_npairs"] = z2_stat(c1, n, c2, n)
    m1, m2 = protein_metrics(p1, n, d1.f, d1.exp), protein_metrics(p2, n, d2.f, d2.exp)
    for k in ("brier_md_all", "brier_md_all_unb", "brier_md_md", "brier_md_md_unb", "brier_exp", "brier_exp_unb", "rel_exp", "res_exp"):
        s[f"d_{k}"] = m1[k] - m2[k]
    return s


def sample_descr(d: PD, r) -> dict:
    r = np.asarray(r)
    ps = d.per_sample_counts()[r]
    return dict(mean_ntok=float(d.ntok[r].mean()), mean_contacts=float(ps.mean()), frac_finished=float(d.finished[r].mean()))


def run_fp32(paths: Paths, ids=("6fbz_B", "1sei_A", "4zav_A"), n=256, n_null=200, seed=0) -> dict:
    out = paths.root / "data" / "checks"; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fp32_root = paths.root / "raw_samples_fp32" / f"T{PRIMARY_T:.2f}"
    rows, nulls, descr, pairing, curves = [], [], [], [], []
    store = {}
    for pid in ids:
        bf = load_pd(paths, pid)
        fp = load_pd(paths, pid, fp32_root / pid)
        assert fp.n == n, (pid, fp.n)
        first = np.arange(n); second = np.arange(n, 2 * n)
        # null: random disjoint n-subsets of the bf16 samples
        pool = bf.n
        null = []
        for _ in range(n_null):
            perm = rng.permutation(pool)
            null.append(two_set_stats(bf, perm[:n], bf, perm[n:2 * n], n))
        nl = pd.DataFrame(null).assign(protein_id=pid); nulls.append(nl)
        # fp32 vs bf16 first 256 (seed-matched) and vs bf16 second 256 (independent seeds)
        for label, rr in (("bf16_first256_seedmatched", first), ("bf16_second256_independent", second)):
            s = two_set_stats(fp, np.arange(n), bf, rr, n)
            s.update(protein_id=pid, comparison=label)
            for k in ("rmse", "rmse_p05", "z2", "d_brier_md_all", "d_brier_md_md", "d_brier_exp", "d_brier_exp_unb", "d_rel_exp", "d_res_exp"):
                if k in s:
                    v = nl[k].to_numpy(); sd = v.std(ddof=1)
                    s[f"null_mean_{k}"], s[f"null_sd_{k}"] = float(v.mean()), float(sd)
                    if k.startswith("d_"):
                        s[f"null_p_{k}"] = float((np.abs(v) >= abs(s[k])).mean())   # two-sided
                    else:
                        s[f"null_p_{k}"] = float((v >= s[k]).mean())                # one-sided: larger = more different
            rows.append(s)
        # descriptive distributions
        for label, d_, r_ in (("fp32", fp, np.arange(n)), ("bf16_first256", bf, first), ("bf16_second256", bf, second),
                              ("bf16_all", bf, np.arange(bf.n))):
            r = sample_descr(d_, r_); r.update(protein_id=pid, group=label, n=len(r_))
            r["jaccard"] = jaccard_block(d_, 0, n) if label == "fp32" else (
                jaccard_block(d_, 0, n) if label == "bf16_first256" else
                jaccard_block(d_, n, 2 * n) if label == "bf16_second256" else jaccard_block(d_, 0, 1000))
            descr.append(r)
        # KS tests: fp32 vs bf16 first/second/all; null KS by random disjoint splits
        for label, rr in (("bf16_first256", first), ("bf16_second256", second), ("bf16_all", np.arange(bf.n))):
            for var, a, b in (("n_generated_tokens", fp.ntok, bf.ntok[rr]),
                              ("n_contacts", fp.per_sample_counts(), bf.per_sample_counts()[rr])):
                r = ks(a, b); r.update(protein_id=pid, vs=label, variable=var,
                                       mean_fp32=float(np.mean(a)), mean_bf16=float(np.mean(b)),
                                       sd_fp32=float(np.std(a)), sd_bf16=float(np.std(b)))
                pairing.append(r)
        # seed pairing: Jaccard of fp32 sample k with bf16 sample k vs mismatched
        M1 = ag.sample_matrix(fp.sid, fp.idx, fp.n, fp.U)
        M2 = ag.sample_matrix(bf.sid[bf.sid < n], bf.idx[bf.sid < n], n, bf.U)
        inter = (M1 @ M2.T).toarray(); a1 = np.asarray(M1.sum(1)).ravel(); a2 = np.asarray(M2.sum(1)).ravel()
        jac = inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1)
        diag = np.diag(jac).mean(); off = (jac.sum() - np.trace(jac)) / (n * n - n)
        # null: bf16 first 256 vs bf16 second 256 matched index
        M3 = ag.sample_matrix(bf.sid[(bf.sid >= n) & (bf.sid < 2 * n)] - n, bf.idx[(bf.sid >= n) & (bf.sid < 2 * n)], n, bf.U)
        i3 = (M2 @ M3.T).toarray(); a3 = np.asarray(M3.sum(1)).ravel()
        j3 = i3 / np.maximum(a2[:, None] + a3[None, :] - i3, 1)
        descr.append(dict(protein_id=pid, group="seed_pairing", n=n, jaccard_matched_fp32_bf16=float(diag),
                          jaccard_mismatched_fp32_bf16=float(off), jaccard_matched_bf16_bf16_diffseed=float(np.diag(j3).mean()),
                          jaccard_mismatched_bf16_bf16=float((j3.sum() - np.trace(j3)) / (n * n - n))))
        # calibration curves for overlay (single protein, no bootstrap CI over proteins -> sample bootstrap not used)
        for label, p in (("fp32_256", fp.p(n)), ("bf16_first256", bf.p(n)), ("bf16_second256", bf.p(n, n)), ("bf16_1000", bf.p(1000))):
            S = calib_stats(p, bf.f, bf.exp)
            for b_ in range(S.shape[0]):
                curves.append(dict(protein_id=pid, group=label, bin=b_, n_pairs=S[b_, 0],
                                   mean_p=S[b_, 1] / S[b_, 0] if S[b_, 0] else np.nan,
                                   y_md=S[b_, 2] / S[b_, 0] if S[b_, 0] else np.nan,
                                   y_exp=S[b_, 3] / S[b_, 0] if S[b_, 0] else np.nan))
        store[pid] = (bf, fp)
    comp = pd.DataFrame(rows); null_df = pd.concat(nulls, ignore_index=True)
    descr_df = pd.DataFrame(descr); ks_df = pd.DataFrame(pairing); cur = pd.DataFrame(curves)
    comp.to_parquet(out / "fp32_comparison.parquet", index=False); null_df.to_parquet(out / "fp32_null.parquet", index=False)
    descr_df.to_parquet(out / "fp32_descriptives.parquet", index=False); ks_df.to_parquet(out / "fp32_ks.parquet", index=False)
    cur.to_parquet(out / "fp32_calibration.parquet", index=False)
    make_fp32_figures(paths, comp, null_df, cur, descr_df)
    (out / "fp32.json").write_text(json.dumps(dict(ids=list(ids), n=n, n_null=n_null, seed=seed), indent=1))
    return dict(comp=comp, null=null_df, descr=descr_df, ks=ks_df, cur=cur)


def make_fp32_figures(paths, comp, null_df, cur, descr):
    fig_dir = paths.root / "plots" / "checks"
    ids = list(comp.protein_id.unique())
    fig, axs = plt.subplots(2, len(ids), figsize=(4.2 * len(ids), 7), squeeze=False)
    for k, pid in enumerate(ids):
        ax = axs[0, k]; ax.plot([0, 1], [0, 1], "--", color="0.4", lw=1)
        c = cur[(cur.protein_id == pid) & (cur.n_pairs > 0)]
        for label, col in (("bf16_1000", "0.2"), ("bf16_first256", "#1f6fd0"), ("bf16_second256", "#7fa8e0"), ("fp32_256", "#c0602a")):
            g = c[(c.group == label) & (c.mean_p > 0)].sort_values("bin")
            ax.plot(g.mean_p, g.y_md, "o-", ms=3, color=col, label=label, lw=1.2)
        ax.set_title(pid + " calibration vs MD (p>0 bins)", fontsize=9); ax.set_xlabel("mean p"); ax.set_ylabel("MD freq")
        ax = axs[1, k]
        nl = null_df[null_df.protein_id == pid].rmse
        ax.hist(nl, bins=25, color="0.8", label="null: disjoint bf16 256-vs-256")
        for lab, col in (("bf16_first256_seedmatched", "#1f6fd0"), ("bf16_second256_independent", "#7fa8e0")):
            v = comp[(comp.protein_id == pid) & (comp.comparison == lab)].rmse.iloc[0]
            ax.axvline(v, color=col, lw=2, label=f"fp32 vs {lab}")
        ax.set_xlabel("RMSE of p_ij between two 256-sets"); ax.set_title("pairwise p RMSE vs null", fontsize=9)
        if k == 0:
            axs[0, k].legend(frameon=False, fontsize=7); ax.legend(frameon=False, fontsize=6)
    _save(fig, fig_dir, "fp32_vs_bf16")


def _fmt(df):
    return df.to_string(index=False, float_format=lambda x: f"{x:.4g}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["samplecount", "fp32"])
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-null", type=int, default=200)
    a = ap.parse_args(argv)
    paths = Paths(Path(a.root))
    if a.cmd == "samplecount":
        run_samplecount(paths, B=a.B, seed=a.seed)
        print(f"wrote {paths.root}/data/checks (samplecount)")
    else:
        run_fp32(paths, n_null=a.n_null, seed=a.seed)
        print(f"wrote {paths.root}/data/checks (fp32)")


if __name__ == "__main__":
    main()
