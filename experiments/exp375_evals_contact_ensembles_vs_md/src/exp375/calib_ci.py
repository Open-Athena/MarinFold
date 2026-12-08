# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Two-level (hierarchical) bootstrap CIs for the issue-#375-style calibration plot.

Replicate = (1) draw P proteins with replacement; (2) for every drawn copy, draw its N rollouts with
replacement (multinomial count vector w, sum N), recompute count_ij = w @ incidence, p_ij = count_ij / N;
(3) re-bin and recompute per-bin mean p (x) and observed frequency (y: experimental label and MD frequency).
Because bins are defined on p, rollout resampling moves pairs between bins (errors-in-x), which is captured.

Three CI sources are compared (same bins, same B, fixed seed):
  protein   - resample proteins only (what repro375 does)
  rollout   - proteins fixed, resample each protein's rollouts once per replicate (Monte-Carlo noise only)
  two_level - both
Everything is a function of the per-protein histogram H[k] = (n_pairs, sum f, sum exp) over pairs with count k
(k = 0..N), so a rollout resample costs one sparse mat-vec + a bincount. Pairs never sampled stay p=0 under any
rollout resample and enter as constants in H[0].

Supplementary: isotonic (PAVA) calibration curve on the same histograms with the same bootstrap band (no bin edges).

CLI: uv run python -m exp375.calib_ci --split pilot30 --temperatures 0.7 1.0 1.3 --n 256 [--B 1000] [--extra 1.0:512]
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import aggregate as ag
from . import repro375 as rp
from .bootstrap import bootstrap_weights
from .config import DEFAULT_ROOT, Paths
import matplotlib
matplotlib.use("Agg")  # headless: the analysis writes files and opens no window
import matplotlib.pyplot as plt
from .plots import _save

SOURCES = ("protein", "rollout", "two_level")
WEIGHTINGS = ("pooled", "per_protein")
GRID = np.linspace(0, 1, 101)


# ------------------------------------------------------------------ per-protein structure
@dataclass
class Prot:
    pid: str
    n: int                  # rollouts
    inc: sp.csr_matrix      # [n, U'] 0/1, rollouts x ever-sampled pairs
    f_s: np.ndarray         # MD freq of the sampled pairs
    e_s: np.ndarray         # experimental label of the sampled pairs
    n0: float               # never-sampled pairs (constant in H[0])
    f0: float
    e0: float

    @property
    def U(self) -> float:
        return self.n0 + self.inc.shape[1]


def make_prot(pid, sid, idx, n, f, exp) -> Prot:
    """sid/idx: deduped (rollout rank, universe index) pairs; f, exp: per-universe-pair vectors."""
    sel = sid < n
    uniq, inv = np.unique(idx[sel], return_inverse=True)
    inc = sp.csr_matrix((np.ones(sel.sum(), np.float32), (sid[sel], inv)), shape=(n, len(uniq)))
    exp = np.asarray(exp, float); f = np.asarray(f, float)
    return Prot(pid, n, inc, f[uniq], exp[uniq], float(len(f) - len(uniq)),
                float(f.sum() - f[uniq].sum()), float(exp.sum() - exp[uniq].sum()))


def load_prots(paths: Paths, ids, T, n):
    out = []
    for pid in ids:
        ref = np.load(paths.reference / f"{pid}.npz"); L = len(ref["resolved"])
        iu, ju = ag.eligible_pairs(L, ref["resolved"])
        md = np.load(paths.reference_md / f"{pid}.npz")
        f = rp._freq_vector(md["pairs"], md["freq"], iu, ju, L)
        exp, _ = ag.labels_from_reference(ref["pairs"], iu, ju, L)
        raw = ag.load_raw(paths.with_temperature(T).raw / pid)
        if raw is None or raw.n < n:
            raise RuntimeError(f"{pid} T={T}: need {n} rollouts, have {0 if raw is None else raw.n}")
        sid, idx, _ = ag.sample_pair_index(raw, L, iu, ju)
        out.append(make_prot(pid, sid, idx, n, f, exp))
    return out


def point_H(pr: Prot) -> np.ndarray:
    """[n+1, 3] (n_pairs, sum f, sum exp) by count k, observed rollouts."""
    k = np.rint(np.asarray(pr.inc.sum(0)).ravel()).astype(np.int64)
    H = np.zeros((pr.n + 1, 3))
    for c, w in enumerate((np.ones(len(k)), pr.f_s, pr.e_s)):
        H[:, c] = np.bincount(k, w, pr.n + 1)
    H[0] += (pr.n0, pr.f0, pr.e0)
    return H


def resample_H(pr: Prot, W: np.ndarray, max_elems=4_000_000) -> np.ndarray:
    """W [c, n] rollout multiplicities -> H [c, n+1, 3] for each resample."""
    c, n = W.shape; Up = pr.inc.shape[1]; m = n + 1
    H = np.zeros((c, m, 3))
    step = max(1, max_elems // max(Up, 1))
    incT = pr.inc.T.tocsr()
    for s in range(0, c, step):
        Ws = W[s:s + step]; cs = len(Ws)
        K = np.rint(incT @ Ws.T.astype(np.float32)).astype(np.int64)      # [U', cs]
        flat = (K + (np.arange(cs) * m)[None, :]).ravel()
        for ch, w in enumerate((None, pr.f_s, pr.e_s)):
            ww = None if w is None else np.repeat(w, cs).reshape(Up, cs).ravel()
            H[s:s + cs, :, ch] = np.bincount(flat, ww, cs * m).reshape(cs, m)
    H[:, 0] += (pr.n0, pr.f0, pr.e0)
    return H


def multinomial_W(rng, n, c):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=c)


# ------------------------------------------------------------------ bootstrap core
def run_bootstrap(prots, B=1000, seed=0, tag=0, chunk=250):
    """Returns (point, reps): point[w] -> [n+1,3]; reps[(source, w)] -> [B, n+1, 3] histogram sums
    (w = pooled: pair weight 1; per_protein: pair weight 1/U_p)."""
    P = len(prots); n = prots[0].n; m = n + 1
    assert all(p.n == n for p in prots)
    w0 = {"pooled": np.ones(P), "per_protein": np.array([1.0 / p.U for p in prots])}
    H0 = [point_H(p) for p in prots]
    point = {w: sum(w0[w][i] * H0[i] for i in range(P)) for w in WEIGHTINGS}
    mult = bootstrap_weights(P, B, seed)                                   # [B, P] shared across sources / T / n
    reps = {(s, w): np.zeros((B, m, 3)) for s in SOURCES for w in WEIGHTINGS}
    for w in WEIGHTINGS:                                                   # protein only
        reps[("protein", w)] = np.einsum("bp,pkc->bkc", mult * w0[w][None], np.stack(H0))
    for i, pr in enumerate(prots):
        rng = np.random.default_rng([seed, tag, i, 1])                     # rollout only: one resample per replicate
        for s in range(0, B, chunk):
            Hc = resample_H(pr, multinomial_W(rng, n, min(chunk, B - s)))
            for w in WEIGHTINGS:
                reps[("rollout", w)][s:s + len(Hc)] += w0[w][i] * Hc
        rng = np.random.default_rng([seed, tag, i, 2])                     # two-level: one resample per protein copy
        rep_of_copy = np.repeat(np.arange(B), mult[:, i].astype(int))
        for s in range(0, len(rep_of_copy), chunk):
            rc = rep_of_copy[s:s + chunk]
            if not len(rc):
                continue
            Hc = resample_H(pr, multinomial_W(rng, n, len(rc))).reshape(len(rc), -1)
            M = sp.csr_matrix((np.ones(len(rc)), (rc, np.arange(len(rc)))), shape=(B, len(rc)))
            add = (M @ Hc).reshape(B, m, 3)
            for w in WEIGHTINGS:
                reps[("two_level", w)] += w0[w][i] * add
    return point, reps


# ------------------------------------------------------------------ binned summary
def bin_matrix(n, edges):
    b = rp.edge_bins(np.arange(n + 1) / n, edges)
    Bm = np.zeros((n + 1, len(edges) - 1)); Bm[np.arange(n + 1), b] = 1
    return Bm


def bin_stats(A, n, edges):
    """A [..., n+1, 3] -> dict of [..., nb]: n_w, x, y_md, y_exp."""
    Bm = bin_matrix(n, edges); k = (np.arange(n + 1) / n)
    N = A[..., 0] @ Bm
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(n_w=N, x=((A[..., 0] * k) @ Bm) / N, y_md=(A[..., 1] @ Bm) / N, y_exp=(A[..., 2] @ Bm) / N)


def _pct(a, q=(2.5, 97.5)):
    ok = np.isfinite(a)
    return tuple(np.percentile(a[ok], q)) if ok.sum() >= 2 else (np.nan, np.nan)


def bin_table(point, reps, n, edges, T, P, alpha=0.05) -> pd.DataFrame:
    q = (100 * alpha / 2, 100 * (1 - alpha / 2))
    rows = []
    for w in WEIGHTINGS:
        ps = bin_stats(point[w], n, edges)
        raw = bin_stats(point["pooled"], n, edges)["n_w"]
        for s in SOURCES:
            rs = bin_stats(reps[(s, w)], n, edges)
            for b in range(len(edges) - 1):
                r = dict(T=T, n=n, P=P, weighting=w, source=s, bin=b, lo=edges[b], hi=edges[b + 1],
                         n_raw=raw[b], n_w=ps["n_w"][b])
                for key in ("x", "y_md", "y_exp"):
                    r[f"{key}_hat"] = ps[key][b]
                    r[f"{key}_lo"], r[f"{key}_hi"] = _pct(rs[key][:, b], q)
                    r[f"{key}_sd"] = np.nanstd(rs[key][:, b], ddof=1) if np.isfinite(rs[key][:, b]).sum() > 1 else np.nan
                    r[f"{key}_bootmean"] = np.nanmean(rs[key][:, b]) if np.isfinite(rs[key][:, b]).any() else np.nan
                r["n_w_lo"], r["n_w_hi"] = _pct(rs["n_w"][:, b], q)
                for yk in ("y_md", "y_exp"):
                    ok = np.isfinite(rs["x"][:, b]) & np.isfinite(rs[yk][:, b])
                    r[f"corr_x_{yk}"] = np.corrcoef(rs["x"][ok, b], rs[yk][ok, b])[0, 1] if ok.sum() > 2 and rs["x"][ok, b].std() > 0 and rs[yk][ok, b].std() > 0 else np.nan
                    d = rs[yk][:, b] - rs["x"][:, b]
                    r[f"dev_{yk[2:]}_lo"], r[f"dev_{yk[2:]}_hi"] = _pct(d, q)       # y - x
                    r[f"dev_{yk[2:]}_hat"] = ps[yk][b] - ps["x"][b]
                rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ smooth (supplementary): isotonic
def pava(x, y, w):
    """Weighted isotonic (nondecreasing) regression. Returns block (x_mean, y_mean) at block centres."""
    ys, ws, cnt, wx = [], [], [], []
    for xi, yi, wi in zip(x, y, w):
        ys.append(yi); ws.append(wi); wx.append(xi * wi); cnt.append(1)
        while len(ys) > 1 and ys[-2] >= ys[-1]:
            w2 = ws[-2] + ws[-1]
            ys[-2] = (ys[-2] * ws[-2] + ys[-1] * ws[-1]) / w2
            wx[-2] += wx[-1]; ws[-2] = w2; cnt[-2] += cnt[-1]
            ys.pop(); ws.pop(); wx.pop(); cnt.pop()
    return np.array(wx) / np.array(ws), np.array(ys)


def iso_curve(A, n, ycol, grid=GRID):
    """A [n+1,3] histogram -> isotonic calibration curve evaluated on grid (linear interp between block means)."""
    ok = A[:, 0] > 0; k = (np.arange(n + 1) / n)[ok]
    bx, by = pava(k, A[ok, ycol] / A[ok, 0], A[ok, 0])
    return np.interp(grid, bx, by)


def smooth_table(point, reps, n, T, grid=GRID, alpha=0.05) -> pd.DataFrame:
    rows = []
    for w in WEIGHTINGS:
        for lab, col in (("exp", 2), ("md", 1)):
            hat = iso_curve(point[w], n, col, grid)
            for s in SOURCES:
                R = reps[(s, w)]
                C = np.stack([iso_curve(R[b], n, col, grid) for b in range(len(R))])
                lo, hi = np.percentile(C, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
                rows.append(pd.DataFrame(dict(T=T, n=n, weighting=w, label=lab, source=s, p=grid, y_hat=hat, y_lo=lo, y_hi=hi)))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ plotting
SHADE = {0.7: "#8fb4e8", 1.0: "#1f6fd0", 1.3: "#a9c6ee"}
SRC_COL = {"protein": "#6b8e23", "rollout": "#c0602a", "two_level": "#1f4e79"}
SRC_LAB = {"protein": "protein only", "rollout": "rollout only", "two_level": "two-level"}


def plot_two_level(tab, outdir, stem, y="exp", weighting="pooled", n=256, primary_T=1.0):
    d = tab[(tab.weighting == weighting) & (tab.source == "two_level") & (tab.n == n)]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.2, 7.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], "--", color="0.3", lw=1)
    temps = sorted(d["T"].unique())
    for k, t in enumerate(temps):
        dt = d[(d["T"] == t) & (d.n_raw > 0)].sort_values("bin")
        c = SHADE.get(round(t, 2), f"C{k}"); prim = abs(t - primary_T) < 1e-9
        yy = dt[f"y_{y}_hat"]
        ax.errorbar(dt.x_hat, yy, yerr=[(yy - dt[f"y_{y}_lo"]).clip(lower=0), (dt[f"y_{y}_hi"] - yy).clip(lower=0)],
                    xerr=[(dt.x_hat - dt.x_lo).clip(lower=0), (dt.x_hi - dt.x_hat).clip(lower=0)],
                    fmt="-o", color=c, lw=2.5 if prim else 1.2, elinewidth=1.4 if prim else 0.8, ms=4, capsize=2,
                    zorder=3 if prim else 2, label=f"T={t:g}" + (" (default)" if prim else ""))
        ax2.bar(dt.x_hat + 0.012 * (k - (len(temps) - 1) / 2), dt.n_raw, width=0.012, color=c)
    ax.set_ylabel("MD-frame contact frequency" if y == "md" else "fraction experimental contacts")
    ax.set_title(f"Calibration vs {'MD frames' if y == 'md' else 'experimental structure'}, n={n} rollouts, {weighting.replace('_', '-')} weighting\n"
                 "95% two-level bootstrap CI (proteins, then rollouts); bars = x and y", fontsize=8)
    ax.legend(frameon=False, loc="upper left"); ax2.set_yscale("log"); ax2.set_ylabel("pairs per bin")
    ax2.set_xlabel("mean MarinFold frequency p in bin")
    _save(fig, outdir, stem)


def plot_sources(tab, outdir, stem, y="exp", weighting="pooled", n=256):
    d = tab[(tab.weighting == weighting) & (tab.n == n)]
    temps = sorted(d["T"].unique())
    fig, axs = plt.subplots(2, len(temps), figsize=(4.2 * len(temps), 6), sharex=True, squeeze=False)
    for j, t in enumerate(temps):
        for i, (key, lab) in enumerate(((f"y_{y}", "y CI width (95%)"), ("x", "x CI width (95%)"))):
            ax = axs[i, j]
            for k, s in enumerate(SOURCES):
                ds = d[(d["T"] == t) & (d.source == s) & (d.n_raw > 0)].sort_values("bin")
                ax.bar(ds.bin + 0.27 * (k - 1), ds[f"{key}_hi"] - ds[f"{key}_lo"], width=0.27, color=SRC_COL[s], label=SRC_LAB[s])
            ax.set_ylabel(lab); ax.set_title(f"T={t:g}" if i == 0 else "", fontsize=9)
            if i == 1:
                ax.set_xlabel("bin index (0 = [0,.005) ... 12 = [.9,1])")
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Which source of uncertainty dominates? y = {y}, {weighting.replace('_', '-')}, n={n}", fontsize=9)
    fig.tight_layout()
    _save(fig, outdir, stem)


def plot_smooth(sm, outdir, stem, label="exp", weighting="pooled", n=256, primary_T=1.0):
    d = sm[(sm.weighting == weighting) & (sm.label == label) & (sm.n == n)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, srcs in zip(axs, (("two_level",), SOURCES)):
        ax.plot([0, 1], [0, 1], "--", color="0.3", lw=1)
        for t in sorted(d["T"].unique()):
            c = SHADE.get(round(t, 2), None)
            for s in srcs:
                ds = d[(d["T"] == t) & (d.source == s)]
                if len(srcs) == 1:
                    ax.fill_between(ds.p, ds.y_lo, ds.y_hi, color=c, alpha=0.35)
                    ax.plot(ds.p, ds.y_hat, color=c, lw=2.2 if abs(t - primary_T) < 1e-9 else 1.2, label=f"T={t:g}")
                elif abs(t - primary_T) < 1e-9:
                    ax.fill_between(ds.p, ds.y_lo, ds.y_hi, color=SRC_COL[s], alpha=0.25, label=SRC_LAB[s])
                    ax.plot(ds.p, ds.y_hat, color="k", lw=1)
        ax.set_xlabel("MarinFold frequency p"); ax.legend(frameon=False)
    axs[0].set_ylabel("fraction experimental contacts" if label == "exp" else "MD-frame contact frequency")
    axs[0].set_title("SUPPLEMENTARY isotonic curve, two-level 95% band, all T", fontsize=9)
    axs[1].set_title("T=1: band by source", fontsize=9)
    fig.suptitle(f"Smooth (isotonic) calibration, {weighting.replace('_', '-')}, n={n}: no bin edges", fontsize=9)
    _save(fig, outdir, stem)


# ------------------------------------------------------------------ report
def _md(df, fmt="{:.3f}"):
    cols = list(df.columns)
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(L)


def width_table(tab, T, n, weighting, y="y_exp"):
    d = tab[(tab["T"] == T) & (tab.n == n) & (tab.weighting == weighting) & (tab.n_raw > 0)]
    out = d[d.source == "two_level"][["bin", "lo", "hi", "n_raw", "x_hat", f"{y}_hat"]].copy().reset_index(drop=True)
    for s in SOURCES:
        ds = d[d.source == s].reset_index(drop=True)
        out[f"y_w_{s}"] = (ds[f"{y}_hi"] - ds[f"{y}_lo"]).values
    for s in SOURCES:
        ds = d[d.source == s].reset_index(drop=True)
        out[f"x_w_{s}"] = (ds["x_hi"] - ds["x_lo"]).values
    d2 = d[d.source == "two_level"].reset_index(drop=True)
    out["dev_lo"], out["dev_hi"] = d2[f"dev_{y[2:]}_lo"].values, d2[f"dev_{y[2:]}_hi"].values
    out["sig"] = np.where((out.dev_lo > 0) | (out.dev_hi < 0), "*", "")
    return out


def write_report(out: Path, cfg, tab, runtime):
    L = [f"# Two-level bootstrap calibration CIs ({cfg['split']}, {cfg['n_proteins']} proteins)", "",
         f"B={cfg['B']} replicates, seed={cfg['seed']}, percentile 95% CIs, original-style bins {list(cfg['edges'])}. "
         "Replicate = resample proteins with replacement; for each drawn copy resample its N rollouts with replacement "
         "(multinomial), recompute p=k*/N, re-bin, recompute per-bin mean p (x) and observed frequency (y). "
         "`protein` = proteins only; `rollout` = proteins fixed, rollouts resampled; `two_level` = both. "
         "`dev` = replicate-wise y - x (95% CI); `*` = excludes 0 (the point estimate lies off the diagonal under the two-level CI). "
         f"Runtime: {runtime:.0f} s total.", "",
         "Pair counts n_raw are for the observed data (all eligible pairs incl. p=0); weighted n_w / its two-level CI are in the parquet.", ""]
    for (n, T) in cfg["runs"]:
        for w in WEIGHTINGS:
            for y in ("y_exp", "y_md"):
                L += [f"## T={T:g}, n={n}, {w}, y={y}", "", _md(width_table(tab, T, n, w, y), "{:.3g}"), ""]
    # summary: median widths
    s = tab[(tab.n_raw > 0) & (tab.bin >= 4)].copy()
    s["wy"] = s.y_exp_hi - s.y_exp_lo; s["wx"] = s.x_hi - s.x_lo
    g = s.groupby(["n", "T", "weighting", "source"])[["wx", "wy"]].median().reset_index()
    L += ["## Median CI width over bins with p >= 0.1 (bin>=4), exp label", "", _md(g, "{:.4f}"), ""]
    (out / "REPORT.md").write_text("\n".join(L))


# ------------------------------------------------------------------ driver
def run_calib_ci(paths: Paths, split="pilot30", temps=(0.7, 1.0, 1.3), n=256, extra=((1.0, 512),), B=1000, seed=0,
                 edges=rp.DEFAULT_EDGES, make_plots=True, ids=None, smooth=True):
    t0 = time.time()
    out = paths.root / "data" / "calibration_ci"; out.mkdir(parents=True, exist_ok=True)
    fig = paths.root / "plots" / "calibration_ci"
    ids = rp.select_proteins(paths, split, 1.0, ids)
    runs = [(n, float(t)) for t in temps] + [(int(nn), float(t)) for t, nn in extra]
    tabs, sms, timing = [], [], {}
    for n_, T in runs:
        ts = time.time()
        prots = load_prots(paths, ids, T, n_)
        point, reps = run_bootstrap(prots, B, seed, tag=int(round(T * 100)) * 10000 + n_)
        tabs.append(bin_table(point, reps, n_, edges, T, len(prots)))
        if smooth:
            sms.append(smooth_table(point, reps, n_, T))
        timing[f"T{T:g}_n{n_}"] = time.time() - ts
        print(f"T={T} n={n_} done in {timing[f'T{T:g}_n{n_}']:.0f}s", flush=True)
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_parquet(out / "calib_ci_bins.parquet", index=False)
    if smooth:
        sm = pd.concat(sms, ignore_index=True); sm.to_parquet(out / "calib_ci_smooth.parquet", index=False)
    rt = time.time() - t0
    cfg = dict(split=split, temps=list(temps), n=n, extra=[list(e) for e in extra], B=B, seed=seed, edges=list(edges),
               n_proteins=len(ids), protein_ids=ids, runs=runs, runtime_s=rt, runtime_by_run=timing)
    (out / "calib_ci.json").write_text(json.dumps(cfg, indent=1))
    write_report(out, cfg, tab, rt)
    if make_plots:
        for y in ("exp", "md"):
            for w in WEIGHTINGS:
                plot_two_level(tab[tab.n == n], fig, f"calibration_two_level_{y}_{w}", y, w, n)
                plot_sources(tab[tab.n == n], fig, f"ci_sources_{y}_{w}", y, w, n)
                if smooth:
                    plot_smooth(sm, fig, f"smooth_isotonic_{y}_{w}", y, w, n)
    return dict(out=out, tab=tab, cfg=cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="pilot30", choices=["pilot30", "table80"])
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--temperatures", type=float, nargs="*", default=[0.7, 1.0, 1.3])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--extra", nargs="*", default=["1.0:512"], help="extra T:n runs (check), e.g. 1.0:512")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-smooth", action="store_true")
    a = ap.parse_args(argv)
    extra = tuple((float(e.split(":")[0]), int(e.split(":")[1])) for e in a.extra)
    r = run_calib_ci(Paths(Path(a.root)), a.split, tuple(a.temperatures), a.n, extra, a.B, a.seed,
                     make_plots=not a.no_plots, smooth=not a.no_smooth)
    print(f"wrote {r['out']}/REPORT.md ({r['cfg']['n_proteins']} proteins, {r['cfg']['runtime_s']:.0f}s)")


if __name__ == "__main__":
    main()
