# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Calibration / discrimination metrics computed from per-protein histograms.

Core representation: ``hist`` has shape [P, N+1, 2]; hist[p, k, y] = number of eligible pairs of
protein p whose sample count is k (so p_ij = k/N, exact) and whose reference label is y. Every
metric below is a function of this histogram, so protein-level bootstrap = weighted sum of rows.

Bins (reliability diagrams)
  'fixed10': bin 0 is p == 0 exactly (the vast majority of pairs); bins 1..10 are right-closed
             equal-width intervals (0,.1], (.1,.2], ..., (.9,1.0] (p = 1 falls in the last bin).
             Boundaries use a 1e-9 tolerance so that p = 3/10 lands in (.2,.3].
  'exact'  : N+1 bins, one per attainable value k/N.

Aggregation schemes
  'pooled'       every eligible pair has weight 1 (long proteins dominate; ~L^2/2 pairs each).
  'per_protein'  every protein has total weight 1 (pair weight 1/n_pairs_protein). PRIMARY scheme
                 for protein-level inference; the unit of resampling is the protein.

Climatology (Brier reference forecast)
  'protein' (DEFAULT): each protein's own base rate; Brier_clim = weighted mean of y_p(1-y_p).
  'pooled'            : one base rate for all (weighted) pairs; Brier_clim = ybar(1-ybar).
  BSS = 1 - BS / BS_clim.  Reported for both; the headline `bss` uses protein climatology (the
  harder, more honest reference since contact density depends on protein length/fold).
"""

import numpy as np
import pandas as pd

BIN_SPECS = ("fixed10", "exact")
SHARP_EDGES = np.linspace(0, 1, 21)  # 20 widths of 0.05
NCH = 6  # channels: n, sum_p, sum_y, sum_p2, sum_py, sum_p(1-p)


def grid(N: int) -> np.ndarray:
    return np.arange(N + 1) / N


class BinSpec:
    def __init__(self, name: str, N: int):
        p = grid(N)
        if name == "fixed10":
            idx = np.where(p == 0, 0, np.clip(np.ceil(p * 10 - 1e-9), 1, 10)).astype(int)
            self.nbins = 11
            self.lo = np.array([0.0] + [k / 10 for k in range(10)])
            self.hi = np.array([0.0] + [(k + 1) / 10 for k in range(10)])
            self.labels = ["p=0"] + [f"({k/10:.1f},{(k+1)/10:.1f}]" for k in range(10)]
        elif name == "exact":
            idx = np.arange(N + 1)
            self.nbins = N + 1
            self.lo = self.hi = p
            self.labels = [f"{k}/{N}" for k in range(N + 1)]
        else:
            raise ValueError(name)
        self.name, self.N, self.index = name, N, idx
        self.onehot = np.zeros((N + 1, self.nbins)); self.onehot[np.arange(N + 1), idx] = 1


def bin_features(hist: np.ndarray, N: int, spec: BinSpec) -> np.ndarray:
    """[..., B, 6] sufficient statistics per bin from histograms [..., N+1, 2]."""
    p = grid(N)
    n = hist.sum(-1); pos = hist[..., 1]
    ch = np.stack([n, n * p, pos, n * p * p, pos * p, n * p * (1 - p)], -1)  # [...,K,6]
    return np.einsum("...kc,kb->...bc", ch, spec.onehot)


# ----------------------------------------------------------------------------- discrimination
def auroc_hist(h: np.ndarray) -> np.ndarray:
    """AUROC (ties count 1/2) from histograms [..., K, 2] (score order = k ascending). nan if a class is empty."""
    neg, pos = h[..., 0], h[..., 1]
    below = np.cumsum(neg, -1) - neg
    num = (pos * (below + 0.5 * neg)).sum(-1)
    den = pos.sum(-1) * neg.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def ap_hist(h: np.ndarray) -> np.ndarray:
    """Average precision (sklearn definition: sum over distinct thresholds of dRecall * Precision)."""
    neg, pos = h[..., ::-1, 0], h[..., ::-1, 1]  # descending score
    tp, fp = np.cumsum(pos, -1), np.cumsum(neg, -1)
    P = pos.sum(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        ap = (pos / P * prec).sum(-1)
    return np.where(P[..., 0] > 0, ap, np.nan)


def sharpness_counts(hist: np.ndarray, N: int) -> np.ndarray:
    """[..., 22, 2] counts in p==0, 20 right-closed width-0.05 bins over (0,1), p==1 (the last
    width-0.05 bin is (0.95,1.0) with p=1 split off)."""
    p = grid(N)
    idx = np.where(p == 0, 0, np.where(p == 1, 21, np.clip(np.ceil(p * 20 - 1e-9), 1, 20))).astype(int)
    oh = np.zeros((N + 1, 22)); oh[np.arange(N + 1), idx] = 1
    return np.einsum("...kc,kb->...bc", hist, oh)


SHARP_LABELS = ["p=0"] + [f"({k*.05:.2f},{(k+1)*.05:.2f}]" for k in range(19)] + ["(0.95,1)", "p=1"]


# ----------------------------------------------------------------------------- core
def _safe(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def _core(T: np.ndarray, climsum: np.ndarray, N: int) -> dict:
    """Metrics from weighted bin sums T [...,B,6] and weighted per-protein climatology sums."""
    n, sp_, sy, sp2, spy, spq = (T[..., c] for c in range(NCH))
    W = n.sum(-1)
    ybar = _safe(sy.sum(-1), W)
    bs = _safe(sp2.sum(-1) - 2 * spy.sum(-1) + sy.sum(-1), W)
    bs_u = bs - _safe(spq.sum(-1), W) / (N - 1) if N > 1 else np.full_like(bs, np.nan)
    clim_prot = _safe(climsum, W)
    clim_pool = ybar * (1 - ybar)
    pb, yb = _safe(sp_, n), _safe(sy, n)
    ok = n > 0
    rel = _safe(np.where(ok, n * (pb - yb) ** 2, 0).sum(-1), W)
    res = _safe(np.where(ok, n * (yb - ybar[..., None]) ** 2, 0).sum(-1), W)
    ece = _safe(np.where(ok, n * np.abs(pb - yb), 0).sum(-1), W)
    within = np.where(ok, (sp2 - sp_ ** 2 / np.where(ok, n, 1)) - 2 * (spy - sp_ * sy / np.where(ok, n, 1)), 0).sum(-1)
    return dict(brier=bs, brier_unbiased=bs_u, base_rate=ybar, brier_clim_protein=clim_prot,
                brier_clim_pooled=clim_pool, bss_protein=1 - bs / clim_prot, bss_pooled=1 - bs / clim_pool,
                bss=1 - bs / clim_prot, bss_unbiased=1 - bs_u / clim_prot,
                rel=rel, res=res, unc=clim_pool, resid=_safe(within, W), ece=ece,
                mean_p=_safe(sp_.sum(-1), W)), pb, yb, n


def evaluate(hist, N, m=None, scheme="per_protein", keep_bins=("fixed10",), chunk=256) -> dict:
    """Metrics for weighted protein sets.

    hist [P,N+1,2]; m [R,P] non-negative protein weights (bootstrap multiplicities; default one
    replicate of all ones). Returns dict of arrays with leading dim R. Keys: brier, brier_unbiased,
    bss (protein climatology), bss_pooled, rel/res/unc/resid for each spec as `rel_fixed10` etc.
    (decomposition: brier = rel - res + unc + resid; resid == 0 for 'exact' bins when every protein
    has exactly N samples), auroc, ap, and T_<spec> [R,B,6] bin sufficient statistics (weighted;
    under 'per_protein' the weight n is fractional)."""
    hist = np.asarray(hist, float)
    P = hist.shape[0]
    m = np.ones((1, P)) if m is None else np.asarray(m, float)
    specs = {s: BinSpec(s, N) for s in BIN_SPECS}
    S = {s: bin_features(hist, N, sp_) for s, sp_ in specs.items()}  # [P,B,6]
    nP = hist.sum((1, 2))
    yP = _safe(hist[..., 1].sum(1), nP)
    climP = nP * yP * (1 - yP)
    mult = np.ones(P) if scheme == "pooled" else _safe(1.0, nP)
    mult = np.where(np.isfinite(mult), mult, 0.0)
    aP = auroc_hist(hist); apP = ap_hist(hist)
    out: dict[str, list] = {}
    for a in range(0, m.shape[0], chunk):
        mc = m[a:a + chunk]; w = mc * mult
        res = {}
        for s, Sp in S.items():
            T = (w @ Sp.reshape(P, -1)).reshape(len(mc), *Sp.shape[1:])
            core, *_ = _core(T, w @ climP, N)
            if s == "fixed10":
                res.update(core)
            for k in ("rel", "res", "resid", "ece"):
                res[f"{k}_{s}"] = core[k]
            if s in keep_bins:
                res[f"T_{s}"] = T
        if scheme == "pooled":
            H = np.einsum("rp,pkc->rkc", mc, hist)
            res["auroc"], res["ap"] = auroc_hist(H), ap_hist(H)
        else:
            for name, v in (("auroc", aP), ("ap", apP)):
                ok = np.isfinite(v); ww = mc * ok
                res[name] = _safe((ww * np.where(ok, v, 0)).sum(1), ww.sum(1))
        res["n_pairs_w"] = (w @ nP)
        for k, v in res.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def reliability_curve(T: np.ndarray, spec: BinSpec):
    """From weighted bin sums T [...,B,6]: n, mean_p, obs_freq (nan where empty)."""
    n = T[..., 0]
    return n, _safe(T[..., 1], n), _safe(T[..., 2], n)


def per_protein_table(hist, N, ids) -> "pd.DataFrame":
    hist = np.asarray(hist, float)
    spec = BinSpec("fixed10", N); ex = BinSpec("exact", N)
    S = bin_features(hist, N, spec); Se = bin_features(hist, N, ex)
    nP = hist.sum((1, 2)); yP = _safe(hist[..., 1].sum(1), nP)
    core, *_ = _core(S, nP * yP * (1 - yP), N)
    ce, *_ = _core(Se, nP * yP * (1 - yP), N)
    df = pd.DataFrame({"protein_id": list(ids), "n_pairs": nP.astype(np.int64),
                       "n_contacts": hist[..., 1].sum(1).astype(np.int64), "n_samples": N})
    for k in ("base_rate", "mean_p", "brier", "brier_unbiased", "brier_clim_protein", "bss", "ece"):
        df[k] = core[k]
    df["rel_fixed10"], df["res_fixed10"], df["resid_fixed10"] = core["rel"], core["res"], core["resid"]
    df["rel_exact"], df["res_exact"] = ce["rel"], ce["res"]
    df["auroc"], df["ap"] = auroc_hist(hist), ap_hist(hist)
    sc = sharpness_counts(hist, N).sum(-1)
    df["frac_p0"] = sc[:, 0] / nP
    df["frac_p_gt_0"] = 1 - df["frac_p0"]
    return df


def sharpness_table(hist, N):
    """Pooled and per-protein-mean fractions per sharpness bin: all / y=0 / y=1 (within-class)."""
    sc = sharpness_counts(np.asarray(hist, float), N)  # [P,22,2]
    rows = {}
    for scheme in ("pooled", "per_protein"):
        for cls, sel in (("all", slice(None)), ("y0", 0), ("y1", 1)):
            c = sc.sum(-1) if cls == "all" else sc[..., sel]
            if scheme == "pooled":
                f = c.sum(0) / max(c.sum(), 1)
            else:
                tot = c.sum(1, keepdims=True); ok = tot[:, 0] > 0
                f = (c[ok] / tot[ok]).mean(0) if ok.any() else np.full(22, np.nan)
            rows[f"frac_{scheme}_{cls}"] = f
    df = pd.DataFrame(rows); df.insert(0, "bin", SHARP_LABELS)
    df["count_pooled_y0"] = sc[..., 0].sum(0); df["count_pooled_y1"] = sc[..., 1].sum(0)
    return df
