# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Protein-level (cluster) bootstrap. Each replicate draws P proteins with replacement; metrics are
recomputed from per-protein histograms as multiplicity-weighted sums (no re-reading of pairs)."""

import numpy as np
from scipy.stats import norm

from .metrics import evaluate

SCALARS = ["brier", "brier_unbiased", "bss", "bss_pooled", "base_rate", "brier_clim_protein",
           "brier_clim_pooled", "rel_fixed10", "res_fixed10", "resid_fixed10", "rel_exact",
           "res_exact", "unc", "ece_fixed10", "auroc", "ap", "mean_p"]


def bootstrap_weights(P: int, B: int, seed: int) -> np.ndarray:
    """[B,P] multiplicities of a with-replacement resample of P proteins (fixed seed -> reproducible)."""
    return np.random.default_rng(seed).multinomial(P, np.full(P, 1.0 / P), size=B).astype(float)


def percentile_ci(reps, alpha=0.05):
    return np.nanpercentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)


def bca_ci(theta_hat, reps, jack, alpha=0.05):
    """BCa interval for a scalar. reps [B], jack [P] leave-one-protein-out values."""
    reps = reps[np.isfinite(reps)]
    p0 = np.clip((reps < theta_hat).mean() + 0.5 * (reps == theta_hat).mean(), 1e-6, 1 - 1e-6)
    z0 = norm.ppf(p0)
    jack = jack[np.isfinite(jack)]
    d = jack.mean() - jack
    den = 6 * (np.sum(d ** 2) ** 1.5)
    a = np.sum(d ** 3) / den if den > 0 else 0.0
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        z = norm.ppf(q); adj = norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(np.quantile(reps, adj))
    return tuple(out)


def protein_bootstrap(hist, N, scheme="per_protein", B=2000, seed=0, alpha=0.05, bca=False,
                      keep_bins=("fixed10",)) -> dict:
    """Returns dict(point, reps, ci, bca, B, seed, scheme). point/reps/ci hold scalar metrics
    (and T_<spec> bin sums in point/reps when requested). ci[k] = (lo, hi) percentile."""
    hist = np.asarray(hist, float); P = hist.shape[0]
    mult = bootstrap_weights(P, B, seed)
    point = {k: v[0] for k, v in evaluate(hist, N, None, scheme, keep_bins).items()}
    reps = evaluate(hist, N, mult, scheme, keep_bins)
    ci = {k: tuple(percentile_ci(reps[k], alpha)) for k in SCALARS if k in reps}
    out = dict(point=point, reps=reps, ci=ci, B=B, seed=seed, scheme=scheme, P=P, alpha=alpha)
    if bca:
        jm = 1.0 - np.eye(P)
        jack = evaluate(hist, N, jm, scheme, keep_bins=())
        out["bca"] = {k: bca_ci(point[k], reps[k], jack[k], alpha) for k in SCALARS if k in reps}
    return out


def bin_ci(reps_T, alpha=0.05):
    """Per-bin percentile CIs of mean_p and observed frequency from replicate bin sums [B,nb,6]."""
    n = reps_T[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, of = reps_T[..., 1] / n, reps_T[..., 2] / n
    return percentile_ci(of, alpha), percentile_ci(mp, alpha)


def paired_bootstrap(histA, histB, NA, NB, idsA, idsB, scheme="per_protein", B=2000, seed=0,
                     metrics=("brier", "bss", "auroc", "ap", "rel_fixed10", "res_fixed10"), alpha=0.05):
    """Compare condition A vs B on the SAME proteins (inner join on id) with shared resamples.
    diff = A - B. Returns {metric: dict(diff, lo, hi, p_two_sided)}; p is the bootstrap sign-based
    two-sided p-value 2*min(P(d<=0), P(d>=0)) (floored at 1/(B+1))."""
    ia = {p: k for k, p in enumerate(idsA)}; ib = {p: k for k, p in enumerate(idsB)}
    common = [p for p in idsA if p in ib]
    if not common:
        raise ValueError("no common proteins")
    hA = np.asarray(histA)[[ia[p] for p in common]]; hB = np.asarray(histB)[[ib[p] for p in common]]
    mult = bootstrap_weights(len(common), B, seed)
    rA, rB = evaluate(hA, NA, mult, scheme, ()), evaluate(hB, NB, mult, scheme, ())
    pA, pB = evaluate(hA, NA, None, scheme, ()), evaluate(hB, NB, None, scheme, ())
    res = {}
    for k in metrics:
        d = rA[k] - rB[k]; d = d[np.isfinite(d)]
        lo, hi = percentile_ci(d, alpha)
        p2 = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / (B + 1))
        res[k] = dict(diff=float(pA[k][0] - pB[k][0]), lo=float(lo), hi=float(hi), p_two_sided=float(min(p2, 1)))
    res["_n_proteins"] = len(common)
    return res
