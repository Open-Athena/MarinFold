# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample-count sensitivity (nested first-n subsets) and Monte-Carlo vs protein variance.

Finite-sample bias: with p_hat = k/n, k ~ Bin(n, p):  E[(p_hat - y)^2] = (p - y)^2 + p(1-p)/n, so the
plug-in Brier_n over-estimates Brier_inf by E[p(1-p)]/n. Since E[p_hat(1-p_hat)] = p(1-p)(1-1/n), the
unbiased estimator of the bias term is p_hat(1-p_hat)/(n-1), and
    Brier_unbiased = mean[(p_hat - y)^2] - mean[p_hat(1-p_hat)/(n-1)]
is exactly unbiased for Brier_inf (the Brier of the true per-pair sampling probability) when the
n samples are iid. (REL/RES are not corrected here; they carry a similar O(1/n) bias.)
"""

import numpy as np
import pandas as pd

from .aggregate import counts_upto, hist_from_counts, sample_matrix
from .bootstrap import protein_bootstrap

DEFAULT_NS = (16, 32, 64, 128, 256, 512, 1000)


def checkpoints(nmax: int, ns=DEFAULT_NS) -> list[int]:
    out = sorted({n for n in ns if n <= nmax} | {nmax})
    return [n for n in out if n >= 2]


def unbiased_brier(counts, y, n):
    p = np.asarray(counts) / n
    return float(np.mean((p - y) ** 2) - np.mean(p * (1 - p)) / (n - 1))


def protein_convergence(sid, idx, y, U, nmax, ns=DEFAULT_NS) -> dict:
    """Per-protein record for each checkpoint n: histogram, RMSE and max |p_n - p_nmax| over ALL
    eligible pairs (note: the n-subset is nested in the nmax set, so deviation is biased low for n
    close to nmax; it measures stability, not error vs the truth)."""
    cps = checkpoints(nmax, ns)
    cmax = counts_upto(sid, idx, nmax, U).astype(np.float64)
    pmax = cmax / nmax
    rec = {}
    for n in cps:
        c = counts_upto(sid, idx, n, U)
        d = c / n - pmax
        rec[n] = dict(hist=hist_from_counts(c, y, n), rmse=float(np.sqrt(np.mean(d ** 2))),
                      maxabs=float(np.abs(d).max()) if U else 0.0)
    return rec


def sample_bootstrap_brier(sid, idx, y, U, N, R=100, seed=0, chunk=8) -> np.ndarray:
    """Within-protein rollout bootstrap: resample the N samples with replacement R times and return
    the per-protein plug-in Brier of each replicate [R]. (Exposes Monte-Carlo variance only.)"""
    rng = np.random.default_rng(seed)
    first = sid < N  # a protein can have more than N samples; the analysis uses the first N
    M = sample_matrix(sid[first], idx[first], N, U).T.tocsr()  # [U, N]
    y = np.asarray(y, float); out = []
    for a in range(0, R, chunk):
        r = min(chunk, R - a)
        m = rng.multinomial(N, np.full(N, 1.0 / N), size=r).T.astype(np.float32)  # [N, r]
        c = np.asarray(M @ m) / N                                                  # [U, r] p*
        out.append(((c - y[:, None]) ** 2).mean(0))
    return np.concatenate(out)


def convergence_table(records: dict[str, dict], ids, B=500, seed=0) -> pd.DataFrame:
    """records[protein_id][n] -> dict(hist, rmse, maxabs). Rows per (scheme, n)."""
    ids = [p for p in ids if p in records]
    ns = sorted(set.intersection(*[set(records[p]) for p in ids]))
    rows = []
    for n in ns:
        hist = np.stack([records[p][n]["hist"] for p in ids])
        rmse = np.array([records[p][n]["rmse"] for p in ids]); mx = np.array([records[p][n]["maxabs"] for p in ids])
        for scheme in ("per_protein", "pooled"):
            bt = protein_bootstrap(hist, n, scheme, B=B, seed=seed)
            r = {"n": n, "scheme": scheme, "n_proteins": len(ids),
                 "mean_rmse_vs_max": float(rmse.mean()), "max_abs_vs_max": float(mx.max())}
            for k in ("brier", "brier_unbiased", "bss", "bss_unbiased", "rel_fixed10", "res_fixed10",
                      "rel_exact", "res_exact", "auroc", "ap"):
                r[k] = float(bt["point"][k])
                if k in bt["ci"]:
                    r[k + "_lo"], r[k + "_hi"] = bt["ci"][k]
            r["brier_protein_se"] = float(np.nanstd(bt["reps"]["brier"], ddof=1))
            r["finite_sample_bias_est"] = r["brier"] - r["brier_unbiased"]
            rows.append(r)
    return pd.DataFrame(rows)


def variance_components(brier_reps: np.ndarray, hist_max, N, ids=None, B=2000, seed=0) -> dict:
    """Compare the protein-bootstrap SE of the per-protein-mean Brier with the within-protein
    rollout-bootstrap SE. brier_reps [R,P] from sample_bootstrap_brier per protein."""
    P = brier_reps.shape[1]
    mc = brier_reps.mean(1)  # mean over proteins for each rollout-resample
    bt = protein_bootstrap(hist_max, N, "per_protein", B=B, seed=seed)
    prot_se = float(np.nanstd(bt["reps"]["brier"], ddof=1))
    mc_se = float(mc.std(ddof=1))
    # mean of squared per-protein rollout SEs / P^2 is the same quantity if proteins independent
    return dict(protein_bootstrap_se=prot_se, rollout_bootstrap_se=mc_se,
                ratio_rollout_to_protein=mc_se / prot_se if prot_se > 0 else float("nan"),
                n_proteins=P, N=N)
