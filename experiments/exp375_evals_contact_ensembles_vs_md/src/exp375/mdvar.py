# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Variation of contacts-v1 contact maps across ATLAS MD frames, and comparison with MarinFold rollouts.

    uv run python -m exp375.mdvar --split pilot30

Reads data/reference_md_frames/{pid}.npz (see `exp375.dataset md-frames`), data/reference (experimental
start-structure map), raw_samples/T1.00/{pid} (read-only, first N_ROLLOUTS samples; optional).
Writes data/mdvar/{per_protein,lag_jaccard,pairs_variable}.parquet + REPORT.md + mdvar.json and plots/mdvar/.
See docs/MDVAR.md.
"""

import argparse
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata, spearmanr

from .config import DEFAULT_ROOT as ROOT
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from .aggregate import eligible_pairs, load_raw, sample_matrix, sample_pair_index
from .dataset import load_md_frames
import matplotlib
matplotlib.use("Agg")  # headless: the analysis writes files and opens no window
import matplotlib.pyplot as plt

N_ROLLOUTS = 256
STABLE, VARIABLE_LO = 0.9, 0.1
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 199)      # frames; 1 frame = 5 x 100 ps = 0.5 ns
CLUSTER_CUTOFFS = (0.3, 0.4, 0.5)               # average-linkage distance (1 - Jaccard)
MAIN_CUTOFF = 0.4
MAJOR_FRAC = 0.05


# ------------------------------------------------------------------------ pure functions (tested)

def jaccard_matrix(A, B=None):
    """Pairwise Jaccard between rows of bool matrices A [n,K], B [m,K] (default A). Empty-vs-empty -> nan."""
    Af = np.asarray(A, np.float32)
    Bf = Af if B is None else np.asarray(B, np.float32)
    inter = Af @ Bf.T
    union = Af.sum(1)[:, None] + Bf.sum(1)[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, np.nan)


def null_jaccard(f, n=200, seed=0):
    """Mean Jaccard between frames drawn independently with per-pair Bernoulli(f_ij): what frame-to-frame Jaccard
    would be if the observed marginals f_ij were kept but all temporal/pair correlation removed."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, len(f))) < np.asarray(f)[None, :]
    return offdiag_mean(jaccard_matrix(X))


def offdiag_mean(J):
    n = len(J)
    if n < 2:
        return float("nan")
    m = ~np.eye(n, dtype=bool)
    return float(np.nanmean(J[m]))


def lag_jaccard(J, rep, lags=LAGS):
    """Mean Jaccard of frame t vs t+lag within the same replicate (frames ordered by time within replicate).
    Returns {lag: mean} (nan when no pairs)."""
    out = {}
    rep = np.asarray(rep)
    for lag in lags:
        v = []
        for r in np.unique(rep):
            idx = np.flatnonzero(rep == r)
            if len(idx) > lag:
                v.append(J[idx[:-lag], idx[lag:]])
        out[lag] = float(np.nanmean(np.concatenate(v))) if v else float("nan")
    return out


def within_between(J, rep):
    rep = np.asarray(rep)
    same = rep[:, None] == rep[None, :]
    eye = np.eye(len(J), dtype=bool)
    return float(np.nanmean(J[same & ~eye])), float(np.nanmean(J[~same]))


def cluster_counts(J, cutoffs=CLUSTER_CUTOFFS, major_frac=MAJOR_FRAC):
    """Average-linkage hierarchical clustering on D = 1 - J; for each cutoff return (#clusters, #clusters holding
    >= major_frac of the frames). nan in J is treated as distance 1."""
    n = len(J)
    if n < 2:
        return {c: (1, 1) for c in cutoffs}
    D = 1.0 - np.nan_to_num(J, nan=0.0)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    D = np.clip(D, 0, None)
    Z = linkage(squareform(D, checks=False), method="average")
    out = {}
    for c in cutoffs:
        lab = fcluster(Z, t=c, criterion="distance")
        sizes = np.bincount(lab)[1:]
        out[c] = (int(len(sizes)), int((sizes >= major_frac * n).sum()))
    return out


def exp_vs_frames(M, pairs, exp_pairs, L):
    """Jaccard of the experimental map vs each frame. M bool [F,K] over `pairs`; exp_pairs [E,2]."""
    ucode = pairs[:, 0].astype(np.int64) * L + pairs[:, 1]
    ecode = np.unique(exp_pairs[:, 0].astype(np.int64) * L + exp_pairs[:, 1]) if len(exp_pairs) else np.zeros(0, np.int64)
    idx = np.searchsorted(ucode, ecode)
    idc = np.minimum(idx, max(len(ucode) - 1, 0))
    hit = (idx < len(ucode)) & (ucode[idc] == ecode) if len(ucode) else np.zeros(len(ecode), bool)
    inter = M[:, idc[hit]].sum(1).astype(float)
    nf = M.sum(1).astype(float)
    union = len(ecode) + nf - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, np.nan)


def frame_stats(M, rep, pairs, L, exp_pairs=None):
    """All MD-only per-protein statistics for a bool [F,K] matrix."""
    F, K = M.shape
    f = M.mean(0)
    n_c = M.sum(1)
    J = jaccard_matrix(M)
    w, b = within_between(J, rep)
    lj = lag_jaccard(J, rep)
    cl = cluster_counts(J)
    core = f >= VARIABLE_LO                      # drop 'rare' pairs (f<0.1): Jaccard on the non-rare union only
    Jc = jaccard_matrix(M[:, core]) if core.any() else np.full_like(J, np.nan)
    Jn = null_jaccard(f)
    r = {"n_frames": F, "n_union_pairs": K, "contacts_per_frame_mean": float(n_c.mean()),
         "contacts_per_frame_sd": float(n_c.std(ddof=1)) if F > 1 else float("nan"),
         "f_mean_over_union": float(f.mean()) if K else float("nan"),
         "f_median_over_union": float(np.median(f)) if K else float("nan"),
         "frac_stable": float((f >= STABLE).mean()) if K else float("nan"),
         "frac_variable": float(((f >= VARIABLE_LO) & (f < STABLE)).mean()) if K else float("nan"),
         "frac_rare": float((f < VARIABLE_LO).mean()) if K else float("nan"),
         "n_stable": int((f >= STABLE).sum()), "n_variable": int(((f >= VARIABLE_LO) & (f < STABLE)).sum()),
         "n_rare": int((f < VARIABLE_LO).sum()),
         "jaccard_all_mean": offdiag_mean(J), "jaccard_within_rep": w, "jaccard_between_rep": b,
         "jaccard_core_mean": offdiag_mean(Jc), "jaccard_indep_null": Jn,
         "jaccard_adjacent_frame": lj[1], **{f"jaccard_lag{k}": v for k, v in lj.items()},
         "jaccard_offdiag_p05": float(np.nanpercentile(J[~np.eye(F, dtype=bool)], 5)),
         "jaccard_offdiag_p95": float(np.nanpercentile(J[~np.eye(F, dtype=bool)], 95))}
    for c, (n, nm) in cl.items():
        r[f"n_clusters_{c}"] = n
        r[f"n_major_clusters_{c}"] = nm
    if exp_pairs is not None:
        je = exp_vs_frames(M, pairs, exp_pairs, L)
        r.update({"exp_n_contacts": int(len(exp_pairs)), "exp_jaccard_mean": float(np.nanmean(je)),
                  "exp_jaccard_sd": float(np.nanstd(je)), "exp_jaccard_min": float(np.nanmin(je)),
                  "exp_jaccard_max": float(np.nanmax(je)),
                  "exp_jaccard_first50": float(np.nanmean(je[np.concatenate([np.flatnonzero(rep == q)[:50] for q in np.unique(rep)])])),
                  "exp_f_mean": float(np.mean(np.isin(
                      exp_pairs[:, 0].astype(np.int64) * L + exp_pairs[:, 1],
                      pairs[:, 0].astype(np.int64) * L + pairs[:, 1]) * 1.0))})
    return r, J, f


def partial_spearman(x, y, z=None):
    """Spearman correlation of x,y, optionally partialling out covariates z [n] or [n,k] (rank-residual method)."""
    x, y = rankdata(x), rankdata(y)
    if z is None:
        return float(np.corrcoef(x, y)[0, 1])
    Z = np.column_stack([rankdata(c) for c in np.atleast_2d(np.asarray(z, float)).reshape(len(x), -1).T] if np.ndim(z) > 1
                        else [rankdata(z)])
    Z = np.column_stack([np.ones(len(x)), Z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_corr(x, y, z=None, B=2000, seed=0):
    """(point, lo, hi, n) for (partial) Spearman with a protein bootstrap (percentile 95% CI)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = None if z is None else np.asarray(z, float)
    ok = np.isfinite(x) & np.isfinite(y) & (np.ones(len(x), bool) if z is None else np.isfinite(z).reshape(len(x), -1).all(1))
    x, y = x[ok], y[ok]
    z = None if z is None else z[ok]
    n = len(x)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), n
    pt = partial_spearman(x, y, z)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(B):
        k = rng.integers(0, n, n)
        if np.ptp(x[k]) == 0 or np.ptp(y[k]) == 0:
            continue
        reps.append(partial_spearman(x[k], y[k], None if z is None else z[k]))
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return pt, float(lo), float(hi), n


def boot_mean(v, B=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)])
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------------ rollouts

def load_rollout_matrix(pid, L, resolved, n=N_ROLLOUTS, root=ROOT, temperature="T1.00"):
    """Read-only. Returns (R sparse csr [n_samples, U] over the eligible universe, iu, ju, finished) or None."""
    d = root / "raw_samples" / temperature / pid
    if not d.exists():
        return None
    raw = load_raw(d)
    if raw is None:
        return None
    iu, ju = eligible_pairs(L, resolved)
    sid, idx, _ = sample_pair_index(raw, L, iu, ju)
    n = min(n, raw.n)
    keep = sid < n
    R = sample_matrix(sid[keep], idx[keep], n, len(iu)).tocsr()
    R.data[:] = 1
    return R, iu, ju, raw.finished[:n]


def sparse_jaccard(R):
    R = R.astype(np.float32)
    inter = (R @ R.T).toarray()
    s = np.asarray(R.sum(1)).ravel()
    union = s[:, None] + s[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, np.nan)


def rollout_stats(R, iu, ju, L, md_pairs, M, exp_pairs):
    """Rollout-only and rollout-vs-MD/exp statistics. All maps live in the eligible universe (iu, ju)."""
    ucode = iu.astype(np.int64) * L + ju
    n = R.shape[0]
    J = sparse_jaccard(R)
    nc = np.asarray(R.sum(1)).ravel()
    out = {"n_rollouts": n, "rollout_contacts_mean": float(nc.mean()), "rollout_contacts_sd": float(nc.std(ddof=1)),
           "rollout_jaccard_mean": offdiag_mean(J), "rollout_empty_frac": float((nc == 0).mean())}
    # map MD / exp into the same universe columns
    def to_cols(pairs):
        code = pairs[:, 0].astype(np.int64) * L + pairs[:, 1]
        idx = np.searchsorted(ucode, code)
        idc = np.minimum(idx, len(ucode) - 1)
        ok = (idx < len(ucode)) & (ucode[idc] == code)
        return idc, ok
    # MD frames restricted to universe columns -> dense over universe columns that occur in MD
    cm, okm = to_cols(md_pairs)
    # build sparse [F, U]
    Fm = sp.csr_matrix(M[:, okm].astype(np.float32))
    Fm = sp.csr_matrix((Fm.data, cm[okm][Fm.indices], Fm.indptr), shape=(M.shape[0], len(ucode)))
    inter = (R.astype(np.float32) @ Fm.T).toarray()
    union = nc[:, None] + np.asarray(Fm.sum(1)).ravel()[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        cross = np.where(union > 0, inter / union, np.nan)
    out["rollout_vs_md_jaccard_mean"] = float(np.nanmean(cross))
    ce, oke = to_cols(exp_pairs)
    e = np.zeros(len(ucode), np.float32)
    e[ce[oke]] = 1
    ne = float(len(exp_pairs))
    inter_e = np.asarray(R @ e).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        je = inter_e / (nc + ne - inter_e)
        prec = np.where(nc > 0, inter_e / nc, np.nan)
        rec = inter_e / ne if ne > 0 else np.full(n, np.nan)
    out.update({"rollout_vs_exp_jaccard_mean": float(np.nanmean(je)), "rollout_precision_vs_exp": float(np.nanmean(prec)),
                "rollout_recall_vs_exp": float(np.nanmean(rec)),
                "rollout_f1_vs_exp": float(np.nanmean(np.where(nc + ne > 0, 2 * inter_e / (nc + ne), np.nan)))})
    # per-pair p over the universe and MD f over the universe
    p = np.asarray(R.sum(0)).ravel() / n
    f = np.zeros(len(ucode), np.float32)
    f[cm[okm]] = M[:, okm].mean(0)
    return out, J, p, f


# ------------------------------------------------------------------------ driver

def run(split="pilot30", out_summ=None, out_fig=None, root=ROOT, B=2000, make_figs=True):
    suffix = "" if split == "pilot30" else f"_{split}"
    out_summ = out_summ or root / "data" / f"mdvar{suffix}"
    out_fig = out_fig or root / "plots" / f"mdvar{suffix}"
    out_summ.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)
    prot = pd.read_parquet(root / "data" / "proteins.parquet")
    prot = prot[prot["in_" + split]].sort_values("length")
    rows, lagrows, pairrows, Js, Hs = [], [], [], {}, {}
    for r in prot.itertuples():
        pid = r.protein_id
        fp = root / "data" / "reference_md_frames" / f"{pid}.npz"
        if not fp.exists():
            print("skip (no frames)", pid)
            continue
        d = load_md_frames(pid, root / "data" / "reference_md_frames")
        L = d["length"]
        ref = np.load(root / "data" / "reference" / f"{pid}.npz")
        st, J, f = frame_stats(d["M"], d["replicate"], d["pairs"], L, ref["pairs"])
        st.update({"protein_id": pid, "length": L, "avg_RMSF": r.avg_RMSF, "stratum": r.stratum,
                   "rigidity": str(r.stratum).split("/")[0], "af2_difficulty": str(r.stratum).split("/")[1],
                   "mean_plddt_atlas": r.mean_plddt_atlas})
        Js[pid] = (J, d["replicate"])
        Hs[pid] = f
        for lag in LAGS:
            lagrows.append({"protein_id": pid, "lag_frames": lag, "lag_ns": lag * 0.5, "jaccard": st[f"jaccard_lag{lag}"]})
        # rollouts
        ro = load_rollout_matrix(pid, L, ref["resolved"], root=root)
        if ro is not None:
            R, iu, ju, fin = ro
            rs, RJ, p, fu = rollout_stats(R, iu, ju, L, d["pairs"], d["M"], ref["pairs"])
            rs["rollout_finished_frac"] = float(np.mean(fin))
            st.update(rs)
            var = (fu >= VARIABLE_LO) & (fu < STABLE)
            sta = fu >= STABLE
            rare = (fu > 0) & (fu < VARIABLE_LO)
            for name, m in (("variable", var), ("stable", sta), ("rare", rare)):
                st[f"p_mean_{name}"] = float(p[m].mean()) if m.any() else float("nan")
                st[f"p_spread_{name}"] = float((p[m] * (1 - p[m])).mean()) if m.any() else float("nan")
            st["spearman_p_f_variable"] = float(spearmanr(p[var], fu[var])[0]) if var.sum() > 5 and np.ptp(p[var]) > 0 else float("nan")
            st["spearman_p_f_union"] = float(spearmanr(p[fu > 0], fu[fu > 0])[0]) if (fu > 0).sum() > 5 and np.ptp(p[fu > 0]) > 0 else float("nan")
            st["mean_abs_err_variable"] = float(np.abs(p[var] - fu[var]).mean()) if var.any() else float("nan")
            sel = var
            pairrows.append(pd.DataFrame({"protein_id": pid, "i": iu[sel], "j": ju[sel], "p": p[sel], "f": fu[sel]}))
            Js[pid] = (J, d["replicate"], RJ)
        rows.append(st)
        print(pid, L, round(st["jaccard_all_mean"], 3), round(st.get("rollout_jaccard_mean", np.nan), 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out_summ / "per_protein.parquet", index=False)
    pd.DataFrame(lagrows).to_parquet(out_summ / "lag_jaccard.parquet", index=False)
    pairs_df = pd.concat(pairrows) if pairrows else pd.DataFrame(columns=["protein_id", "i", "j", "p", "f"])
    pairs_df.to_parquet(out_summ / "pairs_variable.parquet", index=False)
    summ = summarise(df, pairs_df, B)
    (out_summ / "mdvar.json").write_text(json.dumps(summ, indent=1, default=float))
    write_report(df, summ, out_summ / "REPORT.md", split)
    if make_figs:
        make_figures(df, Js, Hs, pairs_df, out_fig, split, out_summ)
    return df, summ


def summarise(df, pairs_df, B=2000):
    s = {"n_proteins": int(len(df)), "cutoffs": {"stable_f_ge": STABLE, "variable_f_ge": VARIABLE_LO, "main_cluster_cutoff": MAIN_CUTOFF}}
    for c in ("jaccard_all_mean", "jaccard_core_mean", "jaccard_indep_null", "jaccard_within_rep", "jaccard_between_rep", "jaccard_adjacent_frame", "jaccard_lag199",
              "contacts_per_frame_mean", "frac_stable", "frac_variable", "frac_rare", "exp_jaccard_mean",
              f"n_clusters_{MAIN_CUTOFF}", f"n_major_clusters_{MAIN_CUTOFF}"):
        s[c] = {"median": float(df[c].median()), "q25": float(df[c].quantile(.25)), "q75": float(df[c].quantile(.75)),
                "mean_ci": boot_mean(df[c].values, B)}
    # pooled share of union pairs
    tot = df[["n_stable", "n_variable", "n_rare"]].sum()
    s["pooled_pair_shares"] = (tot / tot.sum()).to_dict()
    # contacts of the *time-averaged* map: share of contact-frames that come from variable pairs is not stored here
    by = {}
    for k, g in df.groupby("rigidity"):
        by[k] = {c: float(g[c].median()) for c in ("jaccard_all_mean", "frac_variable", "frac_stable", "exp_jaccard_mean")}
        by[k]["n"] = int(len(g))
    s["by_rigidity"] = by
    s["corr_md"] = {}
    for tgt in ("jaccard_all_mean", "frac_variable", "exp_jaccard_mean", f"n_clusters_{MAIN_CUTOFF}"):
        for cov, name in ((None, "raw"), ("length", "ctrl_length")):
            z = None if cov is None else df[cov].values
            s["corr_md"][f"avg_RMSF_vs_{tgt}__{name}"] = boot_corr(df["avg_RMSF"], df[tgt], z, B)
        s["corr_md"][f"length_vs_{tgt}__raw"] = boot_corr(df["length"], df[tgt], None, B)
    ro = df.dropna(subset=["rollout_jaccard_mean"]) if "rollout_jaccard_mean" in df else df.iloc[:0]
    s["n_with_rollouts"] = int(len(ro))
    if len(ro) >= 5:
        for c in ("rollout_jaccard_mean", "rollout_contacts_mean", "rollout_vs_md_jaccard_mean", "rollout_vs_exp_jaccard_mean",
                  "rollout_precision_vs_exp", "rollout_f1_vs_exp", "spearman_p_f_variable", "spearman_p_f_union",
                  "mean_abs_err_variable", "p_spread_variable", "p_spread_stable", "p_spread_rare"):
            s[c] = {"median": float(ro[c].median()), "q25": float(ro[c].quantile(.25)), "q75": float(ro[c].quantile(.75)),
                    "mean_ci": boot_mean(ro[c].values, B)}
        s["ratio_rollout_J_over_md_J"] = {"median": float((ro.rollout_jaccard_mean / ro.jaccard_all_mean).median())}
        s["ratio_contacts_rollout_over_frame"] = {"median": float((ro.rollout_contacts_mean / ro.contacts_per_frame_mean).median()),
                                                  "mean_ci": boot_mean(ro.rollout_contacts_mean / ro.contacts_per_frame_mean, B)}
        s["spread_variable_minus_stable"] = boot_mean((ro.p_spread_variable - ro.p_spread_stable).values, B)
        pr = ro.rollout_precision_vs_exp.values
        pl = ro.mean_plddt_atlas.values
        cor = {}
        # does rollout-to-rollout agreement track MD frame-to-frame agreement?
        for xname, yname in (("jaccard_all_mean", "rollout_jaccard_mean"), ("avg_RMSF", "rollout_jaccard_mean"),
                             ("frac_variable", "p_spread_variable"), ("jaccard_all_mean", "rollout_vs_md_jaccard_mean"),
                             ("jaccard_all_mean", "spearman_p_f_variable")):
            for covname, z in (("none", None), ("precision_vs_exp", pr), ("plddt", pl), ("length", ro.length.values),
                               ("precision+length", np.column_stack([pr, ro.length.values]))):
                cor[f"{xname}__{yname}__ctrl_{covname}"] = boot_corr(ro[xname].values, ro[yname].values, z, B)
        s["corr_rollout_md"] = cor
        # pooled per-pair (variable pairs): rank corr of p and f, bootstrap over proteins
        if len(pairs_df):
            groups = {k: g for k, g in pairs_df.groupby("protein_id")}
            ids = list(groups)
            rng = np.random.default_rng(0)
            pt = spearmanr(pairs_df.p, pairs_df.f)[0]
            reps = []
            for _ in range(min(B, 1000)):
                pick = rng.integers(0, len(ids), len(ids))
                g = pd.concat([groups[ids[k]] for k in pick])
                if g.p.nunique() > 1:
                    reps.append(spearmanr(g.p, g.f)[0])
            s["pooled_pair_spearman_variable"] = {"point": float(pt), "ci": np.percentile(reps, [2.5, 97.5]).tolist(),
                                                  "n_pairs": int(len(pairs_df)), "n_proteins": len(ids)}
    return s


def _f(v, n=3):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{n}f}"


def write_report(df, s, path, split):
    L = [f"# MD contact-map variation (split `{split}`, n={s['n_proteins']} proteins)\n",
         "Generated by `uv run python -m exp375.mdvar`. Methods and caveats: docs/MDVAR.md. Contact definition: contacts-v1 "
         "(pyconfind degree >= 0.001, j-i >= 6, native residues); 600 frames/protein = 3 replicates x 200 frames (every 5th, 0.5 ns apart).\n",
         "## Headline (median over proteins [IQR]; 95% protein-bootstrap CI of the mean)\n",
         "| quantity | median [q25, q75] | mean (95% CI) |", "|---|---|---|"]
    for k, lab in (("jaccard_all_mean", "MD frame-to-frame Jaccard (all pairs of frames)"),
                   ("jaccard_core_mean", "  same, only pairs with f>=0.1 (rare pairs dropped)"),
                   ("jaccard_indep_null", "  null: independent Bernoulli(f_ij) frames"),
                   ("jaccard_within_rep", "  within replicate"), ("jaccard_between_rep", "  between replicates"),
                   ("jaccard_adjacent_frame", "  adjacent frames (0.5 ns)"), ("jaccard_lag199", "  lag 199 frames (99.5 ns)"),
                   ("contacts_per_frame_mean", "contacts per MD frame"),
                   ("frac_stable", "share of ever-in-contact pairs that are stable (f>=0.9)"),
                   ("frac_variable", "  variable (0.1<=f<0.9)"), ("frac_rare", "  rare (0<f<0.1)"),
                   ("exp_jaccard_mean", "Jaccard(exp start map, MD frame)"),
                   (f"n_clusters_{MAIN_CUTOFF}", f"# clusters (avg-linkage, cut at 1-J={MAIN_CUTOFF})"),
                   (f"n_major_clusters_{MAIN_CUTOFF}", "  clusters with >=5% of frames"),
                   ("rollout_jaccard_mean", "MarinFold rollout-to-rollout Jaccard (256 rollouts, T=1)"),
                   ("rollout_contacts_mean", "contacts per rollout"),
                   ("rollout_vs_md_jaccard_mean", "Jaccard(rollout, MD frame)"),
                   ("rollout_vs_exp_jaccard_mean", "Jaccard(rollout, exp)"),
                   ("rollout_precision_vs_exp", "rollout precision vs exp"),
                   ("p_spread_variable", "mean p(1-p) on MD-variable pairs"), ("p_spread_stable", "mean p(1-p) on MD-stable pairs"),
                   ("spearman_p_f_variable", "per-protein Spearman(p, f) on MD-variable pairs")):
        if k in s:
            v = s[k]
            m = v["mean_ci"]
            L.append(f"| {lab} | {_f(v['median'])} [{_f(v['q25'])}, {_f(v['q75'])}] | {_f(m[0])} ({_f(m[1])}, {_f(m[2])}) |")
    if "ratio_rollout_J_over_md_J" in s:
        L.append(f"\nMedian per-protein ratio rollout Jaccard / MD Jaccard: {_f(s['ratio_rollout_J_over_md_J']['median'])}; "
                 f"contacts per rollout / per frame: {_f(s['ratio_contacts_rollout_over_frame']['median'])} "
                 f"(mean {_f(s['ratio_contacts_rollout_over_frame']['mean_ci'][0])}, CI {_f(s['ratio_contacts_rollout_over_frame']['mean_ci'][1])}-{_f(s['ratio_contacts_rollout_over_frame']['mean_ci'][2])}).")
    ps = s["pooled_pair_shares"]
    L.append(f"\nPooled over proteins, ever-in-contact pairs: stable {ps['n_stable']:.3f}, variable {ps['n_variable']:.3f}, rare {ps['n_rare']:.3f}.\n")
    L += ["## By ATLAS rigidity (medians)", "", "| stratum | n | MD Jaccard | frac variable | frac stable | Jaccard(exp, frame) |", "|---|---|---|---|---|---|"]
    for k, v in s["by_rigidity"].items():
        L.append(f"| {k} | {v['n']} | {_f(v['jaccard_all_mean'])} | {_f(v['frac_variable'])} | {_f(v['frac_stable'])} | {_f(v['exp_jaccard_mean'])} |")
    L += ["", "## Spearman correlations among MD statistics (95% protein-bootstrap CI)", "", "| pair | rho | lo | hi | n |", "|---|---|---|---|---|"]
    for k, v in s["corr_md"].items():
        L.append(f"| {k} | {_f(v[0], 2)} | {_f(v[1], 2)} | {_f(v[2], 2)} | {v[3]} |")
    if "corr_rollout_md" in s:
        L += ["", f"## Rollout spread vs MD flexibility (n={s['n_with_rollouts']} proteins with rollouts)",
              "Partial Spearman = rank-residual method controlling for the named covariate(s).", "",
              "| x | y | control | rho | lo | hi | n |", "|---|---|---|---|---|---|---|"]
        for k, v in s["corr_rollout_md"].items():
            x, y, c = k.split("__")
            L.append(f"| {x} | {y} | {c.replace('ctrl_', '')} | {_f(v[0], 2)} | {_f(v[1], 2)} | {_f(v[2], 2)} | {v[3]} |")
        if "pooled_pair_spearman_variable" in s:
            q = s["pooled_pair_spearman_variable"]
            L.append(f"\nPooled per-pair Spearman(p_ij, f_ij) over MD-variable pairs: {_f(q['point'])} "
                     f"(protein-bootstrap CI {_f(q['ci'][0])}, {_f(q['ci'][1])}; {q['n_pairs']} pairs, {q['n_proteins']} proteins).")
        d = s["spread_variable_minus_stable"]
        L.append(f"Mean p(1-p) on MD-variable minus MD-stable pairs: {_f(d[0])} (CI {_f(d[1])}, {_f(d[2])}).")
    cols = (["protein_id", "length", "stratum", "avg_RMSF", "contacts_per_frame_mean", "frac_variable", "jaccard_all_mean",
             "jaccard_between_rep", f"n_major_clusters_{MAIN_CUTOFF}", "exp_jaccard_mean"]
            + [c for c in ("rollout_jaccard_mean", "rollout_contacts_mean", "rollout_precision_vs_exp") if c in df])
    L += ["", "## Per protein", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        L.append("| " + " | ".join(x if isinstance(x, str) else _f(float(x), 2) for x in r) + " |")
    path.write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------ figures

def make_figures(df, Js, Hs, pairs_df, outdir, split, summ_dir):
    col = {"rigid": "#2a6f97", "flexible": "#d1495b"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # 1. heatmaps: rigid / flexible median-J examples + least stable
    ex = []
    for rg in ("rigid", "flexible"):
        g = df[df.rigidity == rg].sort_values("jaccard_all_mean")
        if len(g):
            ex.append((rg + " (median)", g.iloc[len(g) // 2].protein_id))
    low = df.sort_values("jaccard_all_mean").iloc[0].protein_id
    if low not in [e[1] for e in ex]:
        ex.append(("least stable", low))
    fig, axs = plt.subplots(1, len(ex), figsize=(4.3 * len(ex), 4.1), squeeze=False)
    for ax, (lab, pid) in zip(axs[0], ex):
        J, rep = Js[pid][0], Js[pid][1]
        im = ax.imshow(J, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        for b in np.flatnonzero(np.diff(rep)) + 0.5:
            ax.axhline(b, c="w", lw=.6); ax.axvline(b, c="w", lw=.6)
        r = df[df.protein_id == pid].iloc[0]
        ax.set_title(f"{lab}: {pid}\nL={r.length}, RMSF={r.avg_RMSF:.1f} A, mean J={r.jaccard_all_mean:.2f}", fontsize=8)
        ax.set_xlabel("MD frame (R1|R2|R3)"); ax.set_ylabel("MD frame")
    fig.colorbar(im, ax=axs.ravel().tolist(), label="Jaccard of contact maps", shrink=.8)
    fig.savefig(outdir / "jaccard_heatmaps.png", dpi=160, bbox_inches="tight"); fig.savefig(outdir / "jaccard_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. rollout J vs MD J
    if "rollout_jaccard_mean" in df and df.rollout_jaccard_mean.notna().any():
        ro = df.dropna(subset=["rollout_jaccard_mean"])
        fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9))
        ax = axs[0]
        for rg, g in ro.groupby("rigidity"):
            ax.scatter(g.jaccard_all_mean, g.rollout_jaccard_mean, s=14 + g.length / 8, c=col[rg], alpha=.8, label=rg, edgecolor="w", lw=.4)
        lim = [0, 1]
        ax.plot(lim, lim, "k:", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("MD frame-to-frame Jaccard"); ax.set_ylabel("MarinFold rollout-to-rollout Jaccard"); ax.legend(frameon=False, title="ATLAS")
        ax.set_title("map variability: model vs MD (size ~ L)")
        ax = axs[1]
        for rg, g in ro.groupby("rigidity"):
            ax.scatter(g.contacts_per_frame_mean, g.rollout_contacts_mean, s=16, c=col[rg], alpha=.8, edgecolor="w", lw=.4)
        m = max(ro.contacts_per_frame_mean.max(), ro.rollout_contacts_mean.max()) * 1.05
        ax.plot([0, m], [0, m], "k:", lw=.8)
        ax.set_xlabel("contacts per MD frame"); ax.set_ylabel("contacts per rollout")
        ax.set_title("contact counts")
        ax = axs[2]
        for rg, g in ro.groupby("rigidity"):
            ax.scatter(g.avg_RMSF, g.rollout_jaccard_mean, s=16, c=col[rg], alpha=.8, edgecolor="w", lw=.4)
        ax.set_xscale("log"); ax.set_xlabel("ATLAS avg RMSF (A)"); ax.set_ylabel("rollout Jaccard"); ax.set_title("rollout spread vs flexibility")
        fig.tight_layout(); fig.savefig(outdir / "rollout_vs_md_jaccard.png", dpi=160); fig.savefig(outdir / "rollout_vs_md_jaccard.pdf")
        plt.close(fig)
        if len(pairs_df):
            fig, ax = plt.subplots(figsize=(4.8, 4.4))
            h = ax.hexbin(pairs_df.f, pairs_df.p, gridsize=35, extent=(0.1, 0.9, 0, 1), bins="log", cmap="magma_r", mincnt=1)
            ax.plot([0.1, 0.9], [0.1, 0.9], "c:", lw=1); ax.set_xlabel("MD frequency f_ij"); ax.set_ylabel("MarinFold p_ij")
            ax.set_title("MD-variable pairs (0.1<=f<0.9)"); fig.colorbar(h, label="log10 #pairs")
            fig.tight_layout(); fig.savefig(outdir / "p_vs_f_variable_pairs.png", dpi=160); fig.savefig(outdir / "p_vs_f_variable_pairs.pdf"); plt.close(fig)

    # 3. f histograms + composition bars
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    bins = np.linspace(0, 1, 41)
    for rg in ("rigid", "flexible"):
        ids = df[df.rigidity == rg].protein_id
        allf = np.concatenate([Hs[i] for i in ids])
        axs[0].hist(allf, bins=bins, weights=np.full(len(allf), 1 / len(allf)), histtype="step", color=col[rg], lw=1.5, label=f"{rg} (n={len(ids)})")
    axs[0].set_yscale("log"); axs[0].set_xlabel("MD frequency f_ij (pairs with f>0)"); axs[0].set_ylabel("fraction of pairs"); axs[0].legend(frameon=False)
    axs[0].set_title("pooled f_ij histogram")
    o = df.sort_values("frac_stable")
    x = np.arange(len(o))
    axs[1].bar(x, o.frac_stable, color="#2a6f97", label="stable f>=0.9")
    axs[1].bar(x, o.frac_variable, bottom=o.frac_stable, color="#e9c46a", label="variable")
    axs[1].bar(x, o.frac_rare, bottom=o.frac_stable + o.frac_variable, color="#bbbbbb", label="rare f<0.1")
    axs[1].set_xlabel("protein (sorted)"); axs[1].set_ylabel("share of ever-in-contact pairs"); axs[1].legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1))
    for rg in ("rigid", "flexible"):
        g = df[df.rigidity == rg]
        axs[2].scatter(g.avg_RMSF, g.frac_variable, c=col[rg], s=16, alpha=.85, label=rg)
    axs[2].set_xscale("log"); axs[2].set_xlabel("ATLAS avg RMSF (A)"); axs[2].set_ylabel("share of variable contacts"); axs[2].legend(frameon=False)
    fig.tight_layout(); fig.savefig(outdir / "f_histograms.png", dpi=160); fig.savefig(outdir / "f_histograms.pdf"); plt.close(fig)

    # 4. lag curves + exp-vs-frame
    lag = pd.read_parquet(summ_dir / "lag_jaccard.parquet")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    rig = df.set_index("protein_id").rigidity
    for pid, g in lag.groupby("protein_id"):
        axs[0].plot(g.lag_ns, g.jaccard, c=col[rig[pid]], alpha=.45, lw=1)
    axs[0].set_xscale("log"); axs[0].set_xlabel("lag within replicate (ns)"); axs[0].set_ylabel("mean Jaccard"); axs[0].set_title("decorrelation of contact maps")
    for rg, g in df.groupby("rigidity"):
        axs[1].scatter(g.jaccard_all_mean, g.exp_jaccard_mean, c=col[rg], s=16, alpha=.85, label=rg)
    axs[1].plot([0, 1], [0, 1], "k:", lw=.8); axs[1].set_xlabel("MD frame-to-frame Jaccard"); axs[1].set_ylabel("Jaccard(exp map, MD frame)"); axs[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(outdir / "lag_and_exp.png", dpi=160); fig.savefig(outdir / "lag_and_exp.pdf"); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="exp375.mdvar")
    # `full` is not a choice: its proteins above 400 residues have no stratum, and the rigidity groups need one
    ap.add_argument("--split", default="pilot30", choices=["benchmark", "pilot", "pilot30", "intermediate", "table80"])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-figs", action="store_true")
    a = ap.parse_args(argv)
    run(a.split, B=a.boot, make_figs=not a.no_figs)


if __name__ == "__main__":
    main()
