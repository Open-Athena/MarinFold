# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnostics for the gap between the reconstructed and the original issue #375 Brier table.

Nothing here claims to recover the original protein list or forecaster definitions (neither is recoverable).
It maps how sensitive each number is to reconstruction choices:
  1. protein subset (strata, length, Jaccard) with protein-bootstrap CIs and a forking-paths null,
  2. scored-pair universe / MD-frame selection (climatology),
  3. AF2 forecaster definition (hard / degree / pLDDT-weighted / pLDDT-masked / recalibrated bound),
  4. MarinFold forecaster alternatives (plug-in, bias-corrected, shrunk, N),
  5. confidence split (jaccard vs entropy, with CIs and a split-fraction sweep).

CPU only; reads raw_samples/T1.00 (read-only) and data/reference*. Writes data/brier_diag, plots/brier_diag.
CLI: uv run python -m exp375.brier_diag [--B 2000] [--seed 0] [--no-plots]
"""

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import aggregate as ag
from . import repro375 as rp
from .bootstrap import bootstrap_weights, percentile_ci
from .config import DEFAULT_ROOT, Paths
import matplotlib
matplotlib.use("Agg")  # headless: the analysis writes files and opens no window
import matplotlib.pyplot as plt
from .plots import _save

TARGET = dict(marinfold=0.104, af2=0.102, exp=0.149, clim=0.224)
TARGET_CONF = dict(marinfold=0.083, af2=0.104, exp=0.152, clim=0.233)
TARGET_LEAST = dict(marinfold=0.165, af2=0.097, exp=0.138, clim=0.197)
NS_MF = (128, 256, 512, 1000)
THIN_N = (300, 150, 100, 60)
PLDDT_CUTS = (70, 80, 90)


# ============================================================================ pure helpers (unit-tested)
def shrunk_p(k, n, alpha):
    """Additive-smoothed forecast (k + alpha) / (n + 2 alpha)."""
    return (np.asarray(k, float) + alpha) / (n + 2.0 * alpha)


def brier_bias_correction(p, n):
    """Per-pair E[p_hat(1-p_hat)]/(n-1) estimate of the plug-in Brier inflation (p_hat = k/n)."""
    p = np.asarray(p, float)
    return p * (1 - p) / (n - 1)


def thin_frequencies(f, n_frames_src, n_new, rng):
    """Binomial thinning of MD frequencies f (over n_frames_src frames) to n_new frames, i.i.d.-frame approximation."""
    f = np.asarray(f, float)
    return rng.binomial(n_new, np.clip(f, 0, 1)) / n_new


def pair_plddt_weight(plddt, iu, ju):
    """min(pLDDT_i, pLDDT_j)/100 per pair."""
    s = np.asarray(plddt, float) / 100.0
    return np.minimum(s[iu], s[ju])


def wmean_reps(x, ok, w, mult):
    """Point estimate and bootstrap replicates of sum(m w x)/sum(m w) over valid entries."""
    ww = np.asarray(w, float) * ok
    xx = np.where(ok, x, 0.0)
    den = ww.sum()
    point = float((ww * xx).sum() / den) if den > 0 else np.nan
    mw = mult * ww
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = (mw @ xx) / mw.sum(1)
    return point, reps


def clim_pooled_reps(n, sf, mult, weighting):
    """Pooled-f climatology Brier (constant forecast c = pooled mean f), bootstrap-aware.
    weighting: 'per_protein' (mean over proteins of per-pair mean) or 'pooled' (pair-weighted)."""
    n, sf = np.asarray(n, float), np.asarray(sf, float)
    ok = n > 0
    nn = np.where(ok, n, 1.0)
    fbar = np.where(ok, sf / nn, 0.0)
    m = np.vstack([np.ones(len(n)), mult]) * ok
    C = (m @ sf) / (m @ n)
    b = C[:, None] ** 2 - 2 * C[:, None] * fbar[None] + fbar[None]
    w = m if weighting == "per_protein" else m * n
    v = (w * b).sum(1) / w.sum(1)
    return float(v[0]), v[1:]


def subset_distance(mf, ex, cl, target=TARGET):
    """|MF-0.104| + |Exp-0.149| + |clim-0.224| for subset means (vectorised over leading axis)."""
    return np.abs(mf - target["marinfold"]) + np.abs(ex - target["exp"]) + np.abs(cl - target["clim"])


def forking_null(x_mf, x_ex, x_cl, sizes, R=4000, seed=0):
    """Random-subset null for a family of K named subsets of the given sizes.
    Returns (per-subset p: fraction of same-size random subsets at least as close to the targets,
             family-wise p: fraction of random families whose BEST member is at least as close as the observed best,
             observed distances, null min distances)."""
    rng = np.random.default_rng(seed)
    P = len(x_mf)
    D_null = np.empty((len(sizes), R))
    for k, m in enumerate(sizes):
        idx = np.argsort(rng.random((R, P)), 1)[:, :m]
        D_null[k] = subset_distance(x_mf[idx].mean(1), x_ex[idx].mean(1), x_cl[idx].mean(1))
    return D_null


# ============================================================================ data
@dataclass
class PB:
    pid: str
    L: int
    iu: np.ndarray
    ju: np.ndarray
    f: np.ndarray
    counts: dict          # n -> counts over universe
    exp: np.ndarray
    expd: np.ndarray
    af2: np.ndarray | None
    af2d: np.ndarray | None
    plddt: np.ndarray | None
    jaccard: float = np.nan
    entropy: float = np.nan
    n_avail: int = 0
    f_frames: int = 600

    def p(self, n=512):
        return self.counts[n] / n


def degree_vec(pairs, degree, iu, ju, L):
    return rp._freq_vector(pairs, degree, iu, ju, L)


def load_pb(paths: Paths, pid, T=1.0, ns=NS_MF, Nmain=512, jmax=200):
    ref = np.load(paths.reference / f"{pid}.npz"); L = len(ref["resolved"])
    iu, ju = ag.eligible_pairs(L, ref["resolved"])
    md = np.load(paths.reference_md / f"{pid}.npz")
    f = rp._freq_vector(md["pairs"], md["freq"], iu, ju, L)
    exp, _ = ag.labels_from_reference(ref["pairs"], iu, ju, L)
    expd = degree_vec(ref["pairs"], ref["degree"], iu, ju, L)
    af2 = af2d = None
    fa = paths.reference_af2 / f"{pid}.npz"
    if fa.exists():
        z = np.load(fa)
        af2, _ = ag.labels_from_reference(z["pairs"], iu, ju, L)
        af2d = degree_vec(z["pairs"], z["degree"], iu, ju, L)
    tsv = paths.data / "raw" / "atlas" / "entries" / pid / f"{pid}_pLDDT.tsv"
    plddt = pd.read_csv(tsv, sep="\t")["pLDDT"].to_numpy(float) if tsv.exists() else None
    if plddt is not None and len(plddt) != L:
        plddt = None
    raw = ag.load_raw(paths.with_temperature(T).raw / pid, verify=True)
    if raw is None or raw.n < Nmain:
        # PB.p(Nmain) divides the counts by Nmain, so fewer rollouts would give frequencies that are too low
        raise RuntimeError(f"{pid} T={T}: need {Nmain} rollouts, have {0 if raw is None else raw.n}")
    sid, idx, _ = ag.sample_pair_index(raw, L, iu, ju)
    counts = {}
    for n in (*ns, Nmain):
        if n <= raw.n:
            counts[n] = ag.counts_upto(sid, idx, n, len(iu)).astype(np.int32)
    J = rp.mean_pairwise_jaccard(sid, idx, Nmain, len(iu), jmax)
    H = rp.mean_entropy_bits(counts[Nmain] / Nmain)
    return PB(pid, L, iu, ju, f, counts, exp.astype(float), expd, None if af2 is None else af2.astype(float), af2d,
              plddt, J, H, raw.n)


# ============================================================================ universes and forecasters
def universe_defs():
    """name -> (fn(pb, f) -> mask, description). `f` may be a thinned frequency vector."""
    def p_(pb): return pb.p(512)
    U = {
        "md": (lambda pb, f: f > 0, "f>0 (reconstruction headline)"),
        "f_or_ref": (lambda pb, f: (f > 0) | (pb.exp > 0), "f>0 or experimental contact"),
        "all": (lambda pb, f: np.ones(len(f), bool), "all eligible pairs"),
        "md_f>=0.01": (lambda pb, f: f >= 0.01, "f>=0.01"),
        "md_f>=0.05": (lambda pb, f: f >= 0.05, "f>=0.05"),
        "md_f>=0.10": (lambda pb, f: f >= 0.10, "f>=0.10"),
        "f>0_or_p>=0.01": (lambda pb, f: (f > 0) | (p_(pb) >= 0.01), "f>0 or MarinFold p>=0.01"),
        "f>0_or_p>=0.05": (lambda pb, f: (f > 0) | (p_(pb) >= 0.05), "f>0 or MarinFold p>=0.05"),
        "exp_or_f>=0.01": (lambda pb, f: (pb.exp > 0) | (f >= 0.01), "experimental contact or f>=0.01"),
        "exp_or_f>=0.05": (lambda pb, f: (pb.exp > 0) | (f >= 0.05), "experimental contact or f>=0.05"),
        "exp_or_f>=0.10": (lambda pb, f: (pb.exp > 0) | (f >= 0.10), "experimental contact or f>=0.10"),
    }
    for c in PLDDT_CUTS:
        U[f"md_plddt>={c}"] = ((lambda pb, f, c=c: (f > 0) & (pair_plddt_weight(pb.plddt, pb.iu, pb.ju) * 100 >= c)
                                if pb.plddt is not None else f > 0), f"f>0 and both residues AF2-pLDDT>={c}")
    return U


def forecasts(pb: PB):
    """name -> q over the eligible-pair grid (None if not available)."""
    q = {"marinfold": pb.p(512), "exp": pb.exp, "exp_degree": pb.expd,
         "mf_shrunk_a0.5": shrunk_p(pb.counts[512], 512, 0.5), "mf_shrunk_a1": shrunk_p(pb.counts[512], 512, 1.0),
         "mf_hard_p>=0.5": (pb.p(512) >= 0.5).astype(float)}
    for n in (128, 256, 1000):
        q[f"mf_n{n}"] = pb.counts[n] / n if n in pb.counts else None
    if pb.af2 is not None:
        q["af2"] = pb.af2; q["af2_degree"] = pb.af2d
        if pb.plddt is not None:
            w = pair_plddt_weight(pb.plddt, pb.iu, pb.ju)
            q["af2_x_plddt"] = pb.af2 * w; q["af2_degree_x_plddt"] = pb.af2d * w
            for c in (70, 90):
                q[f"af2_zero_plddt<{c}"] = pb.af2 * (w * 100 >= c)
    if pb.plddt is not None:
        q["exp_x_plddt"] = pb.exp * pair_plddt_weight(pb.plddt, pb.iu, pb.ju)
    return q


def score_protein(pb: PB, f, mask, fc):
    """Per-pair mean Brier vs MD frames of each forecaster over `mask`, plus bookkeeping."""
    n = int(mask.sum()); ff = f[mask]
    r = dict(n=n, sum_f=float(ff.sum()))
    if n == 0:
        return r
    for name, q in fc.items():
        r[name] = np.nan if q is None else float(rp.brier_vs_frames(q[mask], ff).mean())
    p = pb.p(512)[mask]
    r["marinfold_unbiased"] = r["marinfold"] - float(brier_bias_correction(p, 512).mean())
    c = ff.mean(); r["clim_protein"] = float(c * (1 - c))
    return r


def _nanmean_quiet(v):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(v))


def build_long(pbs, B_thin_draws=5, seed=0):
    """Long table: protein x variant -> scores. Includes binomially thinned MD-frame variants."""
    U = universe_defs(); rows = []
    for k, pb in enumerate(pbs):
        fc = forecasts(pb)
        for u, (fn, _) in U.items():
            rows.append(dict(protein_id=pb.pid, variant=u, **score_protein(pb, pb.f, fn(pb, pb.f), fc)))
        for nfr in THIN_N:
            acc = []
            for r in range(B_thin_draws):
                rng = np.random.default_rng([seed, k, nfr, r])
                fn_ = thin_frequencies(pb.f, pb.f_frames, nfr, rng)
                acc.append(score_protein(pb, fn_, fn_ > 0, fc))
            keys = set().union(*[a.keys() for a in acc])
            rows.append(dict(protein_id=pb.pid, variant=f"md_thin{nfr}frames",
                             **{kk: _nanmean_quiet([a.get(kk, np.nan) for a in acc]) for kk in keys}))
    return pd.DataFrame(rows)


def recal_scores(pbs, universe, names, edges=rp.DEFAULT_EDGES):
    """In-sample (optimistic) recalibration lower bound: replace q by the pooled mean MD frequency in its q-bin."""
    fn = universe_defs()[universe][0]
    out = {}
    for name in names:
        have = [(pb, forecasts(pb).get(name)) for pb in pbs]
        have = [(pb, q) for pb, q in have if q is not None]
        e = np.array(edges, float); e[-1] += 1e-9
        S, C = np.zeros(len(e)), np.zeros(len(e))
        masks = {}
        for pb, q in have:
            m = fn(pb, pb.f); masks[pb.pid] = m
            b = np.clip(np.searchsorted(e, q[m] + 1e-12, side="right") - 1, 0, len(e) - 2)
            S += np.bincount(b, pb.f[m], len(e)); C += np.bincount(b, minlength=len(e))
        mapv = np.where(C > 0, S / np.maximum(C, 1), 0.0)
        for pb, q in have:
            m = masks[pb.pid]
            b = np.clip(np.searchsorted(e, q[m] + 1e-12, side="right") - 1, 0, len(e) - 2)
            out.setdefault(pb.pid, {})[f"recal_{name}"] = float(rp.brier_vs_frames(mapv[b], pb.f[m]).mean())
    return pd.DataFrame(out).T.rename_axis("protein_id")


# ============================================================================ aggregation with protein bootstrap
def aggregate_table(W: pd.DataFrame, sel, cols, B=2000, seed=0, diffs=(), alpha=0.05):
    """W: index protein_id; columns per-protein per-pair-mean Brier + n, sum_f. Aggregates over the selected proteins
    with protein bootstrap (shared resamples). Returns rows with value/lo/hi for per_protein and pooled weighting."""
    W = W[np.asarray(sel)]
    P = len(W)
    if P == 0:
        return pd.DataFrame()
    mult = bootstrap_weights(P, B, seed)
    n, sf = W["n"].to_numpy(float), W["sum_f"].to_numpy(float)
    rows = []
    for agg in ("per_protein", "pooled"):
        w = np.ones(P) if agg == "per_protein" else n
        cache = {}
        for c in cols:
            if c not in W.columns:
                continue
            x = W[c].to_numpy(float); ok = np.isfinite(x) & (n > 0)
            pt, reps = wmean_reps(x, ok, w, mult); cache[c] = (x, ok)
            lo, hi = percentile_ci(reps, alpha) if np.isfinite(reps).any() else (np.nan, np.nan)
            rows.append(dict(aggregation=agg, forecaster=c, value=pt, lo=lo, hi=hi, n_proteins=int(ok.sum())))
        pt, reps = clim_pooled_reps(n, sf, mult, agg)
        lo, hi = percentile_ci(reps, alpha)
        rows.append(dict(aggregation=agg, forecaster="clim_pooled", value=pt, lo=lo, hi=hi, n_proteins=int((n > 0).sum())))
        for a, b in diffs:
            if a in cache and b in cache:
                (xa, oa), (xb, ob) = cache[a], cache[b]; ok = oa & ob
                pt, reps = wmean_reps(xa - xb, ok, w, mult)
                lo, hi = percentile_ci(reps, alpha) if np.isfinite(reps).any() else (np.nan, np.nan)
                rows.append(dict(aggregation=agg, forecaster=f"{a}-{b}", value=pt, lo=lo, hi=hi, n_proteins=int(ok.sum())))
    d = pd.DataFrame(rows)
    d["pooled_base_rate"] = float(sf.sum() / max(n.sum(), 1)); d["n_pairs"] = int(n.sum())
    return d


def wide_for(long: pd.DataFrame, variant, extra=None):
    W = long[long.variant == variant].set_index("protein_id").drop(columns="variant")
    if extra is not None:
        W = W.join(extra)
    return W


# ============================================================================ tasks
def protein_table(pbs, paths: Paths):
    prot = pd.read_parquet(paths.proteins).set_index("protein_id")
    rows = []
    for pb in pbs:
        r = prot.loc[pb.pid]
        rows.append(dict(protein_id=pb.pid, length=pb.L, stratum=r.stratum, rigidity=r.stratum.split("/")[0],
                         af2_difficulty=r.stratum.split("/")[1], avg_RMSF=float(r.avg_RMSF),
                         mean_plddt_atlas=float(r.mean_plddt_atlas), jaccard=pb.jaccard, neg_entropy=-pb.entropy,
                         af2_available=pb.af2 is not None, n_raw_samples=pb.n_avail,
                         md_base_rate=float(pb.f[pb.f > 0].mean()), n_md_pairs=int((pb.f > 0).sum())))
    A = pd.DataFrame(rows)
    for m in ("jaccard", "entropy"):
        col = "jaccard" if m == "jaccard" else "neg_entropy"
        conf, _ = rp.split_confident(A[col])
        A[f"conf_{m}"] = conf
    return A.set_index("protein_id")


def named_subsets(A: pd.DataFrame):
    s = {}
    L = A.length; J = A.jaccard
    s["all"] = np.ones(len(A), bool)
    s["easy (AF2 pLDDT)"] = (A.af2_difficulty == "easy").to_numpy()
    s["hard (AF2 pLDDT)"] = (A.af2_difficulty == "hard").to_numpy()
    s["rigid (RMSF)"] = (A.rigidity == "rigid").to_numpy()
    s["flexible (RMSF)"] = (A.rigidity == "flexible").to_numpy()
    for r in ("rigid", "flexible"):
        for d in ("easy", "hard"):
            s[f"{r}/{d}"] = ((A.rigidity == r) & (A.af2_difficulty == d)).to_numpy()
    s["jaccard-confident (22)"] = A.conf_jaccard.to_numpy()
    s["jaccard-least (8)"] = ~A.conf_jaccard.to_numpy()
    s["entropy-confident (22)"] = A.conf_entropy.to_numpy()
    s["entropy-least (8)"] = ~A.conf_entropy.to_numpy()
    s["high-Jaccard half"] = (J >= J.median()).to_numpy()
    s["low-Jaccard half"] = (J < J.median()).to_numpy()
    s["short (<=median len)"] = (L <= L.median()).to_numpy()
    s["long (>median len)"] = (L > L.median()).to_numpy()
    s["len<=150"] = (L <= 150).to_numpy()
    s["len<=250"] = (L <= 250).to_numpy()
    s["RMSF<=median"] = (A.avg_RMSF <= A.avg_RMSF.median()).to_numpy()
    s["RMSF>median"] = (A.avg_RMSF > A.avg_RMSF.median()).to_numpy()
    s["AF2 available (25)"] = A.af2_available.to_numpy()
    s["easy & jaccard-confident"] = ((A.af2_difficulty == "easy") & A.conf_jaccard).to_numpy()
    s["rigid & jaccard-confident"] = ((A.rigidity == "rigid") & A.conf_jaccard).to_numpy()
    return s


def task1(long, A, B, seed, R=4000):
    out, dist = [], []
    subs = named_subsets(A)
    for u in ("md", "f_or_ref", "all"):
        W = wide_for(long, u).loc[A.index]
        for name, sel in subs.items():
            t = aggregate_table(W, sel, ["marinfold", "exp", "af2", "clim_protein"], B, seed,
                                diffs=[("marinfold", "exp"), ("marinfold", "af2")])
            t.insert(0, "subset", name); t.insert(0, "universe", u); t["n_subset"] = int(sel.sum())
            out.append(t)
    T1 = pd.concat(out, ignore_index=True)
    # distance to targets (md universe, per-protein aggregation) and forking-paths null
    W = wide_for(long, "md").loc[A.index]
    x_mf, x_ex, x_cl = W.marinfold.to_numpy(), W.exp.to_numpy(), W.clim_protein.to_numpy()
    names = [k for k, v in subs.items() if k != "all" and 5 <= v.sum() < len(A)]
    sizes = [int(subs[k].sum()) for k in names]
    Dn = forking_null(x_mf, x_ex, x_cl, sizes, R, seed)
    for k, nm in enumerate(names):
        m = subs[nm]
        d = float(subset_distance(x_mf[m].mean(), x_ex[m].mean(), x_cl[m].mean()))
        dist.append(dict(subset=nm, n=sizes[k], marinfold=x_mf[m].mean(), exp=x_ex[m].mean(), clim_protein=x_cl[m].mean(),
                         distance_to_targets=d, p_same_size_random=float((Dn[k] <= d).mean())))
    D = pd.DataFrame(dist)
    obs_min = D.distance_to_targets.min()
    fam_p = float((Dn.min(0) <= obs_min).mean())
    D.attrs["family_p"] = fam_p; D["family_min_distance"] = obs_min; D["family_wise_p_best"] = fam_p
    D["all_distance"] = float(subset_distance(x_mf.mean(), x_ex.mean(), x_cl.mean()))
    # extreme selection (illustration of selection pressure needed)
    order = np.argsort(x_mf)
    ext = pd.DataFrame([dict(best_m=m, marinfold=x_mf[order[:m]].mean(), exp=x_ex[order[:m]].mean(),
                             clim_protein=x_cl[order[:m]].mean(), mean_len=A.length.to_numpy()[order[:m]].mean())
                        for m in (30, 25, 22, 20, 15, 10, 8)])
    # per-protein correlations
    corr = []
    Wd = W.join(A)
    Wd["mf_minus_exp"] = Wd.marinfold - Wd.exp
    for y in ("marinfold", "exp", "mf_minus_exp", "clim_protein"):
        for xcol in ("length", "avg_RMSF", "mean_plddt_atlas", "jaccard", "neg_entropy", "md_base_rate"):
            r = float(pd.Series(Wd[y]).corr(Wd[xcol], method="spearman"))
            corr.append(dict(y=y, x=xcol, spearman=r))
    frac_mf_better = float((x_mf < x_ex).mean())
    return T1, D, ext, pd.DataFrame(corr), frac_mf_better


def task2(long, A, B, seed):
    variants = list(universe_defs().keys()) + [f"md_thin{n}frames" for n in THIN_N]
    cols = ["marinfold", "marinfold_unbiased", "exp", "af2", "clim_protein"]
    af2_ok = A.af2_available.to_numpy()
    out = []
    for v in variants:
        W = wide_for(long, v).loc[A.index]
        for label, sel in (("all30", np.ones(len(A), bool)), ("af2_25", af2_ok)):
            t = aggregate_table(W, sel, cols, B, seed, diffs=[("marinfold", "exp"), ("af2", "exp")])
            t.insert(0, "variant", v); t.insert(1, "proteins", label); out.append(t)
    T = pd.concat(out, ignore_index=True)
    T["descr"] = T.variant.map({k: d for k, (_, d) in universe_defs().items()}).fillna("MD frequencies binomially thinned to fewer frames, then f>0 (i.i.d. approx.)")
    return T


def task3(pbs, long, A, B, seed):
    af2_ok = A.af2_available.to_numpy()
    names_af = ["af2", "af2_degree", "af2_x_plddt", "af2_degree_x_plddt", "af2_zero_plddt<70", "af2_zero_plddt<90"]
    names_exp = ["exp", "exp_degree", "exp_x_plddt"]
    out = []
    for u in ("md", "f_or_ref", "md_f>=0.05", "md_plddt>=70", "md_plddt>=80", "md_plddt>=90"):
        extra = None
        if u in ("md", "f_or_ref"):
            have = [pb for pb in pbs]
            extra = pd.concat([recal_scores(have, u, ["marinfold", "exp", "exp_degree", "af2", "af2_degree", "af2_x_plddt"])], axis=1)
        W = wide_for(long, u, extra).loc[A.index]
        cols = ["marinfold", "clim_protein"] + names_exp + names_af + ([c for c in W.columns if c.startswith("recal_")])
        t = aggregate_table(W, af2_ok, cols, B, seed,
                            diffs=[("af2", "exp"), ("af2_degree", "exp"), ("af2_x_plddt", "exp"), ("af2_degree_x_plddt", "exp"),
                                   ("af2_degree", "exp_degree"), ("marinfold", "af2")])
        t.insert(0, "universe", u); out.append(t)
    return pd.concat(out, ignore_index=True)


def task4(pbs, long, A, B, seed):
    cols = ["marinfold", "marinfold_unbiased", "mf_shrunk_a0.5", "mf_shrunk_a1", "mf_n128", "mf_n256", "mf_hard_p>=0.5", "exp"]
    out = []
    for u in ("md", "f_or_ref"):
        extra = recal_scores(pbs, u, ["marinfold"])
        W = wide_for(long, u, extra).loc[A.index]
        t = aggregate_table(W, np.ones(len(A), bool), cols + ["recal_marinfold"], B, seed,
                            diffs=[("mf_shrunk_a1", "marinfold"), ("mf_n256", "marinfold"), ("marinfold_unbiased", "marinfold"),
                                   ("marinfold", "exp")])
        t.insert(0, "universe", u); t.insert(1, "proteins", "all30"); out.append(t)
        # N=1000 on the 10 proteins that have it
        has = np.array([1000 in pb.counts for pb in pbs])
        W2 = W.copy()
        t = aggregate_table(W2, has, ["marinfold", "mf_n1000", "mf_n256"], B, seed, diffs=[("mf_n1000", "marinfold")])
        t.insert(0, "universe", u); t.insert(1, "proteins", f"N1000_subset({int(has.sum())})"); out.append(t)
    # expected Brier of n-rollout forecasters (bias-corrected infinite-n Brier + E[p(1-p)]/n), md universe
    exp_rows = []
    for u in ("md",):
        fn = universe_defs()[u][0]
        per = []
        for pb in pbs:
            m = fn(pb, pb.f); p = pb.p(512)[m]; f = pb.f[m]
            binf = float((rp.brier_vs_frames(p, f) - brier_bias_correction(p, 512)).mean())
            v = float((p * (1 - p)).mean() * 512 / 511)
            per.append((binf, v))
        per = np.array(per)
        for n in (1, 4, 16, 64, 512, 100000):
            exp_rows.append(dict(universe=u, n_rollouts=n, expected_brier_per_protein_mean=float((per[:, 0] + per[:, 1] / n).mean())))
    return pd.concat(out, ignore_index=True), pd.DataFrame(exp_rows)


def task5(long, A, B, seed):
    rows, sweep = [], []
    for u in ("md", "f_or_ref"):
        W = wide_for(long, u).loc[A.index]
        for method, col in (("jaccard", "jaccard"), ("entropy", "neg_entropy")):
            conf, thr = rp.split_confident(A[col])
            for grp, sel in (("confident", conf), ("least_confident", ~conf), ("all", np.ones(len(A), bool))):
                t = aggregate_table(W, sel, ["marinfold", "exp", "af2", "clim_protein"], B, seed,
                                    diffs=[("marinfold", "exp"), ("marinfold", "af2")])
                t.insert(0, "universe", u); t.insert(1, "split", method); t.insert(2, "group", grp)
                t["n_group"] = int(sel.sum()); t["threshold"] = thr; rows.append(t)
            for nl in range(2, 17):
                order = np.argsort(A[col].to_numpy(), kind="stable")
                low = np.zeros(len(A), bool); low[order[:nl]] = True
                for grp, sel in (("confident", ~low), ("least_confident", low)):
                    x = W[["marinfold", "exp", "clim_protein"]].to_numpy()[sel]
                    sweep.append(dict(universe=u, split=method, n_low=nl, group=grp, n=int(sel.sum()),
                                      marinfold=x[:, 0].mean(), exp=x[:, 1].mean(), clim_protein=x[:, 2].mean()))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(sweep)


# ============================================================================ figures
STR_COL = {"rigid/easy": "#2a6f97", "rigid/hard": "#8ecae6", "flexible/easy": "#d1495b", "flexible/hard": "#f4a259"}


def make_figures(A, long, T1, T3, T2, figdir):
    W = wide_for(long, "md").loc[A.index]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    lim = (0.0, max(W.marinfold.max(), W.exp.max()) * 1.08)
    for ax in axs:
        ax.plot(lim, lim, "--", color="0.5", lw=1); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_xlabel("Experimental-structure Brier (vs MD frames, f>0 pairs)"); ax.set_ylabel("MarinFold Brier")
        ax.axhline(0.104, color="k", lw=0.6, ls=":"); ax.axvline(0.149, color="k", lw=0.6, ls=":")
    for s, c in STR_COL.items():
        m = (A.stratum == s).to_numpy()
        axs[0].scatter(W.exp[m], W.marinfold[m], c=c, s=24 + A.length[m] * 0.25, edgecolor="k", lw=0.4, label=s)
    axs[0].legend(frameon=False, fontsize=8, title="stratum (size ~ length)", loc="upper left")
    sc = axs[1].scatter(W.exp, W.marinfold, c=A.jaccard, cmap="viridis", s=24 + A.length * 0.25, edgecolor="k", lw=0.4)
    plt.colorbar(sc, ax=axs[1], fraction=0.046, label="mean pairwise rollout Jaccard (high = rollouts agree = confident)")
    axs[0].set_title("per protein: MarinFold vs Exp Brier; dotted = original 'All' targets", fontsize=9)
    axs[1].set_title("same, colored by rollout Jaccard", fontsize=9)
    _save(fig, figdir, "scatter_marinfold_vs_exp")

    # forest of subset means
    d = T1[(T1.universe == "md") & (T1.aggregation == "per_protein")]
    subs = list(dict.fromkeys(d.subset))
    fig, axs = plt.subplots(1, 3, figsize=(13, 0.28 * len(subs) + 1.8), sharey=True)
    for ax, (fc, tgt, ttl) in zip(axs, (("marinfold", 0.104, "MarinFold"), ("exp", 0.149, "Experimental"), ("clim_protein", 0.224, "Climatology (per-protein mean f)"))):
        for k, s in enumerate(subs):
            r = d[(d.subset == s) & (d.forecaster == fc)].iloc[0]
            ax.errorbar(r.value, k, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt="o", color="#1f4e79" if s != "all" else "#c0392b", ms=4, capsize=2)
        ax.axvline(tgt, color="k", ls="--", lw=1); ax.set_title(f"{ttl} (target {tgt})", fontsize=9)
        ax.set_yticks(range(len(subs))); ax.set_yticklabels([f"{s} (n={int(d[d.subset == s].n_subset.iloc[0])})" for s in subs], fontsize=8)
        ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Subset means (universe f>0, per-protein mean) with 95% protein-bootstrap CI; exploratory, not a reproduction", fontsize=10)
    _save(fig, figdir, "forest_subset_means")

    # AF2 variants
    d = T3[(T3.universe == "md") & (T3.aggregation == "per_protein")]
    d = d[d.forecaster.isin(["marinfold", "exp", "exp_degree", "af2", "af2_degree", "af2_x_plddt", "af2_degree_x_plddt",
                             "af2_zero_plddt<70", "af2_zero_plddt<90", "clim_protein", "recal_af2", "recal_af2_degree", "recal_exp", "recal_marinfold"])]
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(d) + 1.4))
    for k, (_, r) in enumerate(d.iterrows()):
        ax.errorbar(r.value, k, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt="o", color="#1f4e79", ms=4, capsize=2)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.forecaster, fontsize=8); ax.invert_yaxis()
    ax.axvline(0.102, color="#2a9d8f", ls="--", label="original AF2 0.102"); ax.axvline(0.149, color="k", ls=":", label="original Exp 0.149")
    ax.legend(frameon=False, fontsize=8); ax.set_xlabel("Brier vs MD frames (25 proteins with AF2; universe f>0)")
    ax.set_title("AF2 / Exp forecaster definitions; recal_* = in-sample recalibration lower bound", fontsize=9)
    _save(fig, figdir, "af2_variants")

    # universe sensitivity
    d = T2[(T2.proteins == "all30") & (T2.aggregation == "per_protein") & T2.forecaster.isin(["marinfold", "exp", "clim_protein", "clim_pooled"])]
    vs = list(dict.fromkeys(d.variant))
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(vs) + 1.6))
    for fc, c, off, tgt in (("marinfold", "#1f4e79", -0.2, 0.104), ("exp", "#d1495b", 0, 0.149), ("clim_protein", "#6a994e", 0.2, 0.224)):
        for k, v in enumerate(vs):
            r = d[(d.variant == v) & (d.forecaster == fc)].iloc[0]
            ax.errorbar(r.value, k + off, xerr=[[r.value - r.lo], [r.hi - r.value]], fmt="o", color=c, ms=3.5, capsize=1.5, label=fc if k == 0 else None)
        ax.axvline(tgt, color=c, ls="--", lw=0.8)
    ax.set_yticks(range(len(vs))); ax.set_yticklabels(vs, fontsize=8); ax.invert_yaxis(); ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("Brier vs MD frames (per-protein mean, 30 proteins); dashed = original targets"); ax.set_xlim(0, 0.45)
    ax.set_title("Scored-pair universe / frame-count sensitivity", fontsize=9)
    _save(fig, figdir, "universe_sensitivity")


# ============================================================================ report
def _md(df, fmt="{:.3f}"):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(L)


def _cell(r):
    return f"{r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if np.isfinite(r.value) else "nan"


def _pivot(t, index, cols, agg="per_protein"):
    d = t[t.aggregation == agg]
    rows = []
    for key, g in d.groupby(index, sort=False):
        row = dict(zip(index if isinstance(index, list) else [index], key if isinstance(key, tuple) else (key,)))
        for c in cols:
            h = g[g.forecaster == c]
            row[c] = _cell(h.iloc[0]) if len(h) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def _by_forecaster(t, keys, agg="per_protein"):
    """Rows = forecaster, columns = combinations of `keys` (e.g. universe, proteins); cells = value [CI]."""
    d = t[t.aggregation == agg].copy()
    d["_k"] = d[keys].astype(str).agg(" / ".join, axis=1)
    order = list(dict.fromkeys(d.forecaster)); ks = list(dict.fromkeys(d["_k"]))
    rows = []
    for f in order:
        row = {"forecaster": f}
        for k in ks:
            h = d[(d.forecaster == f) & (d["_k"] == k)]
            row[k] = _cell(h.iloc[0]) if len(h) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(out, A, T1, D, ext, corr, frac_better, T2, T3, T4, T4b, T5, sweep, cfg):
    L = ["# Brier diagnostics (data/brier_diag)", "",
         f"Proteins: {cfg['n_proteins']} (pilot30 reconstruction), T=1, N=512 rollouts, B={cfg['B']} protein-bootstrap resamples, seed {cfg['seed']}.",
         "All values are per-pair mean Brier vs MD frames, then mean over proteins (per_protein) unless stated. Brackets = 95% percentile CI over proteins.",
         "The original protein list and forecaster definitions are NOT recoverable; everything below is exploratory sensitivity analysis, not a reproduction.",
         "Targets (original 'All'): MarinFold 0.104, AF2 0.102, Exp 0.149, climatology 0.224.", "",
         "## Task 1: protein-selection sensitivity (universe f>0)", ""]
    d = T1[T1.universe == "md"]
    L += [_md(_pivot(d.assign(sub=d.subset + " (n=" + d.n_subset.astype(str) + ")"), ["sub"],
                      ["marinfold", "exp", "af2", "clim_protein", "marinfold-exp"])), ""]
    L += [f"Fraction of proteins with MarinFold Brier < Exp Brier (universe f>0): {frac_better:.2f}.", "",
          "### Distance of each named subset to the three targets (|MF-.104|+|Exp-.149|+|clim-.224|), with a random-subset null", "",
          f"Family-wise p (probability that a family of the same {len(D)} subset sizes, drawn at random from these 30 proteins, contains a member at least as close as the closest named subset): {D.family_wise_p_best.iloc[0]:.3f}.",
          f"All-30 distance: {D.all_distance.iloc[0]:.3f}.", "",
          _md(D.sort_values("distance_to_targets")[["subset", "n", "marinfold", "exp", "clim_protein", "distance_to_targets", "p_same_size_random"]]), "",
          "### Extreme selection (illustration only): mean over the m proteins with lowest MarinFold Brier", "", _md(ext), "",
          "### Per-protein Spearman correlations (universe f>0)", "", _md(corr.pivot(index="y", columns="x", values="spearman").reset_index()), "",
          "### Universe f_or_ref and all (same subsets)", ""]
    for u in ("f_or_ref", "all"):
        d = T1[T1.universe == u]
        L += [f"#### universe {u}", "", _md(_pivot(d.assign(sub=d.subset + " (n=" + d.n_subset.astype(str) + ")"), ["sub"],
                                                 ["marinfold", "exp", "af2", "clim_protein"], "per_protein"), "{:.4f}"), ""]
    L += ["## Task 2: universe / climatology / frame-count sensitivity (per-protein mean; 30 proteins)", ""]
    d = T2[T2.proteins == "all30"]
    P = _pivot(d, ["variant"], ["marinfold", "marinfold_unbiased", "exp", "af2", "clim_protein", "clim_pooled"])
    P.insert(1, "n_pairs", [int(d[d.variant == v].n_pairs.iloc[0]) for v in P.variant]); P.insert(2, "base_rate", [f"{d[d.variant == v].pooled_base_rate.iloc[0]:.3f}" for v in P.variant])
    L += [_md(P), "", "Pooled (pair-weighted) aggregation:", "",
          _md(_pivot(d, ["variant"], ["marinfold", "exp", "af2", "clim_protein", "clim_pooled"], "pooled")), "",
          "Thinned-frame variants are an i.i.d.-frame binomial approximation (they can only shrink the universe); "
          "MD frequencies at other strides need pyconfind on the xtc and were NOT recomputed.", "",
          "## Task 3: AF2 / Exp forecaster definitions (25 proteins with AF2; per-protein mean)", ""]
    L += [_md(_by_forecaster(T3, ["universe"])), ""]
    L += ["## Task 4: MarinFold forecaster alternatives (columns: universe / protein set)", "", _md(_by_forecaster(T4, ["universe", "proteins"])), "",
          "Expected Brier of an n-rollout forecaster (bias-corrected):", "", _md(T4b, "{:.4f}"), "",
          "## Task 5: confidence split", ""]
    for u in ("md", "f_or_ref"):
        d = T5[T5.universe == u]
        L += [f"### universe {u}", "", _md(_pivot(d.assign(g=d.split + "/" + d.group + " (n=" + d.n_group.astype(str) + ")"), ["g"],
                                                 ["marinfold", "exp", "af2", "clim_protein", "marinfold-exp", "marinfold-af2"])), ""]
    L += ["### Split-fraction sweep (n_low least-confident proteins; universe f>0)", "",
          _md(sweep[sweep.universe == "md"].drop(columns="universe"), "{:.3f}"), ""]
    (out / "REPORT.md").write_text("\n".join(L))


# ============================================================================ driver
def run(root=DEFAULT_ROOT, B=2000, seed=0, make_plots=True):
    paths = Paths(Path(root))
    out = paths.root / "data" / "brier_diag"; out.mkdir(parents=True, exist_ok=True)
    figdir = paths.root / "plots" / "brier_diag"
    cfg0 = json.loads((paths.root / "data" / "repro375" / "repro375.json").read_text())
    ids = cfg0["protein_ids"]
    pbs = [load_pb(paths, pid) for pid in ids]
    A = protein_table(pbs, paths)
    ref = pd.read_parquet(paths.root / "data" / "repro375" / "confidence_scores.parquet").set_index("protein_id")
    dj = float((ref.jaccard.reindex(A.index) - A.jaccard).abs().max())
    long = build_long(pbs, seed=seed)
    T1, D, ext, corr, frac_better = task1(long, A, B, seed)
    T2 = task2(long, A, B, seed)
    T3 = task3(pbs, long, A, B, seed)
    T4, T4b = task4(pbs, long, A, B, seed)
    T5, sweep = task5(long, A, B, seed)
    cfg = dict(n_proteins=len(pbs), B=B, seed=seed, protein_ids=ids, max_abs_jaccard_diff_vs_repro375=dj)
    A.reset_index().to_parquet(out / "protein_attrs.parquet", index=False)
    long.to_parquet(out / "per_protein_scores.parquet", index=False)
    for name, df in dict(task1_subsets=T1, task1_distance=D, task1_extreme=ext, task1_corr=corr, task2_universe=T2, task3_af2=T3,
                         task4_marinfold=T4, task4_expected_n=T4b, task5_split=T5, task5_sweep=sweep).items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    (out / "brier_diag.json").write_text(json.dumps(cfg, indent=1))
    write_report(out, A, T1, D, ext, corr, frac_better, T2, T3, T4, T4b, T5, sweep, cfg)
    if make_plots:
        make_figures(A, long, T1, T3, T2, figdir)
    return dict(A=A, long=long, T1=T1, D=D, T2=T2, T3=T3, T4=T4, T5=T5, cfg=cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT)); ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.root, a.B, a.seed, not a.no_plots)
    print(f"wrote data/brier_diag ({r['cfg']['n_proteins']} proteins); max |J - repro375 J| = {r['cfg']['max_abs_jaccard_diff_vs_repro375']:.2e}")


if __name__ == "__main__":
    main()
