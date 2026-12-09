# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Experiment B analysis: uncertainty vs autoregressive step within a rollout.

Input : raw_samples_steps/T{T}/{pid}/batch_*.npz  (docs/CONTRACT.md, REVISION 2)
Output: data/steps/*.parquet, plots/steps/*.png, data/steps/REPORT.md
Every CI is a percentile CI of a protein-level bootstrap (proteins resampled with replacement, fixed seed).
Usage: uv run python -m exp375.steps --split pilot30 [--root raw_samples_steps --T 1.0 --B 2000]
"""
import argparse, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")  # headless: the analysis writes files and opens no window
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MIN_SEP = 6
DECILES = 10
NORM_BINS = 20
ABS_EDGES = np.array([0, 1, 2, 3, 4, 6, 9, 14, 20, 30, 45, 70, 110, 170, 260, 400, 10**6])
JAC_K = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80]
PREFIX_M = [5, 10, 25, 50, 100]


# ----------------------------------------------------------------------------------- loading
def load_rollouts(pdir: Path, L: int):
    """List of per-rollout dicts, ordered by sample_index."""
    out = []
    for npz in sorted(pdir.glob("batch_*.npz")):
        with np.load(npz) as z:
            n = len(z["sample_index"])
            for r in range(n):
                t0, t1 = z["tok_offsets"][r], z["tok_offsets"][r + 1]
                s0, s1 = z["st_offsets"][r], z["st_offsets"][r + 1]
                out.append(dict(
                    idx=int(z["sample_index"][r]), finished=bool(z["finished"][r]),
                    lp=z["tok_logprob"][t0:t1].astype(np.float32), ent=z["tok_entropy"][t0:t1].astype(np.float32),
                    kind=z["st_kind"][s0:s1], tok=z["st_tok"][s0:s1], i=z["st_i"][s0:s1].astype(np.int64),
                    j=z["st_j"][s0:s1].astype(np.int64), flag=z["st_flag"][s0:s1]))
    out.sort(key=lambda d: d["idx"])
    return out


def kept_view(ro, L):
    """Emission-ordered KEPT contacts: codes, token idx."""
    m = (ro["flag"] & 64) > 0
    return ro["i"][m] * L + ro["j"][m], ro["tok"][m]


def valid_contact_mask(ro):
    return (ro["kind"] == 0) & ((ro["flag"] & (1 | 2)) == 0)


def load_protein(pid, L, root, T, refdir, mddir):
    pdir = Path(root) / f"T{T:.2f}" / pid
    ros = load_rollouts(pdir, L)
    if not ros:
        return None
    ref = np.load(refdir / f"{pid}.npz"); resolved = ref["resolved"].astype(bool)
    n = len(resolved)
    assert n == L, (pid, n, L)
    y = np.zeros(L * L, bool); rp = ref["pairs"].astype(np.int64); y[rp[:, 0] * L + rp[:, 1]] = True
    f = np.zeros(L * L, np.float32)
    mdp = mddir / f"{pid}.npz"
    has_md = mdp.exists()
    if has_md:
        md = np.load(mdp); mp = md["pairs"].astype(np.int64); f[mp[:, 0] * L + mp[:, 1]] = md["freq"]
    ii, jj = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    univ = (jj - ii >= MIN_SEP) & resolved[:, None] & resolved[None, :]
    univ = univ.ravel()
    y &= univ; f = np.where(univ, f, 0)
    N = len(ros)
    counts = np.zeros(L * L)
    for ro in ros:
        c, _ = kept_view(ro, L); counts[c] += 1
    p = counts / N
    return dict(pid=pid, L=L, ros=ros, y=y, f=f, univ=univ, p=p, N=N, has_md=has_md,
                n_ref=int(y.sum()), md_mass=float(f.sum()))


# ----------------------------------------------------------------------------------- bootstrap
class Boot:
    def __init__(self, P, B, seed):
        self.W = np.random.default_rng(seed).multinomial(P, np.full(P, 1.0 / P), size=B).astype(float)

    def mean_ci(self, V):
        """V [P, ...] per-protein values (NaN = missing) -> (mean, lo, hi) over proteins."""
        V = np.asarray(V, float); P = V.shape[0]
        flat = V.reshape(P, -1); ok = np.isfinite(flat)
        num = self.W @ np.where(ok, flat, 0.0); den = self.W @ ok.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = num / den
        reps[den == 0] = np.nan
        pt = np.where(ok.sum(0) > 0, np.nansum(np.where(ok, flat, 0), 0) / np.maximum(ok.sum(0), 1), np.nan)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5], axis=0)
        sh = V.shape[1:]
        return pt.reshape(sh), lo.reshape(sh), hi.reshape(sh)


def nm(a):
    a = np.asarray(a, float)
    return float(np.nanmean(a)) if a.size and np.isfinite(a).any() else np.nan


def frame(rows, cols):
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------------- analyses
def per_protein_position_stats(d):
    """Binned (decile of normalised index, absolute index bin) stats of the emitted contacts."""
    L = d["L"]; dec = [[] for _ in range(DECILES)]; ab = [[] for _ in range(len(ABS_EDGES) - 1)]
    for ro in d["ros"]:
        c, _ = kept_view(ro, L); K = len(c)
        if K == 0:
            continue
        rank = np.arange(K); u = d["univ"][c]
        vals = np.stack([d["y"][c].astype(float), d["f"][c], d["p"][c], u.astype(float)], 1)
        vals[~u, :2] = np.nan                       # unresolved: no label
        for b, v in zip(np.minimum(rank * DECILES // K, DECILES - 1), vals):
            dec[b].append(v)
        for b, v in zip(np.searchsorted(ABS_EDGES, rank, side="right") - 1, vals):
            ab[b].append(v)
    red = lambda lst: np.array([[nm(np.array(x)[:, c]) if x else np.nan for c in range(3)] for x in lst])  # [bins,3]
    cnt = lambda lst: np.array([len(x) for x in lst], float)
    return red(dec), red(ab), cnt(dec), cnt(ab)


def per_protein_token_curves(d):
    """Mean logprob / entropy vs normalised token position, per token type; and vs statement index."""
    types = ["kind", "pos_a", "pos_b", "all_tokens"]
    acc = {t: {"lp": [[] for _ in range(NORM_BINS)], "ent": [[] for _ in range(NORM_BINS)]} for t in types}
    ab = {t: {"lp": [[] for _ in range(len(ABS_EDGES) - 1)], "ent": [[] for _ in range(len(ABS_EDGES) - 1)]} for t in types[:3]}
    for ro in d["ros"]:
        nt = len(ro["lp"])
        if nt < 3:
            continue
        cm = ro["kind"] == 0
        stt = ro["tok"][cm]; stt = stt[(stt >= 0) & (stt + 2 < nt)]
        tn = np.arange(nt) / nt
        bins_all = np.minimum((tn * NORM_BINS).astype(int), NORM_BINS - 1)
        for b, lp, e in zip(bins_all, ro["lp"], ro["ent"]):
            acc["all_tokens"]["lp"][b].append(lp); acc["all_tokens"]["ent"][b].append(e)
        for s_i, t in enumerate(stt):
            ab_b = np.searchsorted(ABS_EDGES, s_i, side="right") - 1
            for off, name in enumerate(types[:3]):
                tt = t + off; b = bins_all[tt]
                acc[name]["lp"][b].append(ro["lp"][tt]); acc[name]["ent"][b].append(ro["ent"][tt])
                ab[name]["lp"][ab_b].append(ro["lp"][tt]); ab[name]["ent"][ab_b].append(ro["ent"][tt])
    f = lambda lst: np.array([np.mean(x) if x else np.nan for x in lst])
    return ({t: {k: f(v) for k, v in acc[t].items()} for t in types},
            {t: {k: f(v) for k, v in ab[t].items()} for t in ab})


def rollout_targets(d, c):
    """precision/F1 of a final contact-code array vs experiment and MD (resolved universe only)."""
    c = c[d["univ"][c]]
    K = len(c)
    if K == 0:
        return dict(prec_exp=np.nan, f1_exp=np.nan, prec_md=np.nan, f1_md=np.nan, K=0)
    tp = d["y"][c].sum(); fm = d["f"][c].sum()
    return dict(prec_exp=tp / K, f1_exp=2 * tp / (K + d["n_ref"]) if K + d["n_ref"] else np.nan,
                prec_md=fm / K, f1_md=2 * fm / (K + d["md_mass"]) if d["has_md"] and K + d["md_mass"] else np.nan, K=K)


def prefix_features(d):
    """DataFrame: one row per (rollout, m) with model-internal features of the first m% of statements."""
    L, N = d["L"], d["N"]
    rows = []
    # prefix pair sets per m for agreement
    pre = {}
    for ri, ro in enumerate(d["ros"]):
        cm = np.where(ro["kind"] == 0)[0]
        v = valid_contact_mask(ro)
        ncs = len(cm)
        for m in PREFIX_M:
            n_pre = max(1, math.ceil(ncs * m / 100)) if ncs else 0
            sel = cm[:n_pre]
            sel_valid = sel[v[sel]]
            codes = np.unique(ro["i"][sel_valid] * L + ro["j"][sel_valid])
            pre[(ri, m)] = (codes, n_pre, sel)
    cnt = {m: np.zeros(L * L) for m in PREFIX_M}
    for (ri, m), (codes, _, _) in pre.items():
        cnt[m][codes] += 1
    for ri, ro in enumerate(d["ros"]):
        c, _ = kept_view(ro, L)
        tg = rollout_targets(d, c)
        if tg["K"] < 2:
            continue
        for m in PREFIX_M:
            codes, n_pre, sel = pre[(ri, m)]
            if n_pre == 0 or len(codes) == 0:
                continue
            tend = int(ro["tok"][sel[-1]]) + 3 if ro["tok"][sel[-1]] >= 0 else len(ro["lp"])
            tend = min(tend, len(ro["lp"]))
            pos_idx = np.concatenate([ro["tok"][sel] + 1, ro["tok"][sel] + 2]); pos_idx = pos_idx[pos_idx < len(ro["ent"])]
            agree_pre = float(np.mean((cnt[m][codes] - 1) / max(N - 1, 1)))
            # agreement of prefix contacts with the OTHER rollouts' FINAL sets (leave-one-out ensemble p)
            agree_fin = float(np.mean((d["p"][codes] * N - 1) / max(N - 1, 1)))
            rows.append(dict(pid=d["pid"], rollout=ro["idx"], m=m, n_pre=n_pre,
                             lp_mean=float(ro["lp"][:tend].mean()), ent_mean=float(ro["ent"][:tend].mean()),
                             ent_pos_mean=float(ro["ent"][pos_idx].mean()) if len(pos_idx) else np.nan,
                             agree_prefix=agree_pre, agree_final=agree_fin, **tg))
    return rows


def jaccard_curve(d, rng, n_pairs=300):
    L = d["L"]; seqs = [kept_view(ro, L)[0] for ro in d["ros"]]
    out = np.full(len(JAC_K), np.nan)
    sums = np.zeros(len(JAC_K)); cnts = np.zeros(len(JAC_K)); fj = []
    n = len(seqs)
    for _ in range(n_pairs):
        a, b = rng.choice(n, 2, replace=False)
        sa, sb = seqs[a], seqs[b]
        for q, k in enumerate(JAC_K):
            if len(sa) >= k and len(sb) >= k:
                x, y = set(sa[:k].tolist()), set(sb[:k].tolist())
                sums[q] += len(x & y) / len(x | y); cnts[q] += 1
        x, y = set(sa.tolist()), set(sb.tolist())
        if x or y:
            fj.append(len(x & y) / len(x | y))
    out = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    return out, (np.mean(fj) if fj else np.nan)


# ----------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot30"); ap.add_argument("--proteins", default=str(ROOT / "data/proteins.parquet"))
    ap.add_argument("--protein-ids", help="comma list (restrict, e.g. smoke test)")
    ap.add_argument("--root", default=str(ROOT / "raw_samples_steps")); ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--seed", type=int, default=375)
    ap.add_argument("--out", default=str(ROOT / "data/steps")); ap.add_argument("--fig", default=str(ROOT / "plots/steps"))
    a = ap.parse_args(argv)
    out, fig = Path(a.out), Path(a.fig); out.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(a.proteins)
    flag = f"in_{a.split}"
    df = df[df[flag].astype(bool)] if flag in df.columns else df[df["split"] == a.split]
    if a.protein_ids:
        df = df[df.protein_id.isin(a.protein_ids.split(","))]
    refdir, mddir = ROOT / "data/reference", ROOT / "data/reference_md"
    data = []
    for pid, L in zip(df.protein_id, df.length):
        d = load_protein(pid, int(L), a.root, a.T, refdir, mddir)
        if d is None:
            print("no data", pid); continue
        data.append(d)
    P = len(data); assert P, "no proteins with step data"
    pids = [d["pid"] for d in data]
    print(f"{P} proteins, rollouts/protein: {[d['N'] for d in data][:5]}...", flush=True)
    bt = Boot(P, a.B, a.seed); rng = np.random.default_rng(a.seed)

    # 1. precision / calibration vs position
    st = [per_protein_position_stats(d) for d in data]
    rows = []
    for axis, ix, edges in (("norm_decile", 0, None), ("abs_index", 1, ABS_EDGES)):
        V = np.stack([s[ix] for s in st])                      # [P,bins,3]
        Cn = np.stack([s[ix + 2] for s in st])
        for c, name in enumerate(["precision_exp", "mean_f_md", "mean_p_ensemble"]):
            m, lo, hi = bt.mean_ci(V[:, :, c])
            for b in range(V.shape[1]):
                lab = str(b) if edges is None else f"{edges[b]}-{min(edges[b+1]-1, 9999)}"
                rows.append((axis, b, lab, name, m[b], lo[b], hi[b], float(Cn[:, b].sum())))
    pos_df = frame(rows, ["axis", "bin", "label", "metric", "mean", "lo", "hi", "n_contacts"])
    pos_df.to_parquet(out / "position_precision.parquet")

    # 2. token curves
    tc = [per_protein_token_curves(d) for d in data]
    rows = []
    for axis, ix in (("norm_token_pos", 0), ("stmt_index", 1)):
        for t in tc[0][ix]:
            for k in ("lp", "ent"):
                V = np.stack([x[ix][t][k] for x in tc])
                m, lo, hi = bt.mean_ci(V)
                for b in range(V.shape[1]):
                    rows.append((axis, b, t, "logprob" if k == "lp" else "entropy", m[b], lo[b], hi[b]))
    curve_df = frame(rows, ["axis", "bin", "token_type", "metric", "mean", "lo", "hi"])
    curve_df.to_parquet(out / "token_curves.parquet")

    # 3. early-prefix prediction
    feats = pd.DataFrame([r for d in data for r in prefix_features(d)])
    feats.to_parquet(out / "prefix_features.parquet")
    rows = []
    fcols = ["lp_mean", "ent_mean", "ent_pos_mean", "agree_prefix", "agree_final"]
    tcols = ["prec_exp", "f1_exp", "prec_md", "f1_md"]
    for m in PREFIX_M:
        for fc in fcols:
            for tc_ in tcols:
                V = np.full(P, np.nan)
                for pi, pid in enumerate(pids):
                    g = feats[(feats.pid == pid) & (feats.m == m)][[fc, tc_]].dropna()
                    if len(g) >= 8 and g[fc].nunique() > 1 and g[tc_].nunique() > 1:
                        V[pi] = spearmanr(g[fc], g[tc_]).statistic
                mean, lo, hi = bt.mean_ci(V[:, None])
                rows.append((m, fc, tc_, mean[0], lo[0], hi[0], int(np.isfinite(V).sum())))
    spear_df = frame(rows, ["m_pct", "feature", "target", "spearman_mean_within_protein", "lo", "hi", "n_proteins"])
    spear_df.to_parquet(out / "prefix_spearman.parquet")

    # 4. divergence
    jc = [jaccard_curve(d, rng) for d in data]
    V = np.stack([j[0] for j in jc]); m, lo, hi = bt.mean_ci(V)
    fm, flo, fhi = bt.mean_ci(np.array([j[1] for j in jc])[:, None])
    jac_df = frame([(k, m[q], lo[q], hi[q]) for q, k in enumerate(JAC_K)] + [(-1, fm[0], flo[0], fhi[0])],
                   ["k_first_statements", "jaccard", "lo", "hi"])   # k=-1: Jaccard of the full final sets
    jac_df.to_parquet(out / "prefix_jaccard.parquet")

    # per-protein overview
    ov = pd.DataFrame([dict(pid=d["pid"], N=d["N"], mean_K=np.mean([len(kept_view(r, d["L"])[0]) for r in d["ros"]]),
                            finished=np.mean([r["finished"] for r in d["ros"]])) for d in data])
    ov.to_parquet(out / "protein_overview.parquet")
    make_figures(fig, pos_df, curve_df, spear_df, jac_df, P)
    write_report(out, fig, pos_df, curve_df, spear_df, jac_df, ov, P, a)
    print("done ->", out)


# ----------------------------------------------------------------------------------- figures / report
def make_figures(fig, pos_df, curve_df, spear_df, jac_df, P):
    col = {"precision_exp": "#1f77b4", "mean_f_md": "#d95f02", "mean_p_ensemble": "#555555"}
    nice = {"precision_exp": "precision vs experiment", "mean_f_md": "mean MD frequency f", "mean_p_ensemble": "ensemble p (all rollouts)"}
    fg, ax = plt.subplots(1, 2, figsize=(11, 4))
    for axis, a_ in zip(("norm_decile", "abs_index"), ax):
        for met in col:
            g = pos_df[(pos_df.axis == axis) & (pos_df.metric == met)]
            x = np.arange(len(g)); a_.plot(x, g["mean"], "-o", ms=3, color=col[met], label=nice[met])
            a_.fill_between(x, g.lo, g.hi, color=col[met], alpha=0.15)
        a_.set_xticks(np.arange(len(g)));
        a_.set_xticklabels([str(l) for l in g.label] if axis == "abs_index" else [f"{10*i}-{10*i+10}%" for i in range(len(g))], rotation=60, fontsize=7)
        a_.set_xlabel("emission position (decile of K)" if axis == "norm_decile" else "absolute emission index")
        a_.set_ylabel("mean over emitted contacts"); a_.grid(alpha=.3)
    ax[0].legend(fontsize=8); ax[0].set_title(f"Reliability of contacts vs emission position (P={P}, 95% protein-bootstrap)")
    fg.tight_layout(); fg.savefig(fig / "precision_vs_position.png", dpi=140); plt.close(fg)

    fg, ax = plt.subplots(2, 2, figsize=(11, 7))
    for r, met in enumerate(["entropy", "logprob"]):
        for c, axis in enumerate(["norm_token_pos", "stmt_index"]):
            a_ = ax[r, c]
            for t, cc in zip(["kind", "pos_a", "pos_b", "all_tokens"], ["#999999", "#1f77b4", "#d95f02", "#000000"]):
                g = curve_df[(curve_df.axis == axis) & (curve_df.metric == met) & (curve_df.token_type == t)]
                if g.empty: continue
                x = np.arange(len(g)); a_.plot(x, g["mean"], "-", color=cc, label=t); a_.fill_between(x, g.lo, g.hi, color=cc, alpha=.15)
            a_.set_ylabel(f"{met} (nats)"); a_.grid(alpha=.3)
            a_.set_xlabel("normalised token position (20 bins)" if c == 0 else "statement index bin (ABS_EDGES)")
    ax[0, 0].legend(fontsize=8); ax[0, 0].set_title("Per-token uncertainty vs rollout step")
    fg.tight_layout(); fg.savefig(fig / "token_curves.png", dpi=140); plt.close(fg)

    fg, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for a_, tgt in zip(ax, ["prec_exp", "f1_exp", "prec_md", "f1_md"]):
        for fc, cc in zip(["lp_mean", "ent_pos_mean", "agree_prefix", "agree_final"], ["#1f77b4", "#d95f02", "#2ca02c", "#9467bd"]):
            g = spear_df[(spear_df.feature == fc) & (spear_df.target == tgt)].sort_values("m_pct")
            a_.errorbar(np.arange(len(g)) + 0.05 * list(["lp_mean", "ent_pos_mean", "agree_prefix", "agree_final"]).index(fc), g.spearman_mean_within_protein,
                        yerr=[g.spearman_mean_within_protein - g.lo, g.hi - g.spearman_mean_within_protein], fmt="o-", color=cc, ms=3, label=fc)
        a_.set_xticks(np.arange(len(g))); a_.set_xticklabels([f"{m}%" for m in g.m_pct]); a_.axhline(0, color="k", lw=.5)
        a_.set_title(f"target: {tgt}"); a_.set_xlabel("prefix fraction m"); a_.grid(alpha=.3)
    ax[0].set_ylabel("within-protein Spearman (mean, 95% CI)"); ax[0].legend(fontsize=7)
    fg.tight_layout(); fg.savefig(fig / "prefix_prediction.png", dpi=140); plt.close(fg)

    fg, a_ = plt.subplots(figsize=(5.5, 4)); g = jac_df[jac_df.k_first_statements > 0]
    a_.errorbar(g.k_first_statements, g.jaccard, yerr=[g.jaccard - g.lo, g.hi - g.jaccard], fmt="o-")
    full = jac_df[jac_df.k_first_statements == -1].jaccard.iloc[0]; a_.axhline(full, ls="--", color="gray", label=f"full sets: {full:.2f}")
    a_.set_xscale("log"); a_.set_xlabel("k (first k emitted contacts)"); a_.set_ylabel("Jaccard between two rollouts"); a_.legend(); a_.grid(alpha=.3)
    fg.tight_layout(); fg.savefig(fig / "prefix_jaccard.png", dpi=140); plt.close(fg)


def fmt(m, lo, hi): return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def write_report(out, fig, pos_df, curve_df, spear_df, jac_df, ov, P, a):
    L = [f"# Experiment B: uncertainty vs autoregressive step (T={a.T:.2f}, split={a.split})", "",
         f"{P} proteins, {int(ov.N.sum())} rollouts (mean {ov.N.mean():.0f}/protein, mean K={ov.mean_K.mean():.1f} contacts, "
         f"{100*ov.finished.mean():.0f}% hit `<end>`). Every interval is a 95% percentile CI of a protein-level bootstrap "
         f"(B={a.B}, seed={a.seed}); the point estimate is the mean over proteins of per-protein means.", "",
         "Contact sequence c_1..c_K = KEPT statements (first live emission of each final contact) in emission order.", "",
         "## Contact reliability vs emission position", "", "![](../../plots/steps/precision_vs_position.png)", ""]
    g = pos_df[pos_df.axis == "norm_decile"].pivot(index="bin", columns="metric", values=["mean", "lo", "hi"])
    L += ["| decile | precision vs exp | mean MD freq | ensemble p |", "|---|---|---|---|"]
    for b in g.index:
        L.append(f"| {10*b}-{10*b+10}% | " + " | ".join(fmt(g[("mean", m)][b], g[("lo", m)][b], g[("hi", m)][b]) for m in
                                                     ["precision_exp", "mean_f_md", "mean_p_ensemble"]) + " |")
    L += ["", "Calibration-in-position: compare `ensemble p` (the contact's own cross-rollout frequency) with precision/MD frequency per decile.", "",
          "## Per-token uncertainty vs step", "", "![](../../plots/steps/token_curves.png)", ""]
    cn = curve_df[(curve_df.axis == "norm_token_pos")]
    L += ["Mean entropy (nats) by quarter of the rollout, protein-bootstrap CI:", "", "| token type | 0-25% | 25-50% | 50-75% | 75-100% |", "|---|---|---|---|---|"]
    for t in ["kind", "pos_a", "pos_b", "all_tokens"]:
        g = cn[(cn.token_type == t) & (cn.metric == "entropy")].sort_values("bin")
        cells = []
        for q in range(4):
            s = g[(g.bin >= 5 * q) & (g.bin < 5 * q + 5)]
            cells.append(f"{s['mean'].mean():.3f}")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    L += ["", "(`pos_a`/`pos_b` = the two sequence-position tokens of each contact statement; per-bin CIs in token_curves.parquet.)", "",
          "## Early prefix -> final rollout quality", "", "![](../../plots/steps/prefix_prediction.png)", "",
          "Within-protein Spearman (mean over proteins, 95% CI). Features use only the first m% of a rollout's contact statements "
          "(model-internal: mean logprob / entropy of the prefix tokens, entropy of its position tokens, agreement of the prefix's "
          "contacts with other rollouts' prefixes (`agree_prefix`) or final sets (`agree_final`)); targets are the rollout's FINAL "
          "precision/F1 vs experiment or MD (MD precision = mean f over contacts; MD F1 = 2*sum f/(K+sum f_all)).", ""]
    for tgt in ["prec_exp", "f1_exp", "prec_md", "f1_md"]:
        L += [f"**target {tgt}**", "", "| feature | " + " | ".join(f"m={m}%" for m in PREFIX_M) + " |", "|---|" + "---|" * len(PREFIX_M)]
        for fc in ["lp_mean", "ent_mean", "ent_pos_mean", "agree_prefix", "agree_final"]:
            cells = []
            for m in PREFIX_M:
                r = spear_df[(spear_df.m_pct == m) & (spear_df.feature == fc) & (spear_df.target == tgt)].iloc[0]
                cells.append(fmt(r.spearman_mean_within_protein, r.lo, r.hi))
            L.append(f"| {fc} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Divergence between rollouts", "", "![](../../plots/steps/prefix_jaccard.png)", "",
          "| k | Jaccard of first-k contacts |", "|---|---|"]
    for _, r in jac_df.iterrows():
        L.append(f"| {'full sets' if r.k_first_statements < 0 else int(r.k_first_statements)} | {fmt(r.jaccard, r.lo, r.hi)} |")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
