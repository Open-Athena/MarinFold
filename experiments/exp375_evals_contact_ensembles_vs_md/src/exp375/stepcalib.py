# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-step calibration of MarinFold's own next-contact probabilities (Experiment B data, no new compute).

Training documents list a protein's contacts in random order (and coin-flip the order inside each pair), so
after t contacts the next one should be a uniform draw from the contacts that remain. Hence, for a contact
(i,j) the model actually writes at step t,

    pi_t(i,j) = order_factor * q_t(i,j) * K_rem

is the model's implied P((i,j) in contact | prefix), where q_t = P(<contact>) * P(pos_a) * P(pos_b | pos_a) for
the order it drew (exp of the three recorded token logprobs), order_factor = 2 assumes the reverse order is
equally likely (1 = no correction), and K_rem = number of KEPT contacts from this one to the end of the rollout
(realised count; uses the count, not the identities, of future contacts).

Selection of contacts depends on the model's own probabilities, so among written contacts with pi ~ x the fraction
that are real is still P(real | pi ~ x): a reliability curve over written contacts is a valid calibration test.

Targets: experimental contact (y_exp), MD frequency (y_md, mean f), and the contact's 256-rollout frequency (y_ens,
self-consistency). Stages: rank within the rollout's kept contacts split into thirds (early/middle/late).
CIs: two-level bootstrap (proteins resampled; for each drawn copy its rollouts resampled), percentile 95%.

Usage: uv run python -m exp375.stepcalib --split pilot30 [--B 1000]
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

from exp375.steps import ROOT, load_protein
import matplotlib
matplotlib.use("Agg")  # headless: the analysis writes files and opens no window
import matplotlib.pyplot as plt

EDGES = np.array([0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
STAGES = ["early", "middle", "late"]
# precision (vs experiment) of the resolved KEPT contacts written before this one; needs >= MIN_PRIOR of them
PREFIX_GROUPS = [0.0, 0.25, 0.5, 0.75, 1.0001]
GROUP_NAMES = ["0-25%", "25-50%", "50-75%", "75-100%"]
MIN_PRIOR = 5
FACTORS = [1, 2]
NB, NS = len(EDGES) - 1, len(STAGES)
# per (rollout, factor, stage, bin): count, sum pi, sum y_exp, sum y_md, sum y_ens, n_resolved
NF = 6


def contact_pi(ro, L, factor):
    """Kept contacts of one rollout in emission order -> (codes, raw pi (unclipped), stage index)."""
    m = (ro["flag"] & 64) > 0
    t = ro["tok"][m].astype(np.int64)
    codes = ro["i"][m] * L + ro["j"][m]
    K = len(codes)
    if K == 0:
        return codes, np.zeros(0), np.zeros(0, int)
    lp = ro["lp"]
    q = np.exp(lp[t].astype(np.float64) + lp[t + 1] + lp[t + 2])
    k_rem = K - np.arange(K)
    stage = np.minimum(np.arange(K) * NS // K, NS - 1)
    return codes, factor * q * k_rem, stage


def per_protein_table(d):
    """[N_rollouts, len(FACTORS), NS, NB, NF] sums + overflow stats."""
    L = d["L"]; N = d["N"]
    R = np.zeros((N, len(FACTORS), NS, NB, NF))
    G = np.zeros((N, len(GROUP_NAMES), NB, NF))   # x2 factor only, split by prefix precision
    over = np.zeros((len(FACTORS), 2))  # n(pi>1), n
    for r, ro in enumerate(d["ros"]):
        for fi, fac in enumerate(FACTORS):
            codes, pi_raw, stage = contact_pi(ro, L, fac)
            if len(codes) == 0:
                continue
            over[fi] += [(pi_raw > 1).sum(), len(pi_raw)]
            pi = np.minimum(pi_raw, 1.0)
            b = np.clip(np.searchsorted(EDGES, pi, side="right") - 1, 0, NB - 1)
            res = d["univ"][codes]
            vals = np.stack([np.ones_like(pi), pi, d["y"][codes].astype(float), d["f"][codes], d["p"][codes],
                             res.astype(float)], 1)
            vals[~res, 2:4] = 0.0                     # unresolved pair: no exp/MD label (n_resolved excludes it)
            np.add.at(R[r, fi], (stage, b), vals)
            if fac == 2:
                y = d["y"][codes] & res
                cy = np.concatenate([[0], np.cumsum(y)])[:-1]; cn = np.concatenate([[0], np.cumsum(res)])[:-1]
                sel = res & (cn >= MIN_PRIOR)
                g = np.clip(np.digitize(cy / np.maximum(cn, 1), PREFIX_GROUPS) - 1, 0, len(GROUP_NAMES) - 1)
                np.add.at(G[r], (g[sel], b[sel]), vals[sel])
    return R, G, over


def summarise(T):
    """T [..., NF] sums -> dict of x, y_exp, y_md, y_ens, n."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(n=T[..., 0], x=T[..., 1] / T[..., 0], y_exp=T[..., 2] / T[..., 5], y_md=T[..., 3] / T[..., 5],
                    y_ens=T[..., 4] / T[..., 0])


def two_level(tables, B, seed):
    """tables: list of [N_p, ...]. Returns replicate totals [B, ...] (proteins, then rollouts within each copy)."""
    rng = np.random.default_rng(seed); P = len(tables)
    out = np.zeros((B,) + tables[0].shape[1:])
    for b in range(B):
        w = rng.multinomial(P, np.full(P, 1.0 / P))
        for p in np.nonzero(w)[0]:
            Np = tables[p].shape[0]
            v = rng.multinomial(w[p] * Np, np.full(Np, 1.0 / Np)).astype(float)
            out[b] += np.tensordot(v, tables[p], axes=(0, 0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot30"); ap.add_argument("--proteins", default=str(ROOT / "data/proteins.parquet"))
    ap.add_argument("--protein-ids"); ap.add_argument("--root", default=str(ROOT / "raw_samples_steps"))
    ap.add_argument("--T", type=float, default=1.0); ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/stepcalib")); ap.add_argument("--fig", default=str(ROOT / "plots/stepcalib"))
    a = ap.parse_args(argv)
    out, fig = Path(a.out), Path(a.fig); out.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(a.proteins); df = df[df[f"in_{a.split}"].astype(bool)]
    if a.protein_ids:
        df = df[df.protein_id.isin(a.protein_ids.split(","))]
    tables, gtables, overs, pids = [], [], [], []
    for pid, L in zip(df.protein_id, df.length):
        d = load_protein(pid, int(L), a.root, a.T, ROOT / "data/reference", ROOT / "data/reference_md")
        if d is None:
            continue
        R, G, over = per_protein_table(d); tables.append(R); gtables.append(G); overs.append(over); pids.append(pid)
        print(pid, d["N"], flush=True)
    P = len(tables)
    point = sum(t.sum(0) for t in tables)                          # [F, S, NB, NF]
    reps = two_level(tables, a.B, a.seed)
    # add "all" stage
    point = np.concatenate([point, point.sum(1, keepdims=True)], 1)
    reps = np.concatenate([reps, reps.sum(2, keepdims=True)], 2)
    sp, sr = summarise(point), summarise(reps)
    rows = []
    for fi, fac in enumerate(FACTORS):
        for si, st in enumerate(STAGES + ["all"]):
            for b in range(NB):
                row = dict(order_factor=fac, stage=st, bin=b, lo=EDGES[b], hi=EDGES[b + 1], n=int(sp["n"][fi, si, b]))
                for k in ["x", "y_exp", "y_md", "y_ens"]:
                    row[k] = float(sp[k][fi, si, b])
                    row[k + "_lo"], row[k + "_hi"] = (float(v) for v in np.nanpercentile(sr[k][:, fi, si, b], [2.5, 97.5]))
                    if k != "x":
                        dev = sr[k][:, fi, si, b] - sr["x"][:, fi, si, b]
                        row[k + "_dev_lo"], row[k + "_dev_hi"] = (float(v) for v in np.nanpercentile(dev, [2.5, 97.5]))
                rows.append(row)
    bins = pd.DataFrame(rows); bins.to_parquet(out / "bins.parquet")
    # split by precision of the contacts already written (x2 factor)
    gp, gr = summarise(sum(t.sum(0) for t in gtables)), summarise(two_level(gtables, a.B, a.seed + 1))
    grows = []
    for gi, gn in enumerate(GROUP_NAMES):
        for b in range(NB):
            row = dict(prefix_precision=gn, bin=b, lo=EDGES[b], hi=EDGES[b + 1], n=int(gp["n"][gi, b]))
            for k in ["x", "y_exp", "y_md", "y_ens"]:
                row[k] = float(gp[k][gi, b])
                row[k + "_lo"], row[k + "_hi"] = (float(v) for v in np.nanpercentile(gr[k][:, gi, b], [2.5, 97.5]))
            grows.append(row)
    gbins = pd.DataFrame(grows); gbins.to_parquet(out / "bins_by_prefix_precision.parquet")
    ov = np.sum(overs, 0)
    meta = dict(P=P, proteins=pids, B=a.B, seed=a.seed, T=a.T, edges=EDGES.tolist(),
                frac_pi_gt1={str(f): float(ov[i, 0] / ov[i, 1]) for i, f in enumerate(FACTORS)},
                n_contacts=int(ov[0, 1]))
    (out / "stepcalib.json").write_text(json.dumps(meta, indent=1))
    meta["n_by_prefix_precision"] = {gn: int(gbins[gbins.prefix_precision == gn].n.sum()) for gn in GROUP_NAMES}
    (out / "stepcalib.json").write_text(json.dumps(meta, indent=1))
    make_figure(bins, fig, meta, gbins)
    write_report(bins, out, meta, gbins)
    print(json.dumps(meta["frac_pi_gt1"]), "->", out)


def make_figure(bins, fig, meta, gbins):
    fg, ax = plt.subplots(len(FACTORS), 3, figsize=(13, 4.2 * len(FACTORS)), sharex=True, sharey=True)
    cols = {"early": "#9ecae1", "middle": "#4292c6", "late": "#08306b"}
    for r, fac in enumerate(FACTORS):
        for c, (tgt, name) in enumerate([("y_exp", "experimental structure"), ("y_md", "MD frequency"), ("y_ens", "256-rollout frequency")]):
            a_ = ax[r, c]; a_.plot([0, 1], [0, 1], "k--", lw=.7)
            for st in STAGES:
                g = bins[(bins.order_factor == fac) & (bins.stage == st) & (bins.n >= 50)]
                a_.errorbar(g.x, g[tgt], yerr=[g[tgt] - g[tgt + "_lo"], g[tgt + "_hi"] - g[tgt]], fmt="o-", ms=3, color=cols[st], label=st)
            a_.set_title(f"x{fac} order factor | target: {name}", fontsize=9); a_.grid(alpha=.3)
            if c == 0: a_.set_ylabel("observed")
            if r == len(FACTORS) - 1: a_.set_xlabel("model-implied P(contact | prefix)")
    ax[0, 0].legend(fontsize=8)
    fg.suptitle(f"Per-step calibration of written contacts (P={meta['P']}, two-level bootstrap 95% CI)")
    fg.tight_layout(); fg.savefig(fig / "reliability.png", dpi=140); plt.close(fg)
    fg, a_ = plt.subplots(figsize=(5.5, 5)); a_.plot([0, 1], [0, 1], "k--", lw=.7)
    for gn, cc in zip(GROUP_NAMES, ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]):
        g = gbins[(gbins.prefix_precision == gn) & (gbins.n >= 200)]
        a_.errorbar(g.x, g.y_exp, yerr=[g.y_exp - g.y_exp_lo, g.y_exp_hi - g.y_exp], fmt="o-", ms=3, color=cc, label=f"prefix precision {gn}")
    a_.set_xlabel("model-implied P(contact | prefix)"); a_.set_ylabel("observed (experimental structure)"); a_.legend(fontsize=8); a_.grid(alpha=.3)
    a_.set_title("Per-step calibration by accuracy of contacts written so far", fontsize=9)
    fg.tight_layout(); fg.savefig(fig / "reliability_by_prefix_precision.png", dpi=140); plt.close(fg)


def write_report(bins, out, meta, gbins):
    L = ["# Per-step calibration of MarinFold next-contact probabilities", "",
         f"{meta['P']} proteins, {meta['n_contacts']:,} written (KEPT) contacts, T={meta['T']}. Method: module docstring "
         f"(`src/exp375/stepcalib.py`). Two-level bootstrap B={meta['B']}, seed {meta['seed']}.", "",
         "Share of contacts whose implied probability exceeds 1 (clipped to 1, last bin): " +
         ", ".join(f"x{k}: {v:.1%}" for k, v in meta["frac_pi_gt1"].items()), "",
         "![](../../plots/stepcalib/reliability.png)", ""]
    for fac in FACTORS:
        for st in STAGES + ["all"]:
            g = bins[(bins.order_factor == fac) & (bins.stage == st)]
            L += [f"## x{fac}, stage {st}", "", "| bin | n | x | y_exp [CI] | y_md [CI] | y_ens [CI] |", "|---|---|---|---|---|---|"]
            for _, r in g.iterrows():
                if r.n == 0: continue
                cell = lambda k: f"{r[k]:.3f} [{r[k+'_lo']:.3f}, {r[k+'_hi']:.3f}]" + ("*" if not (r[k+'_dev_lo'] <= 0 <= r[k+'_dev_hi']) else "")
                L.append(f"| {r.lo:g}-{r.hi:g} | {r.n} | {r.x:.3f} | {cell('y_exp')} | {cell('y_md')} | {cell('y_ens')} |")
            L.append("")
    L.append("`*` = two-level CI of (observed - x) excludes 0.")
    L += ["", f"## By precision of the contacts already written (x2; needs >= {MIN_PRIOR} prior resolved contacts)", "",
          "![](../../plots/stepcalib/reliability_by_prefix_precision.png)", "",
          "| prefix precision | bin | n | x | y_exp [CI] | y_ens [CI] |", "|---|---|---|---|---|---|"]
    for _, r in gbins.iterrows():
        if r.n == 0: continue
        L.append(f"| {r.prefix_precision} | {r.lo:g}-{r.hi:g} | {r.n} | {r.x:.3f} | {r.y_exp:.3f} [{r.y_exp_lo:.3f}, {r.y_exp_hi:.3f}] | "
                 f"{r.y_ens:.3f} [{r.y_ens_lo:.3f}, {r.y_ens_hi:.3f}] |")
    (out / "REPORT.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
