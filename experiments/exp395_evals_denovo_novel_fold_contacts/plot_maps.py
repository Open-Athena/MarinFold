"""Contact maps for the eight NF folds: where each predictor's top-L/5 lands against the truth.

    uv run plot_maps.py --out plots/

The table says the model scores 2.25x the agents. It cannot say WHERE the agents go wrong, and that
is the interesting part: they are bimodal, so the failures should look structured rather than
scattered. One panel a protein, split on the diagonal — **model above, agent below** — so the same
protein's two answers share a frame and the truth is the same set of cells on both sides.

Marks, in the order they are drawn:
  truth        every contact in the ground truth, light grey, both triangles
  hit          a predicted pair that is a true contact
  false call   a predicted pair that is not

Only the top L/5 pairs are drawn, which is what the metric scores. A predictor that found everything
would show L/5 blue cells and no orange; one that guessed would show orange scattered over a grey
background it never touched.

Colours are the dataviz reference palette's first two categorical steps in fixed order (blue #2a78d6,
orange #eb6834) — 🔴 chosen that way because this box has no node to run the palette validator, and
the documented fixed order is what that validator checks. Blue/orange is also the pairing that
survives the common CVD types.
"""

import argparse
import glob
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

NF = ["7bpl_A", "7bpm_A", "7bpn_A", "7bpp_A", "7bqb_A", "7bqc_A", "7bqd_A", "7bqe_A"]
TRUTH, HIT, MISS = "#d7dbd8", "#2a78d6", "#eb6834"
INK, MUTED = "#1d2320", "#5d6762"
SEP = 6          # the metric's own: pairs closer than this along the sequence are never scored

ROOT = pathlib.Path("/home/ubuntu/data/opus-contacts")
SWEEP = ROOT / "native-sweep/k8-s0"          # cf-mfold, K=8, seed 0
RUNS = ROOT / "marinfold/runs-var_core-high"


def truth_pairs(stem):
    sys.path.insert(0, str(ROOT / "marinfold"))
    import mf_metrics as M
    rec = M.gt(stem, "native")
    L = rec["L"]
    out = {(int(i), int(j)) for i, j, d in rec["contacts"]
           if d >= M.MIN_DEG and (int(j) - int(i)) >= SEP and int(i) < int(j) < L}
    return out, L


def model_pairs(stem, n):
    d = json.load(open(SWEEP / stem / "contacts.json"))
    return [(i - 1, j - 1) for i, j in d["pairs"][:n]]        # the file is 1-based


def agent_pairs(stem, model, n):
    """The agent's own ranked list, from the session directory it wrote."""
    anon = None
    for f in glob.glob(str(ROOT / "marinfold" / "*.log")):
        for line in open(f):
            line = line.strip()
            if not line.startswith("{") or '"mf_all_L5"' not in line:
                continue
            r = json.loads(line)
            if r.get("target") == stem and r.get("model") == model and r.get("prompt") == "var_core":
                anon = r.get("anon_id")
                break
    if anon is None:
        return []
    hits = sorted(glob.glob(str(RUNS / model / ("%s-*" % anon) / anon / ("%s_contacts.txt" % anon))))
    if not hits:
        return []
    rows = []
    for line in open(hits[0]):                                 # one session: run 0
        p = line.split()
        if len(p) >= 2:
            try:
                rows.append((int(p[0]) - 1, int(p[1]) - 1, float(p[2]) if len(p) > 2 else 0.0))
            except ValueError:
                pass
    rows.sort(key=lambda r: -r[2])
    return [(min(i, j), max(i, j)) for i, j, _ in rows[:n]]


def panel(ax, stem, model):
    truth, L = truth_pairs(stem)
    n = max(1, L // 5)
    up, lo = model_pairs(stem, n), agent_pairs(stem, model, n)

    ax.add_patch(plt.Rectangle((0, 0), L, L, facecolor="#fcfcfb", edgecolor="none", zorder=0))
    # the truth, on both sides of the diagonal, as the ground every prediction is read against
    if truth:
        ti = np.array([[i, j] for i, j in truth])
        ax.scatter(ti[:, 1], ti[:, 0], s=3, c=TRUTH, marker="s", linewidths=0, zorder=1)
        ax.scatter(ti[:, 0], ti[:, 1], s=3, c=TRUTH, marker="s", linewidths=0, zorder=1)
    for pairs, flip in ((up, False), (lo, True)):
        if not pairs:
            continue
        a = np.array([[i, j] for i, j in pairs])
        ok = np.array([(i, j) in truth for i, j in pairs])
        x, y = (a[:, 0], a[:, 1]) if flip else (a[:, 1], a[:, 0])
        for sel, col in ((ok, HIT), (~ok, MISS)):
            if sel.any():
                ax.scatter(x[sel], y[sel], s=7, c=col, marker="s", linewidths=0, zorder=2)
    ax.plot([0, L], [0, L], color="#c3c9c5", lw=.6, zorder=3)
    ax.set_xlim(0, L); ax.set_ylim(L, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#dde2de")
    sc = sum((i, j) in truth for i, j in up) / max(1, len(up))
    sa = sum((i, j) in truth for i, j in lo) / max(1, len(lo))
    ax.set_title("%s  ·  %d res" % (stem[:4].upper(), L), fontsize=9, color=INK, pad=4)
    ax.text(.03, .97, "%.2f" % sc, transform=ax.transAxes, ha="left", va="top",
            fontsize=8, color=HIT, fontweight="bold")
    ax.text(.97, .03, "%.2f" % sa, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color=INK)
    return sc, sa


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemini-4-neon-high", help="the agent in the lower triangle")
    p.add_argument("--out", default="plots")
    a = p.parse_args()
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(11.5, 7.2))
    fig.patch.set_facecolor("white")
    for ax, stem in zip(axes.ravel(), NF):
        panel(ax, stem, a.model)
    fig.suptitle("Top L/5 predicted contacts against the truth — cf-mfold above the diagonal, %s below"
                 % a.model, fontsize=11, color=INK, y=.985)
    fig.legend(handles=[Patch(facecolor=TRUTH, label="true contact"),
                        Patch(facecolor=HIT, label="predicted, correct"),
                        Patch(facecolor=MISS, label="predicted, wrong")],
               loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.005))
    fig.text(.5, .035, "Each panel is one protein: residue index on both axes, only pairs at least "
             "six apart are scorable. Numbers are that side's precision in the top L/5.",
             ha="center", fontsize=8, color=MUTED)
    # 🔴 the panels are square (set_aspect), so tight_layout cannot reclaim the slack and row 2's
    # titles land on row 1's lower edge. Space the rows explicitly instead.
    fig.tight_layout(rect=[0, .08, 1, .95])
    fig.subplots_adjust(hspace=.26)
    f = out / ("contact_maps_%s.png" % a.model)
    fig.savefig(f, dpi=170, facecolor="white")
    print("wrote", f)


if __name__ == "__main__":
    main()
