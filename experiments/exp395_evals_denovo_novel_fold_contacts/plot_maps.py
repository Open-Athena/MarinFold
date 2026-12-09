"""Contact maps for the eight NF folds, all three predictors side by side.

    uv run plot_maps.py --out plots/

The house style for these maps (2026-12-05): **lower left is the truth** — ConFind full mode, every
amino acid and rotamer at every position, `|i - j| >= 6`, grey — and **upper right is the first L
predicted pairs**, blue where correct and red where wrong, **larger and darker the higher the rank**.
Mirroring the truth under the diagonal lets each panel carry one predictor against the same ground,
so three predictors are three panels of a row rather than a split diagonal that only fits two.

The table says cf-mfold scores about three times what the agents do. It cannot say WHERE their
predictions land, and that is the part worth looking at: the agents are bimodal, so their failures
should be structured rather than scattered.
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

ROOT = pathlib.Path("/home/ubuntu/data/opus-contacts")
SWEEP = ROOT / "native-sweep/k8-s0"                  # cf-mfold, K = 8, seed 0
RUNS = ROOT / "marinfold/runs-var_core-high"
sys.path.insert(0, str(ROOT / "marinfold"))
import mf_metrics as M                                # noqa: E402

NF = ["7bpl_A", "7bpm_A", "7bpn_A", "7bpp_A", "7bqb_A", "7bqc_A", "7bqd_A", "7bqe_A"]
COLS = [("cf-mfold ×8", None),
        ("Claude Fable 5.2", "claude-fable-5-2"),
        ("Gemini 4 Neon", "gemini-4-neon-high")]
FOOT = ("lower left: true contacts (ConFind, all 18 amino acids at every position, |i−j| ≥ 6)"
        "  ·  upper right: first L predicted pairs\nblue = correct, red = wrong, "
        "larger and darker = higher rank")


def model_ranked(stem):
    """cf-mfold's ranked pairs, 1-based, as the panel wants them."""
    return [tuple(p) for p in json.load(open(SWEEP / stem / "contacts.json"))["pairs"]]


def agent_ranked(stem, model):
    """One agent's ranked pairs, voted over its sessions — the same merge the scores use."""
    anon = None
    for f in glob.glob(str(ROOT / "marinfold" / "*.log")):
        for line in open(f):
            line = line.strip()
            if not line.startswith("{") or '"mf_all_L5"' not in line:
                continue
            r = json.loads(line)
            if r.get("target") == stem and r.get("model") == model and r.get("prompt") == "var_core":
                anon = r.get("anon_id")
    if anon is None:
        return []
    votes = {}
    for d in sorted(glob.glob(str(RUNS / model / ("%s-*" % anon)))):
        f = pathlib.Path(d) / anon / ("%s_contacts.txt" % anon)
        if not f.exists():
            continue
        rows = []
        for line in open(f):
            p = line.split()
            if len(p) >= 2:
                try:
                    rows.append((int(p[0]), int(p[1])))
                except ValueError:
                    pass
        n = len(rows) or 1
        for k, (i, j) in enumerate(rows):
            key = (min(i, j), max(i, j))
            c, w = votes.get(key, (0, 0.0))
            votes[key] = (c + 1, w + (n - k) / n)
    return [p for p, _ in sorted(votes.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))]


def panel(a, stem, ranked, title):
    rec = M.gt(stem, "full")
    L = rec["L"]
    T = M.true_matrix(L, rec["contacts"])
    res = set(rec["resolved"])
    k = max(3.6 * 72 / L * 2.2, 4.5) ** 2
    ti, tj = np.where(T)
    a.scatter(ti, tj, s=.55 * k, c="#9a9a9a", lw=0)
    Q = np.array([(i - 1, j - 1) for i, j in ranked
                  if j - i >= 6 and (i - 1) in res and (j - 1) in res][:L])
    if len(Q):
        n = len(Q)
        v = 1 - np.arange(n) / n
        o = np.argsort(v)
        Q, v = Q[o], v[o]
        ok = T[Q[:, 0], Q[:, 1]]
        a.scatter(Q[:, 1], Q[:, 0], s=(.3 + .7 * v) * k, lw=0,
                  c=np.where(ok[:, None], plt.cm.Blues(.35 + .6 * v), plt.cm.Reds(.3 + .7 * v)))
        p = {(q["range"], q["cut"]): q["precision"] for q in M.rows_for_pairs(ranked, rec)}
        sub = "P@L/5 %.2f  P@L/2 %.2f  P@L %.2f" % (p[("all", "L/5")], p[("all", "L/2")], p[("all", "L")])
    else:
        sub = "no prediction"
    a.set_title("%s\n%s" % (title, sub), fontsize=9.5)
    a.plot([0, L], [0, L], c="#cccccc", lw=.6)
    a.set_xlim(-1, L); a.set_ylim(L, -1); a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color("#cccccc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)

    fig, axes = plt.subplots(len(NF), 3, figsize=(11, 3.55 * len(NF)))
    fig.patch.set_facecolor("white")
    for r, stem in enumerate(NF):
        L = M.gt(stem, "full")["L"]
        for c, (label, model) in enumerate(COLS):
            ranked = model_ranked(stem) if model is None else agent_ranked(stem, model)
            panel(axes[r, c], stem, ranked, "%s · %d res\n%s" % (stem[:4].upper(), L, label))
    fig.suptitle("The eight NF novel folds: first L predicted pairs against the truth", fontsize=13, y=.998)
    fig.text(.5, .004, FOOT, ha="center", fontsize=9, color="#5d6762")
    fig.tight_layout(rect=[0, .018, 1, .993])
    f = out / "contact_maps.png"
    fig.savefig(f, dpi=150, facecolor="white")
    print("wrote", f)


if __name__ == "__main__":
    main()
