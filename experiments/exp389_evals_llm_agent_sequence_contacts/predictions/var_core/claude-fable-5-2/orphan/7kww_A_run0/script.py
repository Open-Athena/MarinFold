#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_542cc3 (sequence only).

Model: 5-stranded antiparallel meander sheet + C-terminal helix on the
hydrophobic face (face A).
  b1 5-11, turn DG 13-14, b2 15-24, turn NG 25-26, b3 27-32, loop 33-39,
  b4 40-44, turn PS 45-46, b5 47-50, helix 53-62.
Each ladder is entered as a register (i + j = const) with a weight; alternative
registers are blended. Scores are heuristic ranks, not probabilities.
"""
import os
from collections import defaultdict

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
N_OUT = 118
L = len(SEQ)
aa = lambda i: SEQ[i - 1]

# side-chain "contact propensity" (size / stickiness), Gly ~ 0
PROP = dict(G=0.0, A=0.35, S=0.35, T=0.45, P=0.4, D=0.5, N=0.5, C=0.8, H=0.7,
            E=0.7, Q=0.7, K=0.7, R=0.8, V=0.85, I=1.0, L=1.0, M=1.0, F=1.0,
            Y=1.0, W=1.0)
HYD = set("VILMFYWAC")
CHG = {"K": 1, "R": 1, "E": -1, "D": -1}

def pair_factor(i, j):
    a, b = aa(i), aa(j)
    f = PROP[a] * PROP[b]
    if a in HYD and b in HYD:
        f *= 1.15
    elif (a in HYD) != (b in HYD):
        f *= 0.8                      # mixed hydrophobic/polar
    if a in CHG and b in CHG:
        f *= 1.3 if CHG[a] * CHG[b] < 0 else 0.4
    return f

score = defaultdict(float)
def add(i, j, w):
    if i > j:
        i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        score[(i, j)] += w

def ladder(s, lo, hi, w, direct=0.9, diag=0.45):
    """Antiparallel ladder, N-strand residues lo..hi, partner j = s - i.
    Direct cross-strand pairs plus the favoured diagonal (i, j-2)."""
    for i in range(lo, hi + 1):
        add(i, s - i, w * direct * pair_factor(i, s - i))
        add(i, s - i - 2, w * diag * pair_factor(i, s - i - 2))

# --- hairpin b2/b3 (NG type I' turn, I24:V27 flank) : most reliable
ladder(51, 17, 24, 1.0)
# --- hairpin b1/b2 : register uncertain (DG 2-res turn vs 3-res turns)
ladder(27, 4, 12, 0.45)
ladder(28, 4, 12, 0.30)
ladder(26, 4, 11, 0.25)
# --- b3/b4 antiparallel, loop 33-39: I31:F40, I29:Q42, V27:I44
ladder(71, 27, 32, 0.75)
ladder(77, 33, 36, 0.20)   # alt: long bent b3 with QG turn (I34:I43)
# --- b4/b5 hairpin over PS turn
ladder(91, 40, 44, 0.50)
ladder(92, 40, 44, 0.25)

# --- C-terminal helix (V54, I57, M61 face; A60/R58 flank) on sheet face A
helix = {
    54: [(47, .45), (40, .40), (31, .25), (37, .20), (34, .15)],
    57: [(40, .42), (29, .38), (31, .36), (20, .32), (49, .36), (47, .26),
         (42, .18), (37, .18), (18, .14)],
    61: [(20, .32), (29, .30), (22, .26), (27, .24), (18, .20), (44, .20),
         (24, .18), (9, .16), (8, .16), (10, .12), (47, .14), (40, .14)],
    60: [(20, .16), (29, .14), (22, .10)],
    58: [(40, .14), (49, .14), (35, .14), (33, .12)],
    56: [(47, .12), (49, .10)],
    53: [(47, .08)],
    62: [(16, .10), (18, .10)],
}
for h, lst in helix.items():
    for r, w in lst:
        add(r, h, 0.8 * w)   # helix placement is the least certain part

# --- loop 33-39 hydrophobics (I34, V37) capping the top of face A
for i, j, w in [(18, 34, .30), (20, 37, .26), (20, 34, .18), (31, 37, .16),
                (18, 37, .14), (16, 34, .12), (10, 34, .10), (8, 37, .10)]:
    add(i, j, w)

# --- face-B / edge extras and b1 long-range hedges
for i, j, w in [(23, 43, .16), (9, 23, .10), (24, 44, .16), (24, 47, .12),
                (22, 44, .10), (20, 40, .14), (22, 42, .10), (2, 24, .12),
                (9, 47, .10), (9, 49, .10), (8, 47, .08), (10, 49, .08),
                (5, 24, .10), (5, 61, .08), (2, 44, .06), (31, 51, .10),
                (15, 33, .12), (16, 32, .12), (15, 35, .08)]:
    add(i, j, w)

# --- weak generic filler so the list always reaches N_OUT
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in score:
            score[(i, j)] = 0.01 * pair_factor(i, j)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
ranked = [(p, s) for p, s in ranked if "G" not in (aa(p[0]), aa(p[1]))][:N_OUT]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_542cc3_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {min(0.99, s / top * 0.9):.3f}\n")
print(len(ranked), "pairs written to", out)
for (i, j), s in ranked[:40]:
    print(i, aa(i), j, aa(j), round(s, 3))
