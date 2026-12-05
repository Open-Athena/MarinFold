#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_578de4 (sequence only).

Model: all-beta protein, three tight hairpins (b4-b5, b6-b7, b8-b9), a long
N-terminal strand, 6 Cys (3-119 disulfide assumed, ML-domain-like pattern).
Scores are a hypothesis-weighted heuristic rank, NOT calibrated probabilities.
"""
import os
from collections import defaultdict

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSC"
       "TWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
NPAIRS = 230
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.0, A=0.5, S=0.5, T=0.65, C=0.7, P=0.6, D=0.7, N=0.7, H=0.9,
            E=0.95, Q=0.95, K=0.95, R=1.0, V=1.0, M=1.05, L=1.1, I=1.1,
            F=1.1, Y=1.1, W=1.1)
sf = lambda i, j: (SIZE[aa(i)] * SIZE[aa(j)]) ** 0.5

score = defaultdict(float)

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        score[(i, j)] += s

def ladder(r1, r2, total, p, turn_end=None, direct=0.8, diag=0.25):
    """Antiparallel pairing i+j=total between residue ranges r1 and r2.
    direct cross-strand pairs + same-face diagonal pairs (i, j+-2)."""
    for i in range(r1[0], r1[1] + 1):
        j = total - i
        if not (r2[0] <= j <= r2[1]):
            continue
        # fray: confidence decays away from the turn
        fr = 1.0
        if turn_end is not None:
            d = abs(j - i)
            fr = max(0.45, 1.0 - 0.04 * max(0, (d - 9) // 2))
        add(i, j, p * direct * sf(i, j) * fr)
        for dj in (-2, 2):
            jj = j + dj
            if r2[0] <= jj <= r2[1]:
                add(i, jj, p * diag * sf(i, jj) * fr)

# --- Module 1: hairpin b6 (72-84) / b7 (89-97), turn 85-88 -----------------
for tot, p in {173: 0.50, 172: 0.20, 174: 0.12, 171: 0.09, 175: 0.09}.items():
    ladder((74, 85), (88, 98), tot, p, turn_end=True)

# --- Module 2: hairpin b4 (43-51) / b5 (56-63), turn G53-N54 (type II') ----
for tot, p in {107: 0.62, 106: 0.14, 108: 0.14, 105: 0.05, 109: 0.05}.items():
    ladder((44, 52), (55, 62), tot, p, turn_end=True)

# --- Module 3: hairpin b8 (108-113) / b9 (117-121), turn N114-P115-N116 ----
for tot, p in {229: 0.33, 230: 0.30, 231: 0.30, 228: 0.035, 232: 0.035}.items():
    ladder((107, 113), (116, 121), tot, p, turn_end=True)

# --- Module 4: N-terminal strand; possible hairpin 4-8 / 12-16 -------------
for tot, p in {20: 0.30, 19: 0.10, 21: 0.05}.items():
    ladder((3, 8), (11, 17), tot, p)

# --- Module 5: cysteines ----------------------------------------------------
add(3, 119, 0.55)
for a, b in ((22, 69), (22, 71), (26, 69), (26, 71)):
    add(a, b, 0.13)
for a, b in ((3, 22), (3, 26), (69, 119), (71, 119), (22, 119), (26, 119),
             (3, 69), (3, 71)):
    add(a, b, 0.05)

# --- Module 6: b5 next to N-terminal half of b6 (meander) ------------------
for tot, p in {134: 0.16, 136: 0.12, 132: 0.07}.items():
    ladder((55, 63), (71, 81), tot, p)

# --- Module 7: N-terminal strand next to C-terminal strand -----------------
ladder((1, 7), (115, 121), 122, 0.20)              # antiparallel around 3-119
for i in range(1, 9):                                # parallel around 3-119
    if i + 116 <= L:
        add(i, i + 116, 0.10 * sf(i, i + 116))
    if i + 114 <= L:
        add(i, i + 114, 0.04 * sf(i, i + 114))

# --- Module 8: N-terminal strand (4-15) vs strand 37-43 (antiparallel) -----
for tot, p in {47: 0.05, 49: 0.06, 51: 0.06, 53: 0.05}.items():
    ladder((4, 15), (36, 43), tot, p)

# --- Module 9: b4 next to b8 (Ig-like C-F pairing) -------------------------
for tot, p in {157: 0.06, 159: 0.07, 161: 0.06}.items():
    ladder((43, 51), (107, 113), tot, p)

# --- Generic core packing between hydrophobic faces of different elements --
ELEM = {  # element id -> {residue: burial weight}
    'A':  {6: 1, 8: 1, 12: 1, 14: 1, 10: 0.3, 4: 0.3},
    'L1': {25: 0.6, 27: 0.3, 29: 0.7},
    'B':  {37: 0.7, 41: 0.8, 42: 0.5},
    'b4': {45: 1, 49: 1, 51: 1, 48: 0.45, 47: 0.3},
    'b5': {56: 1, 58: 0.7, 60: 1, 57: 0.5},
    'b6': {76: 1, 78: 1, 80: 1, 84: 0.9, 73: 0.6, 77: 0.55, 81: 0.6, 75: 0.3},
    'b7': {89: 1, 91: 1, 93: 1, 95: 1, 92: 0.3},
    'L2': {102: 0.45},
    'b8': {108: 0.9, 110: 1, 112: 1, 111: 0.4},
    'b9': {117: 0.7, 119: 0.6, 120: 0.6},
}
HAIRPIN = {frozenset(p) for p in (('b4', 'b5'), ('b6', 'b7'), ('b8', 'b9'))}
BOOST = {  # element pairs believed to pack face to face / side by side
    frozenset(('b5', 'b6')): 1.5, frozenset(('b4', 'b6')): 1.1,
    frozenset(('b4', 'b7')): 1.1, frozenset(('b5', 'b7')): 0.9,
    frozenset(('b4', 'b8')): 1.3, frozenset(('A', 'b9')): 1.3,
    frozenset(('A', 'b8')): 1.2, frozenset(('A', 'B')): 1.2,
    frozenset(('b7', 'b8')): 1.2, frozenset(('b6', 'b8')): 1.1,
    frozenset(('B', 'b4')): 0.0, frozenset(('A', 'L1')): 0.8,
}
names = list(ELEM)
for x in range(len(names)):
    for y in range(x + 1, len(names)):
        key = frozenset((names[x], names[y]))
        if key in HAIRPIN:
            continue
        b = BOOST.get(key, 0.8)
        for i, wi in ELEM[names[x]].items():
            for j, wj in ELEM[names[y]].items():
                add(i, j, 0.085 * b * wi * wj * sf(i, j))

# --- weak sequence-only fallback so that the list can always be filled -----
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if SIZE[aa(i)] == 0 or SIZE[aa(j)] == 0:
            score[(i, j)] = 0.0
            continue
        h = max(0.0, KD[aa(i)]) * max(0.0, KD[aa(j)]) / 20.25
        score[(i, j)] += 0.004 * h * sf(i, j)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_578de4_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(L, len(ranked))
