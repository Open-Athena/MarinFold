#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_36765b (sequence only).

Model: VHL-beta-domain-like beta sandwich (recognised from the motif
YPTL ... RIxxxHGxLW ... TH..VVL), extended by extra C-terminal strands.
  sheet 1: S1(4-8) - A(12-19) - B(24-30) - B'(33-37)      (+ H'(113-121), I(128-135))
  sheet 2: C(40-45) - D(50-54) - E(71-80) - F(85-91) - G(95-103)
Scores are heuristic ranks (weighted votes over alternative registers), not
calibrated probabilities.
"""
import math, os
from collections import defaultdict

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQ"
       "AVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ)
NPAIRS = 266
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.0, A=0.6, S=0.55, T=0.7, P=0.5, D=0.7, N=0.7, C=0.8, H=0.9, V=0.95,
            K=0.9, E=0.9, Q=0.9, R=1.0, I=1.05, L=1.05, M=1.05, F=1.1, Y=1.1, W=1.1)
HYD = set("VILMFYWC")
POS, NEG = set("KR"), set("DE")

def pairfac(i, j):
    a, b = aa(i), aa(j)
    f = SIZE[a] * SIZE[b]
    if a in HYD and b in HYD: f *= 1.1
    if (a in POS and b in NEG) or (a in NEG and b in POS): f *= 1.15
    if (a in POS and b in POS) or (a in NEG and b in NEG): f *= 0.7
    return f

score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L and s > 0:
        score[(i, j)] += s

# ---- antiparallel ladders: (name, i-range, j-range, {register sum: weight}) ----
LADDERS = [
    ("S1-A",  (2, 9),     (12, 20),   {21: 0.30}),
    ("A-B",   (11, 20),   (23, 32),   {43: 0.50, 45: 0.25, 41: 0.05}),
    ("B-B'",  (25, 31),   (33, 39),   {64: 0.50, 63: 0.30}),
    ("B'-C",  (33, 37),   (40, 45),   {78: 0.08, 79: 0.06, 77: 0.06}),
    ("C-D",   (39, 45),   (49, 56),   {95: 0.65, 97: 0.10, 93: 0.08}),
    ("D-E",   (49, 56),   (71, 81),   {130: 0.15, 128: 0.10, 132: 0.10}),
    ("E-F",   (71, 80),   (84, 93),   {165: 0.60, 167: 0.10, 163: 0.08}),
    ("F-G",   (84, 92),   (94, 104),  {188: 0.42, 186: 0.35}),
    ("H'-I",  (113, 122), (127, 137), {249: 0.18, 251: 0.08, 247: 0.06, 250: 0.14, 248: 0.04}),
]
DIAG = 0.30
for name, (i0, i1), (j0, j1), regs in LADDERS:
    for S, w in regs.items():
        direct = [(i, S - i) for i in range(i0, i1 + 1) if j0 <= S - i <= j1]
        if not direct: continue
        imax = max(i for i, _ in direct)          # pair closest to the turn
        for i, j in direct:
            decay = max(0.6, 1.0 - 0.05 * (imax - i))
            add(i, j, w * decay * pairfac(i, j))
            for dj in (-2, 2):
                jj = j + dj
                if j0 <= jj <= j1:
                    add(i, jj, w * decay * DIAG * pairfac(i, jj))

# ---- cross-sandwich packing (core faces of the two sheets) ----
# strand: (x column, y(i) function, core-facing residues, weight)
sheet1 = [
    (0,  lambda i: i - 5,   [4, 6, 8],            0.6),   # S1
    (1,  lambda i: 16 - i,  [13, 15, 17, 19],     1.0),   # A
    (2,  lambda i: i - 27,  [24, 26, 28, 30],     1.0),   # B
    (3,  lambda i: 37 - i,  [34, 36],             1.0),   # B'
    (-1, lambda i: 118 - i, [115, 117, 119, 121], 0.45),  # H' (face a)
    (-1, lambda i: 118 - i, [114, 118, 120],      0.45),  # H' (face b)
]
sheet2 = [
    (3,  lambda i: i - 40,  [40, 42, 44],         1.0),   # C
    (2,  lambda i: 55 - i,  [51, 53],             1.0),   # D
    (1,  lambda i: i - 75,  [71, 73, 75, 77, 79], 1.0),   # E
    (0,  lambda i: 90 - i,  [86, 88, 90],         1.0),   # F
    (-1, lambda i: i - 98,  [98, 100, 102],       1.0),   # G
]
WCS, SIG = 0.26, 5.5
for x1, y1, res1, w1 in sheet1:
    for x2, y2, res2, w2 in sheet2:
        for i in res1:
            for j in res2:
                d2 = ((x1 - x2) * 4.8) ** 2 + ((y1(i) - y2(j)) * 3.4) ** 2
                h = (1.0 if aa(i) in HYD else 0.45) * (1.0 if aa(j) in HYD else 0.45)
                add(i, j, WCS * w1 * w2 * h * math.exp(-d2 / (2 * SIG ** 2)) * pairfac(i, j))

# ---- small extras: exposed aromatic patch on sheet 1 (VHL pocket face), loop aromatics ----
for i, j, s in [(16, 35, 0.14), (14, 35, 0.08), (16, 29, 0.05), (19, 107, 0.08),
                (17, 107, 0.06), (59, 71, 0.07), (62, 71, 0.06), (35, 43, 0.06),
                (107, 115, 0.06), (107, 121, 0.05), (100, 117, 0.05), (129, 137, 0.05),
                (10, 16, 0.07), (10, 29, 0.05), (68, 79, 0.05), (62, 75, 0.04)]:
    add(i, j, s)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
# pad (should not be needed) with remaining hydrophobic pairs
if len(ranked) < NPAIRS:
    have = {p for p, _ in ranked}
    extra = [((i, j), 1e-4 * pairfac(i, j)) for i in range(1, L + 1) for j in range(i + 6, L + 1)
             if (i, j) not in have and aa(i) in HYD and aa(j) in HYD]
    ranked += sorted(extra, key=lambda kv: -kv[1])
ranked = ranked[:NPAIRS]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / top:.4f}\n")
print(L, len(ranked), "pairs ->", out)
