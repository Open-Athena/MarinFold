#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_d37529 (sequence only).

Model: CBM4-like jelly-roll beta-sandwich (recognised by resemblance to the
C. fimi CenC CBD-N1 family) with an extra N-terminal strand.
  Sheet A (order): S1 - S1' - S3 - S10 - S5 - S8
  Sheet B (order): S2 - S4 - S9 - S6 - S7
  Stacking A over B: S1'/S2, S3/S4, S10/S9, S5/S6, S8/S7
Scores are heuristic ranks, not probabilities.
"""
import math, os
from collections import defaultdict

SEQ = ("DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKTITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQYDEISIFLDFAGFTAGDFYIDDIEQN")
L = len(SEQ)
NPAIRS = 314
aa = lambda i: SEQ[i - 1]
PROP = dict(F=1, W=1, Y=1, L=1, I=1, M=1, C=1, V=.9, R=.9, H=.85, K=.8, E=.8, Q=.8,
            T=.65, N=.6, D=.6, P=.5, S=.45, A=.45, G=0.0)
p = lambda i: PROP[aa(i)]
score = defaultdict(float)

def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s *= p(i) * p(j)
    if s > 0: score[(i, j)] += s

# strand ranges (generous)
S = {"1": (2, 8), "1p": (10, 16), "2": (20, 28), "3": (38, 46), "4": (50, 59),
     "5": (69, 77), "6": (79, 88), "7": (94, 103), "8": (108, 117),
     "9": (139, 149), "10": (156, 163)}

# antiparallel in-sheet ladders: (strand a, strand b, confidence, {i+j : weight})
LADDERS = [
    ("6", "7", 1.00, {182: .45, 184: .40, 180: .15}),   # E-F hairpin
    ("6", "9", 0.90, {228: .50, 230: .30, 226: .20}),
    ("4", "9", 0.85, {201: .50, 203: .25, 199: .25}),
    ("5", "8", 0.85, {186: .50, 184: .30, 188: .20}),
    ("5", "10", 0.85, {232: .50, 234: .25, 230: .25}),
    ("3", "10", 0.75, {200: .45, 198: .20, 202: .20, 199: .15}),
    ("2", "4", 0.60, {79: .40, 81: .30, 77: .30}),
    ("1p", "3", 0.50, {53: .40, 55: .35, 57: .25}),
    ("1", "1p", 0.40, {20: .40, 18: .30, 22: .15, 19: .15}),
]
for a, b, conf, regs in LADDERS:
    (a0, a1), (b0, b1) = S[a], S[b]
    for s, w in regs.items():
        for i in range(a0, a1 + 1):
            j = s - i
            if b0 <= j <= b1:
                add(i, j, conf * w)
            for d in (-2, 2):
                if b0 <= j + d <= b1:
                    add(i, j + d, conf * w * 0.3)

# cross-sheet core packing: inward-facing residues with height z along the sandwich
#          name: (x position, z(r), inward residues, confidence)
A = {"1":  (-1, lambda r: r - 2,   [2, 4, 6, 8], .45),
     "1p": (0,  lambda r: 18 - r,  [12, 14], .6),
     "3":  (1,  lambda r: r - 36,  [39, 41, 43, 45], .9),
     "10": (2,  lambda r: 164 - r, [157, 159, 161], 1.0),
     "5":  (3,  lambda r: r - 68,  [71, 73, 75], 1.0),
     "8":  (4,  lambda r: 118 - r, [109, 111, 113, 115], 1.0)}
B = {"2":  (0,  lambda r: r - 18,  [21, 23, 25], .6),
     "4":  (1,  lambda r: 61 - r,  [52, 54, 56, 58], .9),
     "9":  (2,  lambda r: r - 140, [143, 145, 147, 149], 1.0),
     "6":  (3,  lambda r: 88 - r,  [79, 81, 83, 85, 87], 1.0),
     "7":  (4,  lambda r: r - 95,  [95, 97, 99, 101, 103], 1.0)}
POLAR = set("DEKRNQHST")
for xa, za, ra, ca in A.values():
    for xb, zb, rb, cb in B.values():
        dx = abs(xa - xb)
        if dx > 1: continue
        for i in ra:
            for j in rb:
                dz = za(i) - zb(j)
                g = math.exp(-dz * dz / (2 * 1.5 ** 2))
                f = 0.55 * ca * cb * g * (1.0 if dx == 0 else 0.5)
                for r in (i, j):
                    if aa(r) in POLAR: f *= 0.7
                add(i, j, f)

# loop residues capping the two ends of the core (low confidence)
bottom = [58, 143, 71, 85, 87, 115, 14, 39, 21]
for r in (62, 64):
    for c in bottom: add(r, c, 0.16)
for r in (122, 123, 134, 135):
    for c in (115, 71, 87, 85, 143, 64, 62): add(r, c, 0.10)
add(122, 134, 0.14); add(123, 135, 0.10); add(122, 135, 0.10); add(123, 134, 0.10)
for c in (79, 81, 103, 75, 43, 54, 111, 101): add(152, c, 0.14)       # F152 top cap
for c in (23, 21, 25, 14, 12, 6, 4, 8): add(34, c, 0.10)              # I34 in long loop
for c in (64, 62, 122): add(91, c, 0.08)
# N-term strand hydrophobic face over the S1'/S2 edge handled above; Ca-like acidic cluster
add(13, 160, 0.10); add(11, 160, 0.08)

ranked = sorted(score.items(), key=lambda kv: -kv[1])[:NPAIRS]
assert len(ranked) == NPAIRS, len(ranked)
mx = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_d37529_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / mx:.4f}\n")
print(L, len(score), "candidates; wrote", len(ranked))
for (i, j), s in ranked[:45]:
    print(i, aa(i), j, aa(j), round(s / mx, 3))
