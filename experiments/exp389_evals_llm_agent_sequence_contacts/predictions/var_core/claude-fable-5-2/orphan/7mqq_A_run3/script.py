#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_91ecfe (sequence only).
Assumed fold: PH-domain-like 7-stranded antiparallel beta sandwich + C-terminal helix.
Scores are heuristic ranks, not probabilities."""
import math, os
seq = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(seq); N = 215
prop = dict(F=1, W=1, Y=1, L=1, I=1, M=1, V=.95, K=.8, R=.8, E=.8, Q=.8, C=.8,
            H=.65, N=.6, D=.6, T=.55, S=.4, A=.4, P=.35, G=.03)
aa = lambda i: seq[i-1]
f = lambda i, j: math.sqrt(prop[aa(i)] * prop[aa(j)])
S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6: return
    S[(i, j)] = max(S.get((i, j), 0), s)

# residues pointing into the sandwich core (others on strands face out)
inner = {8,10,12, 17,19,21,23, 49,51,53, 62,64,66, 73,75, 81,83,85, 89,91,93}
def ladder(A, B, sums):
    """antiparallel pairing: i+j == const; sums = {const: weight}"""
    for i in range(A[0], A[1]+1):
        for j in range(B[0], B[1]+1):
            w = sums.get(i+j)
            if w:
                face = 1.0 if (i in inner and j in inner) else 0.85
                add(i, j, w * f(i, j) * face)

b1, b2, b3, b4, b5, b6, b7 = (4,12), (16,25), (48,55), (60,67), (71,76), (79,85), (88,95)
ladder((72,76), b6, {156:.92, 154:.75, 158:.5})                 # b5-b6 hairpin (NPHE turn)
ladder(b6, b7, {174:.90, 172:.6, 176:.6, 173:.28, 175:.22}) # b6-b7 hairpin (SRK turn)
ladder(b1, b7, {99:.72, 101:.5, 97:.45, 98:.18, 100:.18})   # b1 N-half pairs b7
ladder((6,12), (16,23), {27:.82, 29:.82, 25:.35, 31:.35})            # b1-b2 hairpin (SGS turn)
ladder(b2, b3, {70:.65, 72:.5, 68:.35, 71:.18})             # b2-b3 (long loop 26-47 excursion)
ladder(b3, b4, {115:.75, 113:.45, 117:.45, 114:.28, 116:.28}) # b3-b4 hairpin (NSSG turn)

# cross-sandwich core packing (sheet b1C-b4 inner face vs sheet b5-b7 inner face)
cross = [(19,83,.44),(19,91,.42),(19,85,.36),(19,89,.34),(19,73,.3),(51,83,.42),(51,85,.36),
         (51,73,.36),(51,91,.3),(51,81,.3),(51,75,.32),(64,73,.42),(64,75,.4),(64,83,.36),
         (64,85,.3),(62,73,.4),(62,85,.38),(62,83,.3),(17,85,.38),(17,89,.38),(17,91,.26),
         (49,75,.36),(49,81,.34),(49,83,.28),(49,93,.26),(66,75,.3),(66,73,.26),(53,85,.28),
         (12,85,.3),(12,89,.34),(8,81,.26),(8,83,.26),(10,83,.24),(8,93,.3),(65,73,.25),(65,74,.25)]
for i, j, s in cross: add(i, j, s)

# C-terminal helix (97-110) packing on the helix-end of the sandwich
helix = [(7,104,.42),(20,104,.4),(94,104,.38),(20,107,.38),(50,107,.36),(7,103,.33),(8,104,.33),
         (93,104,.3),(65,107,.3),(50,104,.3),(7,97,.3),(7,107,.3),(94,103,.28),(22,107,.25),
         (22,104,.25),(75,104,.25),(81,104,.25),(25,107,.25),(49,107,.25),(94,107,.25),
         (20,108,.2),(97,104,.2),(50,108,.2),(5,97,.2),(65,108,.18),(90,97,.2),(5,100,.2),
         (93,103,.2),(50,111,.15),(65,111,.15)]
for i, j, s in helix: add(i, j, s)

# low-rank filler: long-loop hydrophobics near helix-end cluster
for i, j, s in [(71,85,.3),(71,83,.25),(5,22,.2),(36,49,.12),(25,36,.12),(36,107,.1),(40,50,.1),(25,49,.14),(40,107,.1),(36,104,.1)]:
    add(i, j, s)

pairs = sorted(S.items(), key=lambda kv: -kv[1])
if len(pairs) < N:
    raise SystemExit("too few pairs: %d" % len(pairs))
pairs = pairs[:N]
mx = pairs[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_91ecfe_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in pairs:
        fh.write("%d %d %.4f\n" % (i, j, s / mx))
print(len(S), "candidates;", N, "written to", out)
