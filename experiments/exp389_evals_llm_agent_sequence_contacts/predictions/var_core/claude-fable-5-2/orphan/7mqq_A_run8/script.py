#!/usr/bin/env python3
"""Heuristic contact prediction for protein_91ecfe from sequence only.
Assumed fold: PH-like 7-strand antiparallel sandwich + C-terminal helix.
Scores are heuristic ranks (sum of register-hypothesis weights x residue-pair
propensity), NOT calibrated probabilities."""
from collections import defaultdict
SEQ = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(SEQ); N = 215
aa = lambda i: SEQ[i-1]
SIZE = dict(G=0, A=.5, S=.5, T=.7, P=.45, D=.6, N=.65, C=.9, E=.8, Q=.8, K=.85, R=.9, H=.85,
            V=.92, I=1, L=1, M=1, F=1.05, Y=1.05, W=1.05)
HYD = set("VILMFYWC"); POS = set("KR"); NEG = set("DE")
def prop(a, b):
    p = SIZE[a]*SIZE[b]
    if a in HYD and b in HYD: p *= 1.15
    elif (a in POS and b in NEG) or (a in NEG and b in POS): p *= 1.15
    elif (a in POS and b in POS) or (a in NEG and b in NEG): p *= 0.55
    elif (a in HYD and b in POS|NEG) or (b in HYD and a in POS|NEG): p *= 0.85
    return p
score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L: score[(i, j)] += s

# secondary structure (1-based, inclusive)
# b1 5-12, b2 15-22, [insertion loop 23-47], b3 48-55, b4 60-67, b5 71-76, b6 79-85, b7 88-95, helix 97-110
DIAG = 0.22
def ladder(r1, r2, hyps):
    """antiparallel pairing: i in r1 pairs with j = s - i in r2, weight w per register s"""
    for s, w in hyps.items():
        for i in range(r1[0], r1[1]+1):
            j = s - i
            if r2[0] <= j <= r2[1]:
                add(i, j, w*prop(aa(i), aa(j)))
            for d in (-2, 2):          # same-face diagonal neighbours
                j2 = s - i + d
                if r2[0] <= j2 <= r2[1]:
                    add(i, j2, DIAG*w*prop(aa(i), aa(j2)))
ladder((4, 12), (15, 23), {27: .80, 26: .07, 28: .07})            # b1-b2 hairpin
ladder((48, 55), (60, 67), {116: .50, 114: .25, 115: .20})        # b3-b4 hairpin
ladder((71, 76), (79, 85), {156: .50, 155: .22, 154: .15})        # b5-b6 hairpin
ladder((79, 85), (88, 95), {174: .50, 173: .33, 172: .08})        # b6-b7 hairpin
ladder((4, 12), (88, 96), {101: .34, 99: .24, 100: .08, 102: .10, 103: .08})   # b1-b7 (closes barrel)
ladder((15, 25), (47, 55), {69: .26, 71: .20, 70: .14, 68: .08, 72: .08, 67: .08})  # b2-b3
ladder((62, 67), (72, 76), {139: .10, 138: .10, 140: .08})        # b4-b5 corner (weak)

manual = [
 # C-terminal helix (F97,V103,F104,F107,A108 face) capping the 'bottom' of the sandwich
 (8,104,.40),(19,104,.40),(81,104,.36),(75,104,.36),(93,104,.34),(50,104,.30),
 (75,107,.30),(50,107,.28),(19,107,.24),(49,107,.18),(7,103,.30),(8,103,.22),
 (7,97,.30),(8,97,.24),(81,97,.22),(20,103,.24),(7,104,.24),(20,104,.22),(20,107,.20),
 (75,97,.18),(94,104,.20),(94,103,.14),(91,104,.18),(74,107,.16),(74,104,.14),
 (7,100,.14),(5,100,.14),(19,108,.14),(50,108,.14),(73,104,.12),(81,107,.14),(66,107,.12),
 (64,104,.14),(3,97,.12),(3,103,.12),(7,107,.14),(22,107,.12),(49,104,.12),(81,100,.10),
 (65,107,.14),(75,108,.12),(49,108,.10),(75,111,.10),(74,111,.10),(72,107,.10),
 # cross-sandwich core, level-matched (bottom / middle / top rings)
 (19,81,.36),(19,93,.30),(50,75,.36),(50,81,.28),(66,75,.18),(19,75,.24),
 (17,83,.36),(17,91,.30),(17,85,.24),(52,83,.14),(64,73,.28),(64,75,.26),(64,83,.20),
 (54,73,.30),(54,85,.28),(54,83,.24),(62,73,.34),(62,85,.18),(12,85,.30),(12,54,.24),
 (10,83,.14),(8,81,.12),(12,17,0.0),(17,54,.10),(19,83,.18),(50,83,.16),(52,73,.10),
 (12,83,.10),(15,85,.08),(10,85,.10),(17,89,.14),(62,75,.12),
 # alternative inward face for b3/b4 (Y49,V51,Y63,F65)
 (51,75,.14),(65,75,.14),(63,73,.14),(51,81,.10),(51,104,.10),(65,104,.10),
 # insertion 23-47 (Y25,F36,M40) packing on outer faces - low confidence
 (25,49,.14),(25,51,.14),(36,51,.12),(36,65,.12),(40,65,.12),(36,63,.10),(40,49,.10),
 (25,107,.12),(36,107,.10),(20,40,.10),(20,36,.10),(7,36,.08),(25,40,.08),(25,36,.08),
 (36,49,.12),(40,51,.10),(25,53,.08),(40,63,.08),(24,49,.08),(25,65,.08),
 # surface salt bridges / polar pairs
 (5,96,.14),(11,88,.10),(9,16,.08),(26,53,.08),(27,55,.08),(61,67,.08),(60,67,.06),
 (80,87,.10),(79,88,.10),(52,16,.08),(96,109,.06),(98,109,.05),(46,26,.05),(42,53,.04),
]
for i, j, s in manual: add(i, j, s)

ranked = sorted(score.items(), key=lambda kv: -kv[1])
ranked = [(p, s) for p, s in ranked if s > 0][:N]
assert len(ranked) == N, len(ranked)
mx = ranked[0][1]
with open("protein_91ecfe_contacts.txt", "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s/mx:.4f}\n")
