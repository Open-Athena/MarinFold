#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_36765b from sequence only.
Model: mostly-beta up-and-down (meander) barrel/sheet with hairpin registers chosen from
turn positions and in/out hydrophobic alternation.  Scores are heuristic ranks, not probabilities."""
import os
from collections import defaultdict
SEQ = "PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN"
L = len(SEQ); N = 266
SIZE = dict(G=0.0, A=0.5, S=0.5, T=0.65, P=0.6, C=0.75, D=0.7, N=0.7, H=0.9, V=0.95,
            F=1.1, W=1.1, Y=1.1, L=1.1, I=1.1, M=1.1, K=0.9, R=1.0, E=0.95, Q=0.95)
HYD = set("FWYLIMVC")
sc = defaultdict(float)
def add(i, j, w):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    a, b = SEQ[i-1], SEQ[j-1]
    f = SIZE[a] * SIZE[b]
    if a in HYD and b in HYD: f *= 1.1
    if (a in "KR" and b in "DE") or (a in "DE" and b in "KR"): f *= 1.1
    if (a in "DE" and b in "DE") or (a in "KR" and b in "KR"): f *= 0.5
    sc[(i, j)] += w * f

def anti(r1, r2, hyps, diag=0.3):
    """antiparallel pairing: residues i (in r1) and j (in r2) with i+j = s are directly
    opposite; i/j+-2 are same-face diagonal neighbours (weaker)."""
    for s, p in hyps.items():
        for i in range(r1[0], r1[1] + 1):
            j = s - i
            if r2[0] <= j <= r2[1]:
                add(i, j, p)
                for d in (-2, 2):
                    if r2[0] <= j + d <= r2[1]: add(i, j + d, p * diag)

# --- hairpins of the meander (register hypotheses with heuristic weights) ---
anti((12, 20), (23, 31), {43: 0.50, 45: 0.30, 44: 0.10, 41: 0.10})          # b1-b2, turn NHRG
anti((22, 30), (33, 42), {64: 0.45, 62: 0.25, 63: 0.20, 66: 0.10})          # b2-b3, turn HG
anti((39, 46), (49, 56), {95: 0.60, 97: 0.22, 93: 0.13, 96: 0.05})          # b3-b4, turn KT
anti((49, 55), (58, 64), {113: 0.65, 112: 0.2, 115: 0.1, 111: 0.05})        # b4-b5, turn NG
anti((71, 81), (84, 94), {165: 0.30, 167: 0.12, 163: 0.08})                 # 71-81 (strand or helix) - b6
anti((84, 92), (95, 102), {186: 0.35, 188: 0.35, 187: 0.2, 184: 0.05, 190: 0.05})  # b6-b7, turn KR
anti((113, 121), (124, 135), {247: 0.25, 246: 0.15, 245: 0.1, 249: 0.1})    # b8 - C-term strand
# --- long-range strand neighbours (low confidence) ---
anti((12, 19), (113, 121), {133: 0.15, 132: 0.10, 134: 0.10, 131: 0.05, 135: 0.05})  # b1-b8 closure
anti((95, 102), (113, 121), {215: 0.10, 217: 0.07, 213: 0.07})              # b7-b8 across helix
anti((12, 19), (95, 101), {113: 0.07, 115: 0.07})                           # b1-b7 closure (alt)
anti((12, 19), (126, 134), {147: 0.04, 145: 0.04, 149: 0.04, 146: 0.04, 148: 0.04})
anti((58, 64), (71, 79), {137: 0.10, 135: 0.08, 133: 0.08})                 # b5 - 71-81
# --- helix packing (hand list) ---
for i, j, w in [(95,107,.18),(91,107,.15),(98,107,.12),(100,107,.10),(103,115,.15),(107,115,.15),
                (107,117,.15),(103,117,.12),(106,119,.10),(110,117,.12),(107,118,.10),(103,114,.10),
                (103,110,.08),(102,109,.06),(104,111,.06),(100,110,.08),(102,115,.10),
                (117,132,.12),(115,133,.12),(121,129,.12),(121,128,.12),(114,133,.08),(117,133,.12),
                (118,132,.12),(121,132,.10),(115,129,.10),(125,132,.08),(128,135,.06),
                (71,78,.08),(75,82,.08),(72,79,.05),(62,75,.08),(53,75,.08),(51,79,.06),(44,79,.06),
                (35,29,.0),(10,29,.06),(10,16,.06),(6,16,.05),(4,13,.05),(16,35,.08),(35,43,.10),
                (29,43,.06),(43,54,.10),(54,59,.0),(16,107,.05),(29,107,.05)]:
    add(i, j, w)
# --- generic core filler: inward-facing hydrophobics of the two halves ---
first = [13, 15, 17, 19, 24, 28, 34, 42, 44, 51, 53, 62]
second = [75, 79, 86, 88, 90, 98, 100, 115, 117, 118, 120, 121, 129, 132, 133]
for i in first:
    for j in second: add(i, j, 0.035)
for a in range(len(first)):
    for b in range(a + 1, len(first)): add(first[a], first[b], 0.03)

ranked = sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))
ranked = [(p, s) for p, s in ranked if s > 0]
assert len(ranked) >= N, len(ranked)
top = ranked[:N]; mx = top[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in top: f.write(f"{i} {j} {s/mx:.4f}\n")
print(len(ranked), "candidates;", N, "written")
for (i, j), s in top[:40]: print(i, SEQ[i-1], j, SEQ[j-1], round(s/mx, 3))
