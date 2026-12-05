#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_91ecfe (sequence only).
Model: PH-like 7-strand antiparallel sandwich (sheet order 5-6-7-1-2-3-4, folded
at b1) with a C-terminal amphipathic helix. Scores are heuristic ranks, not
probabilities."""
import os
from collections import defaultdict

seq = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(seq)
N = 215
aa = lambda i: seq[i - 1]

# side-chain "size / contact propensity"
g = dict(G=0.05, A=0.40, S=0.45, T=0.62, P=0.40, D=0.60, N=0.60, C=0.8, H=0.80,
         E=0.85, Q=0.85, K=0.85, R=0.90, V=0.92, I=1.0, L=1.0, M=1.0, F=1.08,
         Y=1.08, W=1.12)
HYD = set("AVILMFYWC")
POS, NEG = set("KR"), set("DE")

def f(i, j):
    a, b = aa(i), aa(j)
    v = g[a] * g[b]
    if a in HYD and b in HYD: v *= 1.15
    if (a in POS and b in NEG) or (a in NEG and b in POS): v *= 1.25
    if (a in POS and b in POS) or (a in NEG and b in NEG): v *= 0.55
    if (a in POS and b in "FYW") or (b in POS and a in "FYW"): v *= 1.05
    return v

score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        score[(i, j)] += s

# secondary structure (1-based, inclusive)
strands = dict(b1=(5, 12), b2=(15, 22), b3=(48, 55), b4=(60, 67),
               b5=(71, 76), b6=(79, 86), b7=(88, 97))
helix = (99, 111)
DIAG = 0.30

def ladder(sa, sb, prior, registers):
    """antiparallel pairing: i in sa pairs with j = S - i in sb."""
    a0, a1 = strands[sa]; b0, b1 = strands[sb]
    for S, w in registers.items():
        for i in range(a0 - 1, a1 + 2):
            j = S - i
            edge = 1.0 if (a0 <= i <= a1 and b0 <= j <= b1) else 0.45
            if b0 - 1 <= j <= b1 + 1:
                add(i, j, prior * w * edge * f(i, j))
            for jj in (j - 2, j + 2):          # same-face diagonal neighbours
                if b0 <= jj <= b1 and a0 <= i <= a1:
                    add(i, jj, prior * w * DIAG * f(i, jj))

# hairpins (most confident) and other sheet neighbours, with register hedging
ladder('b1', 'b2', 0.95, {29: 0.55, 27: 0.45})
ladder('b6', 'b7', 0.90, {174: 0.50, 175: 0.30, 173: 0.20})
ladder('b3', 'b4', 0.90, {116: 0.45, 115: 0.30, 117: 0.25})
ladder('b5', 'b6', 0.80, {154: 0.50, 155: 0.25, 156: 0.25})
ladder('b2', 'b3', 0.60, {69: 0.35, 71: 0.25, 67: 0.10, 68: 0.15, 70: 0.15})
ladder('b1', 'b7', 0.55, {103: 0.40, 101: 0.30, 105: 0.30})
ladder('b4', 'b5', 0.25, {139: 0.40, 137: 0.30, 141: 0.30})

# buried-face weights (probability that the residue points into the sandwich core)
core = {8: 1.0, 10: 0.8, 12: 1.0, 7: 0.4, 17: 1.0, 19: 1.0, 20: 0.4,
        49: 0.5, 50: 0.6, 51: 0.5, 54: 0.6, 62: 0.55, 63: 0.45, 64: 0.55,
        65: 0.45, 66: 0.4, 73: 0.8, 74: 0.35, 75: 0.9, 81: 1.0, 83: 1.0,
        85: 1.0, 89: 0.7, 91: 0.7, 93: 0.7, 97: 0.7, 90: 0.4, 94: 0.4}
def sid(i):
    for k, (a, b) in strands.items():
        if a <= i <= b: return k
half_A = {'b2', 'b3', 'b4'}; half_B = {'b5', 'b6', 'b7'}
for i in core:
    for j in core:
        if i >= j: continue
        si, sj = sid(i), sid(j)
        if si == sj: continue
        if (si in half_A and sj in half_B):
            add(i, j, 0.17 * core[i] * core[j] * f(i, j))
        elif si == 'b1' and sj in ('b3', 'b4', 'b5', 'b6'):
            add(i, j, 0.09 * core[i] * core[j] * f(i, j))

# C-terminal helix: hydrophobic stripe 103/104/107/108 caps the open end
hx = {104: 1.0, 107: 1.0, 103: 0.8, 108: 0.6, 100: 0.3, 111: 0.4}
tg = {7: 0.25, 20: 0.25, 8: 0.16, 19: 0.16, 22: 0.18, 90: 0.18, 94: 0.20,
      92: 0.14, 49: 0.14, 50: 0.14, 73: 0.13, 74: 0.12, 89: 0.10, 5: 0.10,
      97: 0.17, 96: 0.10, 95: 0.08}
for h, wh in hx.items():
    for t, wt in tg.items():
        add(t, h, wh * wt * f(t, h))
# surface salt bridges between helix and strands (weak)
for i, j, s in [(9, 96, 0.10), (98, 102, 0.0), (96, 102, 0.12), (100, 109, 0.05),
                (5, 98, 0.08), (82, 87, 0.0), (16, 53, 0.05), (16, 55, 0.05)]:
    add(i, j, s)
# long 22-47 loop: weak guesses that its aromatics tuck against the sheet edge
for i, j, s in [(25, 49, 0.05), (20, 25, 0.0), (36, 49, 0.04), (36, 63, 0.03),
                (40, 49, 0.03), (25, 51, 0.03), (36, 65, 0.03), (25, 63, 0.03)]:
    add(i, j, s)

ranked = sorted(score.items(), key=lambda kv: -kv[1])
ranked = [(p, s) for p, s in ranked if s > 0]
assert len(ranked) >= N, len(ranked)
top = ranked[:N]
mx = top[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_91ecfe_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in top:
        fh.write(f"{i} {j} {s / mx:.4f}\n")
print(L, len(ranked), "written", N)
for (i, j), s in top[:60]:
    print(i, aa(i), j, aa(j), round(s / mx, 3))
