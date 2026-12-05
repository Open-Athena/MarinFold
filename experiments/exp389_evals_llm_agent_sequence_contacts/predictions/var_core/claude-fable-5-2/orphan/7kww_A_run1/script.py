#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_542cc3 (sequence only).

Model: 5-stranded antiparallel meander sheet (b1 4-11, b2 17-24, b3 27-32,
b4 37-44, b5 47-51) + C-terminal helix (53-61) packed diagonally across the
hydrophobic sheet face.  Scores are heuristic ranks, not probabilities.
"""
import os
seq = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(seq); N = 118

size = dict(G=0.0, A=0.45, S=0.45, T=0.6, P=0.5, C=0.8, D=0.6, N=0.65, H=0.85,
            Q=0.85, E=0.85, K=0.85, R=0.9, V=1.0, M=1.05, L=1.1, I=1.1,
            F=1.15, Y=1.15, W=1.15)
hyd = set("VILMFYWAC")

def sf(i, j):
    a, b = seq[i-1], seq[j-1]
    s = (size[a] * size[b]) ** 0.5
    if a in hyd and b in hyd: s *= 1.10
    if (a in "KR" and b in "DE") or (a in "DE" and b in "KR"): s *= 1.10
    return s

# sheet grid: residue -> (strand index x, register y); even y = face A (apolar)
grid = {}
for r in range(3, 12):  grid[r] = (0, r - 2)      # b1, pairs with b2: i+j=28
for r in range(16, 25): grid[r] = (1, 26 - r)     # b2, pairs with b3: i+j=51
for r in range(27, 33): grid[r] = (2, r - 25)     # b3, pairs with b4: i+j=69
for r in range(37, 45): grid[r] = (3, 44 - r)     # b4, pairs with b5: i+j=91
for r in range(47, 53): grid[r] = (4, r - 47)     # b5

sc = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6: return
    sc[(i, j)] = max(sc.get((i, j), 0.0), s)

res = sorted(grid)
for a in res:
    for b in res:
        if a >= b: continue
        (xa, ya), (xb, yb) = grid[a], grid[b]
        if abs(xa - xb) != 1: continue
        dy = abs(ya - yb)
        if dy == 0:
            w = 1.0 if ya % 2 == 0 else 0.8      # apolar face first
            add(a, b, w * sf(a, b))
        elif dy == 2:
            add(a, b, 0.42 * sf(a, b))           # diagonal, same face
        elif dy == 1:
            add(a, b, 0.20 * sf(a, b))           # register-shift alternative

# helix (53-61) across face A: V54, I57, R58, A60, M61 face the sheet
helix = {(54, 40): .55, (54, 38): .45, (54, 31): .40, (57, 31): .62, (57, 29): .58,
         (57, 20): .55, (57, 40): .50, (61, 20): .55, (61, 8): .52, (61, 18): .50,
         (61, 10): .45, (60, 8): .30, (58, 22): .30, (58, 40): .30, (60, 20): .30,
         (57, 22): .40, (54, 29): .35, (61, 31): .35, (57, 8): .35, (54, 47): .35,
         (53, 47): .15, (58, 49): .25, (57, 49): .35, (54, 49): .30, (61, 29): .30,
         (58, 31): .25, (61, 22): .25, (57, 44): .25, (57, 27): .30, (50, 57): .2}
for (i, j), s in helix.items(): add(i, j, s * sf(i, j))

# barrel-closure / lower-cluster alternatives (b1 or b2 against b4/b5), weak
alt = {(24, 44): .30, (24, 47): .28, (27, 44): .45, (24, 49): .22, (8, 31): .25,
       (10, 31): .2, (18, 31): .3, (5, 37): .22, (9, 37): .2, (23, 43): .28,
       (23, 37): .2, (5, 43): .2, (34, 23): .2, (9, 34): .18, (2, 23): .25,
       (2, 24): .2, (24, 42): .2, (8, 29): .2, (20, 40): .28, (22, 40): .25,
       (27, 47): .22, (27, 49): .25, (29, 49): .22, (10, 61): .2}
for (i, j), s in alt.items(): add(i, j, s * sf(i, j))

# generic filler: apolar pairs, favouring the modelled elements
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if seq[i-1] in hyd and seq[j-1] in hyd and (i, j) not in sc:
            add(i, j, 0.05 * sf(i, j) / (1 + abs(j - i) / 60.0))

ranked = sorted(sc.items(), key=lambda kv: -kv[1])[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_542cc3_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {min(s, 0.99):.3f}\n")
print(len(ranked))
