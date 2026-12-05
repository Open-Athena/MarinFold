#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_542cc3 (sequence only).

Model: 5-stranded antiparallel meander sheet + C-terminal helix.
  A 5-11, B 16-24, C 27-37 (bent near 32/33), E 40-44, F 47-51, helix 53-62
  hairpin registers (i+j): A/B 27 (DG turn), B/C 51 (NG turn),
                           C/E 77 (QG turn), E/F 91 (PS turn)
Scores are heuristic ranks, not probabilities.
"""
import math, os

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
N_OUT = 118
MINSEP = 6
W = dict(G=0.0, A=0.55, S=0.5, T=0.65, P=0.45, C=0.8, D=0.7, N=0.7, H=0.85,
         V=0.95)
def w(i):
    return W.get(SEQ[i - 1], 1.0)
HYD = set("FWYLIMVAC")

# sheet grid: strand index s, position x along the strand (ladder rows)
grid = {}
for r in range(5, 12):  grid[r] = (0, r - 11)      # A
for r in range(16, 25): grid[r] = (1, 16 - r)      # B  (pairs r <-> 27-r)
for r in range(27, 38): grid[r] = (2, r - 35)      # C  (pairs r <-> 51-r)
for r in range(40, 45): grid[r] = (3, 42 - r)      # E  (pairs r <-> 77-r)
for r in range(47, 52): grid[r] = (4, r - 49)      # F  (pairs r <-> 91-r)
ladder_w = {(0, 1): 0.90, (1, 2): 1.00, (2, 3): 0.80, (3, 4): 0.70}

scores = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < MINSEP: return
    s *= math.sqrt(w(i) * w(j))
    if s <= 0: return
    scores[(i, j)] = max(scores.get((i, j), 0.0), s)

res = sorted(grid)
for a in res:
    for b in res:
        if a >= b: continue
        (sa, xa), (sb, xb) = grid[a], grid[b]
        ds, dx = abs(sa - sb), abs(xa - xb)
        if (xa - xb) % 2: continue                 # opposite faces
        faceA = (xa % 2 == 0)                      # even x = hydrophobic face A
        both_h = SEQ[a-1] in HYD and SEQ[b-1] in HYD
        if ds == 1:
            lw = ladder_w[(min(sa, sb), max(sa, sb))]
            if dx == 0:   add(a, b, lw)                               # direct cross-strand
            elif dx == 2: add(a, b, lw * (0.50 if both_h else 0.40))  # diagonal
        elif ds == 4 and faceA:                    # A/F barrel closure (parallel, register unsure)
            if dx == 0:   add(a, b, 0.42)
            elif dx == 2: add(a, b, 0.36)
            elif dx == 4: add(a, b, 0.22)
        elif ds in (2, 3) and faceA and both_h and dx <= 4:
            add(a, b, 0.24 - 0.03 * dx)            # core packing across a curled sheet / sandwich

# C-terminal helix (hydrophobic face V54, I57, M61, A60) on the sheet
helix = {  # face A / sandwich-opening placement and face B (F8,F10,F23,I34,I43) placement
    (47, 54): .40, (44, 54): .30, (47, 57): .36, (9, 57): .37, (9, 61): .33,
    (18, 57): .30, (44, 57): .30, (20, 61): .31, (5, 61): .29, (31, 61): .26,
    (8, 57): .34, (10, 57): .32, (8, 61): .33, (10, 54): .31, (23, 61): .27,
    (43, 54): .28, (34, 57): .26, (43, 57): .25, (10, 61): .25, (8, 60): .24,
    (49, 57): .24, (29, 61): .22, (22, 61): .20, (40, 54): .22, (9, 54): .22,
    (34, 61): .18, (49, 58): .18, (11, 54): .17, (51, 58): .16, (47, 61): .2,
    (54, 61): .15, (18, 61): .2, (9, 58): .17, (8, 58): .16, (21, 55): .14,
    (15, 55): .12, (32, 55): .12, (16, 58): .15, (35, 58): .15, (16, 59): .1,
}
for (i, j), s in helix.items(): add(i, j, s)

# hedge: alternative A/B register (i+j = 28, 3-residue turn)
for i, j in [(10, 18), (8, 20), (5, 23), (6, 22), (11, 17)]:
    add(i, j, 0.21)
# polar row on face A (H11, E16, E35, Q42, H51) – possible shared site
for i, j, s in [(11, 51, .30), (11, 35, .2), (16, 35, .24), (16, 42, .15), (11, 42, .15)]:
    add(i, j, s)

# down-weight ladder-end / like-charge pairs the grid over-rates
for (i, j), m in {(16, 35): 0.45, (18, 33): 0.85, (6, 21): 0.90, (35, 42): 0.85,
                  (16, 37): 0.60, (18, 35): 0.80, (16, 33): 0.70}.items():
    if (i, j) in scores: scores[(i, j)] *= m

# filler so the list always reaches N_OUT
L = len(SEQ)
for i in range(1, L + 1):
    for j in range(i + MINSEP, L + 1):
        if (i, j) not in scores and w(i) * w(j) > 0:
            h = (SEQ[i-1] in HYD) + (SEQ[j-1] in HYD)
            add(i, j, 0.02 + 0.02 * h + (0.01 if j - i >= 24 else 0))

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:N_OUT]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_542cc3_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked), "pairs written to", out)
