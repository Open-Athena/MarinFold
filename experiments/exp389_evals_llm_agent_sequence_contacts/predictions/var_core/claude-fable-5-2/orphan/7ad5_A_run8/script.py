#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_578de4 (sequence only).

Model: N-terminal arm (1-18), helix 20-37, antiparallel beta meander
b2 39-51 / b3 55-66 / b4 69-84 / b5 87-97 / b6 107-113, helix on the
Cys face of the sheet (CxxxC helix + CxC strand, CS-alpha/beta-like),
N- and C-terminal arms on the other face, C3-C119 disulfide.
Scores are heuristic ranks, not probabilities.
"""
import math, os
SEQ = "HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK"
L = len(SEQ); N = 230
W = dict(G=0.05, A=0.5, S=0.55, T=0.65, P=0.55, C=0.85, D=0.7, N=0.75, H=0.9,
         K=0.95, R=1.0, E=0.95, Q=0.95, V=1.0, M=1.1, I=1.1, L=1.1, F=1.15, Y=1.15, W=1.15)
sc = {}
def add(i, j, base, raw=False):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s = base if raw else base * math.sqrt(W[SEQ[i-1]] * W[SEQ[j-1]])
    sc[(i, j)] = max(sc.get((i, j), 0), s)

def ladder(total, lo, hi, base):
    """antiparallel pairs i + j = total for i in lo..hi"""
    for i in range(lo, hi + 1): add(i, total - i, base)

# --- b4-b5 hairpin (turn D85-E86): most confident
ladder(171, 75, 82, 0.92); add(74, 97, 0.6); add(73, 98, 0.3)
ladder(173, 76, 84, 0.40); ladder(169, 74, 82, 0.30)
# --- b2-b3 hairpin (turn G53-N54)
ladder(107, 45, 50, 0.85); add(44, 63, 0.4); add(43, 64, 0.3); add(42, 65, 0.28); add(41, 66, 0.28)
ladder(109, 45, 51, 0.30); ladder(105, 43, 49, 0.28); ladder(106, 45, 50, 0.12); ladder(108, 45, 51, 0.12)
# --- b3-b4 hairpin (turn P67-K68), register less certain
ladder(135, 55, 62, 0.55); ladder(135, 63, 64, 0.36)
ladder(133, 55, 63, 0.36); ladder(131, 55, 62, 0.20); ladder(137, 56, 64, 0.20)
# --- b5-b6 (long loop 98-106, register uncertain)
ladder(203, 90, 95, 0.40); add(89, 114, 0.2); ladder(201, 89, 94, 0.22); ladder(205, 91, 97, 0.22)
# --- disulfides
add(22, 69, 0.88, True); add(26, 71, 0.88, True); add(3, 119, 0.70, True)
for i, j, s in [(22, 71, .30), (26, 69, .30), (3, 22, .14), (26, 119, .12), (3, 69, .12), (71, 119, .12), (3, 71, .10), (69, 119, .12)]:
    add(i, j, s, True)
# --- helix (20-37) packing on the Cys face, roughly parallel to b4
helix = [(29, 73, .50), (26, 73, .32), (29, 71, .32), (33, 75, .36), (33, 73, .30), (37, 77, .36), (37, 75, .30),
         (29, 60, .30), (29, 62, .26), (25, 62, .26), (25, 64, .22), (25, 71, .26), (25, 69, .26), (33, 60, .26),
         (36, 58, .20), (37, 58, .26), (33, 58, .22), (37, 56, .22), (30, 73, .20), (37, 79, .18), (37, 81, .22),
         (33, 77, .26), (29, 75, .26), (30, 94, .15), (33, 94, .15), (37, 94, .15), (26, 94, .14), (36, 77, .18),
         (22, 64, .2), (22, 66, .18), (29, 45, .15), (33, 45, .15), (33, 49, .15), (36, 49, .14), (37, 45, .2),
         (32, 60, .14), (36, 56, .15), (29, 64, .18), (26, 64, .16), (34, 81, .14), (37, 49, .15), (25, 60, .16),
         (22, 29, .1), (29, 36, .1), (26, 33, .1), (25, 73, .2), (33, 81, .14), (36, 51, .12), (37, 51, .14)]
for i, j, s in helix: add(i, j, s)
# --- N-terminal arm: small hairpin, and cover of the second hydrophobic face with C-term arm
for i, j, s in [(6, 14, .28), (4, 16, .15), (7, 13, .14), (8, 14, .12), (6, 12, .12), (5, 15, .12),
                (6, 110, .14), (8, 108, .14), (12, 108, .12), (14, 110, .12), (6, 112, .12), (8, 110, .12),
                (6, 78, .12), (8, 78, .12), (12, 78, .11), (14, 78, .11), (8, 48, .11), (12, 48, .11),
                (6, 117, .12), (4, 117, .1), (6, 120, .12), (8, 120, .1), (14, 57, .1), (12, 42, .1), (14, 42, .1),
                (6, 93, .1), (8, 93, .1), (12, 76, .1), (14, 76, .1), (8, 80, .1), (12, 57, .1),
                (108, 78, .14), (110, 78, .13), (108, 76, .13), (110, 80, .12), (112, 80, .11), (108, 117, .12),
                (110, 117, .14), (112, 120, .1), (110, 120, .12), (93, 120, .1), (95, 117, .1), (91, 117, .1),
                (102, 108, .14), (102, 110, .12), (102, 95, .12), (102, 76, .1), (48, 78, .1), (42, 57, .1),
                (42, 48, .12), (41, 49, .1), (73, 94, .14), (73, 81, .1), (20, 69, .1), (19, 26, .08), (18, 25, .08)]:
    add(i, j, s)

ranked = sorted(sc.items(), key=lambda kv: -kv[1])
assert len(ranked) >= N, len(ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_578de4_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked[:N]:
        f.write(f"{i} {j} {s:.3f}\n")
print(L, len(ranked), "candidates; wrote", N)
