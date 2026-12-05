#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_d37529 (sequence only).

Model: CBM4/9/22-like beta jelly-roll sandwich (assignment from sequence pattern +
memory of the fold).  Two 5-stranded antiparallel sheets:
  sheet 1 (convex):  N(2-8) - B(19-27) - I(156-164) - D(69-76) - G(108-116)
  sheet 2 (cleft):   A'(12-16) - C(50-59) - H(140-150) - E(79-88) - F(96-103)
F and G also H-bond (hairpin closing one edge).  Scores are heuristic ranks,
not probabilities: sum over plausible registers of (adjacency confidence x
register weight x residue-type factor), plus weaker cross-sheet core terms.
"""
import math, os
from collections import defaultdict

SEQ = ("DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKTITMKVYSEV"
       "AYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQYDEISIFLDFAGFTAGDFYIDDIEQN")
L = len(SEQ); NPAIRS = 314
aa = lambda i: SEQ[i-1]
F = dict(G=0, A=.6, S=.6, T=.7, P=.6, C=1, D=.75, N=.75, H=.9, E=.9, Q=.9, K=.9, R=.95,
         V=1, I=1.05, L=1.05, M=1.05, F=1.1, Y=1.1, W=1.1)
POS, NEG, HYD = set("KR"), set("DE"), set("VILMFYW")

def pf(i, j):
    a, b = aa(i), aa(j)
    x = (F[a]*F[b])**0.75
    if (a in POS and b in NEG) or (a in NEG and b in POS): x *= 1.15
    if (a in POS and b in POS) or (a in NEG and b in NEG): x *= 0.75
    if a in HYD and b in HYD: x *= 1.1
    return x

score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L and s > 0: score[(i, j)] += s

# ---- in-sheet antiparallel ladders: (range1, range2, {i+j: weight}, confidence)
LADDERS = [
    ((96, 103), (108, 116), {212: .65, 210: .2, 214: .15}, .95),   # F-G hairpin
    ((140, 150), (79, 88),  {230: .5, 228: .3, 232: .2}, .90),     # H-E
    ((50, 59), (141, 150),  {202: .5, 200: .3, 204: .2}, .85),     # C-H
    ((69, 76), (108, 116),  {184: .5, 186: .3, 182: .2}, .90),     # D-G
    ((156, 164), (69, 76),  {232: .45, 230: .3, 234: .25}, .85),   # I-D
    ((79, 88), (96, 103),   {184: .5, 186: .25, 182: .25}, .85),   # E-F
    ((19, 27), (155, 163),  {180: .45, 182: .35, 178: .1, 184: .1}, .70),  # B-I
    ((2, 8), (19, 27),      {27: .45, 29: .35, 25: .2}, .60),      # N-B
    ((11, 16), (52, 59),    {70: .35, 69: .3, 71: .2, 68: .15}, .45),  # A'-C
    ((43, 47), (50, 56),    {97: .5, 98: .5}, .30),                # excursion hairpin onto C
    ((34, 40), (43, 47),    {83: .5, 85: .5}, .30),                # excursion hairpin
]
for (a0, a1), (b0, b1), regs, conf in LADDERS:
    for S, w in regs.items():
        for i in range(a0-1, a1+2):
            j = S - i
            if not (b0-1 <= j <= b1+1): continue
            edge = (0.5 if i < a0 or i > a1 else 1) * (0.5 if j < b0 or j > b1 else 1)
            add(i, j, conf*w*edge*pf(i, j))

# ---- cross-sheet core packing (primary registers): strand -> (sheet, pos, z(r), core parity, range, wt)
ST = {
    'N': (1, 0, lambda r: r-3,   0, (2, 8), 1.0),
    'B': (1, 1, lambda r: 24-r,  1, (19, 27), 1.0),
    'I': (1, 2, lambda r: r-156, 1, (157, 163), 1.0),
    'D': (1, 3, lambda r: 76-r,  1, (69, 76), 1.0),
    'G': (1, 4, lambda r: r-108, 1, (108, 116), 1.0),
    'A': (2, 0, lambda r: 18-r,  0, (12, 16), 0.6),
    'C': (2, 1, lambda r: r-52,  1, (50, 59), 1.0),
    'H': (2, 2, lambda r: 150-r, 1, (141, 149), 1.0),
    'E': (2, 3, lambda r: r-80,  1, (79, 88), 1.0),
    'F': (2, 4, lambda r: 104-r, 1, (96, 103), 1.0),
}
for n1, (s1, p1, z1, par1, (a0, a1), w1) in ST.items():
    if s1 != 1: continue
    for n2, (s2, p2, z2, par2, (b0, b1), w2) in ST.items():
        if s2 != 2 or (n1, n2) == ('G', 'F'): continue
        dp = abs(p1-p2)
        if dp > 1: continue
        g = 1.0 if dp == 0 else 0.5
        for i in range(a0, a1+1):
            if i % 2 != par1: continue
            for j in range(b0, b1+1):
                if j % 2 != par2: continue
                dz = z1(i) - z2(j)
                hyd = (1.0 if aa(i) in HYD else .6) * (1.0 if aa(j) in HYD else .6)
                add(i, j, 0.30*g*w1*w2*math.exp(-dz*dz/(2*1.2**2))*pf(i, j)*hyd)

# ---- loops capping the top of the core / long G-H loop (low confidence)
top_core = [143, 87, 85, 71, 69, 115, 113, 161, 163, 145, 97, 21]
for c in (62, 64):
    for t in top_core: add(c, t, 0.10*pf(c, t))
for i, j, s in [(122, 134, .12), (123, 135, .10), (122, 135, .06), (123, 134, .06),
                (134, 140, .08), (134, 143, .06), (122, 146, .05), (134, 146, .05),
                (62, 122, .05), (64, 134, .05), (7, 160, .12), (11, 160, .08), (7, 19, .10),
                (6, 14, .10), (4, 14, .08), (8, 14, .08), (14, 51, .08), (91, 140, .05)]:
    add(i, j, s*pf(i, j))

ranked = sorted(score.items(), key=lambda kv: -kv[1])
assert len(ranked) >= NPAIRS, len(ranked)
top = ranked[:NPAIRS]; mx = top[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_d37529_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in top:
        fh.write(f"{i} {j} {s/mx:.4f}\n")
print(L, len(ranked), "written", len(top))
for (i, j), s in top[:40]: print(i, aa(i), j, aa(j), round(s/mx, 3))
