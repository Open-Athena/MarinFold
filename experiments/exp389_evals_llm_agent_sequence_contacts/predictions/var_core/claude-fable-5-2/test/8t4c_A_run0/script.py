#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_fccd57 (sequence only).
Model: TlpA/ResA-like thioredoxin fold (CxxC = C49/C52), built from memory of the fold.
Scores are heuristic ranks, not probabilities."""
import math, os
seq = "GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKISVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL"
L = len(seq); N = 279
aa = lambda i: seq[i-1]
size = dict(G=0.0, A=0.55, S=0.55, T=0.65, P=0.6, C=0.8, D=0.7, N=0.7, H=0.9,
            K=0.9, E=0.9, R=0.95, Q=0.9, V=0.95, I=1, L=1, M=1, F=1, W=1, Y=1)

# ---- crude 3-D model of side-chain centroids (Angstrom) -------------------
# sheet in x-y plane, strands along y (h = level, 3.3 A), +z = "X" side (CxxC helix, C-term helix)
P = {}
def strand(rng, x, hfun, xface):
    for r in rng:
        P[r] = (x, 3.3*hfun(r), 2.2 if xface(r) else -2.2)
strand(range(38, 47), 0.0,  lambda r: r-38,  lambda r: r % 2 == 1)   # bA  (CxxC strand)
strand(range(69, 77), 4.8,  lambda r: r-69,  lambda r: r % 2 == 0)   # bB  parallel to bA
strand(range(117,124), -4.8, lambda r: 125-r, lambda r: r % 2 == 0)  # bC  antiparallel (after cis-Pro116)
strand(range(125,132), -9.6, lambda r: r-121, lambda r: r % 2 == 0)  # bD  hairpin with bC
strand(range(95, 100), 9.6, lambda r: r-95,  lambda r: r % 2 == 0)   # b-ins parallel to bB (edge)
def helix_down(rng, x, ytop, r0, phi0, z=9.0, R=3.6):
    for r in rng:
        phi = math.radians(phi0 + 100*(r-r0))
        P[r] = (x + R*math.sin(phi), ytop - 1.5*(r-rng[0]), z - R*math.cos(phi))
helix_down(range(50, 67), 2.4, 3.3*9.2, 56, 27)      # a1 (CxxC helix), X side over bA/bB
helix_down(range(135,148), -7.5, 3.3*8.4, 139, -20)  # a4 C-terminal helix, X side over bC/bD
helix_down(range(80, 92), 12.5, 3.3*8.0, 87, -15)    # insert helix, X side at bB/b-ins edge
for r in range(102, 111):                            # helix 102-110 lies across the Y face
    phi = math.radians(100*(r-106.5))
    P[r] = (8.0 - 1.5*(r-102), 3.3*5.0 + 3.6*math.sin(phi), -9.0 + 3.6*math.cos(phi))
P[112] = (-1.0, 3.3*7.5, -5.0); P[113] = (1.5, 3.3*8.5, -6.0)
P[116] = (-3.5, 3.3*8.6, 2.5);  P[78] = (4.0, 3.3*8.6, 1.0); P[49] = (-0.5, 3.3*9.6, 3.0)

geo = {}
for i in P:
    for j in P:
        if j - i >= 6:
            d = math.dist(P[i], P[j])
            geo[(i, j)] = math.exp(-(d/6.3)**2)

# ---- hand-curated tiers (fold memory + register choices) ------------------
H = {}
def add(s, *pairs):
    for i, j in pairs:
        i, j = min(i, j), max(i, j)
        H[(i, j)] = max(H.get((i, j), 0), s)
# sheet ladders
add(.97, (41,72)); add(.96, (42,73), (43,120)); add(.95, (44,75), (44,119)); add(.94, (42,121), (39,70))
add(.86, (43,74), (120,126)); add(.82, (45,118)); add(.76, (41,122)); add(.72, (40,123), (40,71), (119,127))
add(.66, (45,76)); add(.6, (118,128)); add(.5, (117,129)); add(.33, (116,130))
add(.5, (120,127), (41,70), (43,72), (44,73)); add(.45, (119,128), (117,130), (39,72), (41,74), (42,75), (42,119), (44,121), (41,120))
add(.4, (118,129), (45,120)); add(.35, (45,74), (43,118), (43,122), (118,126), (120,128)); add(.3, (42,71), (43,76), (44,117), (46,117), (119,125))
# a1 on bA/bB (X face)
add(.78, (43,59), (41,63), (63,72)); add(.74, (59,72), (43,56)); add(.68, (59,74), (45,56), (39,63), (63,70), (41,59))
add(.55, (45,53), (43,52), (56,74), (41,62), (39,66)); add(.4, (60,74), (39,62), (56,76), (39,67), (52,74))
# a4 on bC/bD (X face) and on a1
add(.76, (120,143), (120,139), (126,143)); add(.7, (59,143), (62,143), (56,139), (130,139), (130,136))
add(.62, (62,147), (62,146), (126,146), (118,139), (126,139), (59,139), (63,147))
add(.52, (56,136), (55,136), (128,139), (122,146), (63,146), (62,144), (59,140), (43,143), (41,147), (45,136), (128,136), (118,136))
add(.42, (41,143), (41,146), (122,147), (126,147), (66,147), (43,139), (55,139), (59,144), (120,144), (125,146), (125,143), (131,139), (127,143))
# active site / cis-Pro
add(.58, (49,116)); add(.5, (45,78)); add(.38, (52,116), (49,115), (45,116), (52,118), (53,78), (49,118))
# helix 102-110 and loop on Y face
add(.72, (44,110)); add(.68, (110,119)); add(.6, (42,106), (73,103), (44,106)); add(.55, (75,103), (42,103), (44,112))
add(.45, (106,119), (106,121), (75,106), (75,99), (73,99), (112,119), (44,113), (75,110), (78,110), (78,112))
add(.33, (103,121), (42,107), (73,106), (42,110), (105,119), (73,107), (78,113), (75,113))
# insert helix 80-91 + insert strand 95-99
add(.55, (72,98), (70,96), (72,87), (87,98)); add(.48, (70,91), (91,98), (74,84), (74,98), (72,96), (74,83))
add(.38, (70,87), (53,84), (57,84), (60,87), (70,98), (71,97), (84,98), (83,98), (64,91), (67,91), (67,93), (70,93), (78,84), (56,83), (72,88), (60,84), (64,87), (87,96), (93,99))
# N-terminal beta-hairpin (19-23 / 28-32), packing against the bottom of the sheet: low confidence
add(.5, (20,32)); add(.38, (22,30), (21,31)); add(.3, (20,30), (23,29), (22,32), (19,33))
add(.2, (20,31), (22,29), (21,30), (19,32), (32,39), (20,39), (20,67), (32,67), (20,93), (32,93), (30,93),
    (32,70), (20,70), (20,147), (32,147), (32,122), (30,39), (32,73), (30,73), (20,73), (26,32), (32,121))

# ---- combine ---------------------------------------------------------------
score = {}
for k in set(geo) | set(H):
    i, j = k
    w = math.sqrt(size[aa(i)] * size[aa(j)])
    if w == 0: continue
    s = max(H.get(k, 0), 0.55*geo.get(k, 0)) * (0.55 + 0.45*w)
    if j - i < 24: s *= 0.93          # most true contacts are long range
    score[k] = s
ranked = sorted(score.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_fccd57_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        assert i < j and j - i >= 6
        f.write(f"{i} {j} {s:.4f}\n")
print(L, len(ranked))
for (i, j), s in ranked[:75]:
    print(i, j, aa(i), aa(j), round(s, 3), "hand" if (i, j) in H else "geo")
