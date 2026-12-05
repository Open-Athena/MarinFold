#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_4da4f5 (sequence only).
Model: GH16-like (ConA-like lectin/glucanase) beta-jelly-roll sandwich, built by
hand from remembered family motifs + amphipathic periodicity. Scores are
heuristic ranks, NOT probabilities."""
import math, os
seq = ("MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPNNPKWKGRQPTFFAKENTTFEDGCCVMRTYK"
       "PEAGSLPEGYTHTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNERNWWTLIDICENCPGNPANRHDLNSNVHVFKAPADKGDIKK"
       "HINFPAKYYIPFELQKDFHVWGLDWSKEYIRLYIDGVLYREIENKYWHQPLRINLNNESNKWFGALPDDNNMDSEYLIDYVRVWYKK")
L = len(seq); N = 507
aa = lambda i: seq[i-1]
SIZE = dict(G=0.08, A=0.55, S=0.5, T=0.65, P=0.5, C=0.7, D=0.6, N=0.65)
f = lambda i: SIZE.get(aa(i), 1.0)
S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    S[(i, j)] = 1 - (1 - S.get((i, j), 0.0)) * (1 - min(s, 0.99))

# ---- in-sheet antiparallel ladders: (rangeA, rangeB, i+j sum, confidence)
def ladder(ra, rb, sm, conf):
    for i in range(ra[0], ra[1] + 1):
        for d, w in ((0, 1.0), (-2, 0.38), (2, 0.38)):
            j = sm - i + d
            if rb[0] <= j <= rb[1]:
                add(i, j, conf * w * f(i) * f(j))
b3, b3p, b4, b5 = (67, 73), (73, 80), (83, 91), (100, 109)
b6n, b6c, b7, b8 = (110, 116), (117, 123), (128, 136), (141, 150)
b9, b10, b13 = (161, 171), (177, 185), (230, 239)
b1, b14, b11, b12 = (36, 45), (256, 266), (196, 206), (207, 222)
ladder(b3p, b4, 163, 0.95)                 # tight DG hairpin
ladder((199, 206), (207, 216), 415, 0.92)  # W-x-(S K E)-x-I hairpin
ladder((196, 198), (217, 222), 415, 0.50)  # its possible continuation past the DG bulge
ladder((104, 109), b6n, 220, 0.70); ladder((104, 109), b6n, 221, 0.45)
ladder((100, 103), b6c, 221, 0.70); ladder((100, 104), b6c, 220, 0.30)
ladder(b6c, b7, 251, 0.55); ladder(b6c, b7, 253, 0.45)
ladder(b7, b8, 279, 0.60); ladder(b7, b8, 277, 0.45)
ladder(b8, b9, 314, 0.55); ladder(b8, b9, 312, 0.30); ladder(b8, b9, 316, 0.30)
ladder(b9, b10, 348, 0.40); ladder(b9, b10, 346, 0.33); ladder(b9, b10, 350, 0.30)
ladder(b10, b13, 417, 0.40); ladder(b10, b13, 415, 0.25); ladder(b10, b13, 419, 0.25)
ladder(b1, b14, 302, 0.45); ladder(b1, b14, 300, 0.25); ladder(b1, b14, 304, 0.25)
ladder(b1, b4, 127, 0.30); ladder(b1, b4, 125, 0.18); ladder(b1, b4, 129, 0.18)
ladder(b11, b14, 464, 0.35); ladder(b11, b14, 462, 0.20); ladder(b11, b14, 466, 0.20)
ladder(b3, b5, 176, 0.35); ladder(b3, b5, 174, 0.20); ladder(b3, b5, 178, 0.20)
ladder((68, 73), (76, 81), 149, 0.30)      # alternative: b3/b3' hairpin
ladder(b4, b14, 344, 0.15)                 # alternative: b4 next to C-term strand

# ---- cross-sheet core packing from a flat two-layer grid model
# (x = strand slot, y = residue height index); concave core = even y, convex core = odd y
conc, conv = {}, {}
def put(d, rng, x, fn):
    for i in range(rng[0], rng[1] + 1): d[i] = (x, fn(i))
put(conc, b3, 0, lambda i: 73 - i);   put(conc, b5, 1, lambda i: i - 103)
put(conc, b6n, 2, lambda i: 117 - i); put(conc, b6c, 2, lambda i: 118 - i)
put(conc, b7, 3, lambda i: i - 133);  put(conc, b8, 4, lambda i: 146 - i)
put(conc, b9, 5, lambda i: i - 168);  put(conc, b10, 6, lambda i: 180 - i)
put(conc, b13, 7, lambda i: i - 237)
put(conv, (74, 80), 0.6, lambda i: i - 76); put(conv, b4, 1.6, lambda i: 87 - i)
put(conv, b1, 2.6, lambda i: i - 40);       put(conv, b14, 3.6, lambda i: 262 - i)
put(conv, b11, 4.6, lambda i: i - 202);     put(conv, b12, 5.6, lambda i: 213 - i)
HYD = dict(F=1, W=1, Y=1, L=1, I=1, M=1, V=0.9, C=0.7, A=0.5, T=0.5, P=0.4, H=0.6,
           K=0.4, R=0.4, Q=0.4, E=0.3, N=0.3, S=0.3, D=0.2, G=0.03)
for i, (xi, yi) in conc.items():
    if yi % 2: continue
    for j, (xj, yj) in conv.items():
        if yj % 2 == 0: continue
        lat = math.hypot((xi - xj) * 4.8, (yi - yj) * 3.3)
        if lat < 9.0:
            add(i, j, max(0.02, 0.30 - 0.028 * lat) * HYD[aa(i)] * HYD[aa(j)])

# ---- loops / special sites (low confidence, family memory)
for i, j, s in [(45, 259, .30), (46, 259, .22), (81, 259, .22), (45, 81, .15),   # Ca-like site at top
                (47, 57, .25), (57, 64, .20), (57, 71, .18), (47, 71, .12), (57, 79, .12), (47, 79, .12),
                (169, 242, .18), (179, 242, .18), (238, 179, .15), (242, 256, .18), (243, 257, .15),
                (246, 258, .12), (143, 134, .2), (134, 167, .12), (143, 242, .1), (147, 167, .1),
                (192, 198, .2), (190, 218, .18), (188, 219, .15), (192, 218, .15), (194, 217, .15),
                (184, 192, .15), (184, 231, .15), (188, 231, .12), (219, 231, .15), (222, 231, .15),
                (227, 233, .15), (226, 235, .1), (218, 227, .12), (252, 260, .12), (37, 256, .1),
                (119, 102, .1), (121, 45, .08), (57, 113, .1), (64, 106, .1), (64, 108, .1)]:
    add(i, j, s)

# ---- generic filler so the list always reaches N (very low rank)
for i in range(37, L - 5):
    for j in range(i + 6, L + 1):
        if (i, j) not in S:
            S[(i, j)] = 1e-4 * HYD[aa(i)] * HYD[aa(j)] / (1 + abs(j - i) / 50.0)

rank = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_4da4f5_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in rank:
        fh.write(f"{i} {j} {s:.4f}\n")
print(L, len(rank))
