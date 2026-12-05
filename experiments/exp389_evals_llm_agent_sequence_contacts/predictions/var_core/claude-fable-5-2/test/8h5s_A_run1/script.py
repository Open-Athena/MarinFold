#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_4c435d.
Sequence recognised (from memory, no lookup) as a HAD-superfamily hydrolase of the
beta-phosphoglucomutase type: Rossmann-like core (parallel sheet S3-S2-S1-S4-S5-S6)
plus a 4-helix cap inserted after motif I.  Scores are heuristic ranks only."""
import math, os
seq = "MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGEKFVPFDPAADYHTYVDGKKREDGVRSFLSSRAIEIPDGSPDDPGAAETVYGLGNRKNDMLLKLMRDDGAQVFDGSRRYLEAVTAAGLGVAVVSSSANTRDVLATTGLDRFVQQRVDGVTLREEHIAGKPAPDSFMRAAEMLGVTPDAAAVFEDALSGVAAGRAGNFAVVVGINRTGRAAQAAQLRRHGADVVVTDLAELL"
L = len(seq); N = 494
aa = lambda i: seq[i-1]
W = dict(F=1, W=1, Y=1, L=1, I=1, M=1, V=.95, C=.85, K=.8, R=.8, E=.8, Q=.8, H=.8,
         D=.65, N=.65, T=.6, P=.5, A=.5, S=.45, G=.02)
def size(i, j): return (W[aa(i)] * W[aa(j)]) ** 0.35
S = {}
def add(i, j, s, raw=False):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    if not raw: s *= size(i, j)
    if s > S.get((i, j), 0): S[(i, j)] = s

# ---------- parallel beta sheet: order S3-S2-S1-S4-S5-S6 ----------
strand = dict(S1=range(21, 29), S2=range(147, 155), S3=range(175, 181),
              S4=range(207, 214), S5=range(226, 233), S6=range(250, 255))
def par(a, b, off, base):
    for i in strand[a]:
        for j in strand[b]:
            d = j - i - off
            f = {0: 1.0, 2: .55, -2: .55, 1: .22, -1: .22}.get(d)
            if f: add(i, j, base * f)
par('S1', 'S2', 126, 1.00)   # D27 <-> S153
par('S1', 'S4', 186, 1.00)   # D27 <-> D213
par('S4', 'S5', 19, 0.95)    # V210 <-> V229
par('S2', 'S3', 27, 0.80)    # V151 <-> V178
par('S5', 'S6', 23, 0.80)    # V229 <-> V252

# ---------- burial weights ----------
B = {}
def bur(d, lo, hi, default=.15):
    out = {i: default for i in range(lo, hi + 1)}; out.update(d); return out
hA = bur({38: 1, 42: .8, 43: 1, 46: 1, 47: 1, 50: 1, 51: .9, 54: .5, 49: .5, 45: .4, 39: .6, 35: .4, 41: .3, 53: .3, 55: .3}, 35, 57)
hB = bur({71: 1, 75: 1, 74: .8, 68: .5, 72: .4}, 68, 76)
hC = bur({84: 1, 87: 1, 88: 1, 91: .6, 81: .6, 80: .5, 90: .3, 85: .3, 92: .4}, 79, 92)
hD = bur({109: 1, 112: 1, 116: .8, 120: 1, 123: .9, 124: 1, 121: .8, 119: .7, 110: .5, 105: .5, 106: .5, 117: .5, 115: .4, 113: 0}, 105, 125)
h5 = bur({138: 1, 139: 1, 142: 1, 135: .5, 145: .6, 141: .4, 143: .5, 136: .4, 144: .3}, 134, 146)
h6 = bur({161: 1, 162: 1, 165: .7, 158: .4, 164: .3}, 157, 166)
h7 = bur({194: 1, 195: .8, 197: .5, 198: .9, 201: 1, 200: .5, 203: .7, 193: .3, 191: .3}, 191, 203)
h8 = bur({215: .8, 218: 1, 219: .6, 222: .7, 214: .4, 216: .3, 220: .5, 223: .4}, 214, 224)
h9 = bur({238: .6, 241: .7, 242: .6, 244: 1, 245: .6, 239: .4, 240: .3, 237: .3}, 237, 247, .2)
h10 = bur({256: 1, 257: .5, 258: .3, 259: 1, 260: 1}, 255, 260, .2)
side = lambda res, lo=.1: {i: 1 for i in res}
S1x, S1y = side([21, 23, 25, 27]), {22: .6, 24: 1, 26: 1, 28: .8}
S2x, S2y = side([147, 149, 151, 153]), side([148, 150, 152])
S3x, S3y = side([176, 178, 180]), side([175, 177, 179])
S4x, S4y = side([207, 209, 211, 213]), side([208, 210, 212])
S5x, S5y = side([226, 228, 230, 232]), side([227, 229, 231])

def pack(a, b, base, c=None, off=None, sig=3.0):
    """a,b: burial dicts. antiparallel: i+j ~ c ; parallel: j-i ~ off."""
    for i, bi in a.items():
        for j, bj in b.items():
            d = (i + j - c) if c is not None else (j - i - off)
            add(i, j, base * bi * bj * math.exp(-(d / sig) ** 2))

# cap domain (4-helix bundle A-B-C-D, up-down-up-down)
pack(hA, hB, .60, c=121.5)
pack(hB, hC, .60, c=158.5)
pack(hC, hD, .60, c=196.5)
pack(hA, hD, .50, c=160.5, sig=3.5)
pack(hA, hC, .35, off=37)
pack(hB, hD, .28, off=38)
# core, side X (alpha5, alpha6, alpha10)
pack(h5, S1x, .70, c=163.5)
pack(h5, S2x, .65, c=189.5)
pack(h5, S4x, .38, c=349.5)
pack(h6, S2x, .60, c=312.5)
pack(h6, S3x, .50, c=339.5)
pack(h5, h6, .45, off=23)
pack(h10, S5x, .45, c=486.5)
pack(h10, S4x, .30, c=469.5)
# core, side Y (alpha7, alpha8, alpha9)
pack(h7, S1y, .60, c=222)
pack(h7, S2y, .55, c=347.5)
pack(h7, S3y, .30, c=374)
pack(h7, S4y, .30, c=409)
pack(h7, h8, .45, off=20.5)
pack(h8, S4y, .55, c=428.5)
pack(h8, S5y, .55, c=447.5)
pack(h9, S5y, .40, c=470)
pack(h8, h9, .35, off=23.5)

# ---------- explicit pairs ----------
E = [  # active site (motifs I-IV), metal / phosphate ligands
 (27, 213, 1.05), (27, 188, .95), (153, 188, .80), (27, 153, .95), (29, 213, .70), (188, 213, .60),
 (188, 212, .55), (29, 35, .60), (27, 212, .45), (35, 153, .35), (155, 188, .35), (27, 35, .30),
 (29, 116, .40), (29, 39, .35), (39, 116, .45), (80, 155, .25), (80, 157, .25), (35, 188, .25),
 (29, 212, .35), (157, 188, .25), (27, 155, .25),
 # hinge linkers running side by side
 (32, 132, .55), (31, 132, .45), (32, 131, .45), (31, 131, .35), (132, 138, .40), (32, 138, .35),
 (32, 38, .35), (32, 124, .35), (31, 124, .30), (32, 121, .30), (28, 132, .35), (131, 139, .25),
 (32, 139, .25), (31, 43, .25), (28, 195, .40), (28, 194, .40),
 # alpha6 C-terminal extension (167-173)
 (170, 147, .35), (170, 149, .30), (170, 142, .35), (170, 145, .30), (167, 142, .25), (170, 178, .30),
 (171, 178, .25), (170, 176, .20), (167, 139, .20), (171, 147, .20), (162, 170, .25),
 # C-terminal helix / S6, alpha9 / S6, misc core
 (259, 253, .35), (260, 251, .35), (259, 251, .30), (260, 253, .25), (244, 252, .40), (241, 252, .30),
 (244, 254, .30), (242, 252, .25), (244, 250, .20), (232, 256, .30), (215, 232, .30), (185, 194, .35),
 (185, 178, .25), (185, 152, .25), (211, 226, .45), (25, 138, .1), (15, 226, .12), (17, 226, .12),
 (17, 211, .12), (15, 259, .10),
 # cap insert loops packing on the bundle
 (62, 71, .30), (65, 71, .30), (65, 74, .28), (62, 51, .28), (62, 54, .22), (65, 51, .22), (62, 74, .22),
 (63, 50, .20), (65, 50, .20), (63, 54, .18), (62, 50, .18),
 (93, 109, .30), (95, 109, .28), (93, 87, .28), (95, 88, .28), (95, 110, .22), (93, 110, .22),
 (95, 106, .20), (93, 106, .18), (93, 84, .15), (81, 116, .50), (81, 115, .40), (80, 116, .2),
]
for i, j, s in E: add(i, j, s, raw=True)

# ---------- generic low-level filler (hydrophobic pairs, same domain) ----------
dom = lambda i: 'cap' if 35 <= i <= 125 else 'core'
for i in range(11, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in S and dom(i) == dom(j) and aa(i) in 'FWYLIMV' and aa(j) in 'FWYLIMV':
            S[(i, j)] = 1e-4 * size(i, j) / (1 + abs(j - i) / 50)

rank = sorted(S.items(), key=lambda kv: -kv[1])[:N]
assert len(rank) == N, len(rank)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_4c435d_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in rank:
        f.write(f"{i} {j} {s:.4f}\n")
print(L, len(rank))
for (i, j), s in rank[:70]: print(i, aa(i), j, aa(j), round(s, 3))
