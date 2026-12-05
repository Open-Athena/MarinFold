#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_3c5cb5 (sequence only).

Fold assumed from sequence motifs: class I (Rossmann-like) SAM-dependent
methyltransferase (motif I VLDLGAGTG, acidic end of beta2 ..VVLVD, motif
FDAVVS / LRPGG).  Sheet order 3-2-1-4-5-7-6, beta7 antiparallel.
Scores are heuristic ranks, not probabilities.
"""
import math, os, itertools
from collections import defaultdict

SEQ = ("GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELPDSE"
       "VVLVDRSELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREALRPGG"
       "VFVNVEQVQGPLPHLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFRSVDCLAK"
       "DFRFATYAGWVS")
L = len(SEQ)
NOUT = 435
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.08, A=0.55, S=0.55, T=0.65, P=0.5, C=0.8, D=0.65, N=0.7, H=0.8,
            K=0.8, E=0.85, Q=0.85, R=0.95, V=0.95)
HYD = set("FWYLIMVC")
def tf(i, j):
    a, b = aa(i), aa(j)
    f = math.sqrt(SIZE.get(a, 1.0) * SIZE.get(b, 1.0))
    pos, neg = set("KR"), set("DE")
    if (a in pos and b in neg) or (a in neg and b in pos): f *= 1.15
    if (a in pos and b in pos) or (a in neg and b in neg): f *= 0.5
    if (a in HYD and b in "DEK") or (b in HYD and a in "DEK"): f *= 0.8
    return f

score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        score[(i, j)] += s

# ---------------- strand-strand contacts: mixture over registers -------------
STR = dict(b1=(50, 55), b2=(73, 79), b3=(96, 102), b4=(112, 119),
           b5=(145, 153), b6=(209, 217), b7=(218, 228))
DIRECT, DIAG = 0.95, 0.22
def parallel(A, B, opts):
    (a0, a1), (b0, b1) = STR[A], STR[B]
    for off, w in opts:
        for i in range(a0, a1 + 1):
            for d, p in ((0, DIRECT), (-2, DIAG), (2, DIAG)):
                j = i + off + d
                if b0 <= j <= b1: add(i, j, w * p * tf(i, j))
def antipar(A, B, opts):
    (a0, a1), (b0, b1) = STR[A], STR[B]
    for sm, w in opts:
        for i in range(a0, a1 + 1):
            for d, p in ((0, DIRECT), (-2, DIAG), (2, DIAG)):
                j = sm - i + d
                if b0 <= j <= b1: add(i, j, w * p * tf(i, j))

parallel('b1', 'b2', [(24, .5), (23, .3), (22, .2)])
parallel('b2', 'b3', [(23, .6), (22, .4)])
parallel('b1', 'b4', [(64, .5), (62, .3), (63, .2)])
parallel('b4', 'b5', [(33, .4), (31, .35), (32, .25)])
antipar('b5', 'b7', [(371, .4), (373, .3), (375, .12), (372, .18)])
antipar('b6', 'b7', [(435, .5), (433, .33), (434, .17)])

# ---------------- crude 3D model (primary registers) for helix packing -------
# x: across sheet (4.8 A / strand), y: +X face (aA,aB,aZ) / -Y face (aD,aE), z: up = C-term of parallel strands
pos = {}
def ext(i):
    return {'G': 1.0, 'A': 2.0, 'S': 2.0, 'P': 2.2, 'T': 2.5, 'V': 2.6, 'C': 2.5,
            'D': 2.8, 'N': 2.8}.get(aa(i), 3.3)
def strand(x, lev):  # lev: {res: level}; even level -> X face (+y)
    for r, l in lev.items():
        sgn = 1 if l % 2 == 0 else -1
        pos[r] = (x, sgn * ext(r), 3.3 * l)
strand(0.0,   {r: r - 54 for r in range(50, 56)})
strand(-4.8,  {r: r - 78 for r in range(73, 80)})
strand(-9.6,  {r: r - 101 for r in range(96, 103)})
strand(4.8,   {r: r - 118 for r in range(112, 120)})
strand(9.6,   {r: r - 151 for r in range(145, 154)})
strand(14.4,  {r: 220 - r for r in range(218, 229)})
strand(19.2,  {r: r - 215 for r in range(209, 218)})

def helix(r0, r1, x, yside, ztop, i0, phi0=0.0, down=True, dist=10.0):
    """axis parallel to z at (x, yside*dist); residue r0 at ztop if down else r1 at ztop."""
    for r in range(r0, r1 + 1):
        z = ztop - 1.5 * (r - r0) if down else ztop - 1.5 * (r1 - r)
        phi = math.radians(phi0 + 100.0 * (r - i0))
        rad = 1.8 + ext(r)
        # phi = 0 points at the sheet; handedness of an alpha helix
        if yside > 0:
            dx = -math.sin(phi) if down else math.sin(phi)
            dy = -math.cos(phi)
        else:
            dx = math.sin(phi) if down else -math.sin(phi)
            dy = math.cos(phi)
        pos[r] = (x + rad * dx, yside * dist + rad * dy, z)

W = {}
def tag(r0, r1, w):
    for r in range(r0, r1 + 1): W[r] = w
helix(59, 69, -1.5, +1, 5.0, 65);            tag(59, 69, 1.0)    # alpha A
helix(80, 92, -10.0, +1, 4.0, 87);           tag(80, 92, 1.0)    # alpha B
helix(29, 45, 8.0, +1, 8.0, 37);             tag(29, 45, 0.75)   # alpha Z
helix(15, 27, 17.0, +1, 8.0, 22, -40, down=False); tag(15, 27, 0.45)  # alpha Y (lid, speculative)
helix(128, 142, 6.5, -1, 7.5, 137);          tag(128, 142, 1.0)  # alpha D
helix(196, 208, 15.5, -1, 4.5, 201, 20);     tag(196, 208, 1.0)  # alpha E
# crossover beta3 -> beta4 on the Y face, post-beta4 loop, F209
manual_xyz = {104: (-8.0, -4.0, 4.0), 105: (-7.0, -7.0, 1.0), 107: (-4.0, -6.0, -3.0),
              108: (-1.5, -4.5, -6.5), 109: (0.5, -6.5, -9.5), 110: (2.5, -5.0, -13.0),
              120: (4.0, -3.0, 5.5), 122: (5.5, -6.0, 8.5), 125: (8.0, -7.0, 10.0),
              209: (17.0, -5.0, -17.0), 79: (-5.5, 1.0, 4.5)}
for r, p in manual_xyz.items():
    pos[r] = p; W[r] = 0.6

def pc(d): return 1.0 / (1.0 + math.exp((d - 6.3) / 0.9))
res = sorted(pos)
for i, j in itertools.combinations(res, 2):
    if j - i < 6: continue
    if i not in W and j not in W: continue          # strand-strand handled above
    d = math.dist(pos[i], pos[j])
    w = min(W.get(i, 1.0), W.get(j, 1.0))
    hh = 0.5 if (i in W and j in W) else 1.0       # helix-helix pairs are the most speculative
    s = 0.5 * hh * w * pc(d) * tf(i, j)
    if s > 0.01: add(i, j, s)

# ---------------- low-confidence extras / filler ------------------------------
extra = [  # aY-aZ helical hairpin, N-terminal segment, insertion 153-195 (speculative)
    (22, 33, .16), (22, 34, .14), (19, 37, .14), (19, 38, .13), (23, 34, .12), (26, 33, .12),
    (15, 41, .10), (16, 41, .10), (19, 34, .10), (14, 41, .09), (14, 38, .09), (13, 22, .08),
    (14, 22, .09), (6, 19, .08), (8, 19, .08), (6, 193, .07), (8, 191, .07), (6, 191, .06),
    (160, 170, .10), (163, 170, .10), (164, 173, .09), (160, 173, .09), (163, 172, .08),
    (182, 191, .09), (182, 193, .08), (173, 182, .08), (170, 182, .08), (164, 191, .08),
    (163, 193, .08), (160, 191, .07), (189, 201, .08), (191, 201, .09), (193, 204, .09),
    (191, 204, .08), (195, 204, .08), (193, 203, .09), (182, 203, .08), (191, 219, .07),
    (193, 221, .07), (149, 164, .08), (151, 159, .07), (147, 163, .07), (30, 120, .09),
    (30, 54, .10), (33, 116, .10), (34, 147, .10), (26, 147, .07), (22, 224, .08),
    (19, 224, .07), (53, 118, .10), (53, 120, .08), (78, 104, .10), (83, 104, .10),
    (103, 120, .07), (122, 134, .12), (120, 133, .10), (125, 197, .08), (134, 201, .12),
    (137, 204, .10), (141, 207, .09), (133, 197, .09), (60, 30, .10), (64, 34, .12),
    (67, 38, .08), (64, 37, .10), (66, 84, .12), (69, 91, .10), (62, 83, .08), (203, 219, .08),
    (209, 227, .14), (209, 225, .12), (203, 216, .08), (160, 22, .06), (163, 19, .06),
    (170, 26, .05), (173, 14, .05), (159, 124, .05), (123, 151, .06), (124, 149, .06)]
for i, j, s in extra: add(i, j, s * tf(i, j))

# generic filler so that N lines always exist: hydrophobic pairs, mild separation prior
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in score and aa(i) in HYD and aa(j) in HYD:
            score[(i, j)] = 0.004 * tf(i, j) / (1 + abs(j - i) / 60.0)

ranked = sorted(score.items(), key=lambda kv: -kv[1])[:NOUT]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_3c5cb5_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(len(ranked), "pairs written to", out)
