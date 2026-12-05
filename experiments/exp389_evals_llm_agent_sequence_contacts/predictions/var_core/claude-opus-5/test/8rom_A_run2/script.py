#!/usr/bin/env python3
"""
Contact prediction for protein_fef4d8 (202 aa).

Recognition (from memory, no database/web use):
  ...LTQLCVGF-NGGKDC-TALLHLF...   the "SGGKDS / NGGKDC" PP-loop sits at the
  C-terminal end of beta1.  That is the signature of the
  PAPS-reductase / FAD-synthetase family (PF01507), part of the
  adenine-nucleotide alpha-hydrolase (AANH, "N-type ATP PPase") superfamily.
  SCOP core for that superfamily: 3 layers alpha/beta/alpha, 5-stranded
  PARALLEL beta sheet, strand order 3-2-1-4-5.

Model built here (all from the sequence + memory of that fold):

  aA   6- 21  N-terminal helix        ) antiparallel helix hairpin,
  aB   26- 43  N-terminal helix        ) register i+j ~ 51, packs under the sheet
  b1   45- 52  (L T Q L C V G F)  -> PP loop 53-58 (NGGKDC)
  a1   59- 72  (TALLHLFHAAVQRK)
  b2   80- 86  (L Q I L Y I R)
  a2   92-105  (PELEQFLQDTIKRY)
  b3  107-113  (L Q M L E A E)
  a3  116-127  (MKQALGELQARH)
  b4  129-136  (Q L E A V L M G)
  lid 137-165  Pro-rich irregular lid (P142,P149,P152,P155,P158,P165)
  a4  166-183  (LLDWTYRDIWDFLRQLFV)
  b5  184-190  (P Y C I L Y D)
  tail 191-202

  Sheet (left->right): b3 b2 b1 b4 b5, all parallel, C-termini aligned at the
  nucleotide (active-site) edge.  Right-handed crossovers put a1,a2 on one
  face of the sheet and a3,a4 on the other; the N-terminal helix hairpin caps
  the remaining part of the a3/a4 face at the sheet's N-terminal edge; the
  Pro-rich lid caps the exposed face of b5/b4 top.

Geometry: idealised coordinates for every residue (strands 3.3 A rise with
alternating side-chain faces; helices 1.5 A rise, 100 deg/res, radius 2.3 A,
phase optimised so the amphipathic face points at the core; loops splined
through waypoints).  One pseudo-side-chain centre per residue placed along the
Cb direction at a residue-type-dependent length.  Pairs are ranked by a
heuristic score = (closeness) x (reliability of the two elements) x
(side-chain size/propensity), NOT a calibrated probability.
"""

import math
import os

SEQ = ("GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRKLP"
       "DVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYSCSLC"
       "PFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT")
L = len(SEQ)
assert L == 202
NPAIRS = 384
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- residue data
# effective side-chain centroid distance from CA (A)
SCLEN = dict(G=0.0, A=1.4, S=1.8, C=2.1, T=1.9, P=1.7, V=2.1, L=2.7, I=2.5,
             M=3.0, N=2.3, D=2.2, Q=2.9, E=2.8, K=3.4, R=3.6, H=2.9, F=3.2,
             Y=3.5, W=3.7)
# contact propensity (how often this residue type makes side-chain contacts)
PROP = dict(G=0.05, A=0.45, S=0.45, T=0.50, C=0.85, P=0.50, V=0.90, L=1.00,
            I=1.00, M=1.00, F=1.00, Y=1.00, W=1.00, N=0.65, D=0.70, Q=0.85,
            E=0.85, K=0.80, R=0.90, H=0.85)
# hydrophobicity used for helix-phase optimisation
HYD = dict(I=4.5, V=4.2, L=3.8, F=3.6, C=2.5, M=2.6, A=1.8, W=2.6, Y=1.4,
           G=-0.4, T=-0.7, S=-0.8, P=-1.6, H=-2.0, E=-3.5, Q=-3.0, D=-3.5,
           N=-3.0, K=-3.9, R=-4.0)

def aa(i):                      # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- vector utils
def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def mul(a, s): return (a[0]*s, a[1]*s, a[2]*s)
def dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def norm(a): return math.sqrt(dot(a, a))
def unit(a):
    n = norm(a)
    return (a[0]/n, a[1]/n, a[2]/n)
def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dist(a, b): return norm(sub(a, b))

CA = {}     # resid -> CA coord
SC = {}     # resid -> side-chain centroid coord
CLS = {}    # resid -> 'E' strand / 'H' helix / 'L' loop / 'D' lid / 'T' tail

# ---------------------------------------------------------------- beta sheet
# strands run along +x (N->C), sheet plane z=0, strand order along y:
#   b3 (y=0)  b2 (4.9)  b1 (9.8)  b4 (14.7)  b5 (19.6)
# register: strand C-termini aligned at the active-site edge (x=0)
STRANDS = [  # (first, last, reference residue placed at x=0, y)
    (107, 113, 113, 0.0),    # b3
    (80,  86,  86,  4.9),    # b2
    (45,  52,  52,  9.8),    # b1
    (129, 136, 135, 14.7),   # b4
    (184, 190, 189, 19.6),   # b5
]
for first, last, ref, y in STRANDS:
    for i in range(first, last + 1):
        n = i - ref
        zdir = 1.0 if (n % 2 == 0) else -1.0      # pleat / face
        ca = (3.3 * n, y, 0.8 * zdir)
        CA[i] = ca
        d = SCLEN[aa(i)]
        SC[i] = (ca[0] + 0.25 * zdir, y, ca[1] * 0 + ca[2] + zdir * (0.6 + d))
        CLS[i] = 'E'

# ---------------------------------------------------------------- helices
# (first, last, axis start, axis end, core-target point)
HELICES = [
    (6,  21,  (-36.0,  1.0, -12.0), (-14.0, -1.0, -12.0), (-24.0,  5.0, -7.0)),   # aA
    (26, 43,  (-13.0,  7.0, -13.5), (-38.0, 10.0, -13.5), (-24.0,  4.0, -7.0)),   # aB
    (59, 72,  (  3.0, 11.5,  10.0), (-17.0,  7.5,  10.5), ( -7.0, 10.0,  2.0)),   # a1
    (92, 105, (  2.0,  3.0,  10.5), (-17.5,  0.0,  10.0), ( -9.0,  3.0,  2.0)),   # a2
    (116,127, (  2.5,  3.5, -10.0), (-11.0, 13.0, -11.0), ( -5.0,  9.0, -2.0)),   # a3
    (166,183, (  8.0, 16.5, -10.5), (-17.0, 19.5, -11.0), ( -5.0, 16.5, -2.5)),   # a4
]

def build_helix(first, last, p0, p1, phase):
    n = last - first + 1
    u = unit(sub(p1, p0))
    rise = norm(sub(p1, p0)) / (n - 1)
    ref = (0.0, 0.0, 1.0)
    if abs(dot(ref, u)) > 0.9:
        ref = (1.0, 0.0, 0.0)
    v = unit(sub(ref, mul(u, dot(ref, u))))
    w = cross(u, v)
    out = []
    for k in range(n):
        th = math.radians(phase + 100.0 * k)
        axp = add(p0, mul(u, rise * k))
        rad = add(mul(v, math.cos(th)), mul(w, math.sin(th)))
        ca = add(axp, mul(rad, 2.3))
        sc = add(ca, mul(rad, SCLEN[aa(first + k)] * 0.95 + 0.4))
        out.append((ca, sc, rad))
    return out

for first, last, p0, p1, tgt in HELICES:
    best, bestsc = None, -1e9
    for ph in range(0, 360, 5):
        h = build_helix(first, last, p0, p1, ph)
        s = 0.0
        for k, (ca, sc, rad) in enumerate(h):
            s += HYD[aa(first + k)] * (-dist(sc, tgt))
        if s > bestsc:
            bestsc, best = s, (ph, h)
    ph, h = best
    for k, (ca, sc, rad) in enumerate(h):
        i = first + k
        CA[i], SC[i], CLS[i] = ca, sc, 'H'

# ---------------------------------------------------------------- loops / lid
def spline(waypoints, first, last, cls):
    """place residues first..last evenly along a polyline through waypoints"""
    pts = list(waypoints)
    if len(pts) == 1:
        pts = pts + [add(pts[0], (0.5, 0.5, 0.5))]
    seg = [dist(pts[k], pts[k+1]) for k in range(len(pts)-1)]
    tot = sum(seg)
    n = last - first + 1
    for k in range(n):
        t = (k + 0.5) / n * tot
        acc = 0.0
        for s in range(len(seg)):
            if acc + seg[s] >= t or s == len(seg) - 1:
                f = (t - acc) / seg[s] if seg[s] > 0 else 0.0
                p = add(pts[s], mul(sub(pts[s+1], pts[s]), min(max(f, 0.0), 1.0)))
                break
            acc += seg[s]
        i = first + k
        CA[i] = p
        CLS[i] = cls
    # side chains: point away from the global protein centre
    return

# loop definitions: residues, waypoints (start/end taken from flanking SSEs)
LOOPS = [
    (1, 5,   [(-48.0, 4.0, -16.0), (-40.0, 3.0, -14.0)]),                  # N-term
    (22, 25, [(-14.0, -1.0, -12.0), (-10.0, 2.0, -16.0), (-12.0, 7.0, -14.0)]),  # aA->aB turn
    (44, 44, [(-26.0, 10.0, -6.0)]),                                        # aB->b1
    (53, 58, [(2.0, 10.5, 2.0), (7.0, 12.0, 5.0), (8.0, 13.0, 9.0), (4.0, 12.5, 10.5)]),  # PP loop
    (73, 79, [(-18.0, 6.0, 11.0), (-24.0, 4.0, 10.0), (-27.0, 2.0, 6.0), (-25.0, 3.0, 2.0)]),  # a1->b2
    (87, 91, [(1.5, 5.0, 1.5), (5.0, 5.5, 5.0), (4.5, 4.0, 9.0)]),          # b2->a2
    (106,106,[(1.0, 1.5, -3.0)]),                                           # a2->b3  (via edge)
    (114,115,[(2.0, 0.5, 2.0), (3.0, 2.0, -4.0)]),                          # b3->a3
    (128,128,[(-14.0, 14.0, -8.0)]),                                        # a3->b4
    (137,165,[(5.5, 15.5, 1.5), (11.0, 17.5, 3.5), (9.0, 21.0, 6.5),
              (1.0, 22.0, 6.5), (-8.0, 22.5, 6.0), (-17.0, 24.0, 4.0),
              (-20.0, 25.5, 0.0), (-12.0, 26.0, -1.0), (-3.0, 25.0, -3.0),
              (4.0, 22.0, -6.0), (7.5, 19.0, -8.5)]),                        # Pro-rich lid
    (191,202,[(5.5, 20.5, -1.0), (10.0, 22.5, -3.0), (15.0, 20.0, -6.0),
              (19.0, 16.0, -8.0), (23.0, 12.0, -10.0)]),                     # C-term tail
]
for first, last, wp in LOOPS:
    cls = 'D' if first == 137 else ('T' if first == 191 or first == 1 else 'L')
    spline(wp, first, last, cls)

# centroid of the folded core, for loop side-chain directions
core = [SC[i] for i in SC]
cx = (sum(p[0] for p in core)/len(core), sum(p[1] for p in core)/len(core),
      sum(p[2] for p in core)/len(core))
for first, last, wp in LOOPS:
    for i in range(first, last + 1):
        ca = CA[i]
        d = sub(ca, cx)
        if norm(d) < 1e-6:
            d = (0.0, 0.0, 1.0)
        # loop side chains: half-way between "outward" and tangential
        SC[i] = add(ca, mul(unit(d), SCLEN[aa(i)] * 0.6))

# ---------------------------------------------------------------- scoring
RELI = {('E','E'): 1.00, ('E','H'): 0.86, ('H','H'): 0.70,
        ('E','L'): 0.52, ('H','L'): 0.50, ('L','L'): 0.42,
        ('E','D'): 0.45, ('H','D'): 0.45, ('L','D'): 0.33, ('D','D'): 0.35,
        ('E','T'): 0.28, ('H','T'): 0.28, ('L','T'): 0.22, ('D','T'): 0.25,
        ('T','T'): 0.22}
def reli(a, b):
    return RELI.get((a, b), RELI.get((b, a), 0.3))

CUT = 9.0
cand = {}
for i in range(1, L + 1):
    if aa(i) == 'G':
        continue
    for j in range(i + 6, L + 1):
        if aa(j) == 'G':
            continue
        d = dist(SC[i], SC[j])
        if d > CUT:
            continue
        close = max(0.0, (CUT - d) / CUT) ** 0.8
        s = close * reli(CLS[i], CLS[j]) * (0.45 + 0.55 * PROP[aa(i)]) \
                                         * (0.45 + 0.55 * PROP[aa(j)])
        # long-range bonus: most true contacts are far apart in sequence
        if j - i >= 24:
            s *= 1.12
        elif j - i < 12:
            s *= 0.85
        cand[(i, j)] = s

# -------------------------------------------- explicit high-confidence pairs
# cross-strand same-face pairs of the parallel sheet (the backbone of the
# prediction) and the best helix/sheet packing pairs; these are forced to the
# top of the list in the order given.
TOP = [
    # ---- sheet, buried face (covered by a1/a2 on one side, a3/a4 on the other)
    (48, 82), (82, 109), (80, 107), (50, 84), (83, 110), (49, 83),
    (52, 135), (50, 133), (133, 187), (135, 189), (134, 188), (84, 111),
    (81, 108), (52, 86), (86, 113), (132, 186), (130, 184), (47, 81),
    (48, 131), (46, 80), (47, 130), (131, 185), (85, 112), (49, 132),
    # ---- a1 / a2 packing on the b1-b2-b3 face
    (62, 52), (65, 50), (61, 86), (65, 84), (68, 82), (69, 82), (72, 80),
    (64, 84), (68, 48), (61, 52), (69, 48), (64, 50),
    (97, 84), (98, 84), (101, 82), (102, 82), (105, 80), (94, 86),
    (97, 111), (101, 109), (102, 109), (105, 107), (98, 111),
    # ---- a4 packing on the b4-b5 face, a3 on the b1-b2 face
    (171, 188), (174, 186), (175, 134), (178, 132), (181, 130), (182, 130),
    (167, 190), (178, 184), (174, 188), (171, 134), (177, 186),
    (119, 85), (123, 49), (127, 47), (120, 85), (127, 132), (123, 83),
    # ---- N-terminal helix hairpin (antiparallel, i+j ~ 51)
    (15, 36), (18, 33), (11, 40), (8, 43), (19, 32), (12, 39), (16, 35),
    (15, 33), (11, 36), (18, 36), (8, 40), (14, 35),
    # ---- active-site edge: PP loop vs the b4 top loop and b2 top loop
    (56, 137), (57, 139), (53, 135), (56, 86), (58, 135), (52, 56),
]
TOPSET = []
for (i, j) in TOP:
    a, b = min(i, j), max(i, j)
    if b - a >= 6 and aa(a) != 'G' and aa(b) != 'G' and (a, b) not in TOPSET:
        TOPSET.append((a, b))

rest = sorted((p for p in cand if p not in set(TOPSET)),
              key=lambda p: -cand[p])
ranked = TOPSET + rest
ranked = ranked[:NPAIRS]

# heuristic descending scores
lines = []
n = len(ranked)
for k, (i, j) in enumerate(ranked):
    sc = round(0.98 * (1.0 - 0.92 * (k / float(n))), 4)
    lines.append("%d %d %.4f" % (i, j, sc))

with open(os.path.join(OUT, "protein_fef4d8_contacts.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

print("wrote", n, "pairs; forced-top", len(TOPSET), "geometry", n - len(TOPSET))
seps = [j - i for i, j in ranked]
print("mean |i-j| =", round(sum(seps) / float(n), 1),
      " frac >=24:", round(sum(1 for s in seps if s >= 24) / float(n), 2))
