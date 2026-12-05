#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_116a9d (sequence only).
Assumed fold: chalcone-isomerase-like (CHI fold), recalled from memory.
Scores are heuristic ranks, not probabilities."""
import math, itertools, os
seq = ("DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVSEVLDSKF"
       "LSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMDGTKKSVLKNPDSQSQ"
       "DKDRLEAGFQELHDCFRSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHYLAAVDPPS"
       "PEARKEVIDALVSLS")
L = len(seq); N = 471
aa = lambda i: seq[i-1]
W = dict(W=1,F=1,Y=1,L=1,I=1,M=1,V=1,C=.8,H=.8,K=.7,R=.7,E=.7,Q=.7,T=.6,N=.5,D=.5,S=.45,A=.5,P=.4,G=.05)
w = lambda i: W[aa(i)]
score = {}
def put(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        score[(i, j)] = max(score.get((i, j), 0), s)

# ---- 1. beta ladders (antiparallel, i + j = const), hand-ranked tiers ----
def ladder(ri, rj, sums_scores):
    for i in range(ri[0], ri[1]+1):
        for S, base in sums_scores:
            j = S - i
            if rj[0] <= j <= rj[1]:
                put(i, j, base * (0.5 + 0.5 * w(i) * w(j)))
ladder((36, 47), (51, 63), [(98, .95), (96, .65), (100, .65)])        # b3a-b3b hairpin
ladder((181, 189), (192, 200), [(382, .92), (380, .65), (384, .65)])  # b3d-b3e hairpin
ladder((192, 201), (204, 213), [(404, .80), (406, .80), (402, .5), (408, .5)])  # b3e-b3f
ladder((37, 47), (205, 213), [(253, .55), (251, .40), (255, .40)])    # b3a-b3f (topology guess)
ladder((51, 62), (120, 128), [(180, .50), (182, .50), (178, .3), (184, .3)])  # b3b-b3c (guess)
# ---- 2. pocket pairs transferred from memory of the CHI active-site cleft ----
for i, j, s in [(55,135,.48),(57,138,.46),(57,139,.46),(142,221,.48),(139,222,.46),(138,221,.44),
                (55,222,.42),(57,222,.42),(45,221,.42),(45,135,.42),(139,221,.40),(135,222,.38),
                (47,225,.40),(45,225,.38),(13,21,.35),(15,21,.33),(13,19,.33)]:
    put(i, j, s)

# ---- 3. crude 3-D layout to rank the remaining (helix/sheet, helix/helix) pairs ----
P = {}  # residue -> side-chain centroid
def strand(rng, x, yfun, down_parity, z0=0.0):
    for k in range(rng[0], rng[1]+1):
        dz = -2.0 if (k % 2) == down_parity else 2.0
        P[k] = (x, yfun(k), z0 + dz)
strand((36, 47), 9.6, lambda k: (k-42)*3.3, 1)      # b3a  (odd residues face helices, -z)
strand((51, 62), 4.8, lambda k: (56-k)*3.3, 1)      # b3b
strand((120, 128), 0.0, lambda k: (k-124)*3.3, 1)   # b3c
strand((205, 213), 14.4, lambda k: (211-k)*3.3, 0)  # b3f
strand((192, 200), 19.2, lambda k: (k-195)*3.3, 0)  # b3e
strand((181, 189), 24.0, lambda k: (187-k)*3.3, 0)  # b3d
# N-terminal strands on the opposite (+z) face
strand((29, 35), 7.2, lambda k: (29-k)*3.3, 1, 9.5)
strand((18, 22), 12.0, lambda k: (22-k)*3.3+2, 1, 9.5)
strand((11, 15), 16.8, lambda k: (k-12)*3.3+2, 1, 9.5)
def unit(v):
    n = math.sqrt(sum(a*a for a in v)); return tuple(a/n for a in v)
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def helix(rng, p0, u, stripe, toward, r=4.5):
    u = unit(u); d = sum(a*b for a, b in zip(toward, u))
    e1 = unit(tuple(t - d*a for t, a in zip(toward, u))); e2 = cross(u, e1)
    sx = sum(math.cos(math.radians(100*k)) for k in stripe)
    sy = sum(math.sin(math.radians(100*k)) for k in stripe)
    ref = math.atan2(sy, sx)
    for k in range(rng[0], rng[1]+1):
        ph = math.radians(100*k) - ref; t = 1.5*(k - rng[0])
        P[k] = tuple(p0[m] + u[m]*t + r*(math.cos(ph)*e1[m] + math.sin(ph)*e2[m]) for m in range(3))
helix((64, 77), (3, -16, -8), (1, 0, 0), [68, 69, 72, 73, 76, 77], (0, .5, .85))      # a1
helix((78, 87), (17, -12, -17.5), (0, 1, 0), [78, 81, 82, 85, 86], (0, 0, 1))         # a1'
helix((92, 105), (-2, -12, -16.5), (0, 1, 0), [99, 102, 103, 96], (0, 0, 1))          # a2
helix((110, 119), (-5.5, 3, -6), (0, -1, 0), [111, 112, 116, 117, 113], (.8, 0, .4))  # a3
helix((133, 148), (3.5, 10, -9.5), (0, -1, 0), [135, 138, 139, 142, 146], (0, 0, 1))  # a4
helix((156, 173), (21.5, -11, -9.5), (0, 1, 0), [160, 164, 167, 168, 171], (-.4, 0, .9))  # a5
helix((214, 229), (12.5, -9, -9.5), (0, 1, 0), [217, 221, 224, 225, 228], (0, 0, 1))  # a6
helix((234, 247), (8, 12, -17.5), (0, -1, 0), [236, 240, 241, 244, 245], (0, 0, 1))   # a7
for i, j in itertools.combinations(sorted(P), 2):
    d = math.dist(P[i], P[j])
    put(i, j, 0.5 * math.exp(-(d/7.0)**2) * (0.3 + 0.7*w(i)*w(j)))
# tiny filler so that exactly N lines can always be written
for i in range(1, L+1):
    for j in range(i+6, L+1):
        if (i, j) not in score:
            score[(i, j)] = 1e-4 * w(i) * w(j) / (1 + abs(j-i)/50)

out = sorted(score.items(), key=lambda kv: -kv[1])[:N]
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_116a9d_contacts.txt"), "w") as f:
    for (i, j), s in out:
        f.write(f"{i} {j} {s:.4f}\n")
