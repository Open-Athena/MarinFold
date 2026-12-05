#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_116a9d (sequence only).
Assumed fold: chalcone-isomerase-like (CHI / fatty-acid-binding-protein-like) open-faced
beta sandwich.  Sheet order d-e-f-a-b-c (all antiparallel), helices on one face.
Scores are heuristic ranks, not probabilities."""
import math, os
from collections import defaultdict
seq = ("DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVSEVLDSKFLSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMDGTKKSVLKNPDSQSQDKDRLEAGFQELHDCFRSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHYLAAVDPPSPEARKEVIDALVSLS")
L = len(seq); N = 471
aa = lambda i: seq[i-1]
W = dict(G=0.0, A=0.5, S=0.55, T=0.65, P=0.45, C=0.8, D=0.65, N=0.7, E=0.88, Q=0.88, K=0.88,
         R=0.95, H=0.92, V=0.95, I=1.0, L=1.0, M=1.0, F=1.08, Y=1.08, W=1.08)
HYD = dict(G=0.2, A=0.5, S=0.0, T=0.1, P=0.0, C=0.8, D=-1, N=-0.7, E=-1, Q=-0.7, K=-1, R=-0.8,
           H=0.1, V=1.0, I=1.2, L=1.2, M=1.0, F=1.3, Y=0.8, W=1.2)
score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s *= W[aa(i)] * W[aa(j)]
    score[(i, j)] = max(score[(i, j)], s) + 0.15 * min(score[(i, j)], s)

# ---------- 1. beta ladders (antiparallel, register = i+j) ----------
strands = dict(a=(35, 48), b=(50, 63), c=(120, 127), d=(172, 180), e=(183, 189), f=(192, 199))
ladders = [  # (s1, s2, {register: weight}, confidence)
    ('a', 'b', {100: 0.62, 98: 0.26, 102: 0.12}, 1.00),   # R45-Y55 paired (CHI R36/T48 site)
    ('e', 'f', {382: 0.5, 380: 0.5}, 0.90),
    ('d', 'e', {362: 0.55, 364: 0.45}, 0.72),
    ('a', 'f', {239: 0.4, 237: 0.25, 241: 0.25, 235: 0.10}, 0.50),
    ('b', 'c', {180: 0.45, 178: 0.25, 182: 0.30}, 0.45),
    # alternative topology c-a-b-f-e-d (weak hedge)
    ('b', 'f', {253: 0.5, 255: 0.5}, 0.10),
    ('a', 'c', {164: 0.5, 166: 0.5}, 0.10),
]
for s1, s2, regs, conf in ladders:
    (a0, a1), (b0, b1) = strands[s1], strands[s2]
    for i in range(a0, a1 + 1):
        for j in range(b0, b1 + 1):
            p = regs.get(i + j, 0) + 0.42 * (regs.get(i + j - 2, 0) + regs.get(i + j + 2, 0))
            if p: add(i, j, conf * p)
# specific boosts: ligand-site pair and cross-strand salt bridge
for (i, j, s) in [(45, 55, 1.0), (175, 187, 0.62), (40, 60, 0.75), (39, 61, 0.72)]:
    add(i, j, s)

# ---------- 2. crude 3D model for helix packing ----------
pos = {}; cat = {}
def strand_xyz(name, x, yfun, faceA_parity):
    a0, a1 = strands[name]
    for r in range(a0, a1 + 1):
        up = (r % 2 == faceA_parity)
        pos[r] = (x, yfun(r), 2.6 if up else -2.6); cat[r] = name
strand_xyz('d', 0.0, lambda n: (n - 174) * 3.3 + 2, 0)
strand_xyz('e', 4.8, lambda m: (189 - m) * 3.3 + 2, 0)
strand_xyz('f', 9.6, lambda k: (k - 192) * 3.3 + 2, 0)
strand_xyz('a', 14.4, lambda i: (47 - i) * 3.3 + 2, 1)
strand_xyz('b', 19.2, lambda j: (j - 53) * 3.3 + 2, 1)
strand_xyz('c', 24.0, lambda p: (127 - p) * 3.3 + 2, 1)
# N-terminal strands under face B of the a/b hairpin
for r in range(30, 35): pos[r] = (16.0, 37 - (34 - r) * 3.3, -8.5 + (2.4 if r % 2 else -2.4)); cat[r] = 'n'
for r in range(18, 24): pos[r] = (20.8, 26 + (23 - r) * 3.3, -8.5 + (2.4 if r % 2 == 0 else -2.4)); cat[r] = 'n'
for r in range(11, 17): pos[r] = (25.6, 26 + (r - 10) * 3.3, -8.5 + (2.4 if r % 2 else -2.4)); cat[r] = 'n'

def helix(name, r0, r1, P0, P1, target, rad=4.6):
    n = r1 - r0
    ax = [(P1[k] - P0[k]) for k in range(3)]; ln = math.sqrt(sum(v * v for v in ax)); ax = [v / ln for v in ax]
    mid = [(P0[k] + P1[k]) / 2 for k in range(3)]
    t = [target[k] - mid[k] for k in range(3)]; d = sum(t[k] * ax[k] for k in range(3))
    u = [t[k] - d * ax[k] for k in range(3)]; lu = math.sqrt(sum(v * v for v in u)); u = [v / lu for v in u]
    v = [ax[1] * u[2] - ax[2] * u[1], ax[2] * u[0] - ax[0] * u[2], ax[0] * u[1] - ax[1] * u[0]]
    best = None
    for th0 in range(0, 360, 10):       # put hydrophobic moment toward target
        m = sum(HYD[aa(r)] * math.cos(math.radians(th0 + 100 * (r - r0))) for r in range(r0, r1 + 1))
        if best is None or m > best[0]: best = (m, th0)
    th0 = best[1]
    for r in range(r0, r1 + 1):
        f = (r - r0) / n; th = math.radians(th0 + 100 * (r - r0))
        pos[r] = tuple(P0[k] + f * (P1[k] - P0[k]) + rad * (math.cos(th) * u[k] + math.sin(th) * v[k]) for k in range(3))
        cat[r] = name
helix('h6', 204, 229, (8, 33, 9.5), (17, -3, 9.5), (12, 15, 0))
helix('h4', 129, 148, (24.5, -2, 9.5), (22.5, 26, 9.5), (19, 12, 2))
helix('h7', 233, 247, (7, -5, 9.5), (1, 15, 9.5), (5, 5, 0))
helix('h5', 155, 171, (13, 22, 18.5), (-1, -1, 8), (9, 10, 9))
helix('h1', 65, 79, (21, 36, 13), (14, 17, 19), (17, 24, 8))
helix('h2', 96, 104, (33, 22, 14), (27, 12, 17), (24, 15, 9))
helix('h3', 107, 118, (30, 6, 7), (28.5, 23, 4.5), (22, 14, 5))

catw = {('h6', 'sheet'): 0.30, ('h4', 'sheet'): 0.28, ('h4', 'h6'): 0.26, ('h7', 'sheet'): 0.17,
        ('h6', 'h7'): 0.18, ('h5', 'h6'): 0.14, ('h5', 'h7'): 0.13, ('h4', 'h5'): 0.10,
        ('h3', 'h4'): 0.13, ('h3', 'sheet'): 0.11, ('h1', 'h4'): 0.09, ('h1', 'h6'): 0.09,
        ('h1', 'h5'): 0.07, ('h2', 'h4'): 0.08, ('h2', 'h3'): 0.08, ('h1', 'h2'): 0.06,
        ('n', 'sheet'): 0.11, ('h1', 'sheet'): 0.06, ('h5', 'sheet'): 0.08, ('h1', 'h3'): 0.06}
def ck(c): return 'sheet' if c in 'abcdef' else c
res = sorted(pos)
for x in range(len(res)):
    for y in range(x + 1, len(res)):
        i, j = res[x], res[y]
        ci, cj = ck(cat[i]), ck(cat[j])
        if ci == cj: continue
        w = catw.get(tuple(sorted((ci, cj))), 0)
        if not w: continue
        d = math.dist(pos[i], pos[j])
        s = 1 / (1 + math.exp((d - 7.0) / 1.6))
        hyd = 1 + 0.18 * (HYD[aa(i)] + HYD[aa(j)])       # helix packing is mostly apolar
        if s > 0.03: add(i, j, w * s * max(hyd, 0.35))

# ---------- 3. output ----------
ranked = sorted(score.items(), key=lambda kv: -kv[1])
if len(ranked) < N:   # pad with weak generic hydrophobic pairs
    extra = [((i, j), 1e-4 * W[aa(i)] * W[aa(j)] * (HYD[aa(i)] + HYD[aa(j)] + 3))
             for i in range(1, L + 1) for j in range(i + 24, L + 1) if (i, j) not in score]
    ranked += sorted(extra, key=lambda kv: -kv[1])[:N - len(ranked)]
ranked = [r for r in ranked if r[1] > 0][:N]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_116a9d_contacts.txt')
with open(out, 'w') as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {min(0.999, s / top * 0.95):.4f}\n")
print(len(ranked), 'pairs written to', out)
