#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_417273 (sequence only).

Model: minimal Nudix-like fold (recognised from W-x-L-P-x-G-G ... RExxEEGG motif),
built as an ensemble of coarse strand registers plus two helices placed on
opposite faces of a mixed sheet  F-C-B-A-E-D  (A||E parallel, rest antiparallel).
Scores are heuristic ranks, not probabilities.
"""
import math, os
from collections import defaultdict

SEQ = ("GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGD"
       "IVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS")
L = len(SEQ); N_OUT = 239
aa = lambda i: SEQ[i - 1]
PROP = dict(G=0.05, A=0.55, S=0.55, T=0.65, P=0.6, C=0.8, D=0.6, N=0.65, H=0.85,
            F=1, W=1, Y=1, L=1, I=1, M=1, V=1, K=0.8, R=0.85, E=0.8, Q=0.8)
S = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L: S[(i, j)] += s

# ---- secondary structure (1-based, inclusive) ----
A, B, C, Cp = (3, 10), (15, 22), (26, 30), (33, 35)
H1 = (41, 52); D, E, F = (55, 66), (69, 79), (95, 98); H2 = (113, 124)
rng = lambda s: range(s[0], s[1] + 1)

def anti(s1, s2, regs, base, diag=0.4, decay=0.0, turn=None):
    for reg, w in regs:
        for i in rng(s1):
            j = reg - i
            if j < s2[0] or j > s2[1]: continue
            f = 1.0 if turn is None else max(0.6, 1 - decay * abs(turn - i))
            add(i, j, w * base * f)
            for dj in (-2, 2):
                if s2[0] <= j + dj <= s2[1]: add(i, j + dj, w * base * f * diag)

def par(s1, s2, offs, base, diag=0.35):
    for k, w in offs:
        for i in rng(s1):
            j = i + k
            if j < s2[0] or j > s2[1]: continue
            add(i, j, w * base)
            for dj in (-2, 2):
                if s2[0] <= j + dj <= s2[1]: add(i, j + dj, w * base * diag)

# D-E hairpin (turn G67-D68), most confident element
anti(D, E, [(135, 0.80), (136, 0.12), (134, 0.08)], 1.0, diag=0.5, decay=0.03, turn=66)
# A-B hairpin (loop 11-14)
anti(A, B, [(26, 0.50), (25, 0.25), (27, 0.25)], 0.80)
# A || E parallel pair (beta-grasp-like core B-A-E-D)
par(A, E, [(66, 0.40), (64, 0.20), (68, 0.25), (67, 0.08), (65, 0.07)], 0.60)
# B-C antiparallel (short 22-25 link)
anti(B, C, [(47, 0.45), (48, 0.30), (46, 0.25)], 0.50)
# C-F antiparallel edge
anti(C, F, [(124, 0.40), (123, 0.2), (125, 0.2), (126, 0.2)], 0.35)
# C-C' across the GG turn
anti(C, Cp, [(62, 0.6), (61, 0.4)], 0.30, diag=0.2)

# ---- coarse 3D for helix/sheet packing (default register) ----
X = dict(F=-14.4, C=-9.6, B=-4.8, A=0.0, E=4.8, D=9.6)
sheet = {}
def put(i, x, lev, face): sheet[i] = (x, lev * 3.3, face * 3.0, face)
for a in rng(A): put(a, X['A'], a - 3, 1 if a % 2 == 0 else -1)
for b in rng(B): put(b, X['B'], 23 - b, 1 if b % 2 == 0 else -1)
for c in rng(C): put(c, X['C'], c - 24, 1 if c % 2 == 1 else -1)
for f in rng(F): put(f, X['F'], 100 - f, 1 if f % 2 == 1 else -1)
for e in rng(E): put(e, X['E'], e - 69, 1 if e % 2 == 0 else -1)
for d in rng(D): put(d, X['D'], 66 - d, 1 if d % 2 == 1 else -1)
# face +1 = helix-1 side, face -1 = helix-2 side

def helix(seg, start, direc, z, phase_deg, base, sig=3.5):
    n = math.hypot(*direc); ax = (direc[0] / n, direc[1] / n, 0.0)
    u = (0.0, 0.0, -1.0 if z > 0 else 1.0)
    e2 = (ax[1] * u[2] - ax[2] * u[1], ax[2] * u[0] - ax[0] * u[2], ax[0] * u[1] - ax[1] * u[0])
    side = 1 if z > 0 else -1
    for h in rng(seg):
        t = 1.5 * (h - seg[0]); th = math.radians(100 * (h - seg[0]) - phase_deg)
        p = [start[0] + ax[0] * t, start[1] + ax[1] * t, z]
        p = [p[k] + 4.5 * (math.cos(th) * u[k] + math.sin(th) * e2[k]) for k in range(3)]
        w = max(0.0, (math.cos(th) + 0.3) / 1.3)
        for r, (x, y, zz, face) in sheet.items():
            if face != side: continue
            d = math.dist(p, (x, y, zz))
            add(h, r, base * w * math.exp(-max(0.0, d - 4.5) ** 2 / (2 * sig ** 2)))

helix(H1, (-2.5, 16.0), (10.5, 16.5), 10.0, 30 + 0, 0.30)      # Nudix helix, face +1
helix(H2, (-9.0, 1.65), (6.0, 14.85), -10.0, 40 + 200, 0.20)   # C-term helix, face -1
# (phase for H2 is relative to residue 113: buried M115,L116,L119,A122)

# loop aromatics 104/105/108 assumed to cap the D-E hairpin tip on face -1
for r, (x, lev) in {104: (9.6, 3), 105: (6.0, 1.5), 108: (2.0, 0.5)}.items():
    for q, (sx, sy, sz, face) in sheet.items():
        if face == -1:
            d = math.dist((x, lev * 3.3, -7.0), (sx, sy, sz))
            add(r, q, 0.25 * math.exp(-max(0.0, d - 4.5) ** 2 / (2 * 3.5 ** 2)))

# ---- manual extras (C' strand, helix caps, salt bridges, loops) ----
for i, j, s in [(33, 41, .25), (35, 41, .25), (27, 35, .15), (35, 72, .15), (33, 44, .15),
                (18, 33, .15), (20, 33, .12), (35, 63, .10), (27, 41, .15), (29, 41, .12),
                (49, 55, .25), (45, 55, .15), (49, 57, .20), (46, 40, .12), (47, 40, .08),
                (52, 79, .12), (48, 78, .10), (4, 23, .12), (61, 73, .15), (87, 55, .10),
                (87, 57, .10), (98, 104, .15), (98, 105, .15), (96, 105, .10),
                (105, 115, .15), (108, 115, .15), (104, 116, .08), (115, 3, .12),
                (116, 26, .10), (119, 96, .12), (116, 98, .12), (42, 30, .08), (50, 86, .06)]:
    add(i, j, s)

# ---- weak background so the list can always be filled ----
HYD = set("FWYLIMVC")
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        S[(i, j)] += 0.004 * (aa(i) in HYD) * (aa(j) in HYD) + 1e-6 * (j - i)

final = sorted(((min(1.0, s) * PROP[aa(i)] * PROP[aa(j)], i, j) for (i, j), s in S.items()),
               reverse=True)[:N_OUT]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_417273_contacts.txt")
with open(out, "w") as fh:
    for s, i, j in final: fh.write(f"{i} {j} {s:.4f}\n")
print(len(final), "pairs written to", out)
