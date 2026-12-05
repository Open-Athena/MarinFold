#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_417273 (sequence only).

Assumed fold: Nudix hydrolase (recognised from the degenerate Nudix box
R47-E48-A49-x-E51-E52-x-G54-F55 and the 'W-x-L-P-x-G-G' strand before it).
Scores are heuristic ranks (weighted sums over alternative strand registers /
topologies), NOT calibrated probabilities.
"""
import os
from collections import defaultdict

SEQ = ("GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGDIVWYKG"
       "TVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS")
L = len(SEQ)
N_OUT = 239
aa = lambda i: SEQ[i - 1]

# side-chain "size / contact propensity" factor
SIZE = dict(G=0.03, A=0.45, S=0.5, T=0.62, P=0.6, C=0.75, D=0.6, N=0.6, H=0.8,
            V=0.9, I=1.0, L=1.0, M=1.0, F=1.05, W=1.05, Y=1.0, K=0.85, R=0.9,
            E=0.85, Q=0.85)
HYD = set("FWYLIMVC")

score = defaultdict(float)

def add(i, j, p, sized=True):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    f = SIZE[aa(i)] * SIZE[aa(j)] if sized else 1.0
    score[(i, j)] += p * f

def anti(r1, r2, sums, direct=0.75, diag=0.2, damp=None):
    """antiparallel pairing: residue i (in r1) pairs with s-i (in r2)."""
    for s, w in sums.items():
        for i in range(r1[0], r1[1] + 1):
            d = damp(i) if damp else 1.0
            for off, c in ((0, direct), (-2, diag), (2, diag)):
                j = s - i + off
                if r2[0] <= j <= r2[1]:
                    add(i, j, w * c * d)

def para(r1, r2, offs, direct=0.55, diag=0.15):
    """parallel pairing: residue i (r1) level with i+d (r2), same face."""
    for d, w in offs.items():
        for i in range(r1[0], r1[1] + 1):
            for off, c in ((0, direct), (-2, diag), (2, diag)):
                j = i + d + off
                if r2[0] <= j <= r2[1]:
                    add(i, j, w * c)

# ---- secondary structure (Nudix numbering of elements) --------------------
B1, B2, B3 = (3, 10), (14, 22), (25, 30)
H1 = (40, 52)
B4, B5, B6 = (55, 66), (69, 80), (94, 99)
H2 = (113, 123)

# 1. beta1-beta2 hairpin, turn G12-T13 (type II'), F10<->E15 main register
anti(B1, B2, {25: 0.50, 26: 0.22, 24: 0.13},
     damp=lambda i: 0.4 if i <= 4 else 1.0)

# 2. beta4-beta5 hairpin, turn G67-D68, F66<->I69 main register;
#    part of beta4 before the G58-P59 kink is down-weighted
anti(B4, B5, {135: 0.45, 134: 0.18, 136: 0.17},
     damp=lambda i: 0.55 if i <= 59 else 1.0)

# 3. beta1 parallel to beta5 in the centre of the mixed sheet (beta-grasp core)
para(B1, (69, 78), {63: 0.10, 64: 0.15, 65: 0.15, 66: 0.12, 67: 0.08})

# 4. beta3 placement - three alternatives
#  (a) edge strand antiparallel to beta4 (helix-1 inserted in the "hairpin")
anti(B3, B4, {92: 0.08, 91: 0.07, 90: 0.06, 93: 0.05, 85: 0.05, 86: 0.04,
              84: 0.03, 88: 0.02}, direct=0.7, diag=0.15)
#  (b) inserted between beta1 and beta5, parallel to both
para((3, 10), B3, {21: 0.07, 19: 0.05, 20: 0.04, 22: 0.04, 18: 0.02})
para(B3, (69, 78), {43: 0.06, 44: 0.06, 45: 0.05, 42: 0.05})
#  (c) hairpin with beta2
anti((15, 22), (24, 30), {47: 0.08, 46: 0.06, 48: 0.06}, direct=0.7, diag=0.15)

# 5. Nudix helix (W41,C44,V45,A49 buried face) + conserved W/L of beta3 + F55
cluster = {
    (26, 45): .25, (26, 49): .20, (28, 45): .20, (28, 49): .16, (26, 44): .12,
    (28, 44): .12, (26, 41): .12, (28, 41): .14, (26, 48): .10, (28, 48): .06,
    (26, 52): .08, (49, 55): .22, (45, 55): .18, (48, 55): .08, (41, 55): .08,
    (44, 55): .06, (26, 55): .15, (28, 55): .18, (28, 57): .12, (26, 57): .10,
    (45, 57): .12, (41, 57): .10, (49, 57): .08, (44, 57): .06, (27, 45): .06,
    # catalytic-site-like polar cluster (Lys after strand 3, helix glutamates)
    (30, 52): .16, (30, 51): .11, (30, 48): .11, (29, 49): .06,
    # GX5E-like loop packing back on the helix start / salt bridges
    (33, 41): .10, (35, 41): .10, (33, 44): .08, (35, 44): .06, (33, 45): .06,
    (35, 45): .06, (33, 55): .05, (40, 47): .11, (40, 46): .07, (37, 47): .09,
    (34, 47): .07, (37, 46): .06, (34, 46): .05, (34, 50): .05, (37, 50): .05,
}
for (i, j), p in cluster.items():
    add(i, j, p, sized=False)

# helix-1 buried face against one face of the sheet (strand identity uncertain)
for h, wh in ((41, 1.0), (44, 0.9), (45, 1.1), (48, 0.6), (49, 0.9), (52, 0.4)):
    for x in list(range(60, 67)) + list(range(69, 77)):
        add(h, x, 0.055 * wh)
    for x in (5, 7, 8, 9, 16, 17, 18, 19):
        add(x, h, 0.03 * wh)

# 6. C-terminal helix (M115,L116,L119,A122 face) on the other sheet face
for h, wh in ((115, 1.0), (116, 1.0), (119, 1.0), (122, 0.8), (118, 0.7), (114, 0.6)):
    for x in (5, 7, 8, 9, 10, 16, 17, 18, 19):
        add(x, h, 0.065 * wh)
    for x in (27, 60, 62, 63, 66, 69, 70, 71, 72, 76):
        add(x, h, 0.04 * wh)
    for x in (96, 98):
        add(x, h, 0.08 * wh)
link = {(108, 115): .15, (108, 116): .08, (105, 116): .10, (105, 119): .10,
        (104, 115): .06, (104, 119): .06, (105, 115): .06, (108, 119): .08,
        (108, 114): .08, (96, 104): .10, (98, 104): .12, (98, 105): .10,
        (96, 105): .10, (96, 108): .08, (98, 108): .06,
        (55, 96): .06, (57, 96): .06, (55, 98): .05, (57, 98): .05}
for (i, j), p in link.items():
    add(i, j, p, sized=False)

# 7. beta6 (K94-S99): edge strand, most likely antiparallel to beta2
anti((15, 21), B6, {112: .05, 113: .06, 114: .06, 115: .06, 116: .05},
     direct=0.7, diag=0.15)
for x in (7, 8, 10, 16, 17, 18, 19, 62, 66, 69, 71):
    add(x, 96, 0.035)
    add(x, 98, 0.035)

# 8. weak generic prior so the tail is filled with buried hydrophobic pairs
core = [i for i in range(3, 124) if aa(i) in HYD]
for a in core:
    for b in core:
        if b - a >= 6:
            add(a, b, 0.012 + (0.006 if b - a >= 24 else 0.0))

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N_OUT]
assert len(ranked) == N_OUT
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_417273_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / top:.4f}\n")
print("wrote", out, len(ranked))
