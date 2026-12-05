#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_36765b (sequence only).

Model (hand-built, no external tools):
  * Sequence resembles the VHL (von Hippel-Lindau) beta-domain + BC-box helix
    (..RIxxxxG.LW..TH..VVL.., NG turn, K..Q.V.R helix, P.VQKEW helix), so a
    prealbumin-like beta-sandwich is assumed, with VHL strand C deleted and an
    extra C-terminal beta-hairpin.
  * Strands: a 4-10, b 12-19, c 24-31, d 33-38, e 40-46, f 49-55, g 58-66,
    h 114-122, i 128-135.  Helices: H1 70-82, H3 86-96, H4 102-112.
  * Sheet 2 = b-c-d meander; sheet 1 = a(parallel)-e-f-g.
Scores are heuristic ranks (sums of weighted register hypotheses), not
calibrated probabilities.
"""
import os
from collections import defaultdict

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNP"
       "WKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ)
NPAIRS = 266
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.05, A=0.55, S=0.55, T=0.70, P=0.60, C=0.75, D=0.70, N=0.70,
            V=0.90, H=0.90, E=0.90, Q=0.90, K=0.90, R=0.95, I=1.0, L=1.0,
            M=1.0, F=1.05, Y=1.05, W=1.05)
HYD = dict(I=1, L=1, M=1, F=1, V=1, W=1, Y=1, C=.8, A=.8, H=.7, T=.7, P=.7,
           R=.6, K=.6, Q=.45, N=.45, S=.45, E=.45, D=.45, G=.2)
POS, NEG = set("KR"), set("DE")

raw = defaultdict(float)

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        raw[(i, j)] += s

def anti(A, B, regs, conf):
    """antiparallel ladder; regs = {i+j sum: weight}"""
    for i in A:
        for j in B:
            s = i + j
            p = (regs.get(s, 0) * 0.85
                 + (regs.get(s - 2, 0) + regs.get(s + 2, 0)) * 0.30
                 + (regs.get(s - 1, 0) + regs.get(s + 1, 0)) * 0.04)
            if p:
                add(i, j, conf * p)

# ---------------- hairpins / ladders ----------------
anti(range(11, 21), range(23, 33), {44: .5, 43: .3, 45: .1, 42: .1}, .95)   # b-c
anti(range(23, 33), range(32, 41), {63: .6, 64: .15, 65: .15, 61: .1}, .85) # c-d
anti(range(39, 48), range(48, 57), {95: .4, 97: .25, 96: .2, 93: .15}, .70) # e-f
anti(range(47, 57), range(57, 68), {113: .6, 115: .15, 111: .1, 114: .1, 112: .05}, .75)  # f-g
anti(range(113, 125), range(126, 140), {251: .3, 252: .35, 253: .25, 250: .05, 254: .05}, .85)  # h-i
anti(range(32, 39), range(40, 47), {77: .6, 79: .2, 78: .2}, .15)           # alt: d-e hairpin
# alt: h takes the place of the deleted VHL strand C next to b
anti(range(12, 20), range(114, 123), {132: .34, 134: .33, 136: .33}, .22)

# ---------------- sandwich core (sheet 2 vs sheet 1) ----------------
X2 = {}
for r in range(12, 20): X2[r] = 0
for r in range(24, 32): X2[r] = 1
for r in range(33, 39): X2[r] = 2
S1 = {}   # residue -> (x, level) sheet 1
for r in range(40, 47): S1[r] = (1, r - 40)
for r in range(49, 56): S1[r] = (2, 55 - r)
for r in range(58, 67): S1[r] = (3, r - 58)
WX = {0: .45, 1: .28, 2: .10, 3: .03}
WL = {0: 1.0, 1: .9, 2: .55, 3: .3, 4: .12}

def lev2(r, reg_bc):
    if r < 20: return 19 - r
    if r < 32: return r - (25 if reg_bc == 44 else 24)
    return (38 if reg_bc == 44 else 39) - r

def cross(weight, reg_bc, parity, a_shift=None):
    for u in X2:
        lu = lev2(u, reg_bc)
        if lu % 2 != parity:
            continue
        for v, (xv, lv) in S1.items():
            if lv % 2 != 0:          # R face of sheet 1 = even levels
                continue
            dl = abs(lu - lv)
            if dl > 4: continue
            dx = abs(X2[u] - xv)
            h = (HYD[aa(u)] * HYD[aa(v)]) ** 0.5
            add(u, v, weight * 0.7 * WX[dx] * WL[dl] * h)
        # strand a (over b, parallel to e)
        for sh, wsh in ((2, .5), (4, .5)):
            for v in (4, 6, 8, 10):
                lv = v - sh
                dl = abs(lu - lv)
                if dl > 4: continue
                dx = abs(X2[u] - 0)
                h = (HYD[aa(u)] * HYD[aa(v)]) ** 0.5
                add(v, u, weight * 0.4 * wsh * 0.7 * WX[dx] * WL[dl] * h)

cross(.55, 44, 0)   # main: K face (L13 I15 L17 F19 / R27 F29 / L34 A36) to core
cross(.25, 43, 0)   # alt: L13.. + L24 A26 I28 + W35 to core
cross(.20, 43, 1)   # alt: L16 / F29 / L34 A36 to core

# strand a parallel to e (same level, same sheet)
for sh, wsh in ((2, .4), (4, .4), (3, .2)):
    for i in range(4, 11):
        for j in range(40, 47):
            d = (i - sh) - (j - 40)
            if d == 0: add(i, j, .4 * wsh * .8)
            elif abs(d) == 2: add(i, j, .4 * wsh * .25)

# ---------------- alpha region (BC-box-like helix cluster) ----------------
for i, j, s in [(79, 88, .20), (79, 91, .18), (78, 91, .16), (75, 91, .12),
                (75, 95, .20), (78, 95, .14), (79, 95, .14), (71, 95, .14),
                (71, 98, .16), (75, 98, .16), (79, 98, .10), (82, 88, .12),
                (79, 86, .14), (82, 86, .08), (76, 91, .08), (74, 95, .08),
                (72, 98, .06), (68, 79, .10), (68, 75, .10), (68, 78, .06),
                (88, 95, .08), (91, 98, .12), (88, 98, .06), (91, 100, .10),
                (95, 102, .08), (98, 107, .12), (100, 107, .10), (90, 100, .08),
                (86, 100, .06), (79, 100, .08), (71, 100, .06), (75, 102, .05)]:
    add(i, j, s)

# ---------------- H4 helix and C-terminal hairpin packing ----------------
Oface = [14, 16, 18, 24, 26, 28, 30, 33, 35, 37]       # outer face of sheet 2
Sface = [41, 43, 45, 50, 52, 54, 59, 61, 63]           # outer face of sheet 1
H4 = {102: .7, 103: 1.0, 106: .5, 107: 1.0, 110: .9, 111: .4}
for r, w in H4.items():
    for o in Oface:
        add(o, r, .075 * w * HYD[aa(o)] * HYD[aa(r)])
    for o in Sface:
        add(o, r, .045 * w * HYD[aa(o)] * HYD[aa(r)])
hp = [115, 117, 119, 121, 118, 120, 129, 130, 132, 133, 134]
for r in hp:
    for o in Oface:
        add(o, r, .055 * HYD[aa(o)] * HYD[aa(r)])
    for o in (103, 107, 110):
        add(o, r, .07 * HYD[aa(o)] * HYD[aa(r)])
add(107, 114, .10); add(110, 117, .08); add(103, 114, .06)
# His cluster guess (possible metal site across sheet-2 edge / hairpin)
for i, j in [(14, 119), (14, 135), (31, 119), (14, 124), (31, 135)]:
    add(i, j, .03)

# ---------------- residue-type modulation ----------------
final = {}
for (i, j), s in raw.items():
    a, b = aa(i), aa(j)
    f = SIZE[a] * SIZE[b]
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.2
    elif (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.5
    final[(i, j)] = s * f

# filler so that the list is always long enough: generic hydrophobic pairs
if len(final) < NPAIRS + 50:
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            if (i, j) not in final:
                final[(i, j)] = 0.002 * HYD[aa(i)] * HYD[aa(j)] * SIZE[aa(i)] * SIZE[aa(j)]

ranked = sorted(final.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
mx = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / mx * 0.95:.4f}\n")
print(len(ranked), "pairs written to", out)
