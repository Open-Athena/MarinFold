#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_542cc3 (sequence only).

Model: 4-stranded antiparallel meander sheet with tight turns at D13-G14,
N25-G26 and E35-T36, a short edge strand 47-51 and a C-terminal helix 52-62
lying on the hydrophobic sheet face.  Uncertain registers are handled as a
weighted mixture of alternative models.  Scores are heuristic ranks only.
"""
import os
from collections import defaultdict

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ)
NPAIRS = 118
MINSEP = 6
aa = lambda i: SEQ[i - 1]

# side-chain size / contact propensity factor
F = dict(G=0.0, A=0.65, S=0.6, T=0.7, P=0.6, C=0.9, N=0.75, D=0.75, H=0.9,
         Q=0.9, E=0.9, K=0.9, R=1.0, V=1.0, I=1.1, L=1.1, M=1.1, F=1.15,
         Y=1.15, W=1.2)
HYD = set("VILMFYWA")
POS, NEG = set("KR"), set("DE")


def pair_factor(i, j):
    a, b = aa(i), aa(j)
    f = F[a] * F[b]
    if a in HYD and b in HYD:
        f *= 1.1
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.15
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.55
    return f


def sheet_model(n_variant, b4_sum):
    """Return {residue: (column, row)}; rows are indexed by the beta-2 partner."""
    pos = {}
    for i in range(15, 26):            # beta2
        pos[i] = (1, i)
    for i in range(26, 37 if b4_sum != 77 else 38):   # beta3, register sum 51
        pos[i] = (2, 51 - i)
    if n_variant == "long":            # beta1 = 2-12, register sum 27
        for i in range(2, 13):
            pos[i] = (0, 27 - i)
    else:                              # N-term hairpin 1-5 / 8-12 (Q6-G7 turn)
        for i in range(8, 13):
            pos[i] = (0, 27 - i)
        for i in range(1, 6):
            pos[i] = (-1, 14 + i)
    lo = 37 if b4_sum != 77 else 40
    for i in range(lo, 45):            # beta4 paired with beta3
        pos[i] = (3, 51 - (b4_sum - i))
    return pos


def score_sheet(pos):
    s = {}
    res = sorted(pos)
    bycell = {v: k for k, v in pos.items()}
    for x in range(len(res)):
        for y in range(x + 1, len(res)):
            i, j = res[x], res[y]
            if j - i < MINSEP:
                continue
            (ci, ri), (cj, rj) = pos[i], pos[j]
            dc, dr = abs(ci - cj), abs(ri - rj)
            base = 0.0
            if dc == 1 and dr == 0:
                base = 1.0                      # directly across the ladder
            elif dc == 1 and dr == 2:
                base = 0.30                     # diagonal, same face
            elif dc == 2 and dr == 0:
                mid = bycell.get(((ci + cj) // 2, ri))
                base = 0.20 if (mid and aa(mid) == "G") else 0.06
            if base == 0.0:
                continue
            # frayed strand ends
            for r in (i, j):
                if r <= 2 or r in (15, 16, 35, 36, 37, 26):
                    base *= 0.6
            s[(i, j)] = base * pair_factor(i, j)
    return s


N_MODELS = [("long", 0.72), ("hairpin", 0.28)]
B4_MODELS = [(71, 0.55), (69, 0.20), (70, 0.10), (77, 0.15)]
ROBUST = 0.9     # confidence in the two Gly-turn hairpins themselves

score = defaultdict(float)
for nv, wn in N_MODELS:
    for bs, wb in B4_MODELS:
        for k, v in score_sheet(sheet_model(nv, bs)).items():
            score[k] += ROBUST * wn * wb * v

# beta5 (47-51) as edge strand next to beta4, I47/I49 on the core face;
# C-terminal helix (V54, I57, M61, A60 buried) lying across the core face.
EXTRA = {
    (42, 49): .30, (40, 49): .28, (40, 51): .22, (43, 49): .10, (42, 51): .10,
    (38, 51): .07, (29, 49): .15, (27, 47): .15, (24, 47): .12, (31, 49): .12,
    (22, 49): .08,
    (40, 54): .25, (31, 54): .20, (31, 57): .25, (29, 57): .20, (20, 57): .22,
    (40, 57): .20, (20, 61): .22, (22, 61): .18, (9, 61): .15, (18, 61): .15,
    (5, 61): .15, (29, 60): .12, (22, 60): .12, (24, 60): .10, (33, 58): .15,
    (18, 58): .12, (49, 57): .15, (47, 54): .15, (44, 57): .12, (47, 57): .10,
    (44, 61): .08, (47, 61): .08, (49, 61): .06, (16, 59): .06, (44, 54): .08,
    (49, 58): .06, (38, 54): .06, (33, 54): .06, (20, 60): .08, (9, 57): .06,
}
for k, v in EXTRA.items():
    score[k] += v

# weak generic filler: buried-face hydrophobic pairs not otherwise covered
core = [5, 9, 18, 20, 22, 24, 27, 29, 31, 40, 44, 47, 49, 54, 57, 61]
for x in range(len(core)):
    for y in range(x + 1, len(core)):
        i, j = core[x], core[y]
        if j - i >= MINSEP and score[(i, j)] < 0.02:
            score[(i, j)] += 0.02 * F[aa(i)] * F[aa(j)] + 0.0001 * (j - i)

ranked = sorted(((v, k) for k, v in score.items()
                 if k[1] - k[0] >= MINSEP and v > 0 and "G" not in (aa(k[0]), aa(k[1]))),
                reverse=True)
top = ranked[:NPAIRS]
assert len(top) == NPAIRS, len(ranked)
mx = top[0][0]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_542cc3_contacts.txt")
with open(out, "w") as fh:
    for v, (i, j) in top:
        fh.write(f"{i} {j} {min(0.99, v / mx * 0.95):.3f}\n")
print("wrote", out, len(top))
