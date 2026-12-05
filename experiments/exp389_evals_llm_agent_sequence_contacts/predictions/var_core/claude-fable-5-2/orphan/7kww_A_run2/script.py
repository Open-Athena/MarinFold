#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_542cc3 (sequence only).

Model: five-stranded antiparallel meander (tight hairpins) + C-terminal helix.
  b1 5-11 | turn 12-15 (TDGK) | b2 16-25 | turn NG 25-26 | b3 27-32 |
  loop 33-36 | b4 37-44 | turn PS 45-46 | b5 47-50 | helix 53-62
Hairpin registers (i + j = S): b1/b2 S=27, b2/b3 S=51, b3/b4 S=69, b4/b5 S=91.
Face A (buried): V5 L9 | Y18 Y20 A22 I24 | V27 I29 I31 | Q38 F40 Q42 I44 | I47 I49
Face B: F8 F10 | S17 R21 F23 | E28 K32 | V37 Q41 I43 | N48 S50
Helix buried face: V54 I57 A60 M61, assumed to pack on face A.
Scores are heuristic ranks, NOT probabilities.
"""
import os

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ)
N_OUT = 118
aa = lambda i: SEQ[i - 1]

W = dict(G=0.0, A=0.75, S=0.5, T=0.6, P=0.4, D=0.55, N=0.6, C=0.9,
         F=1.0, Y=1.0, W=1.0, L=1.0, I=1.0, M=1.0, V=0.9,
         K=0.75, R=0.85, E=0.75, Q=0.8, H=0.8)

FACE_A = {5, 7, 9, 11, 16, 18, 20, 22, 24, 27, 29, 31, 38, 40, 42, 44, 47, 49}

# (register sum S, strand-1 range, strand-2 range, confidence)
PAIRINGS = [
    (27, range(2, 12), range(15, 26), 0.90),   # b1/b2
    (51, range(16, 26), range(26, 35), 1.00),  # b2/b3 (NG turn)
    (69, range(27, 34), range(36, 45), 0.80),  # b3/b4
    (91, range(37, 45), range(47, 52), 0.65),  # b4/b5
]

scores = {}

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or W[aa(i)] == 0 or W[aa(j)] == 0:
        return
    scores[(i, j)] = max(scores.get((i, j), 0.0), round(s, 4))

LOOP = {12, 13, 14, 15, 33, 34, 35, 36, 45, 46, 51}

def term(i):                      # frayed termini / loop residues are less reliable
    return 0.6 if i <= 3 else (0.5 if i in LOOP else 1.0)

for S, r1, r2, conf in PAIRINGS:
    for i in r1:
        for dS, f in ((0, 1.0), (-2, 0.6), (2, 0.4)):
            j = S + dS - i
            if j not in r2:
                continue
            s = conf * f * W[aa(i)] * W[aa(j)] * term(i) * term(j)
            if i not in FACE_A:
                s *= 0.8           # solvent-side ladder pairs: real but weaker
            if dS != 0:
                # a residue whose direct partner is Gly leans on the diagonal
                pi, pj = S - i, S - j
                if (1 <= pi <= L and aa(pi) == "G") or (1 <= pj <= L and aa(pj) == "G"):
                    s *= 1.4
            add(i, j, s)

# Tertiary contacts: helix (V54, I57, A60, M61) on face A, plus sheet coiling.
TERTIARY = [
    (40, 57, .46), (40, 54, .42), (29, 57, .40), (49, 57, .40), (29, 61, .38),
    (40, 61, .37), (47, 54, .36), (44, 57, .35), (47, 57, .34), (44, 61, .33),
    (27, 61, .32), (31, 57, .31), (38, 54, .30), (20, 61, .30), (31, 61, .29),
    (9, 31, .29), (47, 61, .28), (29, 60, .27), (5, 29, .27), (24, 44, .27),
    (31, 54, .26), (24, 61, .26), (9, 40, .25), (27, 57, .25), (22, 61, .24),
    (20, 57, .24), (9, 61, .23), (18, 61, .22), (9, 57, .22), (47, 60, .22),
    (42, 57, .21), (24, 47, .21), (27, 47, .21), (20, 40, .20), (47, 56, .20),
    (18, 40, .19), (9, 47, .19), (9, 49, .19), (5, 31, .18), (44, 60, .18),
    (49, 61, .18), (42, 58, .17), (40, 58, .17), (38, 55, .17), (31, 60, .16),
    (20, 60, .16), (49, 58, .15), (51, 57, .15), (38, 51, .15), (32, 55, .15),
    (5, 61, .14), (24, 57, .14), (22, 57, .14), (5, 27, .14), (9, 29, .14),
    (18, 33, .14), (11, 31, .13), (18, 29, .13), (22, 40, .13), (24, 42, .13),
    (29, 44, .13), (29, 47, .12), (29, 49, .12), (31, 49, .12), (27, 49, .12),
    (44, 54, .12), (22, 44, .11), (5, 40, .11), (5, 44, .11), (5, 47, .11),
    # alternative registers / face-B hydrophobics as hedges
    (31, 37, .12), (27, 43, .12), (8, 18, .12), (10, 18, .11), (8, 23, .11),
    (23, 43, .10), (23, 37, .10), (10, 37, .10), (8, 37, .10), (34, 54, .10),
    (34, 57, .10), (17, 34, .10), (2, 24, .09), (2, 27, .09), (10, 34, .09),
    (8, 34, .09), (20, 34, .09), (53, 59, .08), (55, 62, .08), (54, 61, .08),
]
for i, j, s in TERTIARY:
    add(i, j, s)

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
assert len(ranked) >= N_OUT, len(ranked)
ranked = ranked[:N_OUT]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_542cc3_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        assert i < j and j - i >= 6
        fh.write(f"{i} {j} {s:.3f}\n")
print(len(ranked), "pairs written to", out)
for (i, j), s in ranked[:31]:
    print(i, aa(i), j, aa(j), s)
