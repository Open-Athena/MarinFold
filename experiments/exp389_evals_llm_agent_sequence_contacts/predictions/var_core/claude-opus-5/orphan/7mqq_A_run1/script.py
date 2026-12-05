#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_91ecfe (L = 113).

Model: a PH-like seven-stranded antiparallel beta-barrel / beta-sandwich
(strand meander b1-b2-b3-b4-b5-b6-b7, b7 closing back onto b1 with a shear
of 2 rungs) capped at one end by a C-terminal amphipathic helix.
A long (27-residue) excursion between b2 and b3 lies over the b2/b3 outer face.

Everything below is built from:
  * hydrophobic periodicity of each segment (strand register),
  * turn signatures (SGS 13-14, NSSGK 56-60, HPQQP 68-72, HEE 78-80, SRK 86-88),
  * a barrel "level" bookkeeping so that strands that are 2 or 3 apart in the
    sheet cycle are paired at matching height across the core.
Scores are heuristic ranks, not probabilities.
"""

import os

SEQ = ("GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHP"
       "QQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR")
L = len(SEQ)
assert L == 113
NPAIRS = 215
OUT = os.path.dirname(os.path.abspath(__file__))


def aa(i):            # 1-based
    return SEQ[i - 1]


# ---------------------------------------------------------------- side-chain size weight
W = {'G': 0.15, 'A': 0.50, 'S': 0.55, 'P': 0.60, 'T': 0.65, 'C': 0.80,
     'N': 0.80, 'D': 0.80, 'V': 0.90, 'Q': 0.90, 'E': 0.90, 'H': 1.00,
     'I': 1.00, 'L': 1.00, 'K': 1.00, 'M': 1.00, 'R': 1.05, 'F': 1.05,
     'Y': 1.10, 'W': 1.15}


POS, NEG = 'KR', 'DE'


def wt(i, j):
    a, b = aa(i), aa(j)
    f = W[a] * W[b]
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.55          # like charges rarely sit side chain to side chain
    elif (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.15          # salt bridge
    elif (a in POS + NEG and b in 'FYW') or (b in POS + NEG and a in 'FYW'):
        f *= 1.05          # cation-pi / stacking on the solvent face
    return f


# ---------------------------------------------------------------- strands
# name: (first, last, level(res) lambda, in-face parity test)
# "level" = rung height in the barrel; paired residues share a level.
# "in"    = side chain points into the barrel core.
STRANDS = {
    'b1': (5, 12, lambda i: 12 - i, lambda i: i % 2 == 0),
    'b2': (15, 22, lambda i: i - 15, lambda i: i % 2 == 1),
    'b3': (48, 55, lambda i: 55 - i, lambda i: i % 2 == 1),
    'b4': (61, 68, lambda i: i - 61, lambda i: i % 2 == 1),
    'b5': (72, 77, lambda i: 79 - i, lambda i: i % 2 == 1),
    'b6': (80, 85, lambda i: i - 79, lambda i: i % 2 == 1),
    'b7': (89, 97, lambda i: 95 - i, lambda i: i % 2 == 1),
}
ORDER = ['b1', 'b2', 'b3', 'b4', 'b5', 'b6', 'b7']

lvl, face, strand_of = {}, {}, {}
for nm, (a, b, lf, ff) in STRANDS.items():
    for i in range(a, b + 1):
        lvl[i] = lf(i)
        face[i] = 'in' if ff(i) else 'out'
        strand_of[i] = nm

# barrel closure b7->b1 carries a shear of +2 rungs
SHEAR = {('b7', 'b1'): 2, ('b1', 'b7'): -2}


def off(s1, s2):
    """level(s2 residue) that matches level(s1 residue): l2 = l1 + off."""
    k = ORDER.index(s2) - ORDER.index(s1)
    if (s1, s2) in SHEAR:
        return SHEAR[(s1, s2)]
    return 0


scores = {}


def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if s > scores.get((i, j), 0):
        scores[(i, j)] = s


def residues(nm, f=None):
    a, b, _, _ = STRANDS[nm]
    return [i for i in range(a, b + 1) if (f is None or face[i] == f)]


# ---------------------------------------------------------------- 1. ladders between
#    sequence-adjacent strands in the sheet (the hairpins + the b2/b3 and b7/b1 pairings)
ADJ = [('b1', 'b2'), ('b2', 'b3'), ('b3', 'b4'), ('b4', 'b5'),
       ('b5', 'b6'), ('b6', 'b7'), ('b7', 'b1')]

for s1, s2 in ADJ:
    d = off(s1, s2)
    for i in residues(s1):
        for j in residues(s2):
            if face[i] != face[j]:
                continue
            dl = lvl[j] - (lvl[i] + d)
            if dl == 0:                      # direct cross-strand partner
                base = 10.0 if face[i] == 'in' else 7.0
                add(i, j, base * wt(i, j))
            elif abs(dl) == 2:               # neighbouring rung, same face
                base = 5.5 if face[i] == 'in' else 3.5
                add(i, j, base * wt(i, j))

# ---------------------------------------------------------------- 2. across the barrel
#    strands 2 and 3 apart in the cycle, buried faces only
for a in range(7):
    for sep, base0, base1 in ((2, 6.5, 4.5), (3, 4.5, 3.0)):
        b = (a + sep) % 7
        s1, s2 = ORDER[a], ORDER[b]
        d = off(s1, s2)
        for i in residues(s1, 'in'):
            for j in residues(s2, 'in'):
                dl = lvl[j] - (lvl[i] + d)
                if dl == 0:
                    add(i, j, base0 * wt(i, j))
                elif abs(dl) == 1:
                    add(i, j, base1 * wt(i, j))

# ---------------------------------------------------------------- 3. C-terminal helix
# helix 99-111, buried face V103 F104 F107 A108 (+ D100, T105, Q111 rim).
# It caps the low-level end of the barrel (W12, S15, R55, R61, T95, F97) and
# lies over the outer face of b7/b1 (L90, A92, L94, L7).
HELIX = [
    (94, 103, 8.0), (94, 104, 8.0), (92, 104, 7.0), (92, 107, 6.5),
    (90, 107, 8.0), (90, 108, 6.0), (90, 111, 4.0), (96, 103, 5.0),
    (97, 104, 6.5), (97, 103, 4.5), (97, 107, 4.5), (95, 104, 5.0),
    (12, 104, 6.0), (12, 107, 5.0), (12, 103, 4.0), (10, 107, 4.0),
    (17, 107, 4.0), (15, 104, 3.0), (89, 107, 4.5), (89, 111, 3.0),
    (7, 104, 5.0), (7, 107, 5.0), (9, 103, 4.0), (11, 104, 3.0),
    (90, 104, 4.5), (93, 103, 3.5), (55, 107, 2.5), (61, 107, 2.5),
    (96, 109, 4.0), (96, 102, 4.0), (100, 110, 3.0), (98, 106, 3.0),
    (105, 90, 3.0), (104, 112, 2.5), (107, 113, 2.5),
]
for i, j, s in HELIX:
    add(i, j, s)

# ---------------------------------------------------------------- 4. the long b2-b3 loop
LOOP = [
    (25, 36, 3.5), (25, 40, 3.2), (36, 46, 2.5), (24, 42, 2.2),
    (26, 46, 2.6), (27, 46, 2.6), (35, 44, 2.0), (23, 44, 1.8),
    (25, 49, 3.0), (36, 50, 3.0), (40, 50, 3.0), (20, 36, 3.0),
    (20, 40, 2.6), (20, 25, 2.6), (42, 52, 2.8), (43, 52, 2.6),
    (44, 53, 2.6), (30, 40, 1.8), (25, 35, 2.0), (36, 52, 2.4),
    (22, 36, 2.2), (18, 25, 2.0), (16, 25, 2.0), (46, 56, 2.2),
    (3, 12, 3.0), (3, 17, 2.4), (3, 97, 2.0), (5, 19, 2.0),
    (24, 49, 2.0), (29, 40, 1.6), (33, 44, 1.5), (39, 50, 1.8),
    (46, 52, 1.6), (47, 68, 1.6), (56, 68, 2.0), (60, 68, 2.0),
    (60, 70, 1.8), (68, 78, 2.2), (70, 78, 2.0), (71, 79, 1.8),
    (76, 87, 2.0), (84, 88, 0.0), (86, 93, 2.2), (87, 93, 2.4),
    (88, 95, 2.2), (82, 88, 2.4), (80, 87, 2.4), (79, 88, 2.2),
    (56, 63, 2.0), (58, 65, 1.8), (13, 17, 0.0), (21, 48, 2.0),
]
for i, j, s in LOOP:
    if s > 0:
        add(i, j, s)

# ---------------------------------------------------------------- rank & write
ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:NPAIRS]

path = os.path.join(OUT, 'protein_91ecfe_contacts.txt')
with open(path, 'w') as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.3f\n" % (i, j, s))

print("wrote", path, len(ranked), "pairs")
print("top 25:")
for (i, j), s in ranked[:25]:
    print("  %3d %s  %3d %s  %.2f" % (i, aa(i), j, aa(j), s))
