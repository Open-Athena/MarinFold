#!/usr/bin/env python3
"""
Contact prediction for protein_4da4f5 (267 aa, His-tagged construct).

Recognition: the sequence is a glycoside hydrolase family 16 (GH16) /
concanavalin-A-like beta-jellyroll (lichenase / laminarinase fold).
Anchors used (from memory of the Bacillus 1,3-1,4-beta-glucanase fold,
e.g. 1GBG/2AYH):
    ours 201-219  WGLDWSKEYIRLYIDGVLY   ~  1GBG 148-166 AFDWQPNSIKWYVDGQLK
    ours 255-267  EYLIDYVRVWYKK        ~  1GBG 202-214 LYAHYDWVRYTKK
    ours 143-150  WTLIDICE             ~  1GBG 103-110 WDEIDIEF (ExDxxE motif,
                                         here degenerate: E->L, E->C)
    ours  44-50   SDEFKGK              ~  1GBG   7-13  FDPFNGY
So residues 13-35 are an N-terminal extension in front of the jellyroll and
are treated as mostly non-contacting.

Model: 16 beta-strands rolled into the canonical jellyroll
    sheet A : 1 16  3 14  5 12  7 10
    sheet B : 2 15  4 13  6 11  8  9
In-sheet neighbours are antiparallel H-bonded ladders (both faces give
side-chain contacts); strands k and k+1 lie in opposite sheets stacked
face to face across the sandwich (core-facing residues contact).
Registers are set by centring one strand on the other (+-2 hedging).
Scores are heuristic ranks, not probabilities.
"""

SEQ = ("MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPNNPKWKGRQPTFFAKENTT"
       "FEDGCCVMRTYKPEAGSLPEGYTHTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNERNWWTLIDICENCPGNP"
       "ANRHDLNSNVHVFKAPADKGDIKKHINFPAKYYIPFELQKDFHVWGLDWSKEYIRLYIDGVLYREIENKYWHQPLRIN"
       "LNNESNKWFGALPDDNNMDSEYLIDYVRVWYKK")
L = len(SEQ)
NPAIRS = 507
assert L == 267

def aa(i):                      # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- strands ---
# (start, end, confidence)
STRANDS = {
    1:  (36, 44, 0.70),
    2:  (51, 58, 0.80),
    3:  (69, 76, 0.80),
    4:  (82, 89, 0.85),
    5:  (104, 113, 0.70),
    6:  (117, 124, 0.85),
    7:  (129, 137, 0.95),
    8:  (143, 151, 0.95),
    9:  (163, 170, 0.80),
    10: (185, 191, 0.60),
    11: (193, 200, 0.80),
    12: (203, 216, 0.90),
    13: (217, 224, 0.85),
    14: (230, 237, 0.80),
    15: (241, 247, 0.80),
    16: (255, 265, 0.95),
}

SHEET_A = [1, 16, 3, 14, 5, 12, 7, 10]
SHEET_B = [2, 15, 4, 13, 6, 11, 8, 9]

IN_SHEET = [(SHEET_A[k], SHEET_A[k + 1]) for k in range(len(SHEET_A) - 1)] + \
           [(SHEET_B[k], SHEET_B[k + 1]) for k in range(len(SHEET_B) - 1)]
# strands k and k+1 face each other across the sandwich
CROSS = [(k, k + 1) for k in range(1, 16)
         if (k in SHEET_A) != (k + 1 in SHEET_A)]

# ------------------------------------------------------------ propensities --
# how readily a residue makes a side-chain contact
PROP = {'W': 1.00, 'F': 1.00, 'Y': 1.00, 'L': 0.95, 'I': 0.95, 'M': 0.95,
        'V': 0.88, 'R': 0.85, 'K': 0.80, 'E': 0.78, 'Q': 0.80, 'N': 0.72,
        'D': 0.70, 'H': 0.88, 'C': 0.85, 'T': 0.55, 'S': 0.50, 'A': 0.45,
        'P': 0.45, 'G': 0.08}

def prop(i):
    return PROP.get(aa(i), 0.6)

def edge(i, s, e):
    """central residues of a strand are more reliably registered"""
    c = (s + e) / 2.0
    half = max(1.0, (e - s) / 2.0)
    return 1.0 - 0.35 * (abs(i - c) / half)

# register offset weighting (antiparallel ladder: i+j = c for same-face pairs)
def regw(d, in_sheet):
    d = int(d)
    if d % 2 == 0:
        base = {0: 1.00, 2: 0.80, -2: 0.80, 4: 0.45, -4: 0.45}.get(d, 0.0)
    else:
        base = {1: 0.42, -1: 0.42, 3: 0.28, -3: 0.28}.get(d, 0.0)
    return base if in_sheet else base * 0.80

pairs = {}

def add(i, j, s):
    if j - i < 6:
        return
    if i > j:
        i, j = j, i
    if s > pairs.get((i, j), 0.0):
        pairs[(i, j)] = s

def ladder(a, b, in_sheet, scale):
    sa, ea, ca_ = STRANDS[a]
    sb, eb, cb_ = STRANDS[b]
    c = (sa + ea) / 2.0 + (sb + eb) / 2.0      # antiparallel, centred
    conf = ca_ * cb_
    for i in range(sa, ea + 1):
        for j in range(sb, eb + 1):
            w = regw(i + j - c, in_sheet)
            if w <= 0:
                continue
            s = (scale * conf * w * prop(i) * prop(j)
                 * edge(i, sa, ea) * edge(j, sb, eb))
            add(i, j, s)

for a, b in IN_SHEET:
    ladder(a, b, True, 1.00)
for a, b in CROSS:
    ladder(a, b, False, 0.82)

# --------------------------------------------------- long-range extras ------
# possible disulfides / Cys clustering: C83 C84 C149 C152
for i in (83, 84):
    for j in (149, 152):
        add(i, j, 0.52)

# the two long insertions relative to the lichenase core (152-162, 171-184)
# sit at the same end of the sandwich and are likely to touch each other
for i in range(153, 163):
    for j in range(172, 185):
        s = 0.17 * prop(i) * prop(j)
        add(i, j, s)
# and to fold back onto the neighbouring strands 9 / 10
for i in range(153, 162):
    for j in range(163, 171):
        add(i, j, 0.14 * prop(i) * prop(j))
for i in range(174, 185):
    for j in range(185, 192):
        add(i, j, 0.13 * prop(i) * prop(j))

# loop-local contacts (turns) in the folded core, low weight
for i in range(36, 256):
    for d in (6, 7, 8, 9):
        j = i + d
        if j > 267:
            continue
        s = 0.10 * prop(i) * prop(j) * (1.0 if d in (6, 7) else 0.85)
        add(i, j, s)

# N-terminal extension 13-35: assumed largely disordered -> only a thin
# set of local contacts at the very bottom of the ranking
for i in range(13, 30):
    for d in (6, 7, 8):
        j = i + d
        add(i, j, 0.02 * prop(i) * prop(j))

# about three quarters of real side-chain contacts are |i-j| >= 24, so
# mildly favour long-range pairs in the final ranking
def sepw(i, j):
    d = j - i
    if d >= 24:
        return 1.00
    if d >= 12:
        return 0.90
    return 0.74

pairs = {k: v * sepw(*k) for k, v in pairs.items()}
ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:NPAIRS]

import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_4da4f5_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))
print(len(ranked), "pairs ->", out)
