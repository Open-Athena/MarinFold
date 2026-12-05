#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_d37529 (L = 165).

Approach (sequence-only, no databases / no structure tools):

1.  Burial / periodicity analysis.  The sequence has essentially no
    amphipathic-helix (3.6-residue) periodicity anywhere, but many
    segments with a clean 2-residue alternation of large hydrophobics
    (e.g. 51-64 even positions L54/F56/L58/I62/F64, 69-89 odd positions
    I71/M73/V75/V79/Y81/V83/F85/L87, 140-149 odd positions
    I143/I145/L147/F149).  => all-beta, two-layer beta-sandwich.

2.  Strands (from the alternation + turn signals G/N/D/S/P):
        S1   2-8     DFALPINF        core face = even (F2,L4,I6,F8)
        S2   11-17   DIEYTTG         core face = even (I12,Y14,T16)
        S3   21-27   VPFEVVT         core face = odd  (V21,F23,V25)
        S4   34-39   INATDT          (weak, loop hairpin)
        S5   42-47   GKVTNQ          (weak, loop hairpin)
        S6   51-64   YEALTFLLDEAIDF  core face = even (L54,F56,L58,I62,F64)
        S7a  69-77   KTITMKVYS       core face = odd  (I71,M73,V75)
        S7b  81-89   YQVLFKLET       core face = odd  (Y81,V83,F85,L87)
        S8   98-104  EVEVSHS         core face = odd  (V99,V101,H103)
        S9   108-117 WEELSFNFNN      core face = odd  (L111,F113,F115)
        S10  120-124 NSFVQ           core face = even (N120,F122,Q124)
        S11  140-149 YDEISIFLDF      core face = odd  (I143,I145,L147,F149)
        S12  156-163 DFYIDDIE        core face = odd  (F157,I159)

3.  Registers fixed by tight turns + hydrophobic-face matching
    (i+j = const for antiparallel ladders):
        S1/S2   i+j=20   (turn 9-10)   F8-I12, I6-Y14, L4-T16
        S2/S3   i+j=37   (turn 18-20)  T16-V21, Y14-F23, I12-V25
        S6/S7a  i+j=133  (turn 65-68 SGSN) I62-I71, L58-V75, L54-V79, D59-K74
        S7a/S7b i+j=158  (turn 78-80 EVA)  I71-L87, M73-F85, V75-V83
        S8/S9   i+j=212  (turn 105-107 GNG) V101-L111, V99-F113  [W108 left
                                        on the solvent face - exposed aromatic]
        S9/S10  i+j=237  (turn 118-119) F115-F122
        S11/S12 i+j=306  (loop 150-155) F149-F157, L147-I159
        S1/S12  i+j=165                 F8-F157, I6-I159
        S7b/S8  i+j=188                 L87-V101

4.  Topology assumed (Model B):
        sheet I  : S3 - S2 - S1 - S12 - S11     (N- and C-terminal halves)
        sheet II : S6 - S7a - S7b - S8 - S9 - S10  (central segment)
    i.e. a beta-sandwich whose two sheets are joined by exactly two
    cross-overs, the long loop 28-50 (S3 -> S6) and the loop 125-139
    (S10 -> S11).  Sheets stacked S3/S6, S2/S7a, S1/S7b, S12/S8, S11/S9.

5.  Cross-sheet (core-packing) pairs are listed explicitly below from the
    facing-strand assignment, matched by position along the strands.

Scores written to the file are heuristic ranks (higher = more confident),
NOT calibrated probabilities.
"""

import os

SEQ = ("DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKT"
       "ITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQY"
       "DEISIFLDFAGFTAGDFYIDDIEQN")
L = len(SEQ)
assert L == 165, L
N_OUT = 314
OUTDIR = os.path.dirname(os.path.abspath(__file__))


def aa(i):            # 1-based
    return SEQ[i - 1]


# ----------------------------------------------------------------------
# residue-type weighting: how likely a residue is to make a side-chain contact
# ----------------------------------------------------------------------
SIZE = {'G': 0.12, 'A': 0.55, 'S': 0.60, 'P': 0.50, 'T': 0.70, 'C': 0.90,
        'V': 0.95, 'N': 0.85, 'D': 0.88, 'I': 1.00, 'L': 1.00, 'M': 1.00,
        'E': 0.95, 'Q': 0.95, 'K': 0.92, 'R': 1.00, 'H': 1.00, 'F': 1.10,
        'Y': 1.10, 'W': 1.10}
HPHOB = set("FILMVWYC")
POS = set("KR")
NEG = set("DE")


def type_factor(i, j):
    a, b = aa(i), aa(j)
    f = (SIZE[a] * SIZE[b]) ** 0.5
    if a in HPHOB and b in HPHOB:
        f *= 1.18
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.12
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.90
    if a == 'G' or b == 'G':
        f *= 0.35
    return f


# ----------------------------------------------------------------------
# 1. antiparallel beta ladders:  (range1, range2, i+j, base weight)
# ----------------------------------------------------------------------
LADDERS = [
    ((2, 8),    (11, 18),  20,  0.90),   # S1/S2  hairpin, turn 9-10
    ((10, 17),  (21, 28),  37,  0.88),   # S2/S3  hairpin, turn 18-20
    ((51, 64),  (69, 82), 133,  0.84),   # S6/S7a hairpin, turn 65-68
    ((69, 77),  (81, 89), 158,  0.84),   # S7a/S7b hairpin, turn 78-80
    ((95, 104), (108, 117), 212, 0.92),  # S8/S9  hairpin, turn 105-107
    ((112, 117), (120, 125), 237, 0.66),  # S9/S10 hairpin, turn 118-119
    ((140, 149), (156, 165), 306, 0.74),  # S11/S12 hairpin, loop 150-155
    ((2, 8),    (157, 163), 165, 0.70),  # S1/S12  (N-term vs C-term strand)
    ((83, 89),  (98, 104), 188,  0.56),  # S7b/S8
    ((34, 40),  (41, 47),   81,  0.30),  # S4/S5 weak loop hairpin
]

# alternative registers (lower weight hedges)
ALT_LADDERS = [
    ((140, 149), (156, 165), 305, 0.33),
    ((140, 149), (156, 165), 307, 0.29),
    ((140, 149), (156, 165), 304, 0.24),
    ((2, 8),    (157, 163), 163, 0.26),
    ((2, 8),    (157, 163), 167, 0.22),
    ((112, 117), (120, 125), 239, 0.26),
    ((83, 89),  (98, 104), 186,  0.24),
    ((51, 64),  (69, 82),  131,  0.22),
    ((51, 64),  (69, 82),  135,  0.22),
    ((69, 77),  (81, 89),  160,  0.21),
    ((95, 104), (108, 117), 214, 0.21),
    ((95, 104), (108, 117), 210, 0.21),
    ((2, 8),    (11, 18),   22,  0.20),
    ((10, 17),  (21, 28),   39,  0.20),
]

# ----------------------------------------------------------------------
# 2. cross-sheet core packing (sheet I core face  x  sheet II core face)
#    facing strands: S1~S7b, S2~S7a, S3~S6, S12~S8, S11~S9, S11~S10
# ----------------------------------------------------------------------
CROSS = [
    # S1 (F2,L4,I6,F8) over S7b (Y81,V83,F85,L87,T89)
    ((2, 81), 0.62), ((4, 83), 0.62), ((6, 85), 0.64), ((8, 87), 0.62),
    ((2, 83), 0.46), ((4, 85), 0.47), ((6, 87), 0.47), ((4, 81), 0.43),
    ((6, 83), 0.45), ((8, 85), 0.47), ((8, 89), 0.33), ((6, 89), 0.26),
    ((2, 85), 0.25), ((8, 83), 0.25),
    # S2 (I12,Y14,T16) over S7a (K69,I71,M73,V75,S77)
    ((12, 71), 0.58), ((14, 73), 0.56), ((16, 75), 0.48),
    ((12, 73), 0.43), ((14, 71), 0.44), ((14, 75), 0.42), ((16, 73), 0.38),
    ((12, 69), 0.30), ((16, 77), 0.26), ((12, 75), 0.26),
    # S3 (V21,F23,V25,T27) over S6 (L54,F56,L58,E60,I62,F64)
    ((21, 58), 0.52), ((23, 60), 0.42), ((25, 62), 0.52), ((27, 64), 0.42),
    ((21, 56), 0.45), ((23, 58), 0.50), ((25, 60), 0.38), ((23, 62), 0.46),
    ((25, 64), 0.42), ((27, 62), 0.34), ((21, 54), 0.30), ((23, 56), 0.34),
    ((25, 58), 0.30), ((27, 60), 0.24),
    # S3 diagonal onto S7a
    ((21, 75), 0.40), ((23, 73), 0.40), ((25, 71), 0.40), ((23, 75), 0.30),
    ((25, 73), 0.30), ((21, 77), 0.22),
    # S2 diagonal onto S6
    ((12, 62), 0.34), ((14, 60), 0.26), ((16, 58), 0.30), ((12, 64), 0.30),
    ((14, 62), 0.32),
    # S12 (F157,I159,D161,E163) over S8 (V99,V101,H103)
    ((157, 101), 0.50), ((159, 103), 0.44), ((157, 99), 0.40),
    ((159, 101), 0.44), ((161, 103), 0.32), ((157, 103), 0.30),
    ((163, 103), 0.22),
    # S12 diagonal onto S7b
    ((157, 87), 0.32), ((157, 89), 0.28), ((159, 87), 0.28), ((155, 89), 0.20),
    # S1 diagonal onto S8
    ((8, 99), 0.28), ((6, 99), 0.24), ((8, 101), 0.24),
    # S11 (I143,I145,L147,F149) over S9 (L111,F113,F115)
    ((149, 111), 0.48), ((147, 113), 0.48), ((145, 115), 0.44),
    ((149, 113), 0.46), ((147, 111), 0.44), ((145, 113), 0.42),
    ((147, 115), 0.42), ((143, 111), 0.34), ((149, 115), 0.36),
    ((143, 113), 0.30), ((145, 111), 0.34), ((141, 111), 0.22),
    # S11 over S10 (F122) and the S9/S10 edge
    ((143, 122), 0.34), ((145, 122), 0.36), ((141, 122), 0.26),
    ((147, 122), 0.28), ((143, 124), 0.22), ((145, 124), 0.22),
    # S12 edge vs S9/S10 region
    ((157, 115), 0.24), ((159, 113), 0.22),
]

# ----------------------------------------------------------------------
# 3. loop / terminal packing
# ----------------------------------------------------------------------
LOOPS = [
    # loop 150-155 (AGFTAG): F152 packs back into the S11/S12 corner & core
    ((152, 143), 0.30), ((152, 145), 0.32), ((152, 147), 0.28),
    ((152, 159), 0.28), ((152, 157), 0.26), ((152, 161), 0.22),
    ((152, 8), 0.24), ((152, 6), 0.22), ((152, 2), 0.18), ((152, 4), 0.20),
    ((153, 157), 0.18), ((154, 159), 0.16),
    # loop 125-139 (GDDANNGQPFVPTG): F134/V135 pack on the S10/S11 edge
    ((134, 145), 0.28), ((134, 147), 0.26), ((135, 143), 0.24),
    ((134, 122), 0.26), ((135, 122), 0.24), ((134, 149), 0.22),
    ((134, 141), 0.22), ((135, 145), 0.22), ((132, 122), 0.16),
    ((137, 141), 0.16), ((139, 143), 0.16), ((134, 124), 0.18),
    ((127, 119), 0.26), ((126, 119), 0.26), ((130, 122), 0.16),
    # loop 90-97 (MNGERANE) caps the S7b/S8 corner
    ((91, 87), 0.26), ((91, 99), 0.24), ((91, 85), 0.22), ((95, 117), 0.24),
    ((94, 119), 0.18), ((91, 101), 0.18), ((96, 115), 0.18),
    # loop 28-50: polar excursion packing along the S3/S6 edge
    ((34, 56), 0.22), ((34, 54), 0.22), ((41, 58), 0.20), ((44, 56), 0.18),
    ((34, 21), 0.20), ((41, 23), 0.18), ((44, 54), 0.16), ((34, 51), 0.18),
    ((44, 51), 0.16), ((41, 53), 0.16), ((30, 40), 0.18), ((34, 41), 0.18),
    ((36, 44), 0.16), ((37, 44), 0.18), ((35, 46), 0.14), ((34, 44), 0.16),
    ((28, 21), 0.16), ((29, 23), 0.14), ((38, 43), 0.14), ((30, 43), 0.16),
    # exposed W108 / surface polar pairs
    ((108, 122), 0.22), ((108, 120), 0.18), ((108, 126), 0.14),
    ((119, 126), 0.22), ((119, 127), 0.22),
    ((1, 157), 0.18), ((1, 8), 0.0),   # (second one filtered: |i-j|<6 kept out)
    ((165, 157), 0.0),
]


def ladder_pairs(r1, r2, s, w, factor=1.0):
    out = []
    for i in range(r1[0], r1[1] + 1):
        j = s - i
        if r2[0] <= j <= r2[1] and j - i >= 6:
            out.append(((i, j), w * factor))
        elif r2[0] <= j <= r2[1] and i - j >= 6:
            out.append(((j, i), w * factor))
    return out


scored = {}


def sep_prior(d):
    # ~3/4 of true side-chain contacts have |i-j| >= 24, so the deep tail of
    # the list is better spent on long-range pairs than on more local ones
    if d < 12:
        return 0.82
    if d < 24:
        return 0.92
    return 1.15


def add(p, sc):
    i, j = min(p), max(p)
    if j - i < 6 or i < 1 or j > L:
        return
    s = sc * type_factor(i, j) * sep_prior(j - i)
    if s <= 0:
        return
    if scored.get((i, j), 0.0) < s:
        scored[(i, j)] = s


# main ladders (both faces of each ladder are generated)
for r1, r2, s, w in LADDERS:
    for p, sc in ladder_pairs(r1, r2, s, w):
        add(p, sc)
# cross-rung "diagonal" neighbours of the strong ladders (i, j+-2)
for r1, r2, s, w in LADDERS:
    if w < 0.6:
        continue
    for p, sc in ladder_pairs(r1, r2, s, w):
        i, j = p
        for dj in (-2, 2):
            add((i, j + dj), sc * 0.34)
# alternative registers
for r1, r2, s, w in ALT_LADDERS:
    for p, sc in ladder_pairs(r1, r2, s, w):
        add(p, sc)
# cross-sheet core packing
for p, sc in CROSS:
    add(p, sc)
# loops
for p, sc in LOOPS:
    add(p, sc)

# ----------------------------------------------------------------------
# generic filler: long-range pairs between core-face hydrophobics of
# strands that face each other in the sandwich, to reach N_OUT lines
# ----------------------------------------------------------------------
SHEET_I = {'S1': [2, 4, 6, 8], 'S2': [12, 14, 16], 'S3': [21, 23, 25, 27],
           'S12': [157, 159, 161, 163], 'S11': [141, 143, 145, 147, 149]}
SHEET_II = {'S6': [52, 54, 56, 58, 60, 62, 64], 'S7a': [69, 71, 73, 75, 77],
            'S7b': [81, 83, 85, 87, 89], 'S8': [99, 101, 103],
            'S9': [109, 111, 113, 115, 117], 'S10': [120, 122, 124]}
FACING = {('S1', 'S7b'): 0.24, ('S1', 'S7a'): 0.17, ('S1', 'S8'): 0.17,
          ('S2', 'S7a'): 0.23, ('S2', 'S7b'): 0.17, ('S2', 'S6'): 0.18,
          ('S3', 'S6'): 0.23, ('S3', 'S7a'): 0.18,
          ('S12', 'S8'): 0.22, ('S12', 'S7b'): 0.16, ('S12', 'S9'): 0.15,
          ('S11', 'S9'): 0.22, ('S11', 'S10'): 0.18, ('S11', 'S8'): 0.13,
          ('S1', 'S9'): 0.10, ('S2', 'S8'): 0.10, ('S12', 'S10'): 0.10}
for (a, b), w in FACING.items():
    for i in SHEET_I[a]:
        for j in SHEET_II[b]:
            add((i, j), w)
# sheet-internal next-nearest-neighbour strands (one strand apart, same sheet)
NEXT_NEAREST = [(('S3',), ('S1',), 0.10), (('S2',), ('S12',), 0.10),
                (('S1',), ('S11',), 0.12)]
for (a,), (b,), w in NEXT_NEAREST:
    for i in SHEET_I[a]:
        for j in SHEET_I[b]:
            add((i, j), w)

ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:N_OUT]
assert len(ranked) == N_OUT, len(ranked)

path = os.path.join(OUTDIR, "protein_d37529_contacts.txt")
with open(path, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.3f\n" % (i, j, s))

seps = [j - i for (i, j), _ in ranked]
print("wrote", path, len(ranked), "pairs")
print("|i-j|>=24 : %.2f ; >=12: %.2f ; median %d" %
      (sum(1 for d in seps if d >= 24) / len(seps),
       sum(1 for d in seps if d >= 12) / len(seps),
       sorted(seps)[len(seps) // 2]))
print("top 20:", [(i, j) for (i, j), _ in ranked[:20]])
