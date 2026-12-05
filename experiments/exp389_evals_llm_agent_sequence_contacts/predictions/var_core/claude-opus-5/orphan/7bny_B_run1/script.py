#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_36765b (140 aa) from sequence alone.

Method
------
1. Burial / periodicity analysis (Kyte-Doolittle + a burial-propensity scale,
   7-residue windows, beta (180 deg) and helix (100 deg) moments) to locate
   extended segments and to decide which face of each segment is buried.
2. Manual assignment of beta strands and of the core-facing parity of each.
3. A two-sheet, all-antiparallel beta-sandwich model (Greek-key-like) whose
   ladder registers were chosen by maximising hydrophobic complementarity
   subject to the "core face pairs with core face" parity constraint.
4. Ladder pairs (both the core face and the solvent face of each ladder) get
   the highest heuristic ranks; cross-sheet (core packing) pairs next;
   loop-hydrophobic packing and surface salt bridges last.

All scores are heuristic ranks, NOT calibrated probabilities.
"""

import os

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATT"
       "PLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDL"
       "LIHDVETN")
L = len(SEQ)
assert L == 140
NPAIRS = 266
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)))

# burial propensity (higher = more often buried)
BUR = {'A': 0.5, 'R': -1.4, 'N': -0.8, 'D': -1.3, 'C': 1.4, 'Q': -0.9,
       'E': -1.4, 'G': 0.0, 'H': 0.1, 'I': 1.8, 'L': 1.6, 'K': -1.8,
       'M': 1.3, 'F': 1.7, 'P': -0.7, 'S': -0.3, 'T': -0.2, 'W': 1.2,
       'Y': 0.7, 'V': 1.6}
# how readily the side chain makes a side-chain contact at all
SIZE = {'G': 0.05, 'A': 0.35, 'S': 0.45, 'T': 0.55, 'C': 0.7, 'P': 0.5,
        'V': 0.85, 'N': 0.8, 'D': 0.85, 'I': 1.0, 'L': 1.0, 'M': 1.0,
        'E': 1.0, 'Q': 1.0, 'K': 1.0, 'R': 1.1, 'H': 0.95, 'F': 1.1,
        'Y': 1.15, 'W': 1.2}


def aa(i):
    """1-based residue type."""
    return SEQ[i - 1]


# ----------------------------------------------------------------------
# 1. secondary structure (1-based, inclusive)
# ----------------------------------------------------------------------
STRANDS = {
    'N':   (4, 9),      # LDVSKT   core face = even
    'S1':  (12, 19),    # TLHILLQF core face = odd   (L13 I15 L17 F19)
    'S2':  (24, 31),    # LEARIFRH core face = even  (L24 A26 I28)
    'S3':  (34, 39),    # LWAETH   (irregular, in the S2->S4 crossover)
    'S4':  (41, 46),    # EVVLRS   core face = even  (V42 L44)
    'S5':  (50, 55),    # QISFLS   core face = odd   (I51 F53)
    'S6':  (61, 66),    # SMDATT   (short, in the long S5->S7 loop)
    'S7':  (73, 81),    # STYQAVLRA core face = odd  (Y75 A77 L79 A81)
    'S8':  (85, 92),    # RVTMDVYH core face = even  (V86 M88 V90)
    'S9':  (95, 100),   # IRPFRL   (irregular loop strand)
    'S10': (102, 110),  # LVQKEWRTC core face = odd  (V103 W107)
    'S11': (113, 121),  # NVFGLYHVF core face = odd  (F115 L117 F121)
    'S12': (128, 137),  # YFSDLLIHDV core face = odd (F129 L133 V137)
}

# sheet A : N - S1 - S2 - S12 - S11      (all antiparallel)
# sheet B : S4 - S5 - S7 - S8 - S10      (all antiparallel)
# the two sheets stack into a sandwich, S2/S4 at one edge, S11/S10 at the other

# ----------------------------------------------------------------------
# 2. antiparallel ladders:  (strandA, strandB, i+j const, weight)
# ----------------------------------------------------------------------
LADDERS = [
    # --- sheet A -------------------------------------------------------
    ('N',  'S1',  21,  0.62),   # hairpin, turn Y10-P11
    ('S1', 'S2',  43,  1.00),   # hairpin, loop N20-H21-R22-G23 ; F19-L24, I15-I28
    ('S1', 'S2',  45,  0.42),   # alternative register (2-residue turn R22-G23)
    ('S2', 'S12', 161, 0.86),   # I28-L133, L24-V137, R30-D131 salt bridge
    ('S11','S12', 254, 1.00),   # hairpin, loop A126-G127-Y128 ; F121-L133, V120-I134
    ('S11','S12', 252, 0.35),   # alternative register
    # --- sheet B -------------------------------------------------------
    ('S4', 'S5',   95, 0.92),   # hairpin, loop R45..Q50 ; V42-F53, L44-I51
    ('S4', 'S5',   97, 0.33),   # alternative register
    ('S5', 'S7',  132, 0.80),   # F53-L79, L54-V78, I51-A81
    ('S5', 'S7',  130, 0.32),   # alternative register
    ('S7', 'S8',  165, 0.88),   # hairpin, turn E82-P83 ; L79-V86, Y75-V90
    ('S7', 'S8',  167, 0.42),   # alternative register (loop E82..R85)
    ('S8', 'S10', 193, 0.78),   # V90-V103, V86-W107
    ('S8', 'S10', 195, 0.30),   # alternative register
]


def ladder_pairs():
    out = []
    for a, b, const, w in LADDERS:
        ia, ja = STRANDS[a]
        ib, jb = STRANDS[b]
        for i in range(ia, ja + 1):
            j = const - i
            if not (ib <= j <= jb):
                continue
            if j - i < 6:
                continue
            # burial / size modulation
            s = w * (0.55 + 0.45 * (SIZE[aa(i)] + SIZE[aa(j)]) / 2.0)
            s *= (1.0 + 0.11 * (BUR[aa(i)] + BUR[aa(j)]))
            out.append((i, j, s, 'ladder:%s-%s' % (a, b)))
            # same-face diagonal neighbours (weaker)
            for d in (-2, 2):
                jj = j + d
                ii = i
                if ib <= jj <= jb and jj - ii >= 6:
                    s2 = 0.33 * w * (0.55 + 0.45 *
                                     (SIZE[aa(ii)] + SIZE[aa(jj)]) / 2.0)
                    s2 *= (1.0 + 0.11 * (BUR[aa(ii)] + BUR[aa(jj)]))
                    out.append((ii, jj, s2, 'diag:%s-%s' % (a, b)))
    return out


# ----------------------------------------------------------------------
# 3. cross-sheet (sandwich core) packing
# ----------------------------------------------------------------------
CORE = {
    'N':   [4, 6, 8],
    'S1':  [13, 15, 17, 19],
    'S2':  [24, 26, 28, 30],
    'S12': [129, 131, 133, 135, 137],
    'S11': [115, 117, 119, 121],
    'S4':  [42, 44, 46],
    'S5':  [51, 53, 55],
    'S7':  [75, 77, 79, 81],
    'S8':  [86, 88, 90, 92],
    'S10': [103, 105, 107, 109],
}

# which sheet-A strand faces which sheet-B strand, and how strongly
FACING = [
    ('S2', 'S4', 0.95), ('S2', 'S5', 0.85), ('S1', 'S4', 0.70),
    ('S1', 'S5', 0.40), ('N', 'S4', 0.35),
    ('S12', 'S5', 0.65), ('S12', 'S7', 0.95), ('S12', 'S8', 0.55),
    ('S11', 'S7', 0.60), ('S11', 'S8', 0.90), ('S11', 'S10', 0.70),
    ('S2', 'S7', 0.30), ('S12', 'S10', 0.30), ('S1', 'S7', 0.20),
]


def cross_pairs():
    out = []
    for a, b, w in FACING:
        for i in CORE[a]:
            for j in CORE[b]:
                lo, hi = min(i, j), max(i, j)
                if hi - lo < 6:
                    continue
                s = 0.62 * w
                s *= (0.4 + 0.6 * (SIZE[aa(lo)] + SIZE[aa(hi)]) / 2.0)
                s *= (1.0 + 0.20 * (BUR[aa(lo)] + BUR[aa(hi)]))
                out.append((lo, hi, s, 'cross:%s-%s' % (a, b)))
    return out


# ----------------------------------------------------------------------
# 4. loop hydrophobics packing onto the sandwich, and aromatic clusters
# ----------------------------------------------------------------------
EXTRA = [
    # W35 (crossover loop S2->S4) buried against the S1/S2/S4 corner
    (35, 42, 0.55), (35, 44, 0.52), (19, 35, 0.50), (28, 35, 0.48),
    (24, 35, 0.44), (35, 53, 0.34), (10, 35, 0.30), (15, 35, 0.28),
    (34, 42, 0.36), (34, 44, 0.34), (29, 34, 0.30),
    # W71 / L68 / M62 in the long S5->S7 loop
    (53, 71, 0.46), (51, 71, 0.42), (71, 79, 0.40), (62, 71, 0.34),
    (68, 71, 0.30), (53, 62, 0.32), (51, 62, 0.28), (62, 79, 0.24),
    (71, 75, 0.0),  # |i-j|<6, dropped automatically
    (68, 75, 0.28), (59, 71, 0.26),
    # I95 / F98 / L100 in the S8->S10 loop
    (90, 98, 0.44), (91, 98, 0.42), (98, 107, 0.40), (95, 103, 0.34),
    (88, 95, 0.36), (98, 102, 0.0), (98, 121, 0.30), (100, 107, 0.0),
    (95, 107, 0.32), (86, 95, 0.30), (98, 115, 0.26), (91, 102, 0.30),
    # aromatic / core clusters across the sandwich
    (115, 121, 0.38), (118, 128, 0.34), (121, 129, 0.34), (115, 129, 0.30),
    (117, 133, 0.32), (119, 128, 0.26), (125, 133, 0.26),
    (19, 129, 0.36), (19, 133, 0.30), (15, 133, 0.26), (17, 137, 0.26),
    (13, 137, 0.24),
    (53, 133, 0.26), (75, 133, 0.28), (79, 129, 0.26),
    (10, 17, 0.34), (10, 19, 0.26), (6, 19, 0.24),
    # N-terminal arm
    (4, 13, 0.30), (6, 17, 0.28),
    # surface salt bridges / polar cross-strand pairs
    (41, 47, 0.30), (41, 49, 0.26), (89, 96, 0.28), (63, 72, 0.22),
    (99, 106, 0.26), (105, 111, 0.24), (104, 112, 0.20), (25, 31, 0.22),
    (84, 89, 0.22), (93, 99, 0.20), (72, 80, 0.20), (56, 63, 0.18),
    (108, 115, 0.22), (85, 108, 0.24), (92, 101, 0.20), (22, 31, 0.20),
    (131, 137, 0.22), (135, 140, 0.18), (122, 131, 0.22), (112, 118, 0.20),
    (5, 10, 0.0), (14, 31, 0.24), (21, 29, 0.22), (76, 89, 0.24),
    (74, 91, 0.26), (87, 106, 0.20), (50, 82, 0.24), (52, 80, 0.22),
]


def extra_pairs():
    out = []
    for i, j, s in EXTRA:
        if j - i < 6 or s <= 0:
            continue
        out.append((i, j, s, 'extra'))
    return out


# ----------------------------------------------------------------------
# 5. generic fallback: buried-buried long-range pairs, to fill the tail
# ----------------------------------------------------------------------
def fallback_pairs():
    out = []
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            bi, bj = BUR[aa(i)], BUR[aa(j)]
            if bi < 0.4 or bj < 0.4:
                continue
            s = 0.06 * (bi * bj) ** 0.5 * (SIZE[aa(i)] * SIZE[aa(j)])
            sep = j - i
            if sep < 12:
                s *= 0.45
            elif sep > 90:
                s *= 0.55
            out.append((i, j, s, 'bg'))
    return out


# ----------------------------------------------------------------------
# assemble
# ----------------------------------------------------------------------
def main():
    best = {}
    for lst in (ladder_pairs(), cross_pairs(), extra_pairs(), fallback_pairs()):
        for i, j, s, tag in lst:
            key = (i, j)
            if key not in best or s > best[key][0]:
                best[key] = (s, tag)
            else:
                # mild reinforcement when several lines of evidence agree
                best[key] = (best[key][0] + 0.25 * s, best[key][1])

    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:NPAIRS]
    path = os.path.join(OUT, 'protein_36765b_contacts.txt')
    with open(path, 'w') as fh:
        for (i, j), (s, tag) in ranked:
            fh.write('%d %d %.4f\n' % (i, j, s))
    print('wrote', path, len(ranked), 'pairs')
    for (i, j), (s, tag) in ranked[:30]:
        print('%3d %3d %s%s %.3f  %s' % (i, j, aa(i), aa(j), s, tag))


if __name__ == '__main__':
    main()
