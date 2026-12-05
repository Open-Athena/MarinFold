#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_91ecfe (113 aa) from sequence alone.

GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR

Reasoning recorded here (no databases, no alignment tools used):

1. Burial / periodicity analysis per segment
   3-13   MARSLIKTDWS  amphipathic HELIX  (buried face M3,A4,L7,I8,W12; polar R5,S6,K9,T10,D11)
   16-21  EYTILG       strand, buried face Y17,I19 ; exposed E16,T18,T20-ish
   22-48  ANHYEEPNTGAAAQFPGTMAEDDGRSP   long loop (G21,P28,G31,P37,G38,G45,P48),
          with Y25, F36, M40 contributing to the core; possible 36/39 PG tight turn
   49-55  YIVRKL R     strand
   61-66  RFYVFT       strand (both faces hydrophobic -> central/buried strand)
   73-76  IIWN         strand, buried face I73,W75
   80-86  EIEIQF       strand, textbook alternation: buried I81,I83,F85 / exposed E80,E82,Q84
   89-95  YLIAVLT      strand, buried Y89,I91,V93 / other face L90,A92,L94 (covered by C-term helix)
   96-110 EFEADSKVFTHFARR  amphipathic HELIX (buried F97,D100-face,V103,F104,F107,A108)

2. Topology assumed: alpha + beta, a strongly curved (cone-like) all-antiparallel
   sheet with spatial strand order  E1(16-21) - E4(49-55) - E5(61-66) - E6(73-76)
   - E7(80-86) - E8(89-95); E4/E5, E5/E6, E6/E7, E7/E8 are hairpin/short-loop
   neighbours, E1 joins the E4 edge after the long 22-48 excursion.
   N-terminal helix packs on the concave face over E1/E4/E5 (W12 central),
   C-terminal helix packs over E8/E1 burying L90/A92/L94 and F97/F104/F107.
   Registers chosen so that the buried faces of neighbouring strands face the
   same side of the sheet:
        E1 /E4 : i+j = 71   (17-54, 19-52, 21-50)
        E4 /E5 : i+j = 116  (55-61, 54-62, 53-63, 52-64, 51-65, 50-66, 49-67)
        E5 /E6 : i+j = 139  (66-73, 65-74, 64-75, 63-76)
        E6 /E7 : i+j = 156  (76-80, 75-81, 74-82, 73-83)
        E7 /E8 : i+j = 174  (85-89, 84-90, 83-91, 82-92, 81-93, 80-94, 79-95)
   Alternative registers (shifted by one) are kept as lower-ranked hedges.

3. Scores are heuristic ranks, not probabilities.
"""

SEQ = ("GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVF"
       "TDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR")
L = len(SEQ)
assert L == 113
NPAIRS = 215
MINSEP = 6


def aa(i):            # 1-based
    return SEQ[i - 1]


# ----------------------------------------------------------------- scoring
SIZE = {'W': 1.00, 'F': 1.00, 'Y': 1.00, 'L': 0.95, 'I': 0.95, 'M': 0.95,
        'V': 0.85, 'R': 0.80, 'K': 0.75, 'E': 0.72, 'Q': 0.72, 'H': 0.80,
        'N': 0.55, 'D': 0.55, 'T': 0.50, 'S': 0.40, 'A': 0.40, 'C': 0.70,
        'P': 0.45, 'G': 0.05}

pairs = {}


def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < MINSEP:
        return
    if not (1 <= i < j <= L):
        return
    if pairs.get((i, j), -1) < s:
        pairs[(i, j)] = s


# ------------------------------------------------- 1. hand-ranked core list
# ordered best-first; these get scores 1.000 .. decreasing
MANUAL = [
    # --- beta ladder, cross-strand direct pairs (buried faces first) -------
    (83, 91), (75, 81), (73, 83), (81, 93), (54, 62), (64, 75), (65, 74),
    (52, 64), (66, 73), (17, 54), (51, 65), (50, 66), (53, 63), (84, 90),
    (80, 94), (19, 52), (74, 82), (12, 19), (20, 51), (63, 76),
    # --- first helix/sheet + hairpin diagonals ----------------------------
    (90, 97), (94, 104), (55, 61), (73, 81), (75, 83), (81, 91), (83, 93),
    (49, 67), (82, 92), (16, 55), (12, 50), (8, 19), (90, 104), (55, 67),
    (18, 53), (89, 104), (91, 97), (64, 73), (62, 75), (52, 62), (50, 64),
    (17, 52), (19, 50), (79, 95), (7, 17), (8, 50), (85, 91), (83, 89),
    (36, 49), (12, 25), (40, 50), (94, 107), (89, 97), (12, 36), (66, 75),
    (54, 64), (51, 63), (53, 65), (7, 54), (61, 67), (87, 96), (21, 50),
    (92, 104), (8, 36), (25, 49), (74, 80), (76, 82), (52, 66), (49, 65),
    (18, 51), (20, 53), (16, 53), (85, 97), (88, 98), (87, 98), (36, 51),
    (25, 40), (40, 52), (4, 54), (8, 52), (7, 62), (19, 54), (21, 52),
    # --- hedge: alternative E7/E8 register (85-88) -------------------------
    (83, 90), (81, 92), (79, 94), (85, 92),
    # --- cone closure (E1/E4 edge approaching E7/E8 edge) -----------------
    (17, 89), (19, 91), (17, 85), (50, 89), (19, 93), (54, 91),
    # --- C-terminal helix against N-terminal helix / E1 -------------------
    (12, 107), (20, 104), (12, 104), (75, 104), (8, 107), (17, 107),
    (93, 104), (91, 104), (93, 107), (85, 104),
    # --- long loop packing ------------------------------------------------
    (12, 20), (7, 20), (4, 50), (25, 36), (24, 36), (30, 36), (34, 40),
    (33, 40), (29, 36), (11, 25), (8, 25), (12, 24), (4, 17), (3, 62),
    # --- surface salt bridges / polar cross-strand ------------------------
    (9, 16), (26, 46), (27, 46), (44, 60), (42, 53), (43, 55), (68, 79),
    (80, 110), (79, 109), (70, 81), (71, 83), (96, 102), (95, 102),
    (86, 92), (84, 92), (82, 94),
]

for rank, (i, j) in enumerate(MANUAL):
    add(i, j, 1.000 - 0.0015 * rank)

# ------------------------------------------- 2. block-generated filler list
H1 = [3, 4, 7, 8, 11, 12]                  # buried face of N-terminal helix
H2 = [97, 100, 101, 103, 104, 107, 108]    # buried face of C-terminal helix
E1c, E1x = [17, 19, 21], [16, 18, 20]
E4c, E4x = [50, 52, 54], [49, 51, 53, 55]
E5c, E5x = [62, 64, 66], [61, 63, 65]
E6c, E6x = [73, 75], [74, 76]
E7c, E7x = [81, 83, 85], [80, 82, 84]
E8c, E8x = [89, 91, 93, 95], [90, 92, 94]
LP1 = [23, 24, 25, 26, 27]                 # 22-31 loop
LP2 = [32, 33, 34, 35, 36, 39, 40, 41]     # 32-44 loop (F36, M40 buried)
TAIL = [109, 110, 111, 112, 113]

BLOCKS = [
    (H1, E1c, 0.46), (H1, E4c, 0.42), (H1, E5c, 0.30), (H1, LP2, 0.36),
    (H1, LP1, 0.30), (H1, H2, 0.30), (H1, E1x, 0.22),
    (H2, E8x, 0.44), (H2, E8c, 0.36), (H2, E7c, 0.28), (H2, E1x, 0.26),
    (H2, E1c, 0.22), (H2, E6c, 0.22),
    (LP2, E4x, 0.34), (LP2, E4c, 0.26), (LP1, E4x, 0.24), (LP1, LP2, 0.28),
    (E1c, E8c, 0.26), (E1c, E7c, 0.22), (E1x, E8x, 0.18),
    (TAIL, E7x, 0.20), (TAIL, E8x, 0.18),
]

for A, B, w in BLOCKS:
    for i in A:
        for j in B:
            if abs(i - j) < MINSEP:
                continue
            s = w * (SIZE[aa(i)] + SIZE[aa(j)]) / 2.0
            add(i, j, s)

# salt-bridge / H-bond filler on the surface
ACID = [i for i in range(1, L + 1) if aa(i) in 'DE']
BASE = [i for i in range(1, L + 1) if aa(i) in 'KRH']
for i in ACID:
    for j in BASE:
        if MINSEP <= abs(i - j) <= 22:
            add(i, j, 0.17 - 0.002 * abs(i - j))

# ------------------------------------------------------------------ output
ranked = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:NPAIRS]
assert len(ranked) == NPAIRS, len(ranked)

with open("protein_91ecfe_contacts.txt", "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))

print("wrote %d pairs" % len(ranked))
