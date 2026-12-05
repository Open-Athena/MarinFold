#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_7469ad (L = 221) from sequence alone.

Recognition / reasoning (from memory of the fold family, no database lookups):
  * "GGIGITPF" (113-120)  -> GxGxxP dinucleotide-binding motif of the
    ferredoxin-NADP+ reductase (FNR) / flavodoxin reductase (FprA, Fpr) family.
  * "ATVYMCGP" (186-193)  -> the conserved C-terminal "CGxxxM" strand of the
    same family (plant FNR: ...YVCGPPPM...).
  * "DRAYGH" (93-98)      -> the RxY(S) FAD-pyrophosphate-binding motif of the
    N-terminal FAD-binding (split beta-barrel, "FAD_binding_6") domain.
  * C-terminal aromatic tail "...EGWKFK" -> the family's C-terminal aromatic
    that stacks on the flavin isoalloxazine between the two domains.
So: two-domain FNR-like oxidoreductase.
  Domain 1 (1-107): antiparallel beta-barrel, FAD binding.
  Domain 2 (108-221): Rossmann NAD(P)-binding domain, parallel sheet 3-2-1-4-5
                      plus an antiparallel edge strand 3' (174-179).

Scores below are heuristic confidence ranks, NOT calibrated probabilities.
"""

import os

SEQ = ("QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFESAPHPFSISGGHGQTLYFTVKT"
       "SGDHTKNIYDNLQAGSKVTLDRAYGHMIIEEGRENQVWIAGGIGITPFISYIREHPILDKQVHFYYSFRGD"
       "ENAVYLDLLRNYAQKNPNFELHLIDSTKDGYLNFEQKEVPEHATVYMCGPISMMKALAKQIKKQNPKTELI"
       "YEGWKFK")
L = len(SEQ)
NPAIRS = 420
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_7469ad_contacts.txt")

# ---------------------------------------------------------------- residue wts
# propensity of a residue type to make a *side-chain* contact
W = {'G': 0.20, 'A': 0.55, 'S': 0.60, 'T': 0.65, 'P': 0.60, 'C': 0.95,
     'V': 1.00, 'I': 1.10, 'L': 1.10, 'M': 1.10, 'F': 1.15, 'Y': 1.15,
     'W': 1.20, 'K': 1.00, 'R': 1.05, 'E': 0.95, 'Q': 0.95, 'N': 0.80,
     'D': 0.80, 'H': 1.00}

def aa(i):
    return SEQ[i - 1]

def wfac(i, j):
    return (W[aa(i)] * W[aa(j)]) ** 0.5

pairs = {}

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    s = s * wfac(i, j)
    if pairs.get((i, j), 0.0) < s:
        pairs[(i, j)] = s

def anti(i0, j0, n, s, decay=0.0):
    """antiparallel ladder: (i0,j0), (i0+1,j0-1), ..."""
    for k in range(n):
        add(i0 + k, j0 - k, s - decay * k)

def para(i0, j0, n, s, decay=0.0):
    """parallel ladder: (i0,j0), (i0+1,j0+1), ..."""
    for k in range(n):
        add(i0 + k, j0 + k, s - decay * k)

# ===========================================================================
# DOMAIN 1 : FAD-binding antiparallel beta-barrel (res 1-107)
#   A1 2-8   A2 11-18  A3 23-30  A4 38-46  A5 65-72  A6 88-94  A7 98-104
#   barrel order A1-A2-A3-A4-A5-A6-A7-A1 (all antiparallel)
#   interior ("up") face: 3,5,7 | 12,14,16,18 | 24,26,28,30 | 39,41,43,45
#                         | 66,68,70,72 | 88,90,92,94 | 98,100,102,104
# ===========================================================================
anti(2, 17, 7, 0.78)              # A1-A2 hairpin  (turn G9-K10)
anti(11, 31, 8, 0.80)             # A2-A3          (turn 19-22)
anti(23, 46, 8, 0.82)             # A3-A4          (turn/loop 31-37)
anti(39, 72, 8, 0.80)             # A4-A5          (FAD loop 47-64)
anti(66, 94, 7, 0.82)             # A5-A6          (loop 73-87)
anti(88, 104, 7, 0.76)            # A6-A7 hairpin  (turn A95-Y96-G97)
anti(2, 103, 6, 0.62)             # A7-A1 barrel closure (long range)

# register hedges (shift by one rung) at reduced weight
anti(2, 18, 7, 0.34)
anti(23, 45, 7, 0.36)
anti(39, 71, 7, 0.36)
anti(66, 93, 6, 0.36)
anti(2, 102, 6, 0.28)

# FAD-binding loop 47-64 packing on the barrel mouth (hairpin-like, 60-64 turn)
for (i, j, s) in [(56, 68, 0.52), (58, 66, 0.50), (57, 67, 0.42),
                  (55, 69, 0.34), (59, 65, 0.34), (56, 67, 0.38),
                  (58, 68, 0.36), (49, 68, 0.32), (49, 41, 0.30),
                  (56, 41, 0.30), (62, 67, 0.26)]:
    add(i, j, s)

# loop/helix 73-87 (I80,Y81,L84) packing back on the barrel wall
for (i, j, s) in [(80, 92, 0.38), (81, 90, 0.36), (84, 90, 0.32),
                  (80, 70, 0.30), (81, 68, 0.28), (77, 88, 0.24),
                  (80, 88, 0.26), (84, 92, 0.26), (79, 90, 0.22)]:
    add(i, j, s)

# aromatic cluster lining the FAD site at the barrel C-terminal mouth
for (i, j, s) in [(32, 56, 0.34), (34, 56, 0.32), (32, 67, 0.30),
                  (34, 67, 0.30), (5, 32, 0.26), (7, 34, 0.26),
                  (32, 45, 0.28), (34, 45, 0.26), (41, 56, 0.28)]:
    add(i, j, s)

# ===========================================================================
# DOMAIN 2 : Rossmann NAD(P)-binding domain (108-221)
#   b1 108-113   aA 120-128   b2 134-139   aB 146-159   b3 162-167
#   b3' 174-179  b4 186-191   aC 195-208   b5 211-216   tail 217-221
#   sheet order 3'-3-2-1-4-5 ; 3,2,1,4,5 parallel, 3' antiparallel to 3
#   "up" (core) face: 110,112 | 134,136,138 | 162,164,166 | 186,188,190 |
#                     211,213,215 | 175,177,179   -> packed by aA and aC
#   "down" face: 109,111,113 | 135,137,139 | 163,165,167 | 187,189,191 |
#                212,214,216 -> aB + cofactor site + FAD domain
# ===========================================================================
para(108, 134, 6, 0.95)           # b1-b2
para(134, 162, 6, 0.93)           # b2-b3
para(108, 186, 6, 0.94)           # b1-b4   (very long range, core)
para(186, 211, 6, 0.92)           # b4-b5
anti(162, 179, 6, 0.80)           # b3-b3' edge hairpin

# parallel-sheet neighbour offsets (same face, +/- one rung)
para(108, 135, 5, 0.52)
para(109, 134, 5, 0.52)
para(134, 163, 5, 0.50)
para(135, 162, 5, 0.50)
para(108, 187, 5, 0.52)
para(109, 186, 5, 0.52)
para(186, 212, 5, 0.50)
para(187, 211, 5, 0.50)

# -------- helix aA (120-128) on the "up" core face, over b1/b2 (and b4 edge)
for (i, j, s) in [(110, 120, 0.76), (110, 121, 0.66), (112, 120, 0.56),
                  (112, 121, 0.54), (110, 124, 0.56), (112, 124, 0.52),
                  (124, 136, 0.64), (121, 136, 0.58), (124, 134, 0.56),
                  (127, 134, 0.46), (128, 136, 0.42), (123, 138, 0.44),
                  (120, 188, 0.46), (120, 190, 0.44), (121, 190, 0.40),
                  (124, 138, 0.42), (117, 136, 0.34), (115, 110, 0.34),
                  (120, 136, 0.40), (111, 120, 0.38)]:
    add(i, j, s)

# -------- helix aB (146-159) on the "down" face, over b2/b3
for (i, j, s) in [(139, 148, 0.62), (137, 148, 0.62), (137, 147, 0.54),
                  (148, 167, 0.64), (151, 167, 0.62), (151, 165, 0.58),
                  (152, 165, 0.52), (152, 163, 0.50), (155, 163, 0.54),
                  (155, 162, 0.56), (135, 155, 0.44), (134, 158, 0.40),
                  (152, 167, 0.46), (147, 167, 0.42), (139, 151, 0.44),
                  (155, 166, 0.40), (148, 165, 0.44), (144, 148, 0.34),
                  (158, 162, 0.36), (151, 164, 0.38)]:
    add(i, j, s)

# -------- helix aC (195-208) on the "up" core face, over b4/b5
for (i, j, s) in [(190, 196, 0.68), (190, 197, 0.62), (188, 197, 0.58),
                  (188, 200, 0.62), (186, 200, 0.54), (186, 204, 0.50),
                  (204, 211, 0.56), (200, 213, 0.60), (204, 213, 0.56),
                  (197, 215, 0.54), (196, 215, 0.52), (200, 215, 0.48),
                  (207, 211, 0.42), (203, 211, 0.38), (190, 200, 0.42),
                  (193, 197, 0.34), (204, 215, 0.44), (201, 213, 0.40)]:
    add(i, j, s)

# -------- b3' / 168-185 excursion packing against aB and b3
for (i, j, s) in [(152, 177, 0.46), (155, 177, 0.40), (151, 177, 0.38),
                  (155, 179, 0.34), (164, 175, 0.52), (166, 175, 0.50),
                  (174, 183, 0.34), (175, 182, 0.32), (177, 186, 0.34),
                  (170, 174, 0.24), (167, 177, 0.38), (162, 177, 0.36)]:
    add(i, j, s)

# ===========================================================================
# INTERDOMAIN  (FAD barrel  <->  Rossmann domain + C-terminal aromatic tail)
#  The C-terminal aromatic (W218 / F220) stacks on the flavin, between the
#  RxY motif (R94/Y96) of the FAD domain and the CGP (191-193) of the
#  nicotinamide site.  These are the family's defining interdomain contacts.
# ===========================================================================
inter = [
    (96, 218, 0.62), (94, 218, 0.56), (96, 215, 0.52), (96, 220, 0.50),
    (92, 218, 0.44), (99, 218, 0.44), (94, 216, 0.40), (96, 191, 0.42),
    (191, 218, 0.48), (193, 218, 0.44), (189, 218, 0.42), (215, 218, 0.40),
    (190, 218, 0.36), (139, 218, 0.34), (137, 218, 0.32),
    (34, 218, 0.36), (32, 218, 0.34), (34, 220, 0.34), (56, 218, 0.32),
    (67, 218, 0.30), (68, 220, 0.28), (58, 220, 0.26),
    (96, 193, 0.34), (94, 191, 0.32), (99, 191, 0.30), (99, 189, 0.30),
    (101, 189, 0.32), (100, 111, 0.52), (101, 110, 0.54), (99, 112, 0.40),
    (103, 108, 0.36), (102, 109, 0.38), (100, 113, 0.30),
    (90, 111, 0.30), (92, 110, 0.32), (92, 189, 0.28), (90, 188, 0.26),
    (101, 120, 0.30), (102, 125, 0.28), (104, 121, 0.24),
    (7, 100, 0.34), (5, 100, 0.34), (3, 102, 0.30), (5, 102, 0.26),
    (67, 96, 0.34), (68, 96, 0.32), (66, 99, 0.30), (70, 99, 0.28),
    (45, 96, 0.26), (41, 68, 0.30), (39, 68, 0.26),
]
for (i, j, s) in inter:
    add(i, j, s)

# ===========================================================================
# surface salt bridges / cross-strand polar pairs (low rank)
# ===========================================================================
polar = [
    (102, 125, 0.26), (144, 153, 0.28), (206, 212, 0.28), (205, 216, 0.26),
    (202, 212, 0.26), (181, 198, 0.26), (184, 198, 0.24), (131, 141, 0.26),
    (126, 141, 0.22), (132, 144, 0.22), (15, 26, 0.24), (16, 25, 0.22),
    (13, 29, 0.22), (22, 30, 0.22), (23, 30, 0.00), (43, 50, 0.20),
    (46, 65, 0.22), (71, 89, 0.24), (78, 93, 0.22), (75, 82, 0.20),
    (89, 103, 0.26), (105, 112, 0.20), (125, 135, 0.24), (127, 135, 0.22),
    (143, 153, 0.22), (150, 158, 0.20), (153, 163, 0.22), (158, 164, 0.20),
    (168, 174, 0.22), (171, 178, 0.20), (180, 184, 0.00), (178, 185, 0.20),
    (198, 205, 0.22), (202, 206, 0.00), (207, 212, 0.22), (210, 216, 0.20),
    (212, 219, 0.20), (216, 221, 0.00), (30, 38, 0.24), (18, 23, 0.00),
    (10, 16, 0.20), (2, 17, 0.00), (47, 43, 0.00), (85, 89, 0.00),
    (113, 139, 0.00), (121, 128, 0.18), (124, 131, 0.18), (147, 155, 0.18),
    (149, 156, 0.18), (196, 204, 0.18), (199, 206, 0.18), (163, 170, 0.18),
    (82, 89, 0.18), (76, 82, 0.16), (12, 19, 0.16), (26, 33, 0.16),
    (42, 49, 0.16), (69, 76, 0.16), (109, 116, 0.16), (136, 143, 0.16),
    (188, 195, 0.16), (211, 218, 0.18), (214, 221, 0.16), (165, 172, 0.14),
    (174, 181, 0.14), (54, 61, 0.14), (33, 40, 0.14), (20, 27, 0.14),
    (6, 13, 0.14), (97, 104, 0.14), (118, 125, 0.14), (159, 166, 0.14),
    (183, 190, 0.14), (36, 43, 0.14), (63, 70, 0.14), (87, 94, 0.14),
]
for (i, j, s) in polar:
    if s > 0:
        add(i, j, s)

# ---- generic helix i,i+7 fillers (same-face packing) at very low rank
helices = [(79, 87), (120, 128), (146, 159), (195, 208)]
for a, b in helices:
    for i in range(a, b - 6):
        add(i, i + 7, 0.12)

# ---- generic fillers: medium-range hydrophobic pairs not yet used
hydro = set('VILMFYWC')
cands = []
for i in range(1, L + 1):
    for j in range(i + 8, min(i + 40, L) + 1):
        if (i, j) in pairs:
            continue
        if aa(i) in hydro and aa(j) in hydro:
            cands.append((i, j, 0.09 * wfac(i, j)))
cands.sort(key=lambda t: -t[2])
for (i, j, s) in cands:
    if len(pairs) >= NPAIRS + 60:
        break
    if (i, j) not in pairs:
        pairs[(i, j)] = s

# ---------------------------------------------------------------- write out
ranked = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:NPAIRS]
with open(OUT, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))
print("wrote", OUT, len(ranked), "pairs; pool was", len(pairs))
