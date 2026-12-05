#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_578de4 (L = 121), sequence only.

MODEL (reasoning summarised)
---------------------------
Sequence:
  HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK

* Composition: no Phe, very N/S/T/D/K/E rich, 3 Trp, 6 Cys -> small secreted
  all-beta protein.
* Cys spacing  C3 ... C22-x3-C26 ...(42)... C69-x-C71 ...(47)... C119
  matches the NPC2 / Der p 2 (ML-domain, "beta-cup") signature
  Ca...Cb-x(n)-Cc ... Cd-x(m)-Ce ... Cf  with S-S  a-f, b-c, d-e.
  (Der p 2: C8-C119, C21-C27, C73-C78; NPC2: C8-C121, C23-C28, C74-C80.)
  -> assumed disulfides  C3-C119 (only one with |i-j|>=6), C22-C26, C69-C71.
* Hydrophobic periodicity gives 9 beta strands; every segment shows a clean
  2-residue alternation, no amphipathic helix anywhere.
* Loop lengths alternate short / long, and with the registers below all the
  LONG loops (32-43, 63-71, 97-106) end up at the same end of the barrel -
  the open end of a beta-cup. This self-consistency is the main support for
  the registers.

Strands (buried face parity in brackets):
  S1  4- 9  HQVTVS    (even: H4  V6  V8)
  S2 11-18  DVTLQNKE  (even: V12 L14 N16 E18)
  S3 24-31  QVCASIDK  (odd : V25 A27 I29 K31)
  S4 44-52  RLTRYMSVK (odd : L45 R47 M49 V51)
  S5 55-62  SIIARVQQ  (even: I56 A58 V60 Q62)
  S6 72-82  TWRAIIWRVYK (even: R74 I76 W78 V80 K82)
  S7 89-96  LNVALHVS  (odd : L89 V91 L93 V95)
  S8 107-113 DWSLVIS  (even: W108 L110 I112)
  S9 116-121 NVHCLK   (odd : V117 C119 K121)

Topology: closed antiparallel up-and-down (meander) beta sandwich / beta-cup.
  sheet A  S1-S2-S3-S4-S5     sheet B  S6-S7-S8-S9
  seams    S5/S6  and  S9/S1 (the latter stapled by the C3-C119 disulfide,
  S9 || S1 - the one parallel pair, forced by the odd strand count).
  Facing across the sandwich: S1~S9, S2~S8/S9, S3~S7/S8, S4~S6/S7, S5~S6.

Registers (antiparallel ladders, i+j = C) fixed from the tight turns plus the
requirement that the two buried faces must face each other (parity of C):
  S1-S2 C=20   S2-S3 C=41   S3-S4 C=74   S4-S5 C=107  S5-S6 C=136
  S6-S7 C=171  S7-S8 C=203  S8-S9 C=229  S9||S1 j = i+115

Scores are heuristic ranks, NOT probabilities.
"""

import os
from math import sqrt

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPK"
       "CSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
assert L == 121
NPAIRS = 230
OUT = os.path.dirname(os.path.abspath(__file__))


def aa(i):                      # 1-based
    return SEQ[i - 1]


# ---------------------------------------------------------------- residues
# propensity of a side chain to make a counted side-chain contact
W = {'W': 1.00, 'Y': 1.00, 'F': 1.00, 'L': 1.00, 'I': 1.00, 'M': 0.95,
     'V': 0.95, 'C': 0.95, 'R': 0.85, 'K': 0.80, 'E': 0.80, 'Q': 0.80,
     'H': 0.75, 'N': 0.65, 'D': 0.65, 'T': 0.55, 'S': 0.50, 'A': 0.50,
     'P': 0.45, 'G': 0.10}

# ---------------------------------------------------------------- strands
# name: (start, end, parity of the BURIED face)
STR = {
    'S1': (4, 9, 0), 'S2': (11, 18, 0), 'S3': (24, 31, 1), 'S4': (44, 52, 1),
    'S5': (55, 62, 0), 'S6': (72, 82, 0), 'S7': (89, 96, 1),
    'S8': (107, 113, 0), 'S9': (116, 121, 1),
}
# height along the barrel axis (paired residues share a height)
H = {'S1': lambda i: i - 4,   'S2': lambda i: 16 - i,  'S3': lambda i: i - 25,
     'S4': lambda i: 49 - i,  'S5': lambda i: i - 58,  'S6': lambda i: 78 - i,
     'S7': lambda i: i - 93,  'S8': lambda i: 110 - i, 'S9': lambda i: i - 119}


def buried(s, i):
    return (i % 2) == STR[s][2]


def instr(s, i):
    a, b, _ = STR[s]
    return a <= i <= b


# antiparallel ladders: (strand, strand, i+j, confidence in the register)
LADDERS = [('S1', 'S2', 20, 0.78), ('S2', 'S3', 41, 0.84),
           ('S3', 'S4', 74, 0.86), ('S4', 'S5', 107, 0.95),
           ('S5', 'S6', 136, 0.95), ('S6', 'S7', 171, 1.00),
           ('S7', 'S8', 203, 1.00), ('S8', 'S9', 229, 0.92)]

# cross-sandwich facing strand pairs: (strand, strand, weight)
CROSS = [('S1', 'S9', 0.86), ('S2', 'S8', 0.80), ('S3', 'S7', 0.80),
         ('S4', 'S6', 0.82),                       # robust to either flattening
         ('S2', 'S9', 0.58), ('S3', 'S8', 0.58), ('S4', 'S7', 0.58),
         ('S1', 'S8', 0.46), ('S2', 'S7', 0.42), ('S3', 'S6', 0.46)]

pool = {}


def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if pool.get((i, j), 0.0) < s:
        pool[(i, j)] = s


def sep(i, j):
    """small bonus for long-range pairs (~3/4 of true contacts are |i-j|>=24)"""
    return 1.0 + 0.34 * min(1.0, (abs(j - i) - 6) / 30.0)


def pairscore(i, j, w, nb):
    """nb = how many of the two residues sit on a buried face"""
    bf = (0.80, 1.05, 1.32)[nb]
    return w * sqrt(W[aa(i)] * W[aa(j)]) * bf * sep(i, j)


# --------------------------------------------------- 1. beta-ladder contacts
for sa, sb, C, w in LADDERS:
    a0, a1, _ = STR[sa]
    for i in range(a0, a1 + 1):
        for d, fac in ((0, 1.0), (2, 0.42), (-2, 0.42)):   # register +/- 2 hedge
            j = C - i + d
            if not instr(sb, j):
                continue
            nb = buried(sa, i) + buried(sb, j)
            if d != 0:
                nb = min(nb, 1)          # a shifted pair cannot be face-matched
            add(i, j, pairscore(i, j, w * fac, nb))

# parallel closure S9 || S1  (j = i + 115)
for i in range(STR['S1'][0] - 2, STR['S1'][1] + 1):
    for d, fac in ((0, 1.0), (2, 0.45), (-2, 0.45)):
        j = i + 115 + d
        if not (114 <= j <= L):
            continue
        nb = (buried('S1', i) if instr('S1', i) else 0) + \
             (buried('S9', j) if instr('S9', j) else 0)
        add(i, j, pairscore(i, j, 0.70 * fac, min(nb, 2)))

# --------------------------------------------------- 2. cross-sandwich core
for sa, sb, w in CROSS:
    a0, a1, _ = STR[sa]
    b0, b1, _ = STR[sb]
    for i in range(a0, a1 + 1):
        if not buried(sa, i):
            continue
        for j in range(b0, b1 + 1):
            if not buried(sb, j):
                continue
            dh = abs(H[sa](i) - H[sb](j))
            if dh <= 1:
                add(i, j, pairscore(i, j, w, 2))
            elif dh == 2:
                add(i, j, pairscore(i, j, w * 0.45, 2))

# --------------------------------------------------- 3. disulfide / termini
add(3, 119, 3.00)                       # Ca-Cf, family signature  -> rank 1
for (i, j, s) in [(2, 119, 0.60), (3, 117, 0.55), (1, 119, 0.45),
                  (3, 121, 0.45), (2, 117, 0.42), (1, 117, 0.35),
                  (3, 118, 0.40), (4, 117, 0.42), (6, 119, 0.45),
                  (2, 120, 0.38), (1, 121, 0.33), (5, 120, 0.33)]:
    add(i, j, s)

# alternative disulfide partners for the Cys cluster (lower confidence)
for (i, j, s) in [(26, 71, 0.52), (22, 69, 0.50), (26, 69, 0.45),
                  (22, 71, 0.44), (69, 119, 0.30), (71, 119, 0.30)]:
    add(i, j, s)

# --------------------------------------------------- 4. loops
# open (high-h) end: loops 10-11, 32-43, 63-71, 97-106 cluster together;
# closed (low-h) end: loops 19-23, 53-54, 83-88, 114-115.
LOOPX = [
    # long loop 32-43 (over S3/S4) against loop 97-106 (over S7/S8) and 63-71
    (41, 102, 0.50), (42, 102, 0.46), (41, 104, 0.42), (42, 100, 0.40),
    (37, 101, 0.36), (40, 104, 0.34), (31, 102, 0.38), (33, 101, 0.30),
    (41, 68, 0.44), (42, 69, 0.38), (37, 66, 0.30), (44, 66, 0.30),
    (41, 73, 0.44), (42, 73, 0.40), (45, 68, 0.36), (42, 76, 0.38),
    (35, 41, 0.30), (30, 41, 0.30), (32, 42, 0.28), (36, 42, 0.28),
    # loop 63-71 against loop 97-106 and the top of S6/S7
    (68, 102, 0.38), (66, 104, 0.30), (69, 100, 0.30), (67, 100, 0.28),
    (64, 105, 0.26), (71, 99, 0.28), (70, 99, 0.26), (62, 102, 0.28),
    # the S1/S2 hairpin tip sits at the open end next to loop 97-106
    (10, 104, 0.30), (11, 102, 0.30), (9, 103, 0.24), (10, 101, 0.26),
    (12, 100, 0.26),
    # closed end: loop 83-88 with the S4/S5 turn and the S8/S9 turn
    (53, 86, 0.32), (54, 85, 0.32), (52, 86, 0.30), (85, 115, 0.28),
    (86, 113, 0.28), (84, 115, 0.26), (88, 91, 0.30), (87, 90, 0.24),
    (77, 84, 0.34), (80, 84, 0.30), (84, 89, 0.28),
    # closed end: loop 19-23 (C22-C26 staple) with S8/S9 turn and S4/S5 turn
    (19, 25, 0.28), (20, 26, 0.28), (21, 27, 0.26), (22, 116, 0.26),
    (18, 24, 0.24), (23, 52, 0.24), (20, 112, 0.24), (18, 114, 0.24),
    # exposed-face cross-strand polar / aromatic pairs that often still touch
    (48, 59, 0.40), (55, 81, 0.34), (57, 79, 0.36), (59, 77, 0.36),
    (74, 97, 0.34), (81, 90, 0.34), (77, 94, 0.36), (79, 92, 0.30),
    (92, 111, 0.32), (94, 109, 0.30), (90, 113, 0.28), (96, 107, 0.28),
    (50, 57, 0.28), (46, 61, 0.28), (24, 50, 0.28), (26, 48, 0.32),
    (28, 46, 0.26), (13, 28, 0.26), (15, 26, 0.28), (17, 24, 0.28),
    (11, 30, 0.26), (5, 15, 0.26), (7, 13, 0.26), (109, 120, 0.34),
    (111, 118, 0.36), (75, 96, 0.26), (61, 75, 0.26), (63, 73, 0.26),
]
for i, j, s in LOOPX:
    add(i, j, s)

# --------------------------------------------------- output
ranked = sorted(pool.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
if len(ranked) < NPAIRS:
    raise SystemExit("only %d candidates" % len(ranked))
ranked = ranked[:NPAIRS]

hi = ranked[0][1]
with open(os.path.join(OUT, "protein_578de4_contacts.txt"), "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s / hi))

print("wrote %d pairs" % len(ranked))
print("top 30:")
for (i, j), s in ranked[:30]:
    print("  %3d %-3s %3d %-3s  %.3f  |i-j|=%d" % (i, aa(i), j, aa(j), s, j - i))
long = sum(1 for (i, j), _ in ranked if j - i >= 24)
print("fraction |i-j|>=24 : %.2f" % (long / len(ranked)))
