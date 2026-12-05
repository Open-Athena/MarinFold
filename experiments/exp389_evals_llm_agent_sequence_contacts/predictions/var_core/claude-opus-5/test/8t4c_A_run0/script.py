#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_fccd57 (147 aa) from sequence alone.

Reasoning summary
-----------------
The sequence carries two unmistakable thioredoxin-fold fingerprints:
  * an active-site CxxC at C49-P50-S51-C52  ("FFQNG CPSC LKEL", cf. Trx "DFWAEW CGPC KMIA")
  * a cis-Pro loop at T115-P116            ("AVFA TP TTIII", cf. Trx "GIRG IP TLLLF")
plus the conserved Tyr of the Trx 70s-loop (Y110 ~ E. coli Trx Y70) and the
conserved glycines G124 (~Trx G84, beta4-beta5 turn) and G132 (~Trx G92).

Aligning onto E. coli thioredoxin (108 aa) gives an essentially constant
offset of +17 over our residues 18-77 (Trx 1-60) and +40 over our residues
109-147 (Trx 69-107), i.e. a ~23-residue insertion in the surface loop that
follows beta3 / precedes the 70s loop, plus a ~16-residue N-terminal
extension (res 1-6 = "GIDPFT" expression-tag remnant, 7-16 flexible).

Assumed secondary structure (1-based):
  tag/loop  1-16
  beta1     17-23      (buried face A18, I20, A22; E19/S21/K23 solvent)
  alpha1    26-36      (buried face L26, A29, V30, L32, A33)
  beta2     39-46      (central strand, both faces packed)
  alpha2    49-66      (active-site helix; buried face C52,L53,L56,L59,F62,I63)
  beta3     70-77
  --- insertion ---
  alpha3    82-92      (buried face V83,V84,V86,L87,F91)
  beta-i1   94-100
  beta-i2   103-110    (hairpin with beta-i1, turn D101-D102)
  -----------------
  70s loop  111-116    (Y110, V112, F113, cis-Pro T115-P116)
  beta4     117-122
  turn      123-125    (D-G-M)
  beta5     126-131
  loop      132-135
  alpha4    136-147    (buried face W136,F139,L143,I144,L146,L147)

Topology (thioredoxin fold): mixed 5-stranded sheet, strand order
  beta1 - beta3 - beta2 - beta4 - beta5
with beta1/beta3/beta2 parallel and beta4/beta5 antiparallel to beta2.
alpha1 (and the inserted alpha3) lie on one face; alpha2 (active site) and
alpha4 on the other.  Registers used:
  beta1 || beta3 : 17 <-> 70
  beta2 || beta3 : 39 <-> 70
  beta2 x| beta4 : i + j = 163
  beta4 x| beta5 : i + j = 248
  beta-i1 x| beta-i2 : i + j = 203

Scores below are heuristic confidence ranks (not probabilities).
"""

import os

SEQ = ("GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKI"
       "SVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFE"
       "SKLISLL")
L = len(SEQ)
assert L == 147, L
NPAIRS = 279
MINSEP = 6

# side-chain contact propensity / size weight (per the task description)
W = {'G': 0.00, 'A': 0.30, 'S': 0.32, 'T': 0.38, 'P': 0.45, 'C': 0.62,
     'N': 0.52, 'D': 0.52, 'H': 0.72, 'V': 0.82, 'I': 0.92, 'L': 0.92,
     'M': 0.90, 'E': 0.80, 'Q': 0.80, 'K': 0.84, 'R': 0.88, 'F': 1.00,
     'W': 1.00, 'Y': 0.98}

raw = {}


def aa(i):
    return SEQ[i - 1]


def add(i, j, s):
    """record a candidate pair with base score s"""
    if i > j:
        i, j = j, i
    if i < 1 or j > L:
        return
    if j - i < MINSEP:
        return
    if raw.get((i, j), 0.0) < s:
        raw[(i, j)] = s


# ---------------------------------------------------------------- beta sheet
# beta1 (17-23) parallel beta3 (70-77), register 17<->70
for k in range(0, 7):
    add(17 + k, 70 + k, 0.86)
for k in range(0, 7):
    add(17 + k, 71 + k, 0.44)
    add(17 + k, 69 + k, 0.42)

# beta2 (39-46) parallel beta3 (70-77), register 39<->70
for k in range(0, 8):
    add(39 + k, 70 + k, 0.90)
for k in range(0, 8):
    add(39 + k, 71 + k, 0.47)
    add(39 + k, 69 + k, 0.45)

# beta2 (39-46) antiparallel beta4 (117-122), i+j = 163
for i in range(39, 47):
    j = 163 - i
    if 117 <= j <= 122:
        add(i, j, 0.94)
for i in range(39, 47):
    for j, s in ((161 - i, 0.48), (165 - i, 0.48)):
        if 116 <= j <= 123:
            add(i, j, s)

# beta4 (117-122) antiparallel beta5 (126-131), i+j = 248
for i in range(117, 123):
    j = 248 - i
    if 126 <= j <= 131:
        add(i, j, 0.80)
for i in range(117, 123):
    for j, s in ((246 - i, 0.40), (250 - i, 0.40)):
        if 126 <= j <= 131:
            add(i, j, s)

# inserted hairpin: 93-100 antiparallel 103-110, i+j = 203
for i in range(93, 101):
    j = 203 - i
    if 103 <= j <= 110:
        add(i, j, 0.46)
for i in range(93, 101):
    for j, s in ((201 - i, 0.26), (205 - i, 0.26)):
        if 103 <= j <= 110:
            add(i, j, s)

# ------------------------------------------------- alpha1 packing (face A)
A1 = [(20, 26, 0.70), (20, 29, 0.66), (20, 30, 0.66), (22, 29, 0.62),
      (22, 30, 0.60), (22, 33, 0.58), (18, 30, 0.50), (18, 32, 0.52),
      (18, 33, 0.48), (17, 36, 0.38),
      (26, 75, 0.72), (26, 76, 0.54), (26, 77, 0.50),
      (29, 73, 0.66), (30, 73, 0.70), (29, 75, 0.64), (30, 75, 0.70),
      (32, 71, 0.50), (32, 73, 0.62), (33, 73, 0.54), (33, 71, 0.46),
      (36, 70, 0.46), (36, 71, 0.44), (33, 77, 0.44), (29, 77, 0.40),
      (26, 42, 0.36), (30, 42, 0.34)]

# ------------------------------- alpha2 (active-site helix) packing (face B)
A2 = [(45, 53, 0.84), (46, 53, 0.62), (45, 52, 0.70), (45, 56, 0.70),
      (43, 56, 0.82), (44, 56, 0.46), (43, 59, 0.76), (41, 59, 0.80),
      (41, 62, 0.80), (39, 62, 0.66), (39, 63, 0.62), (41, 63, 0.58),
      (42, 56, 0.42),
      (53, 76, 0.60), (53, 77, 0.54), (56, 74, 0.60), (56, 76, 0.50),
      (59, 72, 0.76), (59, 74, 0.60), (62, 70, 0.82), (62, 72, 0.80),
      (63, 70, 0.84), (63, 72, 0.70), (66, 72, 0.44), (63, 74, 0.42)]

# ------------------------------------ active site / cis-Pro loop (key motif)
ACT = [(49, 115, 0.86), (49, 116, 0.84), (52, 115, 0.80), (52, 116, 0.78),
       (45, 115, 0.66), (45, 116, 0.60), (52, 117, 0.62), (49, 117, 0.54),
       (53, 117, 0.48), (52, 113, 0.48), (56, 113, 0.38), (49, 113, 0.40),
       (46, 116, 0.44)]

# ---------------------------------------- alpha4 packing on beta4/beta5 (face B)
A4 = [(130, 136, 0.80), (128, 136, 0.58), (128, 139, 0.70), (130, 139, 0.50),
      (120, 139, 0.76), (118, 139, 0.50), (120, 136, 0.52), (118, 136, 0.50),
      (126, 143, 0.72), (122, 143, 0.70), (126, 144, 0.62), (122, 147, 0.58),
      (120, 143, 0.62), (126, 140, 0.48), (122, 146, 0.44), (126, 147, 0.44),
      (130, 140, 0.40), (124, 136, 0.30),
      (41, 147, 0.48), (43, 147, 0.46), (43, 143, 0.42), (45, 139, 0.32)]

# ------------------------------------------- alpha2 / alpha4 helix-helix pair
A24 = [(53, 136, 0.42), (53, 139, 0.36), (56, 139, 0.42), (56, 140, 0.34),
       (59, 143, 0.38), (60, 143, 0.30), (63, 147, 0.28), (56, 143, 0.34),
       (59, 147, 0.28), (52, 136, 0.30)]

# ----------------------------------------------- 70s loop (109-116) packing
LOOP70 = [(112, 118, 0.56), (112, 120, 0.56), (113, 119, 0.52),
          (113, 121, 0.48), (110, 116, 0.44), (110, 118, 0.36),
          (112, 122, 0.30), (110, 121, 0.26), (109, 117, 0.26)]

# ------------------------------------------------------ inserted subdomain
INS = [(87, 96, 0.38), (86, 96, 0.34), (87, 98, 0.36), (83, 98, 0.30),
       (86, 99, 0.32), (83, 99, 0.30), (90, 96, 0.26), (84, 99, 0.28),
       (87, 103, 0.30), (91, 103, 0.26), (86, 103, 0.24), (83, 105, 0.22),
       (90, 105, 0.22), (87, 105, 0.28), (91, 110, 0.28), (87, 110, 0.22),
       (91, 113, 0.28), (87, 113, 0.22), (94, 113, 0.24), (91, 117, 0.24),
       (99, 112, 0.22), (96, 112, 0.20),
       (78, 87, 0.22), (79, 86, 0.22), (80, 87, 0.20), (77, 83, 0.25),
       (77, 86, 0.22), (73, 87, 0.20), (76, 83, 0.22), (69, 79, 0.20),
       (69, 82, 0.18), (66, 79, 0.18), (66, 83, 0.18), (62, 83, 0.14),
       (29, 87, 0.16), (32, 87, 0.16), (33, 91, 0.16), (26, 91, 0.14),
       (104, 110, 0.18), (100, 108, 0.20), (97, 104, 0.16)]

# -------------------------------- surface polar / salt-bridge style guesses
SURF = [(23, 77, 0.30), (24, 77, 0.24), (19, 74, 0.26), (16, 70, 0.14),
        (85, 98, 0.22), (89, 109, 0.18), (122, 128, 0.22), (127, 133, 0.20),
        (129, 137, 0.18), (134, 140, 0.18), (101, 108, 0.16),
        (28, 36, 0.12), (55, 61, 0.12), (8, 14, 0.07), (9, 16, 0.07),
        (12, 19, 0.07), (5, 12, 0.06), (2, 13, 0.05)]

for lst in (A1, A2, ACT, A4, A24, LOOP70, INS, SURF):
    for i, j, s in lst:
        add(i, j, s)

# ------------------------------------------------------------------ padding
# neighbouring-register fallbacks: for every confident pair also allow the
# +-1 shifted pairs at a reduced weight (common when a register is off by one)
seed = sorted(raw.items(), key=lambda kv: -kv[1])
for (i, j), s in seed:
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            add(i + di, j + dj, s * 0.45)

seed2 = sorted(raw.items(), key=lambda kv: -kv[1])
for (i, j), s in seed2:
    if s < 0.20:
        continue
    for di, dj in ((-2, 0), (2, 0), (0, -2), (0, 2), (-2, -2), (2, 2)):
        add(i + di, j + dj, s * 0.30)

# ------------------------------------------- final scoring: residue weighting
final = []
for (i, j), s in raw.items():
    wgt = 0.58 + 0.42 * (W[aa(i)] + W[aa(j)]) / 2.0
    # glycine essentially never makes a side-chain contact
    if aa(i) == 'G' or aa(j) == 'G':
        wgt *= 0.25
    # the N-terminal tag/loop (1-16) is probably disordered
    if i <= 16:
        wgt *= 0.45
    # mild reward for the long-range contacts that dominate real contact maps
    sep = j - i
    lr = 1.0 + (0.06 if sep >= 24 else 0.0)
    final.append((i, j, s * wgt * lr))

final.sort(key=lambda t: (-t[2], t[0], t[1]))
final = final[:NPAIRS]

outdir = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(outdir, "protein_fccd57_contacts.txt")
with open(path, "w") as fh:
    for i, j, s in final:
        fh.write("%d %d %.4f\n" % (i, j, s))

print("wrote", path, len(final), "pairs")
print("top 15:")
for i, j, s in final[:15]:
    print("  %3d %-1s  %3d %-1s  %.3f" % (i, aa(i), j, aa(j), s))
