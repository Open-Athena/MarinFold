#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_417273 (126 aa), sequence only.

GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGDIVWYKG
TVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS

RECOGNITION
-----------
This is a Nudix (MutT-like) hydrolase domain.  The signature Nudix box
G-x5-E-x7-R-E-U-x-E-E-x-G-U is present as R47-E48-A49-R50-E51-E52-G53-G54-F55
("...CVRRE A REEGGF..."), preceded by the glycine-rich loop P29-K30-G31-G32
("WILPKGG", cf. MutT "LEFPGGK" and Ap4A hydrolase "WTPPKGH").  N-terminal "GP"
and C-terminal "GS" are expression-tag remnants.  The fold assignment (alpha/
beta/alpha sandwich: mixed beta-sheet with the Nudix helix on one face and the
C-terminal helix on the other) comes from memory of the MutT / Ap4A-hydrolase
fold; the secondary-structure boundaries and strand registers below were taken
from this sequence (turn signatures, Gly/Pro placement, hydrophobic
alternation).

SECONDARY STRUCTURE ASSUMED
---------------------------
  b1   4-10   RCGVVPF
  turn 11-12  HG            (classic Gly type-I' hairpin turn)
  b2   13-19  TSEVWMV
  turn 20-24  PSKES
  b3   23-28  ESGWIL
  loop 29-39  PKGGLDVQDGG   (Gly-rich / active-site loop)
  a1   40-54  DWETCVRREAREEGG   (Nudix helix; E48/E51/E52 = Mg site)
  loop 55-59  FTLGP
  b4   60-66  VEYLGTF
  turn 67-68  GD
  b5   69-77  IVWYKGTVT
  loop 78-93  HKSDPTDPEVKARGPA  (insertion, mostly surface)
  b6   94-100 KHFTISD
  turn 101-103 ARG
  b7  104-109 YLTGYG        (edge strand / extended loop)
  a2  112-124 KDAMLEALNAATR

TOPOLOGY ASSUMED
----------------
Sheet order (edge -> edge):  b3 - b2 - b1 - b6 - b5 - b4
  b1/b2 antiparallel hairpin (register 10<->13)
  b2/b3 antiparallel hairpin (register 19<->25)
  b1/b6 PARALLEL (register 7<->98)  -> the mixed character of the sheet
  b6/b5 antiparallel (register 71<->98)
  b5/b4 antiparallel hairpin (register 66<->69)
  b7 (104-109) runs antiparallel alongside b6 (register 99<->104)
a1 (Nudix helix) crosses face I (the C5/V7, V16/M18, W26/L28, K94/F96/I98,
I69/W71, V60/Y62/F66 face) going from the b3 edge to the b4 edge.
a2 packs on face II (R4/V8/F10, T13/E15/W17/V19, H95/T97/S99, Y104/Y108).

Scores are heuristic confidence ranks, NOT calibrated probabilities.
"""

import os

SEQ = ("GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGDIVW"
       "YKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS")
L = len(SEQ)
assert L == 126
NPAIR = 239
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_417273_contacts.txt")


def aa(i):
    """1-based residue type."""
    return SEQ[i - 1]


# ---------------------------------------------------------------- weights
# Gly has no side chain -> never a side-chain contact.
# Ala/Ser/Thr/Pro form few; big residues form the most.
W = {'G': 0.0,
     'A': 0.60, 'S': 0.65, 'T': 0.70, 'P': 0.65, 'C': 0.90,
     'V': 1.00, 'N': 0.85, 'D': 0.85, 'H': 0.95, 'Q': 0.95, 'E': 0.95,
     'I': 1.08, 'L': 1.08, 'M': 1.08, 'K': 1.00, 'R': 1.00,
     'F': 1.12, 'Y': 1.12, 'W': 1.15}


def w(i, j):
    return (W[aa(i)] * W[aa(j)]) ** 0.5


def ok(i, j):
    return 1 <= i < j <= L and (j - i) >= 6 and W[aa(i)] > 0 and W[aa(j)] > 0


pairs = {}            # (i,j) -> score  (keep max)


def add(i, j, s):
    if i > j:
        i, j = j, i
    if not ok(i, j):
        return
    key = (i, j)
    if pairs.get(key, 0.0) < s:
        pairs[key] = s


# ============================================================== 1. curated
# ---- b2/b3 hairpin (register 19<->25): the best-defined ladder -----------
for i, j, s in [(17, 27, 0.95), (18, 26, 0.94), (16, 28, 0.92),
                (15, 29, 0.60), (16, 26, 0.62), (18, 28, 0.62),
                (19, 27, 0.50), (15, 27, 0.45), (14, 30, 0.42),
                (17, 29, 0.38), (16, 30, 0.34)]:
    add(i, j, s)

# ---- b1/b2 hairpin (turn H11-G12, register 10<->13) ---------------------
for i, j, s in [(7, 16, 0.90), (5, 18, 0.87), (8, 15, 0.78), (4, 19, 0.70),
                (7, 18, 0.58), (5, 16, 0.55), (3, 18, 0.48), (3, 20, 0.46),
                (4, 17, 0.45), (8, 17, 0.44), (5, 20, 0.32), (9, 16, 0.30)]:
    add(i, j, s)

# ---- b4/b5 hairpin (turn G67-D68, register 66<->69) ---------------------
for i, j, s in [(63, 72, 0.88), (62, 73, 0.80), (60, 75, 0.70),
                (62, 71, 0.66), (63, 70, 0.62), (66, 71, 0.62),
                (65, 72, 0.50), (60, 73, 0.45), (59, 76, 0.44),
                (61, 72, 0.40), (65, 70, 0.0), (58, 77, 0.30),
                (61, 70, 0.33), (64, 73, 0.0)]:
    add(i, j, s)

# ---- b5/b6 ladder (primary register 71<->98; +/-2 hedges) --------------
for i, j, s in [(71, 98, 0.90), (73, 96, 0.84), (71, 96, 0.75),
                (69, 100, 0.72), (72, 97, 0.70), (69, 98, 0.70),
                (72, 95, 0.60), (75, 94, 0.60), (70, 99, 0.55),
                (71, 100, 0.45), (70, 97, 0.45), (72, 98, 0.52),
                (73, 94, 0.40), (76, 93, 0.33), (77, 92, 0.30),
                (69, 96, 0.38), (75, 96, 0.35), (70, 100, 0.33)]:
    add(i, j, s)

# ---- b6 / b7 (register 99<->104; 100<->104 hedge) ----------------------
for i, j, s in [(98, 105, 0.80), (95, 108, 0.72), (96, 108, 0.68),
                (96, 105, 0.65), (97, 106, 0.55), (98, 106, 0.52),
                (95, 105, 0.40), (97, 104, 0.38), (94, 105, 0.33),
                (100, 104, 0.42), (99, 104, 0.40), (98, 104, 0.35)]:
    add(i, j, s)

# ---- b1 / b6 parallel pairing (register 7<->98) ------------------------
for i, j, s in [(7, 98, 0.75), (5, 96, 0.72), (7, 96, 0.60), (8, 99, 0.50),
                (10, 99, 0.45), (9, 100, 0.45), (9, 98, 0.45),
                (4, 95, 0.42), (5, 94, 0.40), (10, 101, 0.38),
                (3, 96, 0.35), (8, 97, 0.35), (5, 98, 0.34), (4, 97, 0.30)]:
    add(i, j, s)

# ---- Nudix helix a1 packing on face I (b3 end -> b4 end) ---------------
for i, j, s in [(26, 41, 0.78), (55, 66, 0.78), (55, 62, 0.75),
                (18, 45, 0.70), (28, 41, 0.70), (16, 45, 0.68),
                (5, 44, 0.65), (55, 71, 0.62), (18, 44, 0.60),
                (7, 49, 0.58), (55, 69, 0.58), (7, 45, 0.55),
                (5, 45, 0.55), (57, 62, 0.55), (26, 44, 0.58),
                (16, 44, 0.50), (5, 49, 0.50), (18, 41, 0.50),
                (57, 66, 0.50), (28, 44, 0.48), (49, 96, 0.45),
                (57, 71, 0.42), (9, 49, 0.40), (26, 45, 0.42),
                (28, 45, 0.38), (49, 94, 0.35), (52, 69, 0.33),
                (16, 48, 0.32), (18, 48, 0.34), (14, 41, 0.30),
                (24, 41, 0.32), (56, 62, 0.38), (55, 73, 0.35),
                (52, 71, 0.30), (48, 96, 0.28), (45, 98, 0.28)]:
    add(i, j, s)

# ---- Gly-rich loop (29-39) against a1 / b3 / active site ---------------
for i, j, s in [(33, 41, 0.42), (35, 41, 0.40), (33, 45, 0.35),
                (30, 42, 0.30), (37, 46, 0.40), (37, 50, 0.38),
                (40, 50, 0.38), (34, 46, 0.36), (34, 47, 0.34),
                (28, 35, 0.30), (26, 35, 0.28), (33, 44, 0.30),
                (30, 41, 0.28), (23, 30, 0.40), (36, 46, 0.26)]:
    add(i, j, s)

# ---- C-terminal helix a2 on face II (+ the 101-112 loop) ---------------
for i, j, s in [(108, 115, 0.62), (105, 116, 0.60), (10, 116, 0.58),
                (104, 116, 0.55), (104, 115, 0.52), (10, 115, 0.50),
                (17, 119, 0.50), (8, 116, 0.50), (108, 116, 0.50),
                (95, 115, 0.48), (10, 119, 0.48), (97, 115, 0.45),
                (108, 119, 0.45), (8, 119, 0.44), (105, 119, 0.42),
                (17, 122, 0.42), (19, 119, 0.40), (19, 122, 0.40),
                (99, 115, 0.40), (104, 119, 0.38), (97, 116, 0.38),
                (100, 115, 0.35), (27, 122, 0.35), (99, 119, 0.35),
                (72, 119, 0.33), (102, 115, 0.32), (13, 122, 0.28),
                (15, 122, 0.28), (105, 115, 0.36), (106, 115, 0.30),
                (104, 112, 0.30), (97, 119, 0.28), (63, 119, 0.26),
                (95, 112, 0.28), (100, 116, 0.26), (70, 122, 0.24)]:
    add(i, j, s)

# ---- surface salt bridges / polar pairs --------------------------------
for i, j, s in [(15, 22, 0.42), (68, 79, 0.40), (84, 90, 0.35),
                (81, 88, 0.32), (79, 86, 0.30), (61, 102, 0.28),
                (22, 34, 0.25), (23, 42, 0.28), (86, 94, 0.26),
                (87, 94, 0.30), (88, 94, 0.26), (78, 81, 0.0),
                (73, 61, 0.24), (110, 117, 0.26), (112, 119, 0.26),
                (113, 120, 0.26), (117, 124, 0.28), (111, 118, 0.22),
                (4, 15, 0.24), (30, 23, 0.0), (90, 100, 0.22),
                (73, 100, 0.26), (80, 86, 0.22), (83, 90, 0.22)]:
    add(i, j, s)


# ======================================================= 2. generic filler
# Face assignment of the sheet (strand index gives sheet order).
faceI = {0: [24, 26, 28], 1: [14, 16, 18], 2: [5, 7, 9],
         3: [94, 96, 98, 100], 4: [69, 71, 73, 75, 77], 5: [60, 62, 64, 66]}
faceII = {0: [25, 27], 1: [13, 15, 17, 19], 2: [4, 6, 8, 10],
          3: [95, 97, 99], 4: [70, 72, 74, 76], 5: [61, 63, 65]}

for face in (faceI, faceII):
    for a in range(6):
        for b in range(a + 1, 6):
            d = b - a
            if d > 2:
                continue
            base = 0.30 if d == 1 else 0.15
            for i in face[a]:
                for j in face[b]:
                    add(i, j, base * w(i, j))

# helix faces against their sheet face
a1_face = [41, 44, 45, 48, 49, 52, 55]
a2_face = [112, 114, 115, 116, 118, 119, 122, 123]
for h in a1_face:
    for st in faceI.values():
        for r in st:
            add(h, r, 0.26 * w(h, r))
for h in a2_face:
    for st in faceII.values():
        for r in st:
            add(h, r, 0.24 * w(h, r))
# hedge: the two helices could be swapped between the faces (coin-flip call),
# so keep the opposite-face pairs in the list at low rank.
for h in a1_face:
    for st in faceII.values():
        for r in st:
            add(h, r, 0.11 * w(h, r))
for h in a2_face:
    for st in faceI.values():
        for r in st:
            add(h, r, 0.10 * w(h, r))
# loop 104-109 and 55-59 against the nearest core
for h in (104, 105, 106, 108):
    for r in [94, 96, 98, 100, 95, 97, 99, 8, 10, 115, 116, 119]:
        add(h, r, 0.22 * w(h, r))
for h in (55, 56, 57):
    for r in [60, 62, 66, 69, 71, 73, 26, 28, 16, 18]:
        add(h, r, 0.22 * w(h, r))


# ================================================================ 3. output
# Re-weight by sequence separation: ~3/4 of true side-chain contacts in a
# domain of this size are between residues >=24 apart, so a long-range pair of
# a given raw confidence is the better bet.  The boost is small enough that the
# best-determined hairpin ladders stay at the top.
def adj(key, sc):
    i, j = key
    return sc * (1.18 if (j - i) >= 24 else (1.0 if (j - i) >= 12 else 0.95))


ranked = sorted(((k, adj(k, v)) for k, v in pairs.items()),
                key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = [p for p in ranked if p[1] > 0.0][:NPAIR]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.3f\n" % (i, j, s))

print("wrote %d pairs to %s" % (len(ranked), OUT))
print("min |i-j| =", min(j - i for (i, j), _ in ranked))
print("long-range (|i-j|>=24) fraction in top 126: %.2f" %
      (sum(1 for (i, j), _ in ranked[:126] if j - i >= 24) / 126.0))
print("top 25:")
for (i, j), s in ranked[:25]:
    print("  %3d %-1s  %3d %-1s  %.3f" % (i, aa(i), j, aa(j), s))
