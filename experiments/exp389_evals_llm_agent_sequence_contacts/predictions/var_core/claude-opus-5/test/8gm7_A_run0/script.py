#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_bc2093 (170 aa) from sequence alone.

Model (built by hand from the sequence, see summary):
  The sequence contains an internal duplication: segment ~9-49 and segment
  ~97-149 align (YIFDK/CVIIF ... IAFMFLK|DG / DTVIDYVE|CNG ... TYFMYH|DG /
  ETLAVARLI|D ...).  Each repeat is an antiparallel beta meander of 5 strands
  separated by tight DG / NG / GKG turns.  The two meanders are assumed to
  stack as a pseudo-two-fold beta sandwich (flattened 10-stranded barrel),
  closing at two corners: b5-b8 and b12-b1.  An inserted subdomain
  (two acidic/amphipathic helices 50-59, 64-72 plus a small hairpin 78-94)
  caps one end; a C-terminal amphipathic helix (156-169) packs back on the
  sandwich.

  Strand order round the barrel:
      b1 b2 b3 b4 b5 | b8 b9 b10 b11 b12 | (back to b1)
  so the face-to-face (cross-sandwich) stacking pairs are
      b1/b12, b2/b11, b3/b10, b4/b9, b5/b8.

Registers for the hairpins come from the turn motifs; the cross-sandwich
registers come from propagating the in-sheet registers round the barrel and
imposing the two-fold (axis perpendicular to the strands, between b3 and b10).

Scores are heuristic confidence ranks, NOT probabilities.
"""

SEQ = ("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRV"
       "KAGKYPENCVVKELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAG"
       "KGNYKVAAVKLKRNEPCLTREEFLKKVEECRK")
L = len(SEQ)
assert L == 170
NPRED = 323

def aa(i):               # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- weights
# generic propensity to make a side-chain contact (Gly ~ none, Ala/Ser/Thr few)
W = {'G': 0.05, 'A': 0.40, 'S': 0.45, 'T': 0.55, 'P': 0.40, 'C': 0.75,
     'V': 0.85, 'I': 0.95, 'L': 0.95, 'M': 0.95, 'F': 1.00, 'Y': 1.00,
     'W': 1.00, 'H': 0.85, 'K': 0.90, 'R': 0.95, 'E': 0.85, 'Q': 0.85,
     'N': 0.70, 'D': 0.70}
# burial propensity, used for the cross-sandwich (core) contacts
B = {'G': 0.10, 'A': 0.55, 'S': 0.35, 'T': 0.45, 'P': 0.30, 'C': 0.90,
     'V': 1.00, 'I': 1.00, 'L': 1.00, 'M': 1.00, 'F': 1.00, 'Y': 0.85,
     'W': 0.95, 'H': 0.60, 'K': 0.35, 'R': 0.40, 'E': 0.30, 'Q': 0.35,
     'N': 0.30, 'D': 0.25}

def w2(i, j):
    return (W[aa(i)] * W[aa(j)]) ** 0.5

def b2(i, j):
    return (B[aa(i)] * B[aa(j)]) ** 0.5

# ---------------------------------------------------------- secondary str.
STRAND = {
    'b1':  (10, 15), 'b2':  (20, 26), 'b3':  (29, 34), 'b4':  (37, 43),
    'b5':  (45, 49), 'b6':  (78, 83), 'b7':  (90, 94), 'b8':  (99, 104),
    'b9':  (109, 115), 'b10': (119, 127), 'b11': (133, 138), 'b12': (141, 149),
}
HELIX = {'a1': (50, 59), 'a2': (64, 73), 'a3': (156, 169)}

# ------------------------------------------------- in-sheet (H-bonded) pairs
# (strandA, strandB, register c with i+j = c, base confidence)
SHEET = [
    ('b2', 'b3',  55, 1.00),   # K26-D27-G28-T29  classic type I' DG turn
    ('b3', 'b4',  71, 1.00),   # H34-D35-G36-R37  classic DG turn
    ('b9', 'b10', 235, 1.00),  # C116-N117-G118-E119  NG turn
    ('b10', 'b11', 260, 0.92), # D128-E129-P130-G131-K132 loop
    ('b11', 'b12', 279, 0.88), # G138-K139-G140-N141 turn
    ('b8', 'b9',  213, 0.88),  # G105-F106-Q107-D108 loop
    ('b1', 'b2',   35, 0.90),  # P16-R17-E18-R19 loop
    ('b4', 'b5',   89, 0.68),  # K44-P45 turn
    ('b6', 'b7',  173, 0.55),  # P84..G89 loop, weakest hairpin call
    # the two corners of the flattened barrel (also H-bonded neighbours)
    ('b5', 'b8',  152, 0.45),
    ('b12', 'b1', 155, 0.45),
]

# ------------------------------------------- cross-sandwich (face-to-face)
CROSS = [
    ('b3', 'b10', 156, 0.62),
    ('b2', 'b11', 159, 0.58),
    ('b4', 'b9',  150, 0.58),
    ('b1', 'b12', 155, 0.50),
    ('b5', 'b8',  152, 0.46),
]

pairs = {}   # (i,j) -> score

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if aa(i) == 'G' or aa(j) == 'G':
        s *= 0.12
    if pairs.get((i, j), 0.0) < s:
        pairs[(i, j)] = s

# --- 1. in-sheet cross-strand pairs ---------------------------------------
for A, Bs, c, base in SHEET:
    a0, a1 = STRAND[A]
    b0, b1_ = STRAND[Bs]
    for i in range(a0 - 1, a1 + 2):
        for d, fac in ((0, 1.00), (2, 0.62), (-2, 0.62), (4, 0.26), (-4, 0.26)):
            j = c - i + d
            if not (b0 - 1 <= j <= b1_ + 1) or not (1 <= i <= L and 1 <= j <= L):
                continue
            # residues just outside the assigned strand (in the turn/loop)
            # are far less reliable
            edge = 1.0
            if i < a0 or i > a1:
                edge *= 0.45
            if j < b0 or j > b1_:
                edge *= 0.45
            add(i, j, base * fac * edge * w2(i, j))

# alternative registers (hedge) for the two least certain hairpins
for c, base in ((215, 0.30),):                      # b8/b9 shifted
    for i in range(99, 107):
        j = c - i
        if 108 <= j <= 116:
            add(i, j, base * w2(i, j))
for c, base in ((277, 0.28),):                      # b11/b12 shifted
    for i in range(132, 139):
        j = c - i
        if 140 <= j <= 150:
            add(i, j, base * w2(i, j))

# --- 2. cross-sandwich core contacts --------------------------------------
for A, Bs, c, base in CROSS:
    a0, a1 = STRAND[A]
    b0, b1_ = STRAND[Bs]
    for i in range(a0, a1 + 1):
        for d, fac in ((0, 1.00), (1, 0.78), (-1, 0.78), (2, 0.58), (-2, 0.58),
                       (3, 0.34), (-3, 0.34)):
            j = c - i + d
            if b0 <= j <= b1_:
                add(i, j, base * fac * (0.45 + 0.55 * b2(i, j)) * w2(i, j))

# --- 3. the inserted helical subdomain (50-98) ----------------------------
# a1 (50-59) / a2 (64-73) amphipathic packing: faces L53,F56 and L65,I66,V69
for i, j, s in [(53, 65, 0.34), (53, 69, 0.32), (56, 65, 0.34), (56, 69, 0.30),
                (52, 66, 0.24), (57, 68, 0.20), (56, 66, 0.26), (53, 66, 0.26),
                (49, 65, 0.18), (57, 64, 0.18), (56, 70, 0.18), (60, 66, 0.16)]:
    add(i, j, s)
# a2 against the b6/b7 hairpin
for i, j, s in [(65, 83, 0.26), (66, 83, 0.26), (69, 80, 0.26), (66, 80, 0.24),
                (69, 79, 0.22), (70, 79, 0.18), (74, 79, 0.18), (73, 78, 0.16),
                (65, 86, 0.20), (66, 86, 0.20), (69, 83, 0.20), (74, 90, 0.16)]:
    add(i, j, s)
# the b6/b7 hairpin and the 86-98 loop lie against the b5/b8 corner
for i, j, s in [(79, 99, 0.22), (80, 102, 0.22), (83, 101, 0.22), (86, 102, 0.20),
                (90, 103, 0.20), (90, 100, 0.18), (93, 100, 0.18), (91, 99, 0.16),
                (86, 99, 0.18), (93, 103, 0.16), (83, 103, 0.16), (79, 48, 0.14),
                (80, 46, 0.14), (83, 46, 0.14), (90, 106, 0.14), (93, 106, 0.14)]:
    add(i, j, s)
# a1/a2 sit over the b4-b5 / b8 end of the sandwich
for i, j, s in [(53, 46, 0.18), (56, 48, 0.18), (53, 43, 0.16), (56, 41, 0.16),
                (65, 41, 0.14), (66, 43, 0.14), (69, 104, 0.12), (66, 104, 0.12)]:
    add(i, j, s)

# --- 4. C-terminal helix a3 (156-169) -------------------------------------
# buried face: C155, L156, F161, L162, V165, C168 -> packs on b12/b11 and b1
for i, j, s in [(142, 161, 0.30), (144, 162, 0.30), (147, 161, 0.28),
                (149, 162, 0.28), (144, 165, 0.26), (147, 165, 0.26),
                (136, 165, 0.22), (142, 165, 0.22), (145, 162, 0.20),
                (149, 165, 0.22), (142, 158, 0.18), (147, 168, 0.18),
                (149, 168, 0.18), (136, 161, 0.18), (134, 161, 0.16),
                (144, 161, 0.22), (146, 165, 0.16), (143, 162, 0.16),
                (141, 156, 0.16), (144, 156, 0.16), (149, 156, 0.16),
                (152, 161, 0.14), (151, 162, 0.14), (155, 162, 0.14)]:
    add(i, j, s)
# a3 against the N-terminal strand b1 / N-terminus and a1 (charge pairing)
for i, j, s in [(11, 161, 0.18), (12, 162, 0.18), (13, 165, 0.16),
                (12, 165, 0.14), (13, 161, 0.16), (2, 162, 0.12),
                (4, 161, 0.12), (2, 13, 0.12), (4, 11, 0.12),
                (52, 164, 0.13), (55, 163, 0.13), (51, 167, 0.11),
                (55, 167, 0.11), (56, 164, 0.12), (56, 161, 0.12)]:
    add(i, j, s)

# --- 5. generic filler: hydrophobic long-range pairs ----------------------
CORE = [11, 12, 13, 20, 22, 23, 24, 25, 29, 30, 31, 32, 33, 38, 39, 40, 41, 43,
        46, 48, 79, 80, 83, 86, 90, 93, 99, 100, 101, 102, 103, 106, 110, 111,
        113, 114, 121, 123, 126, 127, 133, 134, 136, 142, 144, 147, 149, 156,
        161, 162, 165, 168]
for a_i in range(len(CORE)):
    for b_i in range(a_i + 1, len(CORE)):
        i, j = CORE[a_i], CORE[b_i]
        if j - i < 12:
            continue
        s = 0.045 * b2(i, j) * (1.0 - min(1.0, (j - i) / 300.0))
        add(i, j, s)

# ------------------------------------------------------------------ output
ranked = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:NPRED]
assert len(ranked) == NPRED, len(ranked)

import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_bc2093_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))
print("wrote", out, len(ranked), "pairs")
