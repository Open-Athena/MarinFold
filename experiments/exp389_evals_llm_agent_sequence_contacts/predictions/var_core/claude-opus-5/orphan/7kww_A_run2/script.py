#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_542cc3 (62 aa), sequence only.

    NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK

REASONING (all from the sequence itself + general knowledge of folds)
---------------------------------------------------------------------
1. Periodicity / burial analysis

   * 2-13   "VSGVQG FLFHTD"  -> extended; alternation puts V2,(G4),Q6,F8,F10,T12
                                on one face (F8/F10 are the strongest buried
                                aromatics of the N-half), S3,V5,G7,L9,H11,D13
                                on the other.  G7 is read as a kink/bulge, so
                                2-13 is treated as one long, curved strand
                                occupying one position of the sheet.
   * 13-19  "DGKESYG"         -> loop (D-G turn motif, Gly/polar rich).
   * 20-31  "YRAFIN GVEIGI"   -> beta-hairpin with the classic Asn-Gly (N25-G26)
                                type-I' turn.  With that turn, residues
                                20,22,24 and 27,29,31 all point to the SAME
                                face: Y20,A22,I24,V27,I29,I31 = completely
                                apolar face; the opposite face is
                                R21,F23,N25,E28,G30,K32 = completely polar.
                                This two-faced split is the single strongest
                                signal in the sequence.
   * 32-33  "KD"              -> 2-residue turn.
   * 34-44  "IETVQG FQQII"    -> extended, kink at G39; buried face
                                I34,T36,Q38,F40,Q42,I44.
   * 45-46  "PS"              -> turn (Ile-Pro-Ser-Ile); I44/I47 paired.
   * 47-51  "INISH"           -> strand, buried face I47,I49,H51.
   * 52-62  "SDVEAIRKAMK"     -> amphipathic alpha-helix: wheel puts
                                V54,A56,I57,A60,M61 on one face and
                                D53,E55,R58,K59,K62 on the other.

2. Topology assumed
   Small antiparallel beta-barrel / strongly curved sheet, meander order
       b1(2-13) - b2(20-24) - b3(27-31) - b4(34-44) - b5(47-51) - back to b1
   (the three tight turns 25-26, 32-33 and 45-46 force b2-b3, b3-b4 and b4-b5
   to be neighbours; the barrel then closes b5 onto b1, which also places the
   N-terminus next to the C-terminal helix).  The C-terminal helix 52-62 lies
   on the outside of the barrel over the b1/b5 (and b4) surface, burying
   V54/I57/A60/M61 against V2,V5,L9,H11,F23,V37,I43.

3. Scoring
   score = (generic core term + explicit ladder/packing bonus)
           * separation factor * same-element penalty
   The generic core term is burial_i*burial_j*size_i*size_j, so Gly is
   effectively excluded and Ala/Ser/Thr strongly down-weighted; the bonus
   encodes the specific beta-ladder registers and helix packing above.
   Separation factor mildly favours |i-j| >= 24 (long-range), as expected
   for a compact domain of this size.
   Scores are heuristic ranks, NOT probabilities.
"""

import os

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ)
N_OUT = 118
OUTDIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- burial
# 0 = fully exposed, 1 = fully buried (hand-assigned from the analysis above)
burial = {
    1: 0.20, 2: 0.60, 3: 0.20, 4: 0.10, 5: 0.60, 6: 0.30, 7: 0.10,
    8: 0.95, 9: 0.65, 10: 0.95, 11: 0.35, 12: 0.50, 13: 0.20,
    14: 0.10, 15: 0.15, 16: 0.15, 17: 0.20, 18: 0.50, 19: 0.10,
    20: 0.85, 21: 0.20, 22: 0.50, 23: 0.60, 24: 0.90, 25: 0.20, 26: 0.10,
    27: 0.80, 28: 0.15, 29: 0.85, 30: 0.10, 31: 0.85, 32: 0.15, 33: 0.20,
    34: 0.80, 35: 0.15, 36: 0.40, 37: 0.50, 38: 0.40, 39: 0.10,
    40: 0.90, 41: 0.25, 42: 0.40, 43: 0.50, 44: 0.85, 45: 0.30, 46: 0.20,
    47: 0.90, 48: 0.25, 49: 0.90, 50: 0.20, 51: 0.50,
    52: 0.20, 53: 0.20, 54: 0.75, 55: 0.15, 56: 0.40, 57: 0.90,
    58: 0.25, 59: 0.15, 60: 0.50, 61: 0.80, 62: 0.15,
}

# side-chain "reach": Gly makes essentially no side-chain contacts
size = {'G': 0.05, 'A': 0.45, 'S': 0.50, 'C': 0.60, 'P': 0.50, 'T': 0.65,
        'V': 0.80, 'D': 0.75, 'N': 0.80, 'H': 0.90, 'K': 0.95, 'I': 1.00,
        'L': 1.00, 'M': 1.00, 'E': 1.00, 'Q': 1.00, 'R': 1.00, 'F': 1.00,
        'Y': 1.00, 'W': 1.00}

# ------------------------------------------- secondary-structure elements
ELEMENTS = [(1, 7), (8, 13), (14, 19), (20, 24), (25, 26), (27, 31),
            (32, 33), (34, 38), (39, 39), (40, 44), (45, 46), (47, 51),
            (52, 62)]


def elem(i):
    for k, (a, b) in enumerate(ELEMENTS):
        if a <= i <= b:
            return k
    return -1


# ------------------------------------------------------- explicit bonuses
bonus = {}


def add(pairs, w):
    for (i, j) in pairs:
        key = (min(i, j), max(i, j))
        bonus[key] = max(bonus.get(key, 0.0), w)


# --- hairpin b2(20-24)/b3(27-31), N25-G26 type-I' turn; 24<->27 register
add([(22, 29), (20, 31)], 3.0)                       # cross-strand, core face
add([(22, 31), (21, 28)], 1.6)                       # diagonal / R21-E28 bridge
add([(20, 29), (24, 31), (18, 33)], 1.1)

# --- hairpin b4(40-44)/b5(47-51), I-P-S turn; 44<->47 register
add([(42, 49), (40, 51)], 3.0)
add([(41, 48), (40, 49), (42, 51)], 1.8)
add([(38, 53), (44, 51), (40, 47)], 1.0)

# --- barrel closure b5(47-51) x b1(8-13)  (long range, N/C packing)
add([(8, 47), (10, 49)], 2.6)
add([(8, 49), (10, 47), (12, 51)], 2.1)
add([(10, 51), (12, 49), (11, 48), (8, 51)], 1.5)
add([(9, 48), (9, 50), (11, 50), (12, 47), (13, 50), (11, 51)], 1.0)

# --- b1(8-13) x b2(20-24): 8<->24, 10<->22, 12<->20
add([(8, 24)], 2.4)
add([(10, 22), (10, 24), (8, 22)], 1.5)
add([(12, 20), (10, 20), (12, 22), (9, 24), (13, 20)], 1.0)

# --- b3(27-31) x b4(34-38): 31<->34, 29<->36, 27<->38
add([(29, 36), (27, 38)], 1.9)
add([(29, 38), (27, 36), (28, 37), (25, 40), (29, 40), (31, 36)], 1.1)

# --- b1(2-13) long strand also abutting b4(34-44) across the barrel wall
add([(8, 40), (10, 38), (6, 40)], 1.4)
add([(8, 38), (8, 42), (10, 36), (2, 44), (5, 43), (5, 40), (12, 36)], 1.0)

# --- C-terminal helix 52-62 (face V54,A56,I57,A60,M61) on the barrel outside
add([(9, 57), (5, 57)], 2.0)
add([(9, 54), (9, 61), (2, 57), (23, 57), (47, 61), (43, 54)], 1.4)
add([(5, 54), (5, 61), (2, 54), (11, 57), (23, 61), (37, 54), (49, 57),
     (24, 57), (43, 57), (20, 61), (18, 54), (12, 61), (6, 57)], 1.0)
add([(2, 61), (11, 54), (24, 61), (20, 57), (47, 57), (50, 54), (44, 61),
     (31, 57), (34, 54), (27, 54), (13, 58), (40, 54)], 0.7)

# --- Y18 of the 14-19 loop packs back onto the barrel rim
add([(18, 49), (18, 31), (18, 24), (18, 47), (18, 29)], 0.9)

# --- surface polar / salt-bridge candidates (1/3 of real contacts are polar)
add([(16, 59), (35, 59), (28, 58), (33, 59), (32, 55), (21, 55), (13, 21),
     (16, 21), (15, 55), (35, 58), (25, 53), (48, 53), (1, 20), (3, 51)], 0.6)


# ------------------------------------------------------------- separation
def sep_factor(d):
    if d >= 24:
        return 1.15
    if d >= 18:
        return 1.00
    if d >= 12:
        return 0.90
    return 0.80


# ------------------------------------------------------------------ score
rows = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        bi, bj = burial[i], burial[j]
        si, sj = size[SEQ[i - 1]], size[SEQ[j - 1]]
        generic = 0.35 * bi * bj * si * sj
        b = bonus.get((i, j), 0.0) * si * sj
        s = (generic + b) * sep_factor(j - i)
        if elem(i) == elem(j) and j - i < 12:      # intra-element: not a contact
            s *= 0.12
        if s > 0:
            rows.append((s, i, j))

rows.sort(key=lambda r: (-r[0], r[1], r[2]))
rows = rows[:N_OUT]

smax = rows[0][0]
out = os.path.join(OUTDIR, "protein_542cc3_contacts.txt")
with open(out, "w") as fh:
    for s, i, j in rows:
        fh.write("%d %d %.3f\n" % (i, j, round(s / smax, 3)))

print("wrote", out, len(rows), "pairs")
for k, (s, i, j) in enumerate(rows[:20], 1):
    print("%3d  %2d %-2s %2d %-2s  sep%3d  %.3f" %
          (k, i, SEQ[i - 1], j, SEQ[j - 1], j - i, s / smax))
