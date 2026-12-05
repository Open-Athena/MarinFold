#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_b7fb7f (L = 100).

Sequence (1-based):
QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE

RECOGNITION (from memory, no database lookups)
----------------------------------------------
This is a V-set immunoglobulin domain (antibody/TCR/CD8 variable-domain fold):
  * C15 ... C80          -> the canonical buried intradomain disulfide (Kabat C23/C88)
  * W25 in "W-F-R-Q"     -> the invariant framework-2 Trp (Kabat W35) that packs on
                            the disulfide; "WxRQ" is the V-domain FR2 signature
  * "...KDFRKEDSGKYYC"   -> the FR3 "…ED(S/T)..YYC" signature ending at C80
  * "...ALT-F-G-K-P..."  -> the FR4 "FGxG" J-segment-like motif; F90 is the buried
                            Phe (Kabat F98 of VL / W103 of VH)
  * "QKVTLTVKDFR"        -> FR3 E-strand, aligns to VL "TDFTLTISSL" (F71,L73,I75)
Closest relatives in memory: TCR V-alpha / CD8 (alpha or beta) variable domain
("EDSG..YYC..LMV..LTFGK" matches CD8-beta very well).  The exact family member is
uncertain; the FOLD is not.  FR1 looks ~7-8 residues short, i.e. the construct
appears to start inside the A strand, so only the A' half of strand A is present.

Essentially all of the ranked list below comes from memory of the V-set
immunoglobulin beta-sandwich, mapped onto this sequence by the anchors above and
checked against the hydrophobic periodicity of each segment.  Scores are
heuristic ranks, NOT probabilities.

TOPOLOGY ASSUMED (Greek-key beta sandwich, V-set)
-------------------------------------------------
Sheet I  (order D - E - B [- A, absent/truncated]) : all antiparallel
Sheet II (order C'' - C' - C - F - G - A')         : antiparallel except G//A' parallel
Strands (this numbering):
   A'   1-7     (QSTRVEE)          E 62-67   (KVTLTV)
   B    9-16    (SKVAISCS)         loop 68-75 (KDFRKEDS), F70 buried
   CDR1 17-22                      F 76-82   (GKYYCLM)
   C    23-28   (VHWFRQ)           CDR3 83-89 (VKNRALT)
   C'   35-39   (EFLVY)            FR4/G 90-100 (FGKPQDYYVEE)
   CDR2 40-46                      F90 buried under CDR3
   C''  43-45 / D 53-58 (KYSADK)
Buried (core-facing) positions used:
   A' 3,5 | B 11,13,15 | C 23,25,27 | C' 37,39 | C'' 43 | D 54,56,58
   E 63,65,67 | loop 70 | F 78,80,82 | G 90,96,98
Inter-sheet register: B over F (C15-C80 disulfide), E over C, D over C'/C'',
A' over G (parallel).
"""

SEQ = ("QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSS"
       "QKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE")
L = len(SEQ)
N_OUT = 190
OUT = "protein_b7fb7f_contacts.txt"

# ---------------------------------------------------------------------------
# Ranked candidate pairs, most confident first.
# Grouped by the structural argument that produced them.
# ---------------------------------------------------------------------------
RANKED = [
    # --- Tier A: the invariant core of every V-set domain -------------------
    (15, 80),   # C-C intradomain disulfide (Kabat 23-88)            [B x F]
    (25, 80),   # invariant Trp packs directly on the disulfide      [C-F ladder]
    (15, 25),   # ...and on the other Cys
    (13, 78),   # I21-Y86 equivalent, central core                   [B x F]
    (25, 63),   # W35-F71 equivalent                                 [C x E]
    (13, 63),   # B-E ladder, both core-facing
    (11, 65),   # B-E ladder, both core-facing
    (65, 78),   # L73-Y86 equivalent                                 [E x F]
    (27, 78),   # C-F ladder, inner face (Q37-Y86 equivalent)
    (90, 96),   # F98-L104 equivalent, FR4 core
    (23, 82),   # C-F ladder top (L33-Q90 equivalent)
    (63, 78),   # E x F core
    (26, 90),   # Y36-F98 equivalent (aromatic pair under CDR3)
    (54, 65),   # D-E ladder (F62-L73 equivalent)
    (82, 90),   # F-G ladder across CDR3 base
    (27, 37),   # C-C' ladder, inner face (Q37-L47 equivalent)
    (13, 80),   # B x F diagonal
    (25, 90),   # invariant Trp - buried FR4 Phe
    (15, 78),   # B x F diagonal
    (56, 63),   # D-E ladder
    # --- Tier B -------------------------------------------------------------
    (25, 39),   # C-C' (W35-Y49 equivalent)
    (80, 92),   # F-G ladder
    (11, 67),   # B-E alternative register
    (23, 80),   # C-F diagonal
    (27, 63),   # C x E, same rung
    (17, 23),   # base of CDR1 closes (25-33 equivalent)
    (25, 82),   # Trp reaches F-strand top
    (13, 65),   # B-E alternative register
    (5, 98),    # A'-G parallel pair (13-106 equivalent)
    (3, 96),    # A'-G parallel pair (11-104 equivalent)
    (11, 78),   # B x F
    (26, 79),   # C-F outer face (sheet-II outer / dimer face)
    (26, 38),   # C-C' outer face
    (78, 94),   # F-G ladder
    (90, 98),   # FR4 internal packing
    (15, 82),   # B x F diagonal
    (28, 36),   # C-C' outer face
    (54, 63),   # D-E diagonal
    (56, 37),   # D x C' cross-sheet
    (24, 81),   # C-F outer face
    (28, 77),   # C-F outer face
    (77, 95),   # F-G outer face, K-D salt bridge
    (54, 35),   # D x C' cross-sheet
    (70, 13),   # buried Phe of the E-F loop (L78 equivalent) into B
    (70, 63),   # same, onto E strand
    (25, 61),   # Trp down onto the D-E turn
    (82, 88),   # CDR3 base packing
    (81, 89),   # CDR3 base packing
    (81, 90),   # CDR3 base onto buried FR4 Phe
    (17, 82),   # CDR1 base onto F-strand top
    # --- Tier C -------------------------------------------------------------
    (79, 93),   # F-G outer face
    (58, 39),   # D x C'
    (37, 45),   # C'-C'' hairpin
    (37, 43),   # C'-C'' diagonal
    (24, 40),   # C-C' outer / CDR2 start
    (23, 39),   # C-C' diagonal
    (36, 90),   # FR2 outer onto FR4 Phe
    (36, 82),   # FR2 outer onto F-strand top
    (9, 67),    # B-E ladder, bottom
    (10, 66),   # B-E ladder, solvent face
    (12, 64),   # B-E ladder, solvent face
    (14, 62),   # B-E ladder, solvent face
    (53, 66),   # D-E ladder, solvent face
    (55, 64),   # D-E ladder, solvent face
    (7, 100),   # A'-G parallel, bottom
    (4, 97),    # A'-G, solvent face
    (6, 99),    # A'-G, solvent face
    (1, 94),    # A'-G, bottom
    (2, 95),    # A'-G
    (5, 96),    # A'-G diagonal
    (3, 98),    # A'-G diagonal
    (25, 37),   # Trp onto C'
    (63, 21),   # E strand under CDR1 (the "position 71" canonical contact)
    (63, 20),   # same
    (28, 65),   # C x E, bottom rung
    (58, 43),   # D x C''
    (56, 45),   # D x C''
    (18, 90),   # CDR1 onto FR4 Phe
    (92, 98),   # G strand internal
    (20, 84),   # CDR1 - CDR3 (D-K salt bridge across the top)
    (21, 85),   # CDR1 - CDR3
    # --- Tier D: plausible but speculative ----------------------------------
    (17, 25),
    (18, 23),
    (19, 85),
    (21, 40),
    (39, 46),
    (40, 46),
    (43, 54),
    (45, 54),
    (28, 35),
    (70, 11),
    (70, 78),
    (67, 74),
    (13, 67),
    (11, 63),
    (15, 63),
    (23, 78),
    (27, 80),
    (26, 82),
    (79, 96),
    (77, 93),
    (80, 94),
    (82, 96),
    (90, 94),
    (94, 100),
    (5, 100),
    (7, 98),
    (1, 96),
    (4, 99),
    (2, 97),
    (6, 97),
    (30, 36),
    (30, 37),
    (31, 38),
    (24, 38),
    (46, 54),
    (47, 54),
    (52, 58),
    (43, 50),
    (40, 50),
    (39, 50),
    (83, 89),
    (26, 84),
    (36, 83),
    (36, 85),
    (84, 92),
    (13, 82),
    (11, 80),
    (17, 80),
    (15, 23),
    (23, 84),
    (17, 78),
    (56, 67),
    (54, 67),
    (53, 67),
    (55, 66),
    (9, 65),
    (15, 61),
    (10, 64),
    (12, 62),
    (25, 78),
    (24, 79),
    (26, 77),
    (78, 92),
    (80, 90),
    (3, 97),
    (5, 97),
    (27, 39),
    (35, 45),
    (23, 41),
    (33, 39),
    (32, 39),
    (31, 37),
    (30, 38),
    (48, 54),
    (49, 56),
    (50, 56),
    (51, 58),
    (57, 64),
    (59, 65),
    (58, 65),
    (62, 70),
    (64, 70),
    (66, 70),
    (68, 78),
    (68, 74),
    (71, 95),
    (72, 95),
    (73, 79),
    (74, 80),
    (74, 82),
    (85, 20),
    (86, 20),
    (84, 19),
    (85, 90),
    (83, 90),
    (84, 36),
    (86, 36),
    (88, 25),
    (89, 25),
    (88, 36),
    (82, 89),
    (81, 88),
    (19, 63),
    (20, 65),
    (19, 65),
    (18, 25),
    (16, 23),
    (18, 82),
    (18, 80),
]

# ---------------------------------------------------------------------------
# Clean up: order each pair, enforce |i-j| >= 6, drop duplicates,
# drop glycines (no side chain -> essentially never a side-chain contact).
# ---------------------------------------------------------------------------
GLY = {i for i, a in enumerate(SEQ, 1) if a == 'G'}

pairs, seen = [], set()
for a, b in RANKED:
    i, j = min(a, b), max(a, b)
    if j - i < 6:
        continue
    if not (1 <= i and j <= L):
        continue
    if i in GLY or j in GLY:
        continue
    if (i, j) in seen:
        continue
    seen.add((i, j))
    pairs.append((i, j))

# ---------------------------------------------------------------------------
# Pad (if needed) with further pairs between buried positions, preferring
# large side chains and long-range pairs, so the file has exactly N_OUT lines.
# These tail lines are low-confidence filler.
# ---------------------------------------------------------------------------
BURIED = [3, 5, 11, 13, 15, 17, 23, 25, 27, 37, 39, 43, 54, 56, 58,
          63, 65, 67, 70, 78, 80, 82, 90, 96, 98]
SIZE = {'W': 5, 'F': 5, 'Y': 5, 'R': 5, 'K': 4, 'L': 4, 'I': 4, 'M': 4,
        'E': 4, 'Q': 4, 'H': 4, 'V': 3, 'C': 3, 'D': 3, 'N': 3, 'T': 2,
        'P': 2, 'S': 1, 'A': 1, 'G': 0}

filler = []
for ii in range(len(BURIED)):
    for jj in range(ii + 1, len(BURIED)):
        i, j = BURIED[ii], BURIED[jj]
        if j - i < 6 or (i, j) in seen or i in GLY or j in GLY:
            continue
        w = SIZE[SEQ[i - 1]] + SIZE[SEQ[j - 1]] + (1.5 if j - i >= 24 else 0)
        filler.append((-w, i, j))
filler.sort()
for _, i, j in filler:
    if len(pairs) >= N_OUT:
        break
    seen.add((i, j))
    pairs.append((i, j))

pairs = pairs[:N_OUT]
assert len(pairs) == N_OUT, len(pairs)

with open(OUT, "w") as fh:
    for r, (i, j) in enumerate(pairs):
        score = round(1.0 - 0.92 * r / (N_OUT - 1), 4)   # heuristic rank score
        fh.write(f"{i} {j} {score}\n")

print(f"wrote {len(pairs)} pairs to {OUT}")
