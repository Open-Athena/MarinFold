#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_b7fb7f (100 aa).

Fold identification from sequence:
  Immunoglobulin V-set (IgV) beta-sandwich domain.
  Hallmark sequence motifs (1-based):
    - Strand A' (1-7):   Q1 S2 T3 R4 V5 E6 E7  (G8 S9 K10 = conserved IMGT-16 AB turn)
    - Strand B  (11-17): V11 A12 I13 S14 C15 S16 L17  (C15 = 1st-Cys, IMGT 23)
    - BC loop   (18-22): M18 A19 D20 E21 G22  (short 5-aa BC loop)
    - Strand C  (23-28): V23 H24 W25 F26 R27 Q28  (W25 = conserved Trp, IMGT 41)
    - CC' loop  (29-34): G29 K30 K31 P32 N33 P34  (6-aa CC' loop)
    - Strand C' (35-40): E35 F36 L37 V38 Y39 I40  (R27-E35 salt bridge; L37-V38 IgV bulge)
    - C'-C''    (41-46): S41 G42 (turn), I43 G44 S45 Q46 (Strand C'')
    - C''-D     (47-53): N47 P48 A49 A50 K51 D52 K53  (K53 = conserved IMGT-77 basic)
    - Strand D  (54-58): Y54 S55 A56 D57 K58  (Y54 = conserved IMGT-78 aromatic)
    - DE loop   (59-62): S59 S60 Q61 K62
    - Strand E  (63-67): V63 T64 L65 T66 V67  (L65 = conserved buried Leu)
    - EF 3_10   (68-74): K68 D69 F70 R71 K72 E73 D74  (F70 = buried cap; D74 = IMGT-98 Asp)
    - Strand F  (75-82): S75 G76 K77 Y78 Y79 C80 L81 M82  (Y78 = Tyr corner; C80 = 2nd-Cys)
    - FG loop   (83-87): V83 K84 N85 R86 A87
    - Strand G  (88-98): L88 T89 F90 G91 K92 P93 Q94 D95 Y96 Y97 V98  (LTFG + K92-P93 bulge)
    - C-term    (99-100): E99 E100

Scoring notes:
  Scores are heuristic confidence ranks (not calibrated probabilities), combining:
    1. Canonical IgV topology & packing class (disulfide, central/lower/upper core,
       conserved buried salt bridges, direct cross-strand beta-ladders on both core
       and solvent faces, diagonal beta-sheet packing, cap/loop interactions).
    2. Curved IgV beta-barrel 3D geometric distance consistency.
    3. Side-chain contact propensity (excluding Glycine, which lacks a side chain;
       penalizing small Ala/Ser/Thr; rewarding bulky aromatics, hydrophobics,
       and complementary charged/polar interactions).
"""

import math
import os

SEQ = (
    "QSTRVEEGSK"  #  1-10
    "VAISCSLMAD"  # 11-20
    "EGVHWFRQGK"  # 21-30
    "KPNPEFLVYI"  # 31-40
    "SGIGSQNPAA"  # 41-50
    "KDKYSADKSS"  # 51-60
    "QKVTLTVKDF"  # 61-70
    "RKEDSGKYYC"  # 71-80
    "LMVKNRALTF"  # 81-90
    "GKPQDYYVEE"  # 91-100
)
N_PAIRS = 190
L = len(SEQ)
assert L == 100

# Side-chain contact propensity weight (reflecting pyconfind side-chain contact rates)
SC_WEIGHT = {
    "W": 1.00, "Y": 0.98, "F": 0.97, "R": 0.94, "L": 0.94, "I": 0.94,
    "M": 0.92, "V": 0.90, "K": 0.89, "E": 0.88, "Q": 0.87, "H": 0.88,
    "C": 0.86, "D": 0.85, "N": 0.84, "P": 0.80,
    "T": 0.68, "A": 0.62, "S": 0.56, "G": 0.00,
}

POS_AA = set("KRH")
NEG_AA = set("DE")
HYDRO_AA = set("VILMFWYC")
AROM_AA = set("FWY")
POLAR_AA = set("KRHDEQNST")


def add_pair(store, i, j, base_score, label):
    """Register (min(i,j), max(i,j)) keeping the highest heuristic score."""
    if i > j:
        i, j = j, i
    if j - i < 6:
        return
    aa_i, aa_j = SEQ[i - 1], SEQ[j - 1]
    # Glycine has no side chain and essentially never forms a pyconfind contact
    if aa_i == "G" or aa_j == "G":
        return
    if (i, j) not in store or base_score > store[(i, j)][0]:
        store[(i, j)] = (base_score, label)


def build_curated_contacts():
    """
    Assemble tiered structural contact predictions for the IgV fold of protein_b7fb7f.
    Every tier reflects structural certainty and expected side-chain proximity.
    """
    c = {}

    # -------------------------------------------------------------------------
    # TIER 1 (Ranks ~1-20): Canonical IgV core pin, disulfide, conserved
    # buried salt bridge, and direct large-residue cross-strand contacts.
    # -------------------------------------------------------------------------
    tier1 = [
        (15, 80, 0.995, "B-F covalent disulfide"),
        (25, 80, 0.988, "C-F direct central core (W25-C80)"),
        (15, 25, 0.982, "B-C central core (C15-W25)"),
        (25, 65, 0.976, "C-E central core (W25-L65)"),
        (15, 65, 0.970, "B-E direct central core (C15-L65)"),
        (65, 80, 0.964, "E-F central core (L65-C80)"),
        (13, 78, 0.958, "B-F lower core (I13-Y78)"),
        (13, 67, 0.952, "B-E direct lower core (I13-V67)"),
        (67, 78, 0.946, "E-F lower core (V67-Y78)"),
        (26, 79, 0.940, "C-F direct outer-face aromatic stack (F26-Y79)"),
        (27, 78, 0.934, "C-F direct lower core (R27-Y78)"),
        (13, 25, 0.928, "B-C central core (I13-W25)"),
        (25, 37, 0.922, "C-C' direct central core (W25-L37)"),
        (54, 67, 0.916, "D-E direct lower core (Y54-V67)"),
        (27, 35, 0.910, "C-C' direct conserved salt bridge (R27-E35)"),
        (70, 78, 0.904, "EF-F lower-core aromatic stack (F70-Y78)"),
        (54, 70, 0.898, "D-EF lower-core aromatic stack (Y54-F70)"),
        (25, 78, 0.892, "C-F diagonal core aromatic (W25-Y78)"),
        (13, 65, 0.886, "B-E diagonal core (I13-L65)"),
        (26, 36, 0.880, "C-C' direct outer-face aromatic stack (F26-F36)"),
    ]
    for i, j, sc, lbl in tier1:
        add_pair(c, i, j, sc, lbl)

    # -------------------------------------------------------------------------
    # TIER 2 (Ranks ~21-50): High-confidence IgV inter-sheet core, direct
    # cross-strand ladders (including polar/charged pairs), and G/C' bulges.
    # -------------------------------------------------------------------------
    tier2 = [
        (17, 63, 0.874, "B-E direct upper core (L17-V63)"),
        (23, 82, 0.869, "C-F direct upper core (V23-M82)"),
        (37, 65, 0.864, "C'-E central core (L37-L65)"),
        (25, 38, 0.859, "C-C' bulge central core (W25-V38)"),
        (53, 74, 0.854, "C''D-EF conserved buried salt bridge (K53-D74)"),
        (37, 54, 0.849, "C'-D lower-central core (L37-Y54)"),
        (54, 65, 0.844, "D-E diagonal core (Y54-L65)"),
        (79, 90, 0.839, "F-G outer-face aromatic stack (Y79-F90)"),
        (38, 65, 0.834, "C'-E central core (V38-L65)"),
        (11, 70, 0.829, "B-EF lower core (V11-F70)"),
        (13, 70, 0.824, "B-EF lower core (I13-F70)"),
        (25, 67, 0.819, "C-E lower-central core (W25-V67)"),
        (17, 82, 0.814, "B-F upper core (L17-M82)"),
        (17, 23, 0.809, "B-C upper core (L17-V23)"),
        (23, 63, 0.804, "C-E upper core (V23-V63)"),
        (65, 78, 0.799, "E-F diagonal core (L65-Y78)"),
        (25, 63, 0.794, "C-E upper-central core (W25-V63)"),
        (37, 67, 0.789, "C'-E lower-central core (L37-V67)"),
        (38, 54, 0.784, "C'-D core inter-sheet (V38-Y54)"),
        (11, 67, 0.779, "B-E diagonal lower core (V11-V67)"),
        (77, 95, 0.774, "F-G direct outer-face salt bridge (K77-D95)"),
        (28, 77, 0.769, "C-F direct outer-face polar pair (Q28-K77)"),
        (81, 90, 0.764, "F-G direct outer-face hydrophobic (L81-F90)"),
        (70, 96, 0.759, "EF-G lower-core aromatic stack (F70-Y96)"),
        (11, 96, 0.754, "B-G lower-core inter-sheet (V11-Y96)"),
        (13, 96, 0.749, "B-G lower-core inter-sheet (I13-Y96)"),
        (78, 96, 0.744, "F-G diagonal core aromatic (Y78-Y96)"),
        (27, 74, 0.739, "C-EF conserved buried salt bridge (R27-D74)"),
        (17, 65, 0.734, "B-E diagonal core (L17-L65)"),
        (26, 81, 0.729, "C-F diagonal outer-face hydrophobic (F26-L81)"),
    ]
    for i, j, sc, lbl in tier2:
        add_pair(c, i, j, sc, lbl)

    # -------------------------------------------------------------------------
    # TIER 3 (Ranks ~51-100): Secondary IgV core contacts, diagonal ladders,
    # bottom/top core caps, Strand A'-G (and shared A/B) contacts, outer-face
    # polar & aromatic pairs.
    # -------------------------------------------------------------------------
    tier3 = [
        (17, 80, 0.724, "B-F upper-central core (L17-C80)"),
        (13, 80, 0.719, "B-F lower-central core (I13-C80)"),
        (23, 40, 0.714, "C-C' direct upper core (V23-I40)"),
        (24, 39, 0.709, "C-C' direct outer-face aromatic (H24-Y39)"),
        (24, 81, 0.704, "C-F direct outer-face pair (H24-L81)"),
        (78, 94, 0.699, "F-G direct core polar-aromatic (Y78-Q94)"),
        (17, 88, 0.694, "B-G upper core (L17-L88)"),
        (63, 82, 0.689, "E-F upper core (V63-M82)"),
        (82, 88, 0.684, "F-G direct upper core (M82-L88)"),
        (25, 82, 0.679, "C-F diagonal upper core (W25-M82)"),
        (70, 98, 0.674, "EF-G bottom core (F70-V98)"),
        (11, 98, 0.669, "B-G bottom core (V11-V98)"),
        (38, 63, 0.664, "C'-E upper core (V38-V63)"),
        (54, 78, 0.659, "D-F lower core aromatic (Y54-Y78)"),
        (28, 79, 0.654, "C-F diagonal outer-face polar-aromatic (Q28-Y79)"),
        (5, 98, 0.649, "A'-G direct bottom core (V5-V98)"),
        (5, 96, 0.644, "A'-G diagonal lower core (V5-Y96)"),
        (5, 11, 0.639, "A/A'-B bottom core (V5-V11, robust to A topology)"),
        (5, 70, 0.634, "A/A'-EF bottom core cap (V5-F70)"),
        (27, 67, 0.629, "C-E lower core (R27-V67)"),
        (40, 63, 0.624, "C'-E upper core (I40-V63)"),
        (17, 25, 0.619, "B-C diagonal upper core (L17-W25)"),
        (56, 65, 0.614, "D-E direct central core (A56-L65)"),
        (23, 88, 0.609, "C-G upper core (V23-L88)"),
        (80, 88, 0.604, "F-G diagonal core (C80-L88)"),
        (53, 78, 0.599, "C''D-F lower core (K53-Y78)"),
        (79, 92, 0.594, "F-G bulge outer-face cation-pi (Y79-K92)"),
        (28, 34, 0.589, "C-C' direct outer-face base (Q28-P34)"),
        (26, 34, 0.584, "C-C' diagonal outer-face (F26-P34)"),
        (35, 54, 0.579, "C'-D lower core (E35-Y54)"),
        (54, 74, 0.574, "D-EF lower core (Y54-D74)"),
        (67, 74, 0.569, "E-EF lower core (V67-D74)"),
        (4, 97, 0.564, "A'-G direct outer-face cation-pi (R4-Y97)"),
        (4, 95, 0.559, "A'-G diagonal outer-face salt bridge (R4-D95)"),
        (5, 13, 0.554, "A/A'-B lower core (V5-I13)"),
        (23, 38, 0.549, "C-C' diagonal upper core (V23-V38)"),
        (27, 37, 0.544, "C-C' diagonal core (R27-L37)"),
        (77, 97, 0.539, "F-G diagonal outer-face cation-pi (K77-Y97)"),
        (79, 93, 0.534, "F-G bulge outer-face (Y79-P93)"),
        (11, 78, 0.529, "B-F lower core (V11-Y78)"),
        (25, 35, 0.524, "C-C' diagonal IN-face (W25-E35)"),
        (57, 64, 0.519, "D-E direct outer-face polar pair (D57-T64)"),
        (28, 36, 0.514, "C-C' diagonal outer-face (Q28-F36)"),
        (35, 53, 0.509, "C'-C''D buried bottom salt bridge (E35-K53)"),
        (74, 96, 0.504, "EF-G lower core (D74-Y96)"),
        (25, 88, 0.499, "C-G upper-central core (W25-L88)"),
        (23, 65, 0.494, "C-E diagonal upper core (V23-L65)"),
        (15, 67, 0.489, "B-E diagonal core (C15-V67)"),
        (15, 63, 0.484, "B-E diagonal core (C15-V63)"),
        (4, 99, 0.479, "A'-G diagonal outer-face salt bridge (R4-E99)"),
    ]
    for i, j, sc, lbl in tier3:
        add_pair(c, i, j, sc, lbl)

    # -------------------------------------------------------------------------
    # TIER 4 (Ranks ~101-190): Tertiary core/edge pairs, C'' strand & loops,
    # secondary polar/charged surface pairs, small-residue cross-strand pairs,
    # and alternative A-B topology contacts.
    # -------------------------------------------------------------------------
    tier4 = [
        (25, 40, 0.474, "C-C' upper core (W25-I40)"),
        (37, 56, 0.469, "C'-D central core (L37-A56)"),
        (38, 56, 0.464, "C'-D central core (V38-A56)"),
        (40, 56, 0.459, "C'-D upper core (I40-A56)"),
        (27, 65, 0.454, "C-E diagonal core (R27-L65)"),
        (53, 70, 0.449, "C''D-EF lower core (K53-F70)"),
        (13, 94, 0.444, "B-G lower core (I13-Q94)"),
        (26, 77, 0.439, "C-F diagonal outer-face cation-pi (F26-K77)"),
        (79, 95, 0.434, "F-G diagonal outer-face (Y79-D95)"),
        (15, 78, 0.429, "B-F diagonal core (C15-Y78)"),
        (23, 80, 0.424, "C-F diagonal core (V23-C80)"),
        (27, 80, 0.419, "C-F diagonal core (R27-C80)"),
        (58, 65, 0.414, "D-E diagonal upper core (K58-L65)"),
        (37, 43, 0.409, "C'-C'' hydrophobic packing (L37-I43)"),
        (43, 63, 0.404, "C''-E upper core (I43-V63)"),
        (23, 58, 0.399, "C-D upper core (V23-K58)"),
        (40, 58, 0.394, "C'-D upper core (I40-K58)"),
        (43, 58, 0.389, "C''-D upper edge (I43-K58)"),
        (3, 96, 0.384, "A'-G direct IN-face (T3-Y96)"),
        (38, 67, 0.379, "C'-E lower-central core (V38-V67)"),
        (65, 82, 0.374, "E-F diagonal upper core (L65-M82)"),
        (18, 63, 0.369, "BC-E upper cap (M18-V63)"),
        (18, 82, 0.364, "BC-F upper cap (M18-M82)"),
        (18, 88, 0.359, "BC-G upper cap (M18-L88)"),
        (5, 67, 0.354, "A/A'-E lower core (V5-V67)"),
        (10, 69, 0.349, "AB-EF bottom surface salt bridge (K10-D69)"),
        (24, 79, 0.344, "C-F diagonal outer-face (H24-Y79)"),
        (26, 90, 0.339, "C-G concave outer-face aromatic (F26-F90)"),
        (36, 46, 0.334, "C'-C'' outer-face (F36-Q46)"),
        (74, 94, 0.329, "EF-G bottom polar network (D74-Q94)"),
        (53, 67, 0.324, "C''D-E lower edge (K53-V67)"),
        (27, 54, 0.319, "C-D lower core (R27-Y54)"),
        (20, 62, 0.314, "BC-DE top loop salt bridge (D20-K62)"),
        (21, 62, 0.309, "BC-DE top loop salt bridge (E21-K62)"),
        (12, 68, 0.304, "B-E direct outer-face (A12-K68)"),
        (16, 64, 0.299, "B-E direct outer-face (S16-T64)"),
        (14, 66, 0.294, "B-E direct outer-face (S14-T66)"),
        (24, 36, 0.289, "C-C' diagonal outer-face (H24-F36)"),
        (26, 39, 0.284, "C-C' diagonal outer-face (F26-Y39)"),
        (39, 46, 0.279, "C'-C'' outer-face (Y39-Q46)"),
        (37, 46, 0.274, "C'-C'' edge (L37-Q46)"),
        (38, 45, 0.269, "C'-C'' direct IN-face (V38-S45)"),
        (43, 56, 0.264, "C''-D core edge (I43-A56)"),
        (35, 67, 0.259, "C'-E lower core (E35-V67)"),
        (27, 70, 0.254, "C-EF bottom core (R27-F70)"),
        (53, 73, 0.249, "C''D-EF surface salt bridge (K53-E73)"),
        (51, 73, 0.244, "C''D-EF surface salt bridge (K51-E73)"),
        (6, 97, 0.239, "A'-G diagonal outer-face (E6-Y97)"),
        (3, 13, 0.234, "A-B alt-topology IN-face (T3-I13)"),
        (11, 94, 0.229, "B-G lower core (V11-Q94)"),
        (70, 94, 0.224, "EF-G lower core (F70-Q94)"),
        (83, 90, 0.219, "FG hairpin outer-face (V83-F90)"),
        (83, 89, 0.214, "FG hairpin base (V83-T89)"),
        (81, 89, 0.209, "F-G outer-face (L81-T89)"),
        (56, 63, 0.204, "D-E diagonal core (A56-V63)"),
        (56, 67, 0.199, "D-E diagonal core (A56-V67)"),
        (57, 66, 0.194, "D-E diagonal outer-face (D57-T66)"),
        (18, 64, 0.189, "BC-E outer top (M18-T64)"),
        (18, 62, 0.184, "BC-DE top loop (M18-K62)"),
        (20, 84, 0.179, "BC-FG top loop salt bridge (D20-K84)"),
        (21, 86, 0.174, "BC-FG top loop salt bridge (E21-R86)"),
        (20, 86, 0.169, "BC-FG top loop salt bridge (D20-R86)"),
        (21, 84, 0.164, "BC-FG top loop salt bridge (E21-K84)"),
        (35, 56, 0.159, "C'-D core (E35-A56)"),
        (52, 71, 0.154, "C''D-EF surface salt bridge (D52-R71)"),
        (52, 72, 0.149, "C''D-EF surface salt bridge (D52-K72)"),
        (7, 68, 0.144, "A'-E bottom surface salt bridge (E7-K68)"),
        (6, 68, 0.139, "A'-E bottom surface salt bridge (E6-K68)"),
        (43, 65, 0.134, "C''-E upper-central core (I43-L65)"),
        (25, 43, 0.129, "C-C'' upper core (W25-I43)"),
        (23, 43, 0.124, "C-C'' upper edge (V23-I43)"),
        (17, 83, 0.119, "B-FG upper cap (L17-V83)"),
        (15, 88, 0.114, "B-G central-upper core (C15-L88)"),
        (63, 88, 0.109, "E-G upper core (V63-L88)"),
        (75, 97, 0.104, "F-G direct outer-face (S75-Y97)"),
        (55, 66, 0.099, "D-E direct outer-face (S55-T66)"),
        (55, 68, 0.094, "D-E diagonal outer-face (S55-K68)"),
        (58, 64, 0.089, "D-E turn edge (K58-T64)"),
        (14, 68, 0.084, "B-E diagonal outer-face (S14-K68)"),
        (16, 62, 0.079, "B-DE outer edge (S16-K62)"),
        (3, 94, 0.074, "A'-G diagonal IN-face (T3-Q94)"),
        (3, 11, 0.069, "A/A'-B bottom core (T3-V11)"),
        (3, 70, 0.064, "A/A'-EF bottom core (T3-F70)"),
        (1, 94, 0.059, "A'-G N-term edge (Q1-Q94)"),
        (2, 95, 0.054, "A'-G outer edge (S2-D95)"),
        (4, 12, 0.049, "A-B alt-topology outer-face (R4-A12)"),
        (4, 14, 0.044, "A-B alt-topology outer-face (R4-S14)"),
        (37, 49, 0.039, "C'-C''D bottom edge (L37-A49)"),
        (37, 50, 0.034, "C'-C''D bottom edge (L37-A50)"),
        (12, 66, 0.029, "B-E diagonal outer-face (A12-T66)"),
    ]
    for i, j, sc, lbl in tier4:
        add_pair(c, i, j, sc, lbl)

    return c


def main():
    contacts = build_curated_contacts()
    ranked = sorted(contacts.items(), key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]))

    assert len(ranked) >= N_PAIRS, f"Need {N_PAIRS} pairs, got {len(ranked)}"
    ranked = ranked[:N_PAIRS]

    # Strict validation checks
    seen = set()
    prev_score = 2.0
    for (i, j), (score, _) in ranked:
        assert 1 <= i < j <= L, f"Out of range: {i} {j}"
        assert j - i >= 6, f"Seq sep < 6: {i} {j}"
        assert (i, j) not in seen, f"Duplicate pair: {i} {j}"
        assert SEQ[i - 1] != "G" and SEQ[j - 1] != "G", f"Glycine contact: {i} {j}"
        assert score <= prev_score, f"Not sorted: {score} > {prev_score}"
        seen.add((i, j))
        prev_score = score

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_b7fb7f_contacts.txt")
    with open(out_path, "w") as f:
        for (i, j), (score, _) in ranked:
            f.write(f"{i} {j} {score:.4f}\n")

    # Print summary statistics for verification
    for cut in (20, 50, 100, 190):
        sub = ranked[:cut]
        lr = sum(1 for (i, j), _ in sub if j - i >= 24)
        pol = sum(
            1 for (i, j), _ in sub
            if (SEQ[i - 1] in POLAR_AA) or (SEQ[j - 1] in POLAR_AA)
        )
        both_pol = sum(
            1 for (i, j), _ in sub
            if (SEQ[i - 1] in POLAR_AA) and (SEQ[j - 1] in POLAR_AA)
        )
        small = sum(
            1 for (i, j), _ in sub
            if SEQ[i - 1] in "AST" or SEQ[j - 1] in "AST"
        )
        print(
            f"Top {cut:3d}: long-range(|i-j|>=24)={lr:3d} ({100*lr/cut:4.1f}%), "
            f"has-polar={pol:3d} ({100*pol/cut:4.1f}%), "
            f"both-polar={both_pol:2d} ({100*both_pol/cut:4.1f}%), "
            f"has-AST={small:2d} ({100*small/cut:4.1f}%)"
        )
    print(f"Wrote {len(ranked)} contacts to {out_path}")


if __name__ == "__main__":
    main()
