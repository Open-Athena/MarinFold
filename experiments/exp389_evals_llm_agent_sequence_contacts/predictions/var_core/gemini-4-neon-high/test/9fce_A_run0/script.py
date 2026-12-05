#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_3c5cb5 (L = 229).

Sequence-based fold & burial analysis:
  Recognized fold: Class I SAM-dependent Rossmann-like methyltransferase
  (7-stranded beta-sheet topology: b3^ b2^ b1^ b4^ b5^ b7v b6^).

  Signature sequence motifs identified directly from the sequence:
    - Motif I  (b1 + P-loop): 51-VLDLGAGTG-59
    - Motif II (b2 ribose Asp): 73-EVVLVD-78
    - Motif III (b3 adenine): 97-VTVQTGD-103
    - Motif IV (b4 + catalytic loop): 113-FDAVVSGLAIHHL-125
    - Motif V  (PGG + b5): 143-PGGVFVNVE-151
    - C-terminal b6 (191-FDVCID-196), helical hairpin aF1/aF2 (197-220),
      and C-terminal antiparallel b7 (221-FATYAGWVS-229).

  Face convention for the central 7-stranded beta-sheet:
    - Face A (SAM/active-site face): packed against aZ (31-45), aD (131-142),
      and aE (179-190).
    - Face B (opposite face): packed against aA (60-69) and aB (80-88) over
      b3-b2-b1; b5-b7-b6 Face B is more solvent-facing / C-term flanked.

  Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import os
from collections import Counter

SEQ = (
    "GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELPDSEVVLVDR"
    "SELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREALRPGGVFVNVEQVQGPLP"
    "HLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFRSVDCLAKDFRFATYAGWVS"
)
L = len(SEQ)
N_OUT = 435

# Residue side-chain contact propensity (pyconfind-aware heuristic):
# Gly has no side chain (excluded); Ala/Ser/Thr are small; large hydrophobics,
# aromatics, and long charged/polar side chains form the most contacts.
SIZE_BONUS = {
    "W": 0.036, "F": 0.034, "Y": 0.032,
    "L": 0.030, "I": 0.030, "M": 0.028, "V": 0.026,
    "R": 0.028, "K": 0.024, "E": 0.022, "Q": 0.022, "H": 0.022,
    "D": 0.018, "N": 0.018, "C": 0.018, "P": 0.008,
    "T": -0.008, "S": -0.014, "A": -0.018,
    "G": -9.99,
}

HYDROPHOBIC = set("ILVMFWYC")
SMALL_POLAR = set("AST")
POS_CHARGE = set("RK")
NEG_CHARGE = set("DE")
POLAR = set("DEKRQNHSTYC")
HBOND_POLAR = set("DEKRQNHSTY")


def chem_adjustment(a1: str, a2: str, is_sheet_direct: bool = False) -> float:
    """Adjust base structural confidence for side-chain size & chemistry."""
    if a1 == "G" or a2 == "G":
        return -10.0
    adj = 0.5 * (SIZE_BONUS[a1] + SIZE_BONUS[a2])
    # Penalize two tiny side chains touching (A/S/T with A/S/T)
    if a1 in SMALL_POLAR and a2 in SMALL_POLAR:
        adj -= 0.075
    # Reward favorable opposite-charge salt bridges
    if (a1 in POS_CHARGE and a2 in NEG_CHARGE) or (a1 in NEG_CHARGE and a2 in POS_CHARGE):
        adj += 0.048
    # Reward polar H-bond pairs straight across a beta-ladder
    elif is_sheet_direct and (a1 in HBOND_POLAR and a2 in HBOND_POLAR):
        if not ((a1 in POS_CHARGE and a2 in POS_CHARGE) or (a1 in NEG_CHARGE and a2 in NEG_CHARGE)):
            adj += 0.025
    # Mild penalty for same-charge pairs unless specifically active-site/structural
    if (a1 in POS_CHARGE and a2 in POS_CHARGE) or (a1 in NEG_CHARGE and a2 in NEG_CHARGE):
        adj -= 0.065
    # Reward large hydrophobic-hydrophobic core packing
    if a1 in HYDROPHOBIC and a2 in HYDROPHOBIC:
        adj += 0.018
    return adj


def add_pair(contacts: dict, i: int, j: int, base_score: float, tag: str):
    """Register candidate contact (1-based) keeping highest confidence score."""
    if i == j:
        return
    if i > j:
        i, j = j, i
    if i < 1 or j > L or (j - i) < 6:
        return
    a1, a2 = SEQ[i - 1], SEQ[j - 1]
    if a1 == "G" or a2 == "G":
        return
    is_direct = tag.startswith("sheet_direct")
    score = base_score + chem_adjustment(a1, a2, is_sheet_direct=is_direct)
    if (i, j) not in contacts or score > contacts[(i, j)][0]:
        contacts[(i, j)] = (score, tag)


def build_contacts() -> list:
    contacts = {}

    # =========================================================================
    # 1. CENTRAL 7-STRANDED BETA-SHEET: b3^ - b2^ - b1^ - b4^ - b5^ - b7v - b6^
    #    Column parity: odd columns -> Face B, even columns -> Face A.
    # =========================================================================
    sheet = {
        "b3": {1: 95, 2: 96, 3: 97, 4: 98, 5: 99, 6: 100, 7: 101},
        "b2": {1: 73, 2: 74, 3: 75, 4: 76, 5: 77, 6: 78},
        "b1": {1: 50, 2: 51, 3: 52, 4: 53, 5: 54, 6: 55},
        "b4": {1: 114, 2: 115, 3: 116, 4: 117, 5: 118, 6: 119},
        "b5": {1: 145, 2: 146, 3: 147, 4: 148, 5: 149, 6: 150, 7: 151},
        "b7": {1: 228, 2: 227, 3: 226, 4: 225, 5: 224, 6: 223, 7: 222, 8: 221},
        "b6": {1: 190, 2: 191, 3: 192, 4: 193, 5: 194, 6: 195, 7: 196},
    }

    # Direct same-face cross-strand pairs (highest structural certainty)
    strand_pairs = [
        ("b2", "b1", 0.945),  # Rossmann Motif I-II core
        ("b1", "b4", 0.940),  # Central Rossmann seam
        ("b4", "b5", 0.935),  # Core Motif IV-V seam
        ("b3", "b2", 0.915),  # Outer left Rossmann seam
        ("b5", "b7", 0.885),  # Antiparallel b5-b7 seam
        ("b7", "b6", 0.875),  # Antiparallel b7-b6 seam
    ]

    for s_left, s_right, base in strand_pairs:
        dL, dR = sheet[s_left], sheet[s_right]
        for col in range(1, 8):
            if col in dL and col in dR:
                p1, p2 = dL[col], dR[col]
                # Slightly reduce terminal col 1 / col 7 edge pairs unless salt bridge
                edge_pen = 0.030 if col in (1, 7) else 0.0
                add_pair(contacts, p1, p2, base - edge_pen, f"sheet_direct:{s_left}-{s_right}")

        # Converging twisted-sheet diagonals (right-handed beta-sheet twist):
        #   Face A (even cols): Left(c+2) leans toward Right(c)
        #   Face B (odd cols) : Left(c) leans toward Right(c+2)
        for col in range(1, 8):
            if col % 2 == 0:  # Face A
                if (col + 2) in dL and col in dR:
                    add_pair(contacts, dL[col + 2], dR[col], base - 0.070, f"sheet_diagA:{s_left}-{s_right}")
                if col in dL and (col + 2) in dR:
                    add_pair(contacts, dL[col], dR[col + 2], base - 0.155, f"sheet_diagA2:{s_left}-{s_right}")
            else:  # Face B
                if col in dL and (col + 2) in dR:
                    add_pair(contacts, dL[col], dR[col + 2], base - 0.070, f"sheet_diagB:{s_left}-{s_right}")
                if (col + 2) in dL and col in dR:
                    add_pair(contacts, dL[col + 2], dR[col], base - 0.155, f"sheet_diagB2:{s_left}-{s_right}")

    # Extra boost for b7-b6 top diagonal I195-F221 (c6 on b6 with c8 on b7)
    add_pair(contacts, 195, 221, 0.815, "sheet_diagA:b7-b6_top")
    # Extra boost for b2-b3 (75V-99V) which is valid in both Reg 0 diag & Reg -2 direct
    add_pair(contacts, 75, 99, 0.830, "sheet_b2-b3_robust")

    # =========================================================================
    # 2. CORE HELIX-SHEET PACKING (Face A & Face B)
    # =========================================================================

    # --- 2a. aD (131-142, muH=1.11) on Face A packing onto b4 (115A,117V) & b5 (146V,148V,150V) ---
    aD_sheet = [
        # Dead-center core (highest confidence)
        (137, 148, 0.915), (117, 137, 0.905), (134, 148, 0.900),
        (134, 150, 0.900), (117, 133, 0.895), (141, 148, 0.890),
        (137, 146, 0.875), (133, 150, 0.870), (137, 150, 0.840),
        (133, 148, 0.835), (115, 137, 0.845), (115, 141, 0.835),
        (117, 140, 0.820), (140, 146, 0.815), (140, 148, 0.770),
        (115, 140, 0.750), (133, 146, 0.710), (134, 146, 0.720),
        # aD flank (F134, L141, I137) reaching across b5 to b7 (Face A: W227, A225, T223, F221)
        (141, 227, 0.825), (137, 227, 0.765), (134, 225, 0.765),
        (134, 223, 0.755), (134, 221, 0.745), (137, 225, 0.750),
        (141, 225, 0.755), (134, 227, 0.715), (140, 227, 0.700),
        # aD top polar/charged near b4/b5 C-term
        (133, 120, 0.745), (133, 122, 0.755), (134, 122, 0.730),
        (134, 125, 0.735), (133, 125, 0.740), (138, 150, 0.690),
        (138, 151, 0.680), (131, 125, 0.695), (132, 123, 0.680),
        (132, 124, 0.685),
    ]
    for i, j, sc in aD_sheet:
        add_pair(contacts, i, j, sc, "aD_sheet")

    # --- 2b. aA (60-69) on Face B packing onto b1 (52L,54L), b2 (75V,77V), b4 (116V) ---
    aA_sheet = [
        (52, 65, 0.915), (52, 66, 0.900), (54, 65, 0.905),
        (65, 75, 0.910), (65, 77, 0.895), (66, 75, 0.905),
        (66, 77, 0.895), (52, 69, 0.885), (69, 75, 0.840),
        (54, 61, 0.845), (54, 62, 0.840), (62, 77, 0.835),
        (61, 77, 0.825), (54, 66, 0.825), (52, 61, 0.780),
        (52, 62, 0.770), (62, 75, 0.765), (60, 77, 0.760),
        (61, 75, 0.750), (69, 77, 0.740), (60, 54, 0.765),
        # Surface salt bridges / polar contacts at aA bottom <-> b1/b2 N-term
        (50, 68, 0.805), (50, 69, 0.775), (67, 73, 0.720),
        (68, 73, 0.650), (50, 71, 0.745), (52, 71, 0.690),
        # aA beta1-facing flank (L61, I65, L69) contacting b4 Face B (V116, S118, D114)
        (65, 116, 0.820), (61, 116, 0.805), (61, 118, 0.745),
        (65, 118, 0.725), (69, 116, 0.750), (69, 114, 0.700),
        (68, 114, 0.650), (61, 52, 0.780),
        # aA bottom near b3 bottom
        (69, 97, 0.715), (66, 97, 0.705),
    ]
    for i, j, sc in aA_sheet:
        add_pair(contacts, i, j, sc, "aA_sheet")

    # --- 2c. aB (80-88 + F91) on Face B packing onto b2 (75V,77V), b3 (97V,99V), aA ---
    aB_pack = [
        # aB <-> b2 & b3
        (75, 83, 0.895), (83, 97, 0.890), (83, 99, 0.890),
        (77, 83, 0.845), (75, 82, 0.855), (84, 97, 0.840),
        (84, 99, 0.835), (87, 97, 0.835), (75, 87, 0.820),
        (75, 84, 0.815), (82, 99, 0.820), (82, 97, 0.770),
        (80, 99, 0.775), (87, 99, 0.770), (77, 84, 0.760),
        (80, 101, 0.715), (83, 101, 0.725), (86, 97, 0.720),
        (73, 87, 0.700), (73, 88, 0.705), (81, 99, 0.690),
        # aB-b3 turn anchor F91 packing into aB / b3 / b2 / aA bottom pocket
        (75, 91, 0.810), (91, 97, 0.810), (84, 91, 0.805),
        (83, 91, 0.775), (69, 91, 0.765), (66, 91, 0.720),
        (87, 91, 0.720), (91, 99, 0.705), (90, 97, 0.690),
        # aA <-> aB parallel helix-helix packing on Face B
        (66, 82, 0.855), (66, 83, 0.820), (63, 82, 0.815),
        (63, 83, 0.785), (66, 86, 0.775), (67, 86, 0.765),
        (69, 87, 0.775), (69, 86, 0.755), (69, 83, 0.745),
        (62, 82, 0.735), (63, 80, 0.730), (60, 80, 0.720),
        (60, 82, 0.725), (67, 82, 0.715), (66, 87, 0.735),
        (63, 86, 0.705), (67, 85, 0.695), (67, 81, 0.720),
    ]
    for i, j, sc in aB_pack:
        add_pair(contacts, i, j, sc, "aB_pack")

    # --- 2d. aZ (31-45) on Face A packing onto b1 (51V,53D), b2 (74V,76L), b4 (115A,117V), aD ---
    aZ_pack = [
        # aZ <-> b1 (Face A)
        (41, 51, 0.895), (38, 51, 0.885), (45, 51, 0.860),
        (37, 51, 0.840), (34, 53, 0.835), (38, 53, 0.835),
        (33, 53, 0.815), (40, 51, 0.810), (44, 51, 0.785),
        (41, 53, 0.790), (37, 53, 0.780), (34, 51, 0.760),
        # aZ <-> b2 (Face A)
        (41, 74, 0.880), (33, 76, 0.875), (38, 76, 0.855),
        (37, 74, 0.835), (37, 76, 0.835), (45, 74, 0.830),
        (40, 74, 0.815), (40, 76, 0.805), (44, 74, 0.785),
        (34, 76, 0.795), (33, 74, 0.765), (41, 76, 0.775),
        (33, 78, 0.725), (34, 78, 0.715), (44, 76, 0.700),
        # aZ <-> b4 (Face A) + N-term F113
        (38, 117, 0.875), (41, 117, 0.850), (34, 117, 0.845),
        (41, 115, 0.825), (45, 115, 0.820), (45, 113, 0.805),
        (41, 113, 0.785), (38, 115, 0.780), (44, 115, 0.745),
        (44, 113, 0.735), (34, 115, 0.715), (45, 117, 0.740),
        (37, 115, 0.725), (37, 117, 0.735),
        # aZ <-> aD parallel packing on Face A
        (38, 133, 0.810), (34, 133, 0.805), (41, 137, 0.800),
        (41, 140, 0.795), (35, 136, 0.795), (45, 140, 0.775),
        (38, 137, 0.775), (38, 136, 0.755), (41, 133, 0.740),
        (45, 137, 0.740), (45, 141, 0.730), (31, 136, 0.735),
        (31, 135, 0.720), (31, 131, 0.715), (35, 135, 0.710),
        (34, 137, 0.725), (39, 136, 0.650), (41, 141, 0.710),
        # aZ-b1 linker (46-49 PTAP) near b1/b2/b4 bottom
        (45, 72, 0.670), (48, 113, 0.680), (47, 113, 0.685),
        (46, 113, 0.695), (45, 114, 0.690),
    ]
    for i, j, sc in aZ_pack:
        add_pair(contacts, i, j, sc, "aZ_pack")

    # =========================================================================
    # 3. C-TERMINAL CORE: aE (179-190) & aF1/aF2 HAIRPIN (197-220)
    # =========================================================================

    # --- 3a. aE (179-190: AHEWAAGRERMK; buried: A179, W182, A183, M189) on Face A ---
    aE_pack = [
        # aE <-> b6 (191F, 193V, 195I)
        (182, 193, 0.840), (182, 195, 0.840), (182, 191, 0.815),
        (183, 195, 0.785), (183, 193, 0.780), (179, 195, 0.775),
        (186, 193, 0.735), (186, 195, 0.730), (181, 195, 0.710),
        (189, 195, 0.730),  # |i-j|=6
        # aE <-> b7 (Face A: 227W, 225A, 223T, 221F)
        (189, 227, 0.845), (182, 225, 0.815), (182, 227, 0.810),
        (182, 223, 0.800), (182, 221, 0.795), (189, 225, 0.775),
        (183, 223, 0.755), (183, 221, 0.755), (179, 221, 0.745),
        (179, 223, 0.730), (186, 225, 0.715), (186, 227, 0.720),
        (189, 228, 0.715),
        # aE <-> b5 (Face A: 146V, 148V, 150V)
        (146, 189, 0.805), (148, 182, 0.795), (150, 182, 0.795),
        (148, 189, 0.770), (146, 182, 0.750), (150, 179, 0.725),
        (150, 183, 0.720),
        # aE <-> aD parallel packing on Face A
        (141, 189, 0.820), (134, 182, 0.815), (141, 182, 0.790),
        (137, 182, 0.765), (137, 189, 0.755), (138, 181, 0.765),
        (138, 187, 0.755), (142, 187, 0.740), (134, 179, 0.735),
        (134, 183, 0.730), (138, 182, 0.725), (141, 186, 0.715),
    ]
    for i, j, sc in aE_pack:
        add_pair(contacts, i, j, sc, "aE_pack")

    # --- 3b. aF1 (197-207) <-> aF2 (209-220) single-Glycine (G208) antiparallel hairpin ---
    aF_hairpin = [
        # Hydrophobic zipper along antiparallel helical hairpin
        (204, 212, 0.835), (203, 212, 0.825), (204, 215, 0.835),
        (203, 215, 0.825), (201, 215, 0.830), (201, 219, 0.830),
        (197, 219, 0.830), (201, 216, 0.805), (197, 215, 0.800),
        (200, 215, 0.805), (200, 219, 0.800), (203, 209, 0.815),
        (204, 214, 0.785), (200, 216, 0.775), (197, 216, 0.770),
        (201, 212, 0.770), (203, 216, 0.765), (207, 215, 0.745),
        (204, 216, 0.740), (200, 212, 0.730), (201, 214, 0.725),
        (203, 214, 0.720), (197, 218, 0.710), (204, 211, 0.705),
        # Salt bridges & polar contacts across hairpin flanks
        (198, 220, 0.800), (198, 217, 0.790), (205, 213, 0.785),
        (202, 217, 0.735), (199, 219, 0.725), (200, 220, 0.720),
        (196, 220, 0.730), (205, 212, 0.710), (206, 212, 0.700),
        # Base of aF1/aF2 packing against b6 (193V, 195I) & b7 (221F, 223T, 224Y)
        (195, 219, 0.810), (197, 221, 0.805), (201, 221, 0.790),
        (195, 201, 0.785), (195, 215, 0.765), (193, 219, 0.760),
        (197, 223, 0.755), (201, 223, 0.745), (195, 203, 0.740),
        (195, 204, 0.730), (194, 219, 0.735), (194, 214, 0.700),
        (197, 224, 0.720), (215, 221, 0.760), (212, 221, 0.735),
        (216, 221, 0.715), (215, 223, 0.720), (214, 221, 0.700),
        (203, 221, 0.735), (193, 221, 0.740),
    ]
    for i, j, sc in aF_hairpin:
        add_pair(contacts, i, j, sc, "aF_hairpin")

    # =========================================================================
    # 4. N-TERMINAL CAP (aN1 19-27 <-> aZ 31-45) & ACTIVE-SITE / LID CONTACTS
    # =========================================================================

    # --- 4a. aN1 (19-27: FDALRRQLI) <-> aZ (31-45) helical hairpin via P28-S29-F30 ---
    aN1_aZ = [
        (26, 32, 0.825), (26, 33, 0.820), (26, 34, 0.810),
        (27, 33, 0.815), (27, 34, 0.805), (22, 33, 0.810),
        (22, 34, 0.815), (22, 37, 0.775), (22, 38, 0.785),
        (19, 34, 0.790), (19, 38, 0.785), (19, 37, 0.755),
        (26, 36, 0.755), (22, 36, 0.765), (23, 33, 0.740),
        (23, 34, 0.745), (23, 35, 0.755), (24, 35, 0.740),
        (23, 31, 0.745), (20, 39, 0.725), (26, 37, 0.740),
        (27, 36, 0.735), (25, 32, 0.735), (25, 33, 0.730),
        (19, 41, 0.720), (22, 41, 0.725), (21, 37, 0.710),
        (21, 34, 0.715), (19, 33, 0.735), (26, 35, 0.710),
        # F30 turn anchor
        (22, 30, 0.775), (23, 30, 0.730), (19, 30, 0.720),
        (30, 36, 0.715), (30, 37, 0.710),
        # N-terminal tail (6-18: FEIKGNDLWDPTT) packing back onto aN1 / aZ / active site
        (13, 19, 0.765), (14, 22, 0.765), (14, 19, 0.740),
        (13, 22, 0.755), (14, 26, 0.740), (13, 26, 0.725),
        (6, 13, 0.720), (6, 14, 0.730), (8, 14, 0.725),
        (14, 33, 0.720), (14, 34, 0.725), (13, 34, 0.705),
        (15, 23, 0.710), (12, 23, 0.700), (12, 24, 0.695),
    ]
    for i, j, sc in aN1_aZ:
        add_pair(contacts, i, j, sc, "aN1_aZ")

    # --- 4b. Post-b4 catalytic loop (120-128: LAIHHLSHT) & SAM pocket ---
    active_site = [
        # Post-b4 loop packing against b4, b5 C-term, aD N-term, aZ N-term
        (117, 125, 0.765), (120, 150, 0.785), (122, 150, 0.790),
        (122, 148, 0.765), (125, 150, 0.770), (120, 148, 0.755),
        (121, 150, 0.745), (122, 151, 0.740), (124, 150, 0.745),
        (123, 150, 0.735), (123, 151, 0.740), (124, 151, 0.745),
        (125, 148, 0.730), (122, 133, 0.775), (125, 133, 0.770),
        (122, 134, 0.755), (125, 134, 0.755), (121, 133, 0.740),
        (120, 133, 0.740), (127, 133, 0.715), (127, 134, 0.715),
        (120, 34, 0.745), (122, 34, 0.755), (122, 38, 0.740),
        (120, 38, 0.735), (125, 34, 0.730), (121, 34, 0.720),
        (123, 34, 0.720), (124, 34, 0.720),
        # SAM pocket edge pairs (b1-b2-b3-b4 C-termini & aA N-term)
        (53, 78, 0.725), (53, 120, 0.740), (54, 120, 0.725),
        (60, 78, 0.745), (60, 120, 0.715), (60, 100, 0.700),
        (78, 103, 0.700), (76, 103, 0.695), (79, 100, 0.710),
        (79, 101, 0.705), (79, 103, 0.720), (58, 78, 0.715),
        (56, 78, 0.705), (56, 118, 0.700), (58, 120, 0.690),
    ]
    for i, j, sc in active_site:
        add_pair(contacts, i, j, sc, "active_site")

    # --- 4c. b3-b4 crossover loop (102-113: GDLTDPLPEGGF) packing on Face A / bottom ---
    crossover_loop = [
        (51, 113, 0.790), (74, 113, 0.775), (113, 146, 0.770),
        (50, 113, 0.745), (76, 104, 0.760), (74, 108, 0.745),
        (76, 108, 0.740), (51, 108, 0.745), (98, 104, 0.740),
        (99, 104, 0.725), (104, 108, 0.700),  # |i-j|=4 skip -> handled automatically
        (74, 104, 0.720), (41, 108, 0.735), (45, 108, 0.730),
        (37, 108, 0.715), (38, 108, 0.710), (40, 108, 0.710),
        (104, 113, 0.730), (108, 115, 0.725), (108, 117, 0.715),
        (110, 50, 0.710), (106, 79, 0.690),
    ]
    for i, j, sc in crossover_loop:
        add_pair(contacts, i, j, sc, "crossover_loop")

    # --- 4d. b5-b6 cap helices aE1 (159-165: HLESLYD) & aE2 (166-177: SQHELHVIREQA) ---
    cap_pack = [
        # Local packing between aE1 (159-165), aE2 (166-177), and aE3/aE (179-190)
        (160, 170, 0.785), (160, 173, 0.785), (163, 170, 0.790),
        (163, 173, 0.790), (164, 170, 0.780), (164, 173, 0.785),
        (163, 172, 0.765), (164, 172, 0.765), (160, 172, 0.755),
        (170, 182, 0.790), (173, 182, 0.795), (172, 182, 0.785),
        (170, 179, 0.755), (173, 179, 0.750), (173, 183, 0.750),
        (172, 183, 0.745), (163, 182, 0.770), (164, 182, 0.775),
        (160, 182, 0.750), (170, 189, 0.720), (173, 189, 0.725),
        (161, 174, 0.755), (165, 174, 0.750), (169, 174, 0.700),  # |i-j|=5 skipped
        (169, 186, 0.730), (175, 186, 0.735), (174, 181, 0.745),
        (175, 188, 0.720),
        # Cap (aE1/aE2) packing onto b5 C-term, aD top, b7 top, aF1/aF2 cap, post-b4 loop
        (150, 160, 0.765), (150, 163, 0.765), (150, 164, 0.755),
        (153, 160, 0.755), (153, 163, 0.755), (157, 163, 0.750),
        (157, 164, 0.745), (150, 170, 0.745), (150, 173, 0.745),
        (134, 160, 0.750), (134, 163, 0.750), (134, 164, 0.750),
        (134, 170, 0.745), (134, 173, 0.745), (133, 160, 0.730),
        (133, 163, 0.730), (131, 165, 0.720), (135, 165, 0.715),
        (163, 221, 0.750), (164, 221, 0.755), (170, 221, 0.755),
        (173, 221, 0.760), (172, 221, 0.750), (173, 195, 0.765),
        (170, 195, 0.755), (172, 195, 0.750), (173, 223, 0.735),
        (170, 223, 0.730), (164, 195, 0.735),
        # Cap <-> aF1/aF2 lid interface (over active site)
        (163, 203, 0.740), (164, 203, 0.745), (164, 204, 0.740),
        (163, 204, 0.735), (170, 201, 0.740), (173, 201, 0.745),
        (173, 203, 0.740), (173, 204, 0.735), (172, 201, 0.730),
        (164, 215, 0.735), (163, 215, 0.730), (173, 215, 0.735),
        (173, 219, 0.740), (170, 219, 0.735), (164, 219, 0.730),
        (182, 201, 0.745), (182, 219, 0.750), (182, 197, 0.740),
        (182, 215, 0.730), (179, 201, 0.720),
        # Cap <-> post-b4 active site (L120, I122, H123, H124, L125)
        (122, 160, 0.735), (125, 160, 0.740), (125, 163, 0.740),
        (125, 164, 0.735), (122, 163, 0.730), (124, 164, 0.730),
        (123, 164, 0.725), (125, 203, 0.725), (122, 203, 0.720),
        (125, 215, 0.720), (122, 219, 0.720), (125, 221, 0.730),
        (122, 221, 0.725),
    ]
    for i, j, sc in cap_pack:
        add_pair(contacts, i, j, sc, "cap_pack")

    # =========================================================================
    # 5. SECONDARY / BACKUP REGISTER & BROADER CORE CONTACTS (Ranks ~220-435)
    # =========================================================================
    backup = [
        # Alternative b7 register (b7-1: 228V/224Y Face A, 227W/223T Face B)
        # Included at lower tier so primary b7-2 dominates L/5 & L/2
        (147, 227, 0.755), (146, 228, 0.745), (191, 228, 0.745),
        (150, 224, 0.740), (195, 224, 0.740), (192, 227, 0.715),
        (151, 223, 0.710), (196, 223, 0.710), (193, 227, 0.745),
        (148, 224, 0.725), (193, 224, 0.725), (149, 225, 0.715),
        (194, 225, 0.715), (147, 228, 0.720), (192, 228, 0.700),
        # Alternative b4 register (Option III: 116V-51V, 117V-52L, 118S-53D, 116V-146V, 117V-147F)
        (51, 116, 0.730), (52, 117, 0.730), (53, 118, 0.720),
        (116, 146, 0.730), (117, 147, 0.730), (118, 148, 0.710),
        (120, 150, 0.785), (115, 50, 0.700),
        # Alternative b3 register (-2: 73E-97V, 74V-98T, 76L-100Q, 77V-101T)
        (73, 97, 0.695), (77, 101, 0.705),
        # Additional Face B back-sheet & bottom-sheet contacts
        (147, 191, 0.690), (146, 191, 0.705), (52, 147, 0.700),
        (116, 227, 0.690), (115, 227, 0.695), (147, 225, 0.705),
        (147, 223, 0.690), (149, 223, 0.700), (150, 221, 0.725),
        (151, 221, 0.705), (151, 224, 0.720), (149, 227, 0.695),
        # Additional aN1 / N-term <-> active site & lid contacts
        (19, 122, 0.715), (19, 125, 0.715), (22, 122, 0.710),
        (22, 125, 0.710), (26, 122, 0.705), (19, 160, 0.705),
        (19, 163, 0.705), (19, 164, 0.705), (22, 164, 0.700),
        (19, 203, 0.705), (19, 215, 0.700), (14, 122, 0.705),
        (14, 125, 0.700), (14, 164, 0.700), (14, 203, 0.700),
        (6, 22, 0.695), (6, 26, 0.695), (8, 22, 0.695),
        (8, 26, 0.690), (8, 19, 0.695), (6, 19, 0.700),
        (13, 30, 0.710), (14, 30, 0.715), (13, 33, 0.710),
        # Additional intra-loop / turn contacts (|i-j| >= 6)
        (120, 127, 0.705), (121, 127, 0.695), (122, 128, 0.695),
        (153, 164, 0.715), (153, 170, 0.710), (153, 173, 0.710),
        (157, 170, 0.715), (157, 173, 0.715), (157, 182, 0.710),
        (160, 168, 0.700), (160, 171, 0.705), (163, 171, 0.710),
        (164, 171, 0.705), (168, 182, 0.700), (171, 182, 0.710),
        (171, 189, 0.695), (173, 186, 0.705), (172, 186, 0.700),
        (180, 189, 0.695), (183, 189, 0.700), (183, 191, 0.715),
        (179, 193, 0.715), (179, 191, 0.705), (186, 191, 0.700),
        (189, 196, 0.695), (190, 227, 0.710), (190, 225, 0.695),
        (191, 223, 0.705), (191, 224, 0.700), (192, 224, 0.715),
        (193, 221, 0.740), (194, 221, 0.705), (194, 223, 0.710),
        (195, 225, 0.715), (196, 221, 0.705),
        # Additional aF1/aF2 <-> b5/b6/b7/aD/aE contacts
        (197, 212, 0.705), (200, 209, 0.705), (201, 209, 0.715),
        (202, 209, 0.695), (203, 211, 0.700), (203, 219, 0.720),
        (204, 219, 0.715), (205, 215, 0.700), (206, 215, 0.695),
        (207, 214, 0.690), (209, 215, 0.715), (209, 216, 0.700),
        (209, 219, 0.705), (212, 219, 0.715), (212, 223, 0.695),
        (215, 224, 0.705), (216, 223, 0.695), (219, 225, 0.710),
        (150, 201, 0.715), (150, 203, 0.715), (150, 219, 0.720),
        (150, 215, 0.710), (148, 219, 0.705), (148, 221, 0.715),
        (151, 201, 0.700), (151, 219, 0.705), (151, 220, 0.715),
        (134, 201, 0.710), (134, 203, 0.710), (134, 219, 0.715),
        (137, 221, 0.705), (137, 223, 0.710), (141, 228, 0.715),
        (141, 191, 0.725), (141, 193, 0.715), (137, 193, 0.700),
        (137, 191, 0.705), (134, 195, 0.715), (134, 193, 0.705),
        # Additional aZ / aA / aB / sheet core periphery
        (32, 53, 0.715), (32, 76, 0.715), (32, 78, 0.700),
        (33, 51, 0.730), (33, 117, 0.725), (33, 133, 0.720),
        (34, 74, 0.715), (34, 125, 0.730), (36, 51, 0.710),
        (36, 74, 0.705), (36, 76, 0.705), (37, 133, 0.710),
        (37, 137, 0.710), (38, 74, 0.720), (38, 140, 0.710),
        (39, 132, 0.710), (40, 53, 0.715), (40, 115, 0.705),
        (41, 52, 0.700), (42, 51, 0.700), (43, 51, 0.705),
        (43, 115, 0.695), (44, 140, 0.695), (45, 76, 0.705),
        (45, 146, 0.720), (41, 146, 0.715), (38, 148, 0.710),
        (51, 137, 0.715), (51, 140, 0.715), (51, 141, 0.715),
        (51, 146, 0.710), (53, 133, 0.720), (53, 137, 0.715),
        (53, 148, 0.705), (54, 78, 0.710), (54, 116, 0.715),
        (60, 75, 0.715), (60, 83, 0.710), (61, 82, 0.710),
        (61, 83, 0.705), (63, 75, 0.710), (63, 77, 0.705),
        (64, 75, 0.700), (65, 82, 0.715), (65, 83, 0.720),
        (65, 86, 0.700), (65, 114, 0.700), (65, 147, 0.705),
        (66, 84, 0.720), (66, 99, 0.705), (69, 82, 0.710),
        (69, 84, 0.715), (69, 95, 0.695), (74, 97, 0.700),
        (75, 80, 0.705), (75, 86, 0.705), (75, 92, 0.695),
        (76, 83, 0.705), (76, 99, 0.700), (77, 86, 0.700),
        (77, 91, 0.705), (78, 98, 0.700), (79, 99, 0.700),
        (82, 91, 0.710), (83, 92, 0.700), (84, 92, 0.695),
        (84, 98, 0.695), (86, 99, 0.700), (87, 95, 0.695),
        (88, 95, 0.715), (90, 99, 0.700), (91, 98, 0.695),
        (113, 140, 0.715), (113, 141, 0.720), (113, 147, 0.715),
        (114, 146, 0.700), (115, 133, 0.710), (116, 148, 0.700),
        (117, 134, 0.725), (117, 141, 0.715), (117, 150, 0.710),
        (118, 133, 0.695), (118, 147, 0.705), (118, 150, 0.700),
        (120, 134, 0.710), (120, 137, 0.705), (120, 146, 0.695),
        (121, 148, 0.700), (122, 137, 0.710), (122, 146, 0.695),
        (123, 133, 0.700), (124, 133, 0.705), (124, 134, 0.705),
        (125, 137, 0.700), (125, 146, 0.695), (125, 151, 0.705),
        (133, 141, 0.705), (134, 141, 0.710), (134, 147, 0.695),
        (135, 139, 0.600),  # |i-j|=4 skipped
        (136, 146, 0.690), (137, 147, 0.695), (139, 146, 0.685),
        (140, 148, 0.770), (140, 189, 0.705), (141, 150, 0.705),
        (141, 186, 0.715), (142, 189, 0.700),
    ]
    for i, j, sc in backup:
        add_pair(contacts, i, j, sc, "backup")

    # Greedy surface-saturation re-ranking:
    # A real side chain has finite surface area (typically 4-8 pyconfind contacts).
    # Once a residue already participates in >= cap higher-ranked pairs, apply a
    # mild crowding penalty per extra contact so no single hub residue monopolizes
    # L/2 or L slots at the expense of other true core/surface contacts.
    pool = [(i, j, sc, tag) for (i, j), (sc, tag) in contacts.items()]
    if len(pool) < N_OUT:
        raise RuntimeError(f"Generated only {len(pool)} contacts, need at least {N_OUT}")

    # Soft per-residue contact budget based on side-chain size
    def res_cap(pos: int) -> int:
        aa = SEQ[pos - 1]
        if aa in "WFY":
            return 6
        if aa in "ILVMRKEQH":
            return 5
        return 4

    deg = Counter()
    remaining = set(range(len(pool)))
    ranked = []
    while len(ranked) < N_OUT:
        best_idx = None
        best_key = None
        best_eff = None
        for idx in remaining:
            i, j, sc, tag = pool[idx]
            over_i = max(0, deg[i] - res_cap(i))
            over_j = max(0, deg[j] - res_cap(j))
            # Never penalize direct core beta-sheet contacts below their tier
            crowd_pen = 0.0 if tag.startswith("sheet_direct") else 0.018 * (over_i + over_j)
            eff = sc - crowd_pen
            key = (round(eff, 6), j - i, -i, -j)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
                best_eff = eff
        remaining.remove(best_idx)
        i, j, sc, tag = pool[best_idx]
        deg[i] += 1
        deg[j] += 1
        ranked.append((i, j, best_eff, tag))

    # Normalize top N_OUT heuristic scores cleanly to monotonic range [0.9900, 0.2500]
    s_max = ranked[0][2]
    s_min = ranked[-1][2]
    out = []
    prev_norm = 1.0
    for idx, (i, j, eff, tag) in enumerate(ranked):
        norm = 0.250 + 0.740 * (eff - s_min) / max(s_max - s_min, 1e-9)
        norm = min(prev_norm, max(0.0001, min(0.9999, norm)))
        prev_norm = norm
        out.append((i, j, norm, tag))
    return out


def main():
    out_dir = "protein_3c5cb5"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "protein_3c5cb5_contacts.txt")

    contacts = build_contacts()
    assert len(contacts) == N_OUT

    # Verify all constraints
    seen = set()
    prev_score = 10.0
    for i, j, sc, _ in contacts:
        assert 1 <= i < j <= L
        assert (j - i) >= 6
        assert (i, j) not in seen
        assert SEQ[i - 1] != "G" and SEQ[j - 1] != "G"
        assert sc <= prev_score + 1e-9
        seen.add((i, j))
        prev_score = sc

    with open(out_path, "w") as f:
        for i, j, sc, _ in contacts:
            f.write(f"{i} {j} {sc:.4f}\n")

    # Print diagnostic summary
    for cut, label in [(L // 5, "L/5"), (L // 2, "L/2"), (L, "L"), (N_OUT, "All")]:
        sub = contacts[:cut]
        lr = sum(1 for i, j, _, _ in sub if (j - i) >= 24)
        polar = sum(1 for i, j, _, _ in sub if (SEQ[i - 1] in POLAR or SEQ[j - 1] in POLAR))
        tags = Counter(tag.split(":")[0] for _, _, _, tag in sub)
        print(f"Top {cut:3d} ({label:3s}): LR(|i-j|>=24)={lr:3d} ({100*lr/cut:4.1f}%), "
              f"polar/charged={polar:3d} ({100*polar/cut:4.1f}%), top_tags={tags.most_common(4)}")

    print("\nTop 50 predicted contacts:")
    for rank, (i, j, sc, tag) in enumerate(contacts[:50], 1):
        print(f"  {rank:3d}. {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]}  (|i-j|={j-i:3d})  {sc:.4f}  [{tag}]")


if __name__ == "__main__":
    main()
