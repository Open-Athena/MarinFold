#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_36765b from sequence alone.

Predicted secondary structure (140 aa):
  Loop/N-term:   1-12  (PNPLDVSKTYPT)
  beta1 (b1):   13-20  (LHILLQFN)         [TOP: L13,I15,L17,F19; BOT: H14,L16,Q18,N20]
  turn:         21-23  (HRG)              [4:4 type-I + G1 bulge hairpin turn 20N-21H-22R-23G]
  beta2 (b2):   24-30  (LEARIFR)          [TOP: L24,A26,I28; BOT: E25,R27,F29]
  turn:         31-32  (HG)
  alpha1 (a1):  33-45  (QLWAETHAEVVLR)    [buried: W35,A36,H39,A40,V42,V43,L34/L44]
  loop:         46-49  (SKTK)
  beta3 (b3):   50-55  (QISFLS)           [TOP: I51,F53; BOT: Q50,S52,L54]
  loop:         56-69  (NGSYPSMDATTPLN)   [Pro-rich active-site loop, N69-P70 helix N-cap]
  alpha2 (a2):  70-82  (PWKSTYQAVLRAE)    [buried: W71,Y75,A77,V78,L79,A81]
  turn:         83-84  (PH)
  beta4 (b4):   85-91  (RVTMDVY)          [TOP: V86,M88,V90; BOT: R85,T87,D89,Y91]
  loop:         92-100 (HKRIRPFRL)        [basic/Pro crossover loop, P101 helix N1]
  alpha3 (a3): 101-115 (PLVQKEWRTCEENVF)  [buried: V103,W107,C110,V114,L102/F115]
  turn:        116     (G)                [Schellman C-cap Gly]
  beta5 (b5):  117-121 (LYHVF)            [TOP: L117,H119,F121; BOT: Y118,V120]
  turn:        122-124 (ETH)
  beta6 (b6):  125-129 (YAGYF)            [TOP: Y125,G127,F129; BOT: A126,Y128]
  turn:        130     (S)                [S130-D131 helix N-cap]
  alpha4 (a4): 131-139 (DLLIHDVET)        [buried: L133,I134,V137,L132]
  C-term:      140     (N)

Predicted 3D topology (3-layer alpha/beta/alpha fold):
  Sheet order (left -> right): b6(down) - b5(up) - b1(down) - b2(up) - b3(up) - b4(up)
  All three beta-alpha-beta crossovers (b2-a1-b3, b3-a2-b4, b4-a3-b5) are right-handed.
  TOP face (hydrophobic across all 6 strands): packed against a4 (over b6-b5-b1),
    a1 (over b1-b2-b3), and a2 (over b3-b4).
  BOTTOM face: diagonal hydrophobic strip (Y91-L54-F29-H14-L16-V120-Y118-A126-Y128)
    packed against the 15-aa diagonal helix a3; polar/charged corner (E25,R27,Q50,S52,T87,D89)
    remains solvent-exposed.

Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import os

SEQ = (
    "PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYP"
    "SMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHV"
    "FETHYAGYFSDLLIHDVETN"
)
L = len(SEQ)
N_PAIRS = 266  # round(1.9 * 140) = 266

# Additive side-chain contact propensity adjustment (pyconfind-like: G excluded,
# A/S/T penalized modestly, large hydrophobic/aromatic/charged side chains favored)
SIZE_ADJ = {
    "W": +0.025, "F": +0.022, "Y": +0.020, "L": +0.018, "I": +0.018,
    "M": +0.015, "R": +0.016, "K": +0.012, "V": +0.010, "H": +0.012,
    "E": +0.010, "Q": +0.010, "C": +0.012, "D": +0.002, "N": +0.002,
    "P": -0.010, "T": -0.016, "S": -0.024, "A": -0.024, "G": -9.999,
}

AROM = set("FWYH")
POS = set("KR")
NEG = set("DE")
POL = set("STNQH")


def chem_bonus(a, b, env="core"):
    """Small chemical complementarity adjustment without overriding structural tiers."""
    if env == "core":
        if a in AROM and b in AROM:
            return 0.015
        if a in "ILVFMWYC" and b in "ILVFMWYC":
            return 0.010
        if (a in "ILVFMWY" and b == "H") or (b in "ILVFMWY" and a == "H"):
            return 0.008
        return 0.0
    elif env == "polar":
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return 0.022
        if a in AROM and b in AROM:
            return 0.015
        if (a in POS and b in POS) or (a in NEG and b in NEG):
            return -0.040
        if (a in POL | POS | NEG | set("Y")) and (b in POL | POS | NEG | set("Y")):
            return 0.012
        if (a in "RKQEH" and b in "LFIVY") or (b in "RKQEH" and a in "LFIVY"):
            return 0.008
        return 0.0
    return 0.0


def add_pair(contacts, i, j, base_score, env="core", tag=""):
    if i > j:
        i, j = j, i
    if i < 1 or j > L or (j - i) < 6:
        return
    a, b = SEQ[i - 1], SEQ[j - 1]
    if a == "G" or b == "G":
        return
    adj = 0.5 * (SIZE_ADJ[a] + SIZE_ADJ[b])
    score = base_score + adj + chem_bonus(a, b, env)
    key = (i, j)
    if key not in contacts or score > contacts[key][0]:
        contacts[key] = (score, tag)


def build_contacts():
    contacts = {}

    # ------------------------------------------------------------------
    # TIER 1: Local beta-hairpins (topology-invariant, tight side-chain packing)
    # ------------------------------------------------------------------
    # Hairpin 1: b1 (13-20) <-> b2 (24-30), 4:4 turn 20N-21H-22R-23G
    b1_b2 = [
        (17, 28, 0.955, "core"),   # L17-I28 (TOP; direct in 2:2, diag in 4:4)
        (15, 28, 0.945, "core"),   # I15-I28 (TOP direct 4:4)
        (16, 29, 0.935, "core"),   # L16-F29 (BOT; direct in 2:2, diag in 4:4)
        (18, 25, 0.915, "polar"),  # Q18-E25 (BOT direct polar ladder)
        (14, 29, 0.910, "polar"),  # H14-F29 (BOT direct aromatic/His)
        (17, 24, 0.905, "core"),   # L17-L24 (TOP diag)
        (16, 27, 0.890, "polar"),  # L16-R27 (BOT direct aliphatic stem)
        (18, 27, 0.885, "polar"),  # Q18-R27 (BOT; direct in 2:2)
        (17, 26, 0.870, "core"),   # L17-A26 (TOP direct 4:4, Ala smaller)
        (19, 26, 0.860, "core"),   # F19-A26 (TOP; direct in 2:2)
        (13, 28, 0.820, "core"),   # L13-I28 (TOP diag)
        (14, 27, 0.800, "polar"),  # H14-R27 (BOT diag)
        (15, 26, 0.785, "core"),   # I15-A26 (TOP diag)
    ]
    for i, j, sc, env in b1_b2:
        add_pair(contacts, i, j, sc, env, "b1-b2")

    # Hairpin 2: b5 (117-121) <-> b6 (125-129), 3-res turn 122E-123T-124H
    b5_b6 = [
        (117, 129, 0.945, "core"),  # L117-F129 (TOP direct)
        (118, 128, 0.940, "core"),  # Y118-Y128 (BOT direct aromatic)
        (120, 128, 0.895, "core"),  # V120-Y128 (BOT diag)
        (119, 125, 0.890, "polar"), # H119-Y125 (TOP diag His-Tyr)
        (119, 129, 0.885, "polar"), # H119-F129 (TOP diag His-Phe)
        (120, 126, 0.835, "core"),  # V120-A126 (BOT direct)
        (121, 129, 0.805, "core"),  # F121-F129 (shift-robust aromatic)
        (121, 128, 0.795, "core"),  # F121-Y128 (shift-robust aromatic)
        (118, 126, 0.780, "core"),  # Y118-A126 (BOT diag)
        (120, 129, 0.775, "core"),  # V120-F129 (shift-robust)
    ]
    for i, j, sc, env in b5_b6:
        add_pair(contacts, i, j, sc, env, "b5-b6")

    # ------------------------------------------------------------------
    # TIER 2: Long-range beta-sheet ladder contacts (primary topology)
    # Sheet: b6(down) - b5(up) - b1(down) - b2(up) - b3(up) - b4(up)
    # Both hydrophobic core face AND solvent-face polar ladder pairs!
    # ------------------------------------------------------------------
    # b1 (13-20, down) <-> b5 (117-121, up) [ANTIPARALLEL, sep ~100]
    b1_b5 = [
        (19, 117, 0.935, "core"),   # F19-L117 (TOP direct)
        (15, 121, 0.935, "core"),   # I15-F121 (TOP direct)
        (16, 120, 0.925, "core"),   # L16-V120 (BOT direct)
        (17, 119, 0.915, "polar"),  # L17-H119 (TOP direct)
        (18, 118, 0.910, "polar"),  # Q18-Y118 (BOT direct polar-Tyr)
        (17, 117, 0.855, "core"),   # L17-L117 (TOP diag)
        (17, 121, 0.855, "core"),   # L17-F121 (TOP diag)
        (16, 118, 0.850, "core"),   # L16-Y118 (BOT diag)
        (15, 119, 0.840, "polar"),  # I15-H119 (TOP diag)
        (19, 119, 0.830, "polar"),  # F19-H119 (TOP diag)
        (13, 121, 0.825, "core"),   # L13-F121 (TOP diag)
        (14, 120, 0.815, "polar"),  # H14-V120 (BOT diag)
        (18, 120, 0.785, "polar"),  # Q18-V120 (BOT diag)
    ]
    for i, j, sc, env in b1_b5:
        add_pair(contacts, i, j, sc, env, "b1-b5")

    # b2 (24-30, up) <-> b3 (50-55, up) [PARALLEL, sep ~25]
    b2_b3 = [
        (28, 53, 0.935, "core"),    # I28-F53 (TOP direct)
        (29, 54, 0.925, "core"),    # F29-L54 (BOT direct)
        (25, 50, 0.900, "polar"),   # E25-Q50 (BOT direct polar ladder!)
        (24, 51, 0.890, "core"),    # L24-I51 (TOP diag)
        (28, 51, 0.885, "core"),    # I28-I51 (TOP diag)
        (26, 51, 0.875, "core"),    # A26-I51 (TOP direct)
        (27, 52, 0.865, "polar"),   # R27-S52 (BOT direct polar ladder!)
        (27, 54, 0.845, "polar"),   # R27-L54 (BOT diag aliphatic stem)
        (27, 50, 0.835, "polar"),   # R27-Q50 (BOT diag polar)
        (26, 53, 0.825, "core"),    # A26-F53 (TOP diag)
        (29, 52, 0.770, "polar"),   # F29-S52 (BOT diag)
        (30, 55, 0.735, "polar"),   # R30-S55 (TOP end)
    ]
    for i, j, sc, env in b2_b3:
        add_pair(contacts, i, j, sc, env, "b2-b3")

    # b3 (50-55, up) <-> b4 (85-91, up) [PARALLEL, sep ~37]
    b3_b4 = [
        (53, 90, 0.930, "core"),    # F53-V90 (TOP direct)
        (51, 88, 0.930, "core"),    # I51-M88 (TOP direct)
        (54, 91, 0.920, "core"),    # L54-Y91 (BOT direct)
        (51, 86, 0.885, "core"),    # I51-V86 (TOP diag)
        (53, 88, 0.880, "core"),    # F53-M88 (TOP diag)
        (52, 89, 0.875, "polar"),   # S52-D89 (BOT direct polar ladder!)
        (50, 87, 0.865, "polar"),   # Q50-T87 (BOT direct polar ladder!)
        (50, 89, 0.845, "polar"),   # Q50-D89 (BOT diag polar)
        (51, 90, 0.845, "core"),    # I51-V90 (TOP diag)
        (52, 91, 0.790, "polar"),   # S52-Y91 (BOT diag)
        (54, 89, 0.770, "polar"),   # L54-D89 (BOT diag)
    ]
    for i, j, sc, env in b3_b4:
        add_pair(contacts, i, j, sc, env, "b3-b4")

    # ------------------------------------------------------------------
    # TIER 3: Immediate helix-to-strand packing across tight 1-4 aa turns
    # ------------------------------------------------------------------
    # a3 (101-115) <-> b5 (117-121) across 1-aa Schellman C-cap G116
    a3_b5 = [
        (110, 118, 0.930, "core"),  # C110-Y118 (Schellman core)
        (107, 120, 0.925, "core"),  # W107-V120
        (107, 118, 0.920, "core"),  # W107-Y118
        (110, 120, 0.915, "core"),  # C110-V120
        (110, 117, 0.870, "core"),  # C110-L117
        (114, 120, 0.865, "core"),  # V114-V120
        (103, 120, 0.840, "core"),  # V103-V120
        (107, 121, 0.835, "core"),  # W107-F121
        (103, 121, 0.820, "core"),  # V103-F121
        (108, 118, 0.810, "polar"), # R108-Y118 (cation-pi)
        (114, 121, 0.795, "core"),  # V114-F121
        (107, 117, 0.790, "core"),  # W107-L117
    ]
    for i, j, sc, env in a3_b5:
        add_pair(contacts, i, j, sc, env, "a3-b5")

    # a4 (131-139) <-> b5 (117-121) & b6 (125-129) across 1-aa N-cap S130
    a4_b5b6 = [
        (121, 134, 0.915, "core"),  # F121-I134 (TOP b5-a4)
        (125, 133, 0.910, "core"),  # Y125-L133 (TOP b6-a4)
        (125, 134, 0.910, "core"),  # Y125-I134 (TOP b6-a4)
        (117, 133, 0.905, "core"),  # L117-L133 (TOP b5-a4)
        (121, 137, 0.900, "core"),  # F121-V137 (TOP b5-a4)
        (125, 137, 0.885, "core"),  # Y125-V137 (TOP b6-a4)
        (119, 134, 0.865, "polar"), # H119-I134 (TOP b5-a4)
        (119, 133, 0.855, "polar"), # H119-L133 (TOP b5-a4)
        (117, 132, 0.855, "core"),  # L117-L132
        (121, 133, 0.855, "core"),  # F121-L133
        (119, 137, 0.840, "polar"), # H119-V137
        (117, 134, 0.835, "core"),  # L117-I134
        (120, 133, 0.820, "core"),  # V120-L133
        (121, 132, 0.815, "core"),  # F121-L132
        (128, 134, 0.805, "core"),  # Y128-I134
        (129, 137, 0.795, "core"),  # F129-V137
        (120, 134, 0.785, "core"),  # V120-I134
        (126, 133, 0.775, "core"),  # A126-L133
        (126, 134, 0.765, "core"),  # A126-I134
    ]
    for i, j, sc, env in a4_b5b6:
        add_pair(contacts, i, j, sc, env, "a4-b5b6")

    # a2 (70-82) <-> b4 (85-91) across 2-aa turn 83P-84H
    a2_b4 = [
        (79, 86, 0.915, "core"),    # L79-V86 (right across P83-H84 turn)
        (79, 88, 0.915, "core"),    # L79-M88
        (78, 88, 0.910, "core"),    # V78-M88
        (75, 90, 0.905, "core"),    # Y75-V90
        (75, 88, 0.900, "core"),    # Y75-M88
        (71, 90, 0.880, "core"),    # W71-V90
        (78, 86, 0.875, "core"),    # V78-V86
        (78, 90, 0.850, "core"),    # V78-V90
        (75, 86, 0.835, "core"),    # Y75-V86
        (80, 89, 0.830, "polar"),   # R80-D89 (edge salt bridge)
        (71, 88, 0.815, "core"),    # W71-M88
        (81, 88, 0.795, "core"),    # A81-M88
        (77, 88, 0.775, "core"),    # A77-M88
    ]
    for i, j, sc, env in a2_b4:
        add_pair(contacts, i, j, sc, env, "a2-b4")

    # a1 (33-45) <-> b2 (24-30) & b3 (50-55) across tight turns (31-32 & 46-49)
    a1_b2b3 = [
        (28, 35, 0.925, "core"),    # I28-W35 (TOP right across 31H-32G turn)
        (42, 51, 0.915, "core"),    # V42-I51 (TOP right across 46-49 turn)
        (43, 51, 0.915, "core"),    # V43-I51 (TOP right across 46-49 turn)
        (35, 53, 0.910, "core"),    # W35-F53 (TOP a1-b3)
        (24, 42, 0.905, "core"),    # L24-V42 (TOP a1-b2)
        (24, 43, 0.900, "core"),    # L24-V43 (TOP a1-b2)
        (44, 51, 0.875, "core"),    # L44-I51
        (42, 53, 0.865, "core"),    # V42-F53
        (43, 53, 0.855, "core"),    # V43-F53
        (39, 51, 0.855, "polar"),   # H39-I51
        (24, 44, 0.845, "core"),    # L24-L44
        (28, 34, 0.840, "core"),    # I28-L34
        (39, 53, 0.840, "polar"),   # H39-F53
        (26, 35, 0.835, "core"),    # A26-W35
        (36, 53, 0.830, "core"),    # A36-F53
        (40, 51, 0.825, "core"),    # A40-I51
        (28, 36, 0.820, "core"),    # I28-A36
        (26, 42, 0.820, "core"),    # A26-V42
        (26, 43, 0.810, "core"),    # A26-V43
        (26, 39, 0.805, "polar"),   # A26-H39
        (28, 39, 0.800, "polar"),   # I28-H39
        (34, 53, 0.795, "core"),    # L34-F53
        (44, 53, 0.790, "core"),    # L44-F53
        (29, 35, 0.785, "core"),    # F29-W35 (F29 BOT edge, lower)
        (28, 40, 0.780, "core"),    # I28-A40
        (40, 53, 0.775, "core"),    # A40-F53
        (36, 51, 0.770, "core"),    # A36-I51
        (26, 40, 0.745, "core"),    # A26-A40
    ]
    for i, j, sc, env in a1_b2b3:
        add_pair(contacts, i, j, sc, env, "a1-b2b3")

    # ------------------------------------------------------------------
    # TIER 4: Long-range helix-to-sheet packing (3-layer core, sep >= 24)
    # ------------------------------------------------------------------
    # a1 (33-45) <-> b1 (13-20) on TOP face
    a1_b1 = [
        (17, 42, 0.890, "core"),    # L17-V42 (sep 25)
        (19, 43, 0.885, "core"),    # F19-V43 (sep 24)
        (19, 42, 0.885, "core"),    # F19-V42 (sep 23)
        (15, 35, 0.880, "core"),    # I15-W35 (sep 20)
        (17, 43, 0.865, "core"),    # L17-V43 (sep 26)
        (19, 44, 0.860, "core"),    # F19-L44 (sep 25)
        (17, 35, 0.855, "core"),    # L17-W35 (sep 18)
        (13, 35, 0.840, "core"),    # L13-W35 (sep 22)
        (17, 39, 0.835, "polar"),   # L17-H39 (sep 22)
        (15, 39, 0.820, "polar"),   # I15-H39 (sep 24)
        (17, 40, 0.805, "core"),    # L17-A40 (sep 23)
        (15, 36, 0.795, "core"),    # I15-A36 (sep 21)
        (19, 40, 0.790, "core"),    # F19-A40 (sep 21)
        (17, 44, 0.785, "core"),    # L17-L44 (sep 27)
        (15, 34, 0.780, "core"),    # I15-L34 (sep 19)
    ]
    for i, j, sc, env in a1_b1:
        add_pair(contacts, i, j, sc, env, "a1-b1")

    # a2 (70-82) <-> b3 (50-55) on TOP face
    a2_b3 = [
        (51, 78, 0.895, "core"),    # I51-V78 (sep 27)
        (51, 79, 0.890, "core"),    # I51-L79 (sep 28)
        (53, 78, 0.885, "core"),    # F53-V78 (sep 25)
        (53, 75, 0.885, "core"),    # F53-Y75 (sep 22)
        (51, 75, 0.875, "core"),    # I51-Y75 (sep 24)
        (53, 71, 0.870, "core"),    # F53-W71 (sep 18)
        (53, 79, 0.845, "core"),    # F53-L79 (sep 26)
        (51, 81, 0.800, "core"),    # I51-A81 (sep 30)
        (51, 77, 0.790, "core"),    # I51-A77 (sep 26)
    ]
    for i, j, sc, env in a2_b3:
        add_pair(contacts, i, j, sc, env, "a2-b3")

    # a3 (101-115) <-> b1, b6, and BOT diagonal rim (F29, L54, Y91) + BOT salt bridges
    a3_bot = [
        # a3 <-> b1 (BOT face L16, Q18, H14)
        (16, 107, 0.900, "core"),   # L16-W107 (sep 91)
        (16, 110, 0.895, "core"),   # L16-C110 (sep 94)
        (16, 114, 0.865, "core"),   # L16-V114 (sep 98)
        (14, 107, 0.845, "polar"),  # H14-W107 (sep 93)
        (18, 110, 0.835, "polar"),  # Q18-C110 (sep 92)
        (18, 114, 0.830, "polar"),  # Q18-V114 (sep 96)
        (14, 103, 0.810, "polar"),  # H14-V103 (sep 89)
        # a3 <-> BOT diagonal rim (F29, L54, Y91)
        (29, 107, 0.895, "core"),   # F29-W107 (sep 78)
        (29, 103, 0.880, "core"),   # F29-V103 (sep 74)
        (54, 103, 0.880, "core"),   # L54-V103 (sep 49)
        (54, 107, 0.855, "core"),   # L54-W107 (sep 53)
        (91, 103, 0.855, "core"),   # Y91-V103 (sep 12)
        (91, 102, 0.840, "core"),   # Y91-L102 (sep 11)
        (91, 107, 0.830, "core"),   # Y91-W107 (sep 16)
        (54, 102, 0.820, "core"),   # L54-L102 (sep 48)
        (29, 110, 0.815, "core"),   # F29-C110 (sep 81)
        # a3 <-> b6 (BOT face Y128, A126)
        (114, 128, 0.875, "core"),  # V114-Y128 (sep 14)
        (110, 128, 0.870, "core"),  # C110-Y128 (sep 18)
        (115, 128, 0.840, "core"),  # F115-Y128 (sep 13)
        (114, 129, 0.825, "core"),  # V114-F129 (sep 15)
        (115, 129, 0.815, "core"),  # F115-F129 (sep 14)
        (107, 128, 0.815, "core"),  # W107-Y128 (sep 21)
        (110, 126, 0.800, "core"),  # C110-A126 (sep 16)
        (107, 126, 0.785, "core"),  # W107-A126 (sep 19)
        # Electrostatic salt bridges on BOT face (a3 side <-> b2/b4/b1)
        (27, 111, 0.855, "polar"),  # R27-E111 (sep 84, salt bridge!)
        (89, 108, 0.850, "polar"),  # D89-R108 (sep 19, salt bridge!)
        (89, 105, 0.845, "polar"),  # D89-K105 (sep 16, salt bridge!)
        (27, 112, 0.830, "polar"),  # R27-E112 (sep 85, salt bridge!)
        (18, 111, 0.805, "polar"),  # Q18-E111 (sep 93, H-bond)
    ]
    for i, j, sc, env in a3_bot:
        add_pair(contacts, i, j, sc, env, "a3-bot")

    # a4 (131-139) <-> b1 (13-20) on TOP face
    a4_b1 = [
        (19, 133, 0.875, "core"),   # F19-L133 (sep 114)
        (17, 134, 0.875, "core"),   # L17-I134 (sep 117)
        (19, 134, 0.865, "core"),   # F19-I134 (sep 115)
        (17, 137, 0.860, "core"),   # L17-V137 (sep 120)
        (15, 137, 0.855, "core"),   # I15-V137 (sep 122)
        (17, 133, 0.835, "core"),   # L17-L133 (sep 116)
        (19, 132, 0.810, "core"),   # F19-L132 (sep 113)
        (15, 134, 0.805, "core"),   # I15-I134 (sep 119)
    ]
    for i, j, sc, env in a4_b1:
        add_pair(contacts, i, j, sc, env, "a4-b1")

    # ------------------------------------------------------------------
    # TIER 5: Helix-helix packing on TOP face (a1-a2 parallel, a1-a4 antiparallel)
    # Including inter-helix salt bridges!
    # ------------------------------------------------------------------
    a1_a2 = [
        (35, 71, 0.865, "core"),    # W35-W71 (sep 36)
        (35, 75, 0.865, "core"),    # W35-Y75 (sep 40)
        (42, 79, 0.865, "core"),    # V42-L79 (sep 37)
        (42, 78, 0.860, "core"),    # V42-V78 (sep 36)
        (43, 79, 0.855, "core"),    # V43-L79 (sep 36)
        (37, 72, 0.855, "polar"),   # E37-K72 (sep 35, salt bridge!)
        (41, 80, 0.855, "polar"),   # E41-R80 (sep 39, salt bridge!)
        (45, 82, 0.845, "polar"),   # R45-E82 (sep 37, salt bridge!)
        (43, 78, 0.840, "core"),    # V43-V78 (sep 35)
        (39, 75, 0.835, "polar"),   # H39-Y75 (sep 36)
        (39, 78, 0.825, "polar"),   # H39-V78 (sep 39)
        (44, 79, 0.820, "core"),    # L44-L79 (sep 35)
        (36, 75, 0.815, "core"),    # A36-Y75 (sep 39)
        (40, 78, 0.810, "core"),    # A40-V78 (sep 38)
        (40, 79, 0.800, "core"),    # A40-L79 (sep 39)
        (36, 71, 0.795, "core"),    # A36-W71 (sep 35)
        (38, 76, 0.790, "polar"),   # T38-Q76 (sep 38, H-bond)
    ]
    for i, j, sc, env in a1_a2:
        add_pair(contacts, i, j, sc, env, "a1-a2")

    a1_a4 = [
        (42, 133, 0.855, "core"),   # V42-L133 (sep 91)
        (35, 137, 0.850, "core"),   # W35-V137 (sep 102)
        (45, 131, 0.850, "polar"),  # R45-D131 (sep 86, salt bridge!)
        (43, 133, 0.845, "core"),   # V43-L133 (sep 90)
        (42, 134, 0.845, "core"),   # V42-I134 (sep 92)
        (43, 134, 0.830, "core"),   # V43-I134 (sep 91)
        (45, 136, 0.825, "polar"),  # R45-D136 (sep 91, salt bridge!)
        (39, 137, 0.820, "polar"),  # H39-V137 (sep 98)
        (37, 135, 0.805, "polar"),  # E37-H135 (sep 98, polar)
        (40, 134, 0.800, "core"),   # A40-I134 (sep 94)
        (44, 133, 0.795, "core"),   # L44-L133 (sep 89)
        (34, 137, 0.775, "core"),   # L34-V137 (sep 103)
    ]
    for i, j, sc, env in a1_a4:
        add_pair(contacts, i, j, sc, env, "a1-a4")

    # ------------------------------------------------------------------
    # TIER 6: Loop anchors (92-100, 56-69, 1-12) and active-site rim salt bridges
    # ------------------------------------------------------------------
    loop_anchors = [
        # Loop 92-100 (HKRIRPFRL) between b4 (C-end) and a3 (N-end)
        (90, 98, 0.815, "core"),    # V90-F98
        (91, 98, 0.815, "core"),    # Y91-F98
        (98, 107, 0.810, "core"),   # F98-W107
        (91, 100, 0.805, "core"),   # Y91-L100
        (100, 107, 0.795, "core"),  # L100-W107
        (94, 106, 0.795, "polar"),  # R94-E106 (salt bridge)
        (94, 122, 0.790, "polar"),  # R94-E122 (active-site rim salt bridge)
        (96, 122, 0.785, "polar"),  # R96-E122 (active-site rim salt bridge)
        (96, 106, 0.780, "polar"),  # R96-E106 (salt bridge)
        (99, 106, 0.780, "polar"),  # R99-E106 (salt bridge)
        (95, 103, 0.780, "core"),   # I95-V103
        (95, 102, 0.775, "core"),   # I95-L102
        (88, 98, 0.770, "core"),    # M88-F98
        (90, 100, 0.765, "core"),   # V90-L100
        (98, 104, 0.745, "polar"),  # F98-Q104
        # Loop 56-69 (NGSYPSMDATTPLN) between b3 (C-end) and a2 (N-end)
        (68, 75, 0.805, "core"),    # L68-Y75
        (62, 71, 0.795, "core"),    # M62-W71
        (53, 68, 0.790, "core"),    # F53-L68
        (63, 72, 0.785, "polar"),   # D63-K72 (salt bridge)
        (68, 78, 0.780, "core"),    # L68-V78
        (53, 62, 0.780, "core"),    # F53-M62
        (59, 71, 0.775, "core"),    # Y59-W71
        (62, 75, 0.775, "core"),    # M62-Y75
        (53, 59, 0.770, "core"),    # F53-Y59
        (68, 90, 0.770, "core"),    # L68-V90
        (63, 94, 0.765, "polar"),   # D63-R94 (active-site rim salt bridge)
        (62, 90, 0.755, "core"),    # M62-V90
        (59, 68, 0.750, "core"),    # Y59-L68
        # N-term 1-12 (PNPLDVSKTYPT) draping near b1 N-end / b5-b6 TOP
        (10, 17, 0.780, "core"),    # Y10-L17
        (6, 15, 0.775, "core"),     # V6-I15
        (6, 17, 0.765, "core"),     # V6-L17
        (10, 121, 0.765, "core"),   # Y10-F121
        (6, 121, 0.760, "core"),    # V6-F121
        (4, 15, 0.755, "core"),     # L4-I15
        (4, 17, 0.755, "core"),     # L4-L17
        (10, 125, 0.755, "core"),   # Y10-Y125
        (10, 35, 0.755, "core"),    # Y10-W35
        (8, 122, 0.755, "polar"),   # K8-E122 (salt bridge)
        (8, 138, 0.750, "polar"),   # K8-E138 (salt bridge)
        (4, 125, 0.745, "core"),    # L4-Y125
        (5, 14, 0.745, "polar"),    # D5-H14
        (5, 30, 0.740, "polar"),    # D5-R30
    ]
    for i, j, sc, env in loop_anchors:
        add_pair(contacts, i, j, sc, env, "loops")

    # ------------------------------------------------------------------
    # TIER 7: Secondary contacts & tail (ranks ~175-266)
    # ------------------------------------------------------------------
    secondary_core = [
        # Secondary b5-a1 / a3-a4 bottom-edge contacts
        (117, 42, 0.725, "core"),   # L117-V42
        (121, 35, 0.725, "core"),   # F121-W35
        (117, 43, 0.715, "core"),   # L117-V43
        (119, 39, 0.710, "polar"),  # H119-H39
        (119, 42, 0.705, "polar"),  # H119-V42
        (117, 44, 0.705, "core"),   # L117-L44
        (114, 132, 0.720, "core"),  # V114-L132
        (115, 132, 0.720, "core"),  # F115-L132
        (115, 133, 0.710, "core"),  # F115-L133
        (114, 133, 0.710, "core"),  # V114-L133
        (110, 133, 0.695, "core"),  # C110-L133
        # Additional exposed/semi-buried polar pairs in primary fold
        (30, 122, 0.720, "polar"),  # R30-E122
        (49, 82, 0.720, "polar"),   # K49-E82
        (47, 82, 0.710, "polar"),   # K47-E82
        (37, 94, 0.715, "polar"),   # E37-R94
        (37, 96, 0.710, "polar"),   # E37-R96
        (22, 111, 0.710, "polar"),  # R22-E111
        (22, 112, 0.705, "polar"),  # R22-E112
        (93, 106, 0.710, "polar"),  # K93-E106
        (99, 111, 0.705, "polar"),  # R99-E111
        (96, 111, 0.700, "polar"),  # R96-E111
        (47, 25, 0.700, "polar"),   # K47-E25
        (49, 18, 0.695, "polar"),   # K49-Q18
        (33, 72, 0.695, "polar"),   # Q33-K72
        (33, 138, 0.690, "polar"),  # Q33-E138
        (14, 122, 0.695, "polar"),  # H14-E122
        (21, 111, 0.690, "polar"),  # H21-E111
        (92, 106, 0.695, "polar"),  # H92-E106
        (80, 52, 0.690, "polar"),   # R80-S52
        (85, 48, 0.680, "polar"),   # R85-T48
        (76, 55, 0.680, "polar"),   # Q76-S55
        (104, 91, 0.685, "polar"),  # Q104-Y91
        (105, 91, 0.685, "polar"),  # K105-Y91
        (113, 128, 0.685, "polar"), # N113-Y128
        (113, 18, 0.680, "polar"),  # N113-Q18
        (135, 119, 0.685, "polar"), # H135-H119
        (135, 125, 0.685, "polar"), # H135-Y125
        (136, 124, 0.680, "polar"), # D136-H124
        (138, 124, 0.680, "polar"), # E138-H124
        (25, 108, 0.685, "polar"),  # E25-R108
        (25, 105, 0.680, "polar"),  # E25-K105
        (85, 106, 0.680, "polar"),  # R85-E106
        (50, 108, 0.675, "polar"),  # Q50-R108
        (14, 111, 0.675, "polar"),  # H14-E111
        (18, 108, 0.675, "polar"),  # Q18-R108
        # Main alternative topology (Rossmann switch b6-b5-b4-b2-b1-b3) & Alt 2 tail
        (27, 89, 0.675, "polar"),   # R27-D89 (Alt 1 b2-b4 salt bridge)
        (28, 90, 0.675, "core"),    # I28-V90 (Alt 1 b2-b4)
        (24, 86, 0.675, "core"),    # L24-V86 (Alt 1 b2-b4)
        (29, 91, 0.675, "core"),    # F29-Y91 (Alt 1 b2-b4)
        (26, 88, 0.670, "core"),    # A26-M88 (Alt 1 b2-b4)
        (19, 51, 0.670, "core"),    # F19-I51 (Alt 1 b1-b3)
        (17, 53, 0.670, "core"),    # L17-F53 (Alt 1 b1-b3)
        (16, 54, 0.670, "core"),    # L16-L54 (Alt 1 b1-b3)
        (25, 87, 0.660, "polar"),   # E25-T87 (Alt 1 b2-b4)
        (18, 52, 0.660, "polar"),   # Q18-S52 (Alt 1 b1-b3)
        (20, 50, 0.655, "polar"),   # N20-Q50 (Alt 1 b1-b3)
        (90, 120, 0.665, "core"),   # V90-V120 (Alt 1/2 b4-b5)
        (91, 121, 0.665, "core"),   # Y91-F121 (Alt 1/2 b4-b5)
        (88, 118, 0.665, "core"),   # M88-Y118 (Alt 1/2 b4-b5)
        (89, 119, 0.660, "polar"),  # D89-H119 (Alt 1/2 b4-b5)
        (86, 117, 0.655, "core"),   # V86-L117 (Alt 1/2 b4-b5)
        # Additional secondary helix-sheet / loop-core contacts
        (28, 75, 0.655, "core"),
        (28, 71, 0.650, "core"),
        (26, 78, 0.645, "core"),
        (24, 79, 0.645, "core"),
        (53, 86, 0.650, "core"),
        (54, 88, 0.645, "core"),
        (15, 53, 0.650, "core"),
        (17, 51, 0.650, "core"),
        (15, 88, 0.645, "core"),
        (17, 86, 0.645, "core"),
        (19, 90, 0.645, "core"),
        (17, 88, 0.640, "core"),
        (13, 90, 0.635, "core"),
        (16, 78, 0.635, "core"),
        (16, 79, 0.635, "core"),
        (29, 75, 0.635, "core"),
        (29, 71, 0.635, "core"),
        (54, 75, 0.635, "core"),
        (54, 78, 0.635, "core"),
        (59, 75, 0.635, "core"),
        (62, 78, 0.635, "core"),
        (68, 79, 0.635, "core"),
        (68, 86, 0.630, "core"),
        (95, 107, 0.635, "core"),
        (98, 110, 0.635, "core"),
        (100, 110, 0.630, "core"),
        (4, 19, 0.630, "core"),
        (6, 19, 0.630, "core"),
        (10, 19, 0.630, "core"),
        (6, 117, 0.625, "core"),
        (4, 129, 0.625, "core"),
        (10, 129, 0.625, "core"),
        (6, 125, 0.625, "core"),
        (4, 137, 0.620, "core"),
        (6, 137, 0.620, "core"),
        (10, 137, 0.620, "core"),
        (13, 137, 0.625, "core"),
        (15, 133, 0.625, "core"),
        (118, 133, 0.630, "core"),
        (118, 132, 0.630, "core"),
        (118, 134, 0.625, "core"),
        (128, 137, 0.625, "core"),
        (103, 117, 0.625, "core"),
        (103, 118, 0.625, "core"),
        (102, 120, 0.620, "core"),
        (102, 121, 0.620, "core"),
        (114, 126, 0.620, "core"),
        (110, 121, 0.620, "core"),
        (107, 125, 0.620, "core"),
        (107, 129, 0.620, "core"),
        (110, 129, 0.620, "core"),
        (13, 34, 0.620, "core"),
        (24, 39, 0.620, "polar"),
        (28, 42, 0.615, "core"),
        (28, 43, 0.615, "core"),
        (71, 86, 0.615, "core"),
        (71, 51, 0.615, "core"),
        (75, 42, 0.615, "core"),
        (78, 35, 0.615, "core"),
        (79, 39, 0.615, "polar"),
        (75, 43, 0.615, "core"),
        (78, 44, 0.615, "core"),
        (35, 134, 0.615, "core"),
        (39, 134, 0.615, "polar"),
        (44, 132, 0.615, "core"),
        (42, 137, 0.615, "core"),
        (14, 118, 0.615, "polar"),
        (20, 118, 0.610, "polar"),
    ]
    for i, j, sc, env in secondary_core:
        same_helix = (
            (33 <= i <= 45 and 33 <= j <= 45)
            or (70 <= i <= 82 and 70 <= j <= 82)
            or (101 <= i <= 115 and 101 <= j <= 115)
            or (131 <= i <= 139 and 131 <= j <= 139)
        )
        if same_helix:
            continue
        if (SEQ[i - 1] in NEG and SEQ[j - 1] in NEG) or (SEQ[i - 1] in POS and SEQ[j - 1] in POS):
            continue
        add_pair(contacts, i, j, sc, env, "sec")

    ranked = sorted(contacts.items(), key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]))
    assert len(ranked) >= N_PAIRS, f"Only {len(ranked)} pairs generated, need {N_PAIRS}"
    return ranked[:N_PAIRS]


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_36765b_contacts.txt")
    ranked = build_contacts()

    max_s = ranked[0][1][0]
    min_s = ranked[-1][1][0]

    with open(out_path, "w") as f:
        for (i, j), (sc, _tag) in ranked:
            norm = 0.20 + 0.78 * (sc - min_s) / (max_s - min_s)
            f.write(f"{i} {j} {norm:.4f}\n")

    print(f"Wrote {len(ranked)} contacts to {out_path}")
    for cut_name, cut in [("L/5 (28)", 28), ("L/2 (70)", 70), ("L (140)", 140), ("All (266)", 266)]:
        sub = ranked[:cut]
        lr = sum(1 for (i, j), _ in sub if j - i >= 24)
        pol = sum(
            1 for (i, j), _ in sub
            if (SEQ[i - 1] in "KRDEQNSTH" or SEQ[j - 1] in "KRDEQNSTH")
        )
        both_pol = sum(
            1 for (i, j), _ in sub
            if (SEQ[i - 1] in "KRDEQNSTH" and SEQ[j - 1] in "KRDEQNSTH")
        )
        gly = sum(1 for (i, j), _ in sub if SEQ[i - 1] == "G" or SEQ[j - 1] == "G")
        print(
            f"  {cut_name:10s}: long-range(|i-j|>=24)={lr:3d} ({100*lr/cut:4.1f}%) | "
            f"has_polar={pol:3d} ({100*pol/cut:4.1f}%) | both_polar={both_pol:2d} | gly={gly}"
        )


if __name__ == "__main__":
    main()
