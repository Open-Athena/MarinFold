#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_578de4 from sequence alone.

Structural model: 7-rung parallel beta-solenoid (beta-arch / right-handed beta-helix)
derived from three tandem internal repeat regions sharing a unified 15-20 residue period:
  R1 (  1- 19): HDCHQ | VTVSR | DVTLQNKER         (10/19 identical to R2, d=19)
  R2 ( 20- 38): HDCNQ | VCASI | DKETENKLN         (d=16 to R3)
  R3 ( 39- 53):    TD | IIPRL | TRYMSVKG          (IIxR[LV] motif, d=15 to R4)
  R4 ( 54- 73):    NS | IIARV | QQSNSDPKCSCTW     (IIxR[LV] motif, d=20 to R5)
  R5 ( 74- 88):    RA | IIWRV | YKAYDENS          (IIxR[LV] motif, d=15 to R6)
  R6 ( 89-105):    LN | VALHV | SHPNQQIGEN        (xLxxSxPN motif, d=17 to R7)
  R7 (106-121):    PD | WSLVI | SNPNVHCLK         (C-terminal rung + cap)

Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import os

SEQ = (
    "HDCHQVTVSRDVTLQNKER"
    "HDCNQVCASIDKETENKLN"
    "TDIIPRLTRYMSVKG"
    "NSIIARVQQSNSDPKCSCTW"
    "RAIIWRVYKAYDENS"
    "LNVALHVSHPNQQIGEN"
    "PDWSLVISNPNVHCLK"
)
L = len(SEQ)
assert L == 121
N_OUT = 230

# Side-chain size/contact propensity factor (pyconfind side-chain contacts; Gly=0)
SIZE_W = {
    "W": 1.10, "Y": 1.07, "F": 1.07, "I": 1.06, "L": 1.05, "V": 1.03,
    "M": 1.04, "C": 1.02, "R": 1.00, "K": 0.96, "H": 0.99, "Q": 0.97,
    "E": 0.95, "N": 0.95, "D": 0.93, "P": 0.92, "T": 0.85, "S": 0.78,
    "A": 0.81, "G": 0.00,
}

HYD = set("VILMFWYC")
NONPOL = set("VILMFWYCAP")
POS = set("KRH")
NEG = set("DE")
POLAR = set("QNHSTDEKR")

# Start of the 5-residue core Sheet-1 strand (Col 0..4) for each of the 7 rungs (1-based)
CORE_STARTS = [6, 25, 41, 56, 76, 91, 108]

# Back-arc hydrophobic anchors belonging to the return path AFTER Front_r (between Front_r and Front_{r+1}),
# with approximate lateral coordinate u in [0, 4] matching Front Col 0..4 (u~4 near Turn 1, u~0 near Turn 2).
# Note: C3 is N-cap before Front_1 (handled in N-flank/Turn-2 stacks), C22 is at the end of R1 return / Pre-R2.
BACK_ANCHORS = {
    1: [(12, 3.2), (14, 1.8), (22, 0.2)],
    2: [(37, 0.7)],
    3: [(48, 3.3), (49, 2.3), (51, 0.8)],
    4: [(69, 3.2), (71, 2.0), (73, 0.5)],
    5: [(81, 3.8), (83, 2.6), (84, 2.0), (89, 0.4)],
    6: [(102, 1.8)],
    7: [(117, 3.4), (119, 2.0), (120, 0.9)],
}

pairs = {}


def add_pair(i, j, score, reason=""):
    if i > j:
        i, j = j, i
    if i < 1 or j > L or (j - i) < 6:
        return
    a, b = SEQ[i - 1], SEQ[j - 1]
    if a == "G" or b == "G":
        return  # Glycine has no side chain
    if (i, j) not in pairs or score > pairs[(i, j)][0]:
        pairs[(i, j)] = (score, reason)


def pair_size(i, j):
    return 0.5 * (SIZE_W[SEQ[i - 1]] + SIZE_W[SEQ[j - 1]])


def main():
    # =========================================================================
    # 1. DIRECT IN-REGISTER PARALLEL SHEET-1 CONTACTS (R_k <-> R_{k+1})
    #    Cols 0, 2, 4 face INWARD (buried core); Cols 1, 3 face OUTWARD (solvent)
    # =========================================================================
    iface_bonus = {
        (0, 1): 0.035,  # R1-R2: 10/19 identical
        (1, 2): 0.010,  # R2-R3: VCASI / IIPRL
        (2, 3): 0.035,  # R3-R4: IIPRL / IIARV
        (3, 4): 0.035,  # R4-R5: IIARV / IIWRV
        (4, 5): 0.010,  # R5-R6: IIWRV / VALHV
        (5, 6): 0.035,  # R6-R7: VALHVSHPN / WSLVISNPN
    }

    for r in range(6):
        s1, s2 = CORE_STARTS[r], CORE_STARTS[r + 1]
        ib = iface_bonus[(r, r + 1)]
        for col in range(5):
            i, j = s1 + col, s2 + col
            a, b = SEQ[i - 1], SEQ[j - 1]
            sw = pair_size(i, j)
            if col in (0, 2, 4):  # Buried inward core columns
                if a in HYD and b in HYD:
                    base = 0.90
                elif a in NONPOL and b in NONPOL:
                    base = 0.87 if (a in HYD or b in HYD) else 0.78
                else:
                    # R10-I29 (basic stalk + buried Ile on locked R1-R2)
                    base = 0.82
                sc = base * sw + ib
                add_pair(i, j, sc, f"Sheet1_core_c{col}_R{r+1}R{r+2}")
            else:  # Solvent-facing columns 1 and 3
                if a in HYD and b in HYD:
                    # I42-I57, I57-I77, C26-I42
                    base = 0.87
                elif (a == "H" and b in HYD) or (b == "H" and a in HYD):
                    # H94-V111 (locked R6-R7)
                    base = 0.85
                elif (a in POS and b == "H") or (b in POS and a == "H"):
                    # R79-H94
                    base = 0.82
                elif a in POS and b in POS:
                    # R44-R59, R59-R79 (like-charge repulsion at tips, stems touch)
                    base = 0.77
                elif a in HYD or b in HYD:
                    # T7-C26, I77-A92
                    base = 0.80
                else:
                    # S9-S28, S28-R44, A92-S109
                    base = 0.74
                sc = base * sw + ib
                add_pair(i, j, sc, f"Sheet1_solv_c{col}_R{r+1}R{r+2}")

    # =========================================================================
    # 2. CONSERVED FLANKING & TURN LADDERS (N-side Col -3..-1, C-side Col +5..+8)
    # =========================================================================
    r1_r2_ladders = [
        (3, 22, 0.935, "C3-C22_conserved_Cys_stack_or_SS"),
        (5, 24, 0.885, "Q5-Q24_Gln_ladder"),
        (4, 23, 0.845, "H4-N23_R1R2_stack"),
        (1, 20, 0.785, "H1-H20_R1R2_stack"),
        (16, 35, 0.775, "N16-N35_Asn_ladder"),
        (11, 30, 0.745, "D11-D30_R1R2_turn1"),
        (2, 21, 0.700, "D2-D21_R1R2_stack"),
        (12, 31, 0.655, "V12-K31_R1R2_back"),
        (14, 33, 0.645, "L14-T33_R1R2_back"),
        (15, 34, 0.625, "Q15-E34_R1R2_back"),
        (18, 37, 0.635, "E18-L37_R1R2_back"),
        (19, 38, 0.595, "R19-N38_R1R2_back"),
        (17, 36, 0.565, "K17-K36_R1R2_back"),
    ]
    for i, j, sc, desc in r1_r2_ladders:
        add_pair(i, j, sc, desc)

    r6_r7_ladders = [
        (99, 116, 0.880, "N99-N116_Asn_ladder"),
        (98, 115, 0.840, "P98-P115_Pro_stack"),
        (97, 114, 0.835, "H97-N114_turn1_stack"),
        (90, 107, 0.790, "N90-D107_flank_ladder"),
        (96, 113, 0.735, "S96-S113_Ser_ladder"),
        (89, 106, 0.705, "L89-P106_flank_stack"),
        (100, 117, 0.685, "Q100-V117_R6R7_back"),
        (101, 118, 0.665, "Q101-H118_R6R7_back"),
    ]
    for i, j, sc, desc in r6_r7_ladders:
        add_pair(i, j, sc, desc)

    flank_stacks = [
        (61, 81, 0.805, "Q61-Y81_turn1_stack"),
        (24, 40, 0.785, "Q24-D40_flank_ladder"),
        (74, 89, 0.745, "R74-L89_flank_stack"),
        (47, 62, 0.735, "R47-Q62_turn1_stack"),
        (46, 61, 0.730, "T46-Q61_turn1_stack"),
        (54, 74, 0.725, "N54-R74_flank_stack"),
        (23, 39, 0.720, "N23-T39_flank_stack"),
        (62, 82, 0.720, "Q62-K82_turn1_stack"),
        (81, 96, 0.720, "Y81-S96_turn1_stack"),
        (39, 54, 0.710, "T39-N54_flank_stack"),
        (82, 97, 0.710, "K82-H97_turn1_stack"),
        (40, 55, 0.700, "D40-S55_flank_ladder"),
        (30, 46, 0.690, "D30-T46_turn1_stack"),
        (38, 54, 0.680, "N38-N54_turn2_ladder"),
        (87, 105, 0.670, "N87-N105_turn2_ladder"),
        (75, 90, 0.655, "A75-N90_flank_stack"),
        (64, 87, 0.645, "N64-N87_back_Asn_ladder"),
        (55, 75, 0.635, "S55-A75_flank_stack"),
    ]
    for i, j, sc, desc in flank_stacks:
        add_pair(i, j, sc, desc)

    # =========================================================================
    # 3. INTRA-RUNG ACROSS-CORE PACKING (Front Col 0,2,4 <-> Back Anchors of R_k)
    # =========================================================================
    for r in range(1, 8):
        s = CORE_STARTS[r - 1]
        for bpos, bu in BACK_ANCHORS[r]:
            for col in (0, 2, 4):
                fpos = s + col
                du = abs(col - bu)
                if du <= 2.3 and abs(fpos - bpos) >= 6:
                    a, b = SEQ[fpos - 1], SEQ[bpos - 1]
                    if a in HYD and b in HYD:
                        base = 0.77 - 0.032 * du
                    elif a in NONPOL and b in NONPOL:
                        base = 0.72 - 0.032 * du
                    else:
                        base = 0.64 - 0.032 * du
                    sc = base * pair_size(fpos, bpos)
                    add_pair(fpos, bpos, sc, f"IntraCore_R{r}_{fpos}{a}-{bpos}{b}")

    # N-cap C3 packing against R1 back anchor L14 / V12
    add_pair(3, 14, 0.745, "Ncap_C3-L14")
    add_pair(3, 12, 0.685, "Ncap_C3-V12")

    # =========================================================================
    # 4. BACK-TO-BACK PARALLEL INTER-RUNG PACKING (Back R_k <-> Back R_{k+1})
    # =========================================================================
    for r in range(1, 7):
        for p1, u1 in BACK_ANCHORS[r]:
            for p2, u2 in BACK_ANCHORS[r + 1]:
                du = abs(u1 - u2)
                if du <= 1.8 and (p2 - p1) >= 6:
                    a, b = SEQ[p1 - 1], SEQ[p2 - 1]
                    if a in HYD and b in HYD:
                        base = 0.76 - 0.035 * du
                    elif a in NONPOL and b in NONPOL:
                        base = 0.71 - 0.035 * du
                    else:
                        base = 0.64 - 0.035 * du
                    sc = base * pair_size(p1, p2)
                    add_pair(p1, p2, sc, f"BackStack_R{r}R{r+1}_{p1}{a}-{p2}{b}")

    # =========================================================================
    # 5. DIAGONAL ACROSS-CORE PACKING (Back R_k <-> Front R_{k+1} & Front R_k <-> Back R_{k+1})
    # =========================================================================
    for r in range(1, 7):
        s_lo = CORE_STARTS[r - 1]
        s_hi = CORE_STARTS[r]
        # Back R_r <-> Front R_{r+1}
        for bpos, bu in BACK_ANCHORS[r]:
            for col in (0, 2, 4):
                fpos = s_hi + col
                du = abs(col - bu)
                if du <= 1.8 and abs(fpos - bpos) >= 6:
                    a, b = SEQ[bpos - 1], SEQ[fpos - 1]
                    if a in HYD and b in HYD:
                        base = 0.715 - 0.032 * du
                    elif a in NONPOL and b in NONPOL:
                        base = 0.665 - 0.032 * du
                    else:
                        base = 0.595 - 0.032 * du
                    sc = base * pair_size(bpos, fpos)
                    add_pair(bpos, fpos, sc, f"DiagBackFront_R{r}R{r+1}")
        # Front R_r <-> Back R_{r+1} (long-range |i-j| ~ 22-33)
        for bpos, bu in BACK_ANCHORS[r + 1]:
            for col in (0, 2, 4):
                fpos = s_lo + col
                du = abs(col - bu)
                if du <= 1.6 and abs(fpos - bpos) >= 6:
                    a, b = SEQ[fpos - 1], SEQ[bpos - 1]
                    if a in HYD and b in HYD:
                        base = 0.695 - 0.032 * du
                    elif a in NONPOL and b in NONPOL:
                        base = 0.645 - 0.032 * du
                    else:
                        base = 0.575 - 0.032 * du
                    sc = base * pair_size(fpos, bpos)
                    add_pair(fpos, bpos, sc, f"DiagFrontBack_R{r}R{r+1}")

    # =========================================================================
    # 6. SHEET-1 SAME-FACE DIAGONAL CONTACTS (Col c on R_k <-> Col c+-2 on R_{k+1})
    # =========================================================================
    for r in range(6):
        s1, s2 = CORE_STARTS[r], CORE_STARTS[r + 1]
        for c1, c2 in [(0, 2), (2, 0), (2, 4), (4, 2)]:
            i, j = s1 + c1, s2 + c2
            a, b = SEQ[i - 1], SEQ[j - 1]
            if a in HYD and b in HYD:
                base = 0.69
            elif a in NONPOL and b in NONPOL:
                base = 0.635
            else:
                base = 0.565
            sc = base * pair_size(i, j)
            add_pair(i, j, sc, f"Sheet1_buried_diag_R{r+1}R{r+2}")
        for c1, c2 in [(1, 3), (3, 1)]:
            i, j = s1 + c1, s2 + c2
            a, b = SEQ[i - 1], SEQ[j - 1]
            if (a in HYD and b in POS) or (b in HYD and a in POS) or (a in HYD and b in HYD):
                base = 0.61
            elif a in POLAR and b in POLAR:
                base = 0.555
            else:
                base = 0.53
            sc = base * pair_size(i, j)
            add_pair(i, j, sc, f"Sheet1_solv_diag_R{r+1}R{r+2}")

    # =========================================================================
    # 7. INTER-RUNG & SURFACE SALT BRIDGES + POLAR CROSS-STRAND CONTACTS
    # =========================================================================
    salt_bridges = [
        (30, 44, 0.765, "SB_D30-R44"),
        (30, 47, 0.755, "SB_D30-R47"),
        (32, 47, 0.745, "SB_E32-R47"),
        (10, 30, 0.730, "SB_R10-D30"),
        (11, 31, 0.725, "SB_D11-K31"),
        (17, 34, 0.710, "SB_K17-E34"),
        (18, 36, 0.710, "SB_E18-K36"),
        (68, 86, 0.700, "SB_K68-E86"),
        (34, 52, 0.695, "SB_E34-K52"),
        (52, 66, 0.695, "SB_K52-D66"),
        (104, 121, 0.690, "SB_E104-K121"),
        (66, 82, 0.670, "SB_D66-K82"),
        (40, 54, 0.665, "Pol_D40-N54"),
        (68, 85, 0.660, "SB_K68-D85"),
        (85, 97, 0.650, "SB_D85-H97"),
        (19, 34, 0.645, "SB_R19-E34"),
        (74, 90, 0.645, "Pol_R74-N90"),
        (40, 52, 0.635, "SB_D40-K52"),
        (21, 36, 0.635, "SB_D21-K36"),
        (59, 81, 0.635, "Pol_R59-Y81"),
        (19, 32, 0.630, "SB_R19-E32"),
        (5, 22, 0.630, "Pol_Q5-C22"),
        (2, 19, 0.625, "SB_D2-R19"),
        (3, 24, 0.625, "Pol_C3-Q24"),
        (44, 61, 0.625, "Pol_R44-Q61"),
        (97, 116, 0.625, "Pol_H97-N116"),
        (99, 117, 0.620, "Pol_N99-V117"),
        (99, 114, 0.615, "Pol_N99-N114"),
        (98, 116, 0.615, "Pol_P98-N116"),
        (101, 117, 0.610, "Pol_Q101-V117"),
        (4, 22, 0.605, "Pol_H4-C22"),
        (31, 46, 0.605, "Pol_K31-T46"),
        (100, 116, 0.605, "Pol_Q100-N116"),
        (5, 23, 0.595, "Pol_Q5-N23"),
        (94, 113, 0.585, "Pol_H94-S113"),
    ]
    for i, j, sc, desc in salt_bridges:
        add_pair(i, j, sc, desc)

    # =========================================================================
    # 8. SECONDARY CORE / LOOP / CAP / POSSIBLE CORNER-BULGE CONTACTS
    # =========================================================================
    secondary = [
        (49, 71, 0.650, "Back_M49-C71"),
        (49, 73, 0.640, "Back_M49-W73"),
        (73, 81, 0.635, "Back_W73-Y81"),
        (37, 49, 0.630, "Back_L37-M49"),
        (14, 22, 0.630, "Back_L14-C22"),
        (58, 69, 0.625, "Core_A58-C69"),
        (42, 49, 0.625, "Bulge_I42-M49"),
        (57, 73, 0.625, "Bulge_I57-W73"),
        (77, 84, 0.625, "Bulge_I77-Y84"),
        (42, 51, 0.615, "Bulge_I42-V51"),
        (77, 89, 0.615, "Bulge_I77-L89"),
        (57, 76, 0.615, "Bulge_I57-I76"),
        (56, 77, 0.615, "Bulge_I56-I77"),
        (73, 83, 0.615, "Back_W73-A83"),
        (69, 81, 0.615, "Back_C69-Y81"),
        (48, 73, 0.615, "Back_Y48-W73"),
        (81, 102, 0.615, "Back_Y81-I102"),
        (45, 51, 0.615, "Core_L45-V51"),
        (6, 22, 0.615, "Flank_V6-C22"),
        (42, 48, 0.605, "Bulge_I42-Y48"),
        (42, 56, 0.605, "Bulge_I42-I56"),
        (41, 57, 0.605, "Bulge_I41-I57"),
        (57, 71, 0.605, "Bulge_I57-C71"),
        (77, 91, 0.605, "Bulge_I77-V91"),
        (71, 81, 0.605, "Back_C71-Y81"),
        (48, 71, 0.605, "Back_Y48-C71"),
        (51, 69, 0.605, "Back_V51-C69"),
        (60, 73, 0.605, "Core_V60-W73"),
        (14, 37, 0.605, "Back_L14-L37"),
        (57, 78, 0.595, "Bulge_I57-W78"),
        (77, 93, 0.595, "Bulge_I77-L93"),
        (26, 37, 0.595, "Edge_C26-L37"),
        (71, 83, 0.595, "Back_C71-A83"),
        (69, 83, 0.595, "Back_C69-A83"),
        (37, 48, 0.595, "Back_L37-Y48"),
        (12, 22, 0.595, "Back_V12-C22"),
        (111, 117, 0.595, "Cap_V111-V117"),
        (111, 119, 0.595, "Cap_V111-C119"),
        (26, 41, 0.585, "Edge_C26-I41"),
        (25, 42, 0.585, "Edge_V25-I42"),
        (76, 92, 0.585, "Bulge_I76-A92"),
        (12, 37, 0.585, "Back_V12-L37"),
        (83, 102, 0.585, "Back_A83-I102"),
        (111, 120, 0.585, "Cap_V111-L120"),
        (112, 120, 0.585, "Cap_I112-L120"),
        (56, 69, 0.585, "Core_I56-C69"),
        (73, 91, 0.585, "Flank_W73-V91"),
        (89, 108, 0.585, "Flank_L89-W108"),
        (22, 41, 0.585, "Flank_C22-I41"),
        (37, 56, 0.575, "Flank_L37-I56"),
        (3, 25, 0.575, "Flank_C3-V25"),
        (8, 22, 0.575, "Flank_V8-C22"),
        (94, 119, 0.575, "Cap_H94-C119"),
        (101, 108, 0.575, "Core_Q101-W108"),
        (73, 93, 0.565, "Flank_W73-L93"),
        (108, 118, 0.565, "Cap_W108-H118"),
        (110, 118, 0.565, "Cap_L110-H118"),
        (108, 116, 0.565, "Cap_W108-N116"),
        (91, 100, 0.565, "Core_V91-Q100"),
        (93, 100, 0.565, "Core_L93-Q100"),
        (95, 101, 0.565, "Core_V95-Q101"),
        (93, 101, 0.565, "Core_L93-Q101"),
        (101, 110, 0.565, "Core_Q101-L110"),
        (100, 112, 0.565, "Core_Q100-I112"),
        (41, 47, 0.565, "Core_I41-R47"),
        (76, 82, 0.565, "Core_I76-K82"),
        (48, 61, 0.565, "Turn_Y48-Q61"),
        (68, 84, 0.565, "Loop_K68-Y84"),
        (89, 110, 0.555, "Flank_L89-L110"),
        (110, 116, 0.555, "Cap_L110-N116"),
        (60, 67, 0.555, "Loop_V60-P67"),
        (60, 68, 0.555, "Loop_V60-K68"),
        (80, 87, 0.555, "Core_V80-N87"),
        (48, 62, 0.555, "Turn_Y48-Q62"),
        (49, 61, 0.555, "Turn_M49-Q61"),
        (67, 84, 0.555, "Loop_P67-Y84"),
        (58, 67, 0.545, "Loop_A58-P67"),
        (45, 52, 0.545, "Turn_L45-K52"),
        (78, 86, 0.545, "Core_W78-E86"),
        (80, 86, 0.545, "Core_V80-E86"),
        (76, 88, 0.545, "Core_I76-S88"),
        (78, 88, 0.545, "Core_W78-S88"),
        (66, 84, 0.545, "Loop_D66-Y84"),
        (67, 83, 0.535, "Loop_P67-A83"),
    ]
    for i, j, sc, desc in secondary:
        add_pair(i, j, sc, desc)

    # Low-tier next-nearest-rung (R_k <-> R_{k+2}) bulky core contacts
    for r in range(5):
        s1, s2 = CORE_STARTS[r], CORE_STARTS[r + 2]
        for col in (0, 2, 4):
            i, j = s1 + col, s2 + col
            a, b = SEQ[i - 1], SEQ[j - 1]
            if a in HYD and b in HYD:
                sc = 0.51 * pair_size(i, j)
                add_pair(i, j, sc, f"SkipRung_R{r+1}R{r+3}_c{col}")

    # Extended diagonal across-core proximities (low tier)
    for r in range(1, 7):
        s_lo = CORE_STARTS[r - 1]
        s_hi = CORE_STARTS[r]
        for bpos, bu in BACK_ANCHORS[r]:
            for col in (0, 2, 4):
                fpos = s_hi + col
                du = abs(col - bu)
                if 1.8 < du <= 3.2 and abs(fpos - bpos) >= 6:
                    a, b = SEQ[bpos - 1], SEQ[fpos - 1]
                    if a in NONPOL and b in NONPOL:
                        sc = (0.52 - 0.02 * du) * pair_size(bpos, fpos)
                        add_pair(bpos, fpos, sc, f"ExtDiagBF_R{r}R{r+1}")
        for bpos, bu in BACK_ANCHORS[r + 1]:
            for col in (0, 2, 4):
                fpos = s_lo + col
                du = abs(col - bu)
                if 1.6 < du <= 3.2 and abs(fpos - bpos) >= 6:
                    a, b = SEQ[fpos - 1], SEQ[bpos - 1]
                    if a in NONPOL and b in NONPOL:
                        sc = (0.50 - 0.02 * du) * pair_size(fpos, bpos)
                        add_pair(fpos, bpos, sc, f"ExtDiagFB_R{r}R{r+1}")

    ranked = sorted(pairs.items(), key=lambda kv: (-round(kv[1][0], 6), kv[0][0], kv[0][1]))
    assert len(ranked) >= N_OUT, f"Only generated {len(ranked)} pairs, need {N_OUT}"
    top_n = ranked[:N_OUT]

    out_dir = "protein_578de4"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "protein_578de4_contacts.txt")
    with open(out_path, "w") as f:
        for (i, j), (sc, _reason) in top_n:
            f.write(f"{i} {j} {sc:.4f}\n")

    print(f"Wrote {len(top_n)} contacts to {out_path} (total candidates: {len(ranked)})")
    print("\n--- TOP 30 (L/5 = 24) ---")
    for idx, ((i, j), (sc, reason)) in enumerate(top_n[:30], 1):
        print(f"{idx:3d}: {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]} (|d|={j-i:2d})  {sc:.4f}  {reason}")
    print("\n--- RANKS 31-65 (L/2 = 60) ---")
    for idx, ((i, j), (sc, reason)) in enumerate(top_n[30:65], 31):
        print(f"{idx:3d}: {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]} (|d|={j-i:2d})  {sc:.4f}  {reason}")

    # Summary stats
    for cut_name, k in [("L/5 (24)", 24), ("L/2 (60)", 60), ("L (121)", 121), ("All (230)", 230)]:
        sub = top_n[:k]
        polar_cnt = sum(1 for (i, j), _ in sub if SEQ[i-1] in POLAR or SEQ[j-1] in POLAR)
        both_hyd = sum(1 for (i, j), _ in sub if SEQ[i-1] in HYD and SEQ[j-1] in HYD)
        lr = sum(1 for (i, j), _ in sub if j - i >= 24)
        print(f"Stats {cut_name:9s}: both_HYD={both_hyd:3d} ({both_hyd/k*100:4.1f}%), any_POLAR={polar_cnt:3d} ({polar_cnt/k*100:4.1f}%), |i-j|>=24: {lr:3d}")


if __name__ == "__main__":
    main()
