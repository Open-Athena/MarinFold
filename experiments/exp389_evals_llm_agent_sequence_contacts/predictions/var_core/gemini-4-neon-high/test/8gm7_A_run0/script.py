#!/usr/bin/env python3
"""
Predict ranked side-chain residue contacts (pyconfind-like, |i - j| >= 6)
for protein_bc2093 from sequence alone using first-principles burial,
periodicity, secondary-structure, and 3D packing analysis.

Note: Output scores are heuristic ranking scores (not calibrated probabilities).
"""

import os
from collections import Counter

PROTEIN_ID = "protein_bc2093"
SEQ = (
    "MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSR"
    "EELEEFERTGEPPELIKRVKAGKYPENCVVKELPPIDKGLAQLNPNRKCV"
    "IIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVKLK"
    "RNEPCLTREEFLKKVEECRK"
)
L = len(SEQ)
N_OUT = 323  # round(1.9 * 170) = 323

assert L == 170

# ---------------------------------------------------------------------------
# 1. Secondary structure assignment (1-based inclusive ranges)
# ---------------------------------------------------------------------------
# Architecture: Single-domain 3-layer alpha/beta/alpha sandwich built around
# a 7-stranded mixed central beta-sheet:
#   beta3(down) - beta2(up) - beta1(down) - beta4(down) - beta5(up) - beta6(up) - beta7(down)
#   Face A (beta3-beta2-beta1-beta4): covered by alpha1, alpha2, alpha2p, alpha3
#   Face B (beta4-beta5-beta6-beta7 & curved beta1-beta2-beta3): covered by alpha4 and alphaC
#   N-terminal hydrophobic anchor Y11-I12-F13 caps top of beta1-beta2-beta3.

SSE_RANGES = {
    "Ncap":    (11, 14),    # Y11-I12-F13-D14 hydrophobic anchor
    "beta1":   (20, 26),    # IAFMFLK  (down, 20->26)
    "beta2":   (29, 34),    # TYFMYH   (up,   29->34; 2:2 DG turn at 27-28)
    "beta3":   (37, 43),    # RILCYSL  (down, 37->43; 2:2 DG turn at 35-36)
    "loop3a":  (46, 48),    # VDV      (bottom anchor loop before alpha1)
    "alpha1":  (50, 59),    # REELEEFERT (buried: L53, F56; acidic exposed face)
    "alpha2":  (64, 71),    # ELIKRVKA   (buried: L65, I66, V69; basic exposed face)
    "loop2p":  (74, 74),    # Y74        (aromatic anchor in GKYPEN loop)
    "alpha2p": (78, 83),    # CVVKEL     (buried: C78, V79, V80, L83)
    "alpha3":  (86, 93),    # IDKGLAQL   (buried: I86, L90, L93)
    "beta4":   (98, 105),   # KCVIIFTG   (down, 98->105; central buried strand)
    "loop45":  (106, 106),  # F106       (aromatic in 4:4 GFQD turn)
    "beta5":   (109, 116),  # TVIDYVEC   (up,   109->116)
    "alpha4":  (120, 129),  # TLAVARLIDE (buried: V123, L126, I127, A124, L121)
    "beta6":   (132, 137),  # KVCRFA     (up,   132->137; parallel to beta5 via alpha4)
    "beta7":   (141, 150),  # NYKVAAVKLK (down, 141->150; 3:5 GKG turn at 138-140)
    "loop7C":  (155, 156),  # CL         (hydrophobic anchor before alphaC)
    "alphaC":  (157, 170),  # TREEFLKKVEECRK (buried: F161, L162, V165, C168)
}

def get_sse(pos):
    for name, (a, b) in SSE_RANGES.items():
        if a <= pos <= b:
            return name
    return None

# Side-chain size / contact propensity bonus (pyconfind favors large side chains;
# Gly essentially never forms side-chain contacts; Ala/Ser/Thr form few)
SIZE_W = {
    "F": 1.00, "W": 1.00, "Y": 0.98, "L": 0.94, "I": 0.94, "M": 0.92,
    "V": 0.88, "C": 0.86, "R": 0.86, "K": 0.84, "E": 0.82, "Q": 0.82,
    "H": 0.84, "D": 0.78, "N": 0.76, "P": 0.65,
    "T": 0.62, "S": 0.54, "A": 0.56, "G": 0.00,
}

HYDRO = set("VILMFWCY")
AROM = set("FYW")
POS = set("KRH")
NEG = set("DE")
POLAR = set("DEKRQNHST")


def chem_bonus(a, b):
    """Heuristic compatibility bonus for two contacting side chains."""
    if a in AROM and b in AROM:
        return 0.032
    if a in HYDRO and b in HYDRO:
        return 0.024
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        return 0.032  # salt bridge
    if (a in HYDRO and b == "A") or (b in HYDRO and a == "A"):
        return 0.005
    if (a in POLAR and b in POLAR) and not ((a in POS and b in POS) or (a in NEG and b in NEG)):
        return 0.014  # cross-strand H-bond / polar pair
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        return -0.075  # strong electrostatic repulsion
    if (a in HYDRO and b in (POS | NEG)) or (b in HYDRO and a in (POS | NEG)):
        return -0.025  # hydrophobic opposite charged
    return 0.000


def size_factor(a, b):
    return 0.5 * (SIZE_W[a] + SIZE_W[b])


# Store best score and rationale per (i, j)
contacts = {}


def add(i, j, base_score, reason="", apply_size=True, apply_chem=True):
    """Register candidate contact (i, j) keeping the highest heuristic score."""
    if i == j:
        return
    if i > j:
        i, j = j, i
    if i < 1 or j > L or (j - i) < 6:
        return
    a, b = SEQ[i - 1], SEQ[j - 1]
    # Glycine has no side chain and essentially never forms pyconfind contacts
    if a == "G" or b == "G":
        return
    # Do not allow intra-element contacts with |i-j| >= 6
    si, sj = get_sse(i), get_sse(j)
    if si is not None and si == sj:
        return

    sc = base_score
    if apply_size:
        sc += 0.075 * (size_factor(a, b) - 0.80)
        # Ala, Ser, Thr form few side-chain contacts in pyconfind
        if a in "AST" or b in "AST":
            sc -= 0.050
        if a in "AST" and b in "AST":
            sc -= 0.060
    if apply_chem:
        sc += chem_bonus(a, b)

    if (i, j) not in contacts or sc > contacts[(i, j)][0]:
        contacts[(i, j)] = (sc, reason)


# ---------------------------------------------------------------------------
# 2. TIER 1: Direct Antiparallel Beta-Hairpin Ladders (Highest Confidence)
# ---------------------------------------------------------------------------
# In antiparallel beta-sheets:
#   - NHB pairs have Cb-Cb ~ 4.3 A (tightest side-chain contacts)
#   - HB pairs  have Cb-Cb ~ 5.3 A (very strong for medium/large side chains)
#   - Converging diagonal (i, S - i + 2) has side chains leaning toward each other (~6.3 A)

def add_ap_ladder(r1, r2, S, hb_parity_i, base_nhb, base_hb, base_diag, tag):
    """
    r1, r2: inclusive (start, end) ranges for strand 1 and strand 2
    S: i + j sum for direct cross-strand pairs
    hb_parity_i: 0 if even i are HB, 1 if odd i are HB
    """
    for i in range(r1[0], r1[1] + 1):
        j = S - i
        if r2[0] <= j <= r2[1]:
            is_hb = (i % 2 == hb_parity_i)
            base = base_hb if is_hb else base_nhb
            add(i, j, base, f"{tag}_{'HB' if is_hb else 'NHB'}")
        # Converging diagonal (i + j = S + 2, same face, side chains lean toward each other)
        jd = S + 2 - i
        if r2[0] <= jd <= r2[1]:
            add(i, jd, base_diag, f"{tag}_diagC")


# Hairpin 1: beta1 (20-26) - beta2 (29-34), 2:2 DG turn at 27-28, S=55
# Closing HB pair is (26K, 29T) => even i (26,24,22,20) are HB; odd i (25,23,21) are NHB
add_ap_ladder((20, 26), (29, 34), 55, hb_parity_i=0,
              base_nhb=0.935, base_hb=0.910, base_diag=0.815, tag="b1_b2")

# Hairpin 2: beta2 (29-34) - beta3 (37-43), 2:2 DG turn at 35-36, S=71
# Closing HB pair is (34H, 37R) => even i (34,32,30) are HB; odd i (33,31,29) are NHB
add_ap_ladder((29, 34), (37, 43), 71, hb_parity_i=0,
              base_nhb=0.935, base_hb=0.910, base_diag=0.815, tag="b2_b3")

# Hairpin 3: beta4 (98-104) - beta5 (109-116), 4:4 GFQD turn at 105-108, S=213
# Closing HB pair is (104T, 109T) => even i (104,102,100,98) are HB; odd i (103,101,99) are NHB
add_ap_ladder((98, 104), (109, 116), 213, hb_parity_i=0,
              base_nhb=0.915, base_hb=0.890, base_diag=0.800, tag="b4_b5")

# Hairpin 4: beta6 (132-137) - beta7 (141-147), 3:5 GKG turn at 138-140, S=278
# Closing HB pair is (137A, 141N) => odd i (137,135,133) are HB; even i (136,134,132) are NHB
add_ap_ladder((132, 137), (141, 148), 278, hb_parity_i=1,
              base_nhb=0.905, base_hb=0.865, base_diag=0.790, tag="b6_b7")


# ---------------------------------------------------------------------------
# 3. TIER 1-2: Direct Parallel Beta-Ladders (beta5-beta6 and beta1-beta4)
# ---------------------------------------------------------------------------
# Parallel beta-sheet: Cb-Cb ~ 4.9 A on both faces.
def add_par_ladder(r1, r2, D, base_direct, base_diag, tag):
    for i in range(r1[0], r1[1] + 1):
        j = i + D
        if r2[0] <= j <= r2[1]:
            add(i, j, base_direct, f"{tag}_par")
        # Weak diagonal on same face in parallel sheet
        for dj in (-2, 2):
            jd = j + dj
            if r2[0] <= jd <= r2[1]:
                add(i, jd, base_diag, f"{tag}_pdiag")


# beta5 (109-115) parallel to beta6 (132-137), D=+23 (right-handed beta5-alpha4-beta6)
# Includes D112-R135 salt bridge, Y113-F136 aromatic pair, I111-C134, V110-V133
add_par_ladder((109, 115), (132, 137), +23, base_direct=0.885, base_diag=0.710, tag="b5_b6")

# beta1 (20-26) parallel to beta4 (99-105), D=+79 (RNase H-like core extension)
# Includes F24-F103, M23-I102, F22-I101, I20-C99, A21-V100, L25-T104
add_par_ladder((20, 26), (99, 105), +79, base_direct=0.845, base_diag=0.660, tag="b1_b4")


# ---------------------------------------------------------------------------
# 4. TIER 2: Tight Local Helix-Sheet & Helix-Helix Core Packing
# ---------------------------------------------------------------------------

# 4A. alpha4 (120-129) packed directly onto Face B of beta4-beta5-beta6-beta7
# Strictly anchored by 3-res loop 117-119 (TOP) and 2-res loop 130-131 (BOTTOM).
# Face B residues:
#   TOP:    100V (b4), 113Y (b5), 136F (b6), 142Y (b7)  [and 114V/116C near loop]
#   MIDDLE: 102I (b4), 111I (b5), 134C (b6), 144V (b7)
#   BOTTOM: 104T (b4), 109T (b5), 132K (b6), 146A (b7)
# alpha4 buried strip (TOP -> BOTTOM): 123V (upper-mid), 126L (lower-mid), 127I (lower), 121L (top-side), 124A (mid-edge)

alpha4_sheet_pairs = [
    # Primary tight contacts: alpha4 directly over beta5-beta6
    (113, 123, 0.835), (123, 136, 0.835), (111, 126, 0.830), (126, 134, 0.830),
    (111, 127, 0.825), (127, 134, 0.825), (111, 123, 0.805), (123, 134, 0.805),
    (113, 121, 0.790), (121, 136, 0.785), (116, 123, 0.775),
    (113, 126, 0.765), (126, 136, 0.755), (114, 123, 0.745), (114, 121, 0.740),
    # Secondary contacts to flanking beta4 and beta7 Face B
    (100, 123, 0.770), (102, 126, 0.775), (102, 127, 0.770), (102, 123, 0.760),
    (123, 142, 0.775), (123, 144, 0.765), (126, 144, 0.770), (127, 144, 0.760),
    (121, 142, 0.755), (100, 121, 0.735), (109, 127, 0.730), (127, 132, 0.720),
    (124, 136, 0.715), (124, 134, 0.715), (124, 142, 0.700), (124, 144, 0.700),
    (104, 127, 0.700), (120, 136, 0.695), (122, 136, 0.680), (122, 113, 0.690),
    (127, 146, 0.675), (126, 147, 0.670), (127, 147, 0.670),
]
for i, j, sc in alpha4_sheet_pairs:
    add(i, j, sc, "a4_sheetB")

# 4B. alpha1 (50-59) - alpha2 (64-71) antiparallel alpha-hairpin across 60GEPP63
# alpha1 runs BOTTOM->TOP (53L bottom-mid, 56F upper-mid); alpha2 runs TOP->BOTTOM (65L/66I top, 69V bottom)
# Complementary electrostatics: alpha1 acidic (E51,E52,E54,E55,E57) vs alpha2 basic (K67,R68,K70)
alpha1_alpha2_pairs = [
    (56, 65, 0.830), (56, 66, 0.830), (53, 69, 0.825), (53, 66, 0.795),
    (56, 69, 0.775), (53, 65, 0.760),
    # Inter-helix salt bridges
    (57, 67, 0.785), (54, 68, 0.780), (55, 67, 0.765), (52, 68, 0.750),
    (51, 70, 0.735), (55, 68, 0.735), (54, 67, 0.730), (52, 69, 0.710),
    (53, 70, 0.690), (57, 64, 0.650), (56, 63, 0.660),
]
for i, j, sc in alpha1_alpha2_pairs:
    add(i, j, sc, "a1_a2")

# 4C. alpha2p (78-83) - alpha3 (86-93) across 84PP85 turn
# 79V, 80V, 83L pack against 86I, 90L, 93L; salt bridges K81-D87, E82-K88
alpha2p_alpha3_pairs = [
    (79, 90, 0.775), (80, 90, 0.780), (80, 93, 0.765), (79, 93, 0.755),
    (78, 90, 0.735), (78, 93, 0.745), (80, 86, 0.745), (79, 86, 0.730),
    (81, 87, 0.740), (82, 88, 0.735), (83, 90, 0.715), (82, 87, 0.660),
]
for i, j, sc in alpha2p_alpha3_pairs:
    add(i, j, sc, "a2p_a3")


# ---------------------------------------------------------------------------
# 5. TIER 2-3: Face A Packing (alpha1, alpha2, alpha2p, alpha3 onto beta3-beta2-beta1-beta4)
# ---------------------------------------------------------------------------
# Face A core residues of beta3-beta2-beta1-beta4:
#   TOP:    20I (b1), 99C (b4)
#   UPPER:  38I (b3), 33Y (b2), 22F (b1), 101I (b4)
#   LOWER:  40C (b3), 31F (b2), 24F (b1), 103F (b4)
#   BOTTOM: 42S (b3), 29T (b2), 26K (b1)  [and 43L exit, V46/V48 loop]

faceA_packing = [
    # alpha1 (53L lower-mid, 56F upper-mid) onto beta3-beta2-beta1 Face A
    (40, 53, 0.785), (31, 53, 0.785), (24, 53, 0.775), (38, 56, 0.785),
    (33, 56, 0.785), (22, 56, 0.775), (31, 56, 0.760), (40, 56, 0.755),
    (33, 53, 0.745), (38, 53, 0.740), (43, 53, 0.745), (24, 56, 0.735),
    (20, 56, 0.700), (26, 53, 0.690), (26, 52, 0.705), (44, 51, 0.695),
    (44, 54, 0.695), (29, 53, 0.685), (42, 53, 0.680),

    # alpha2 (65L/66I upper-mid, 69V lower-mid) onto beta2-beta1-beta4 Face A
    (33, 65, 0.775), (22, 65, 0.780), (22, 66, 0.785), (66, 101, 0.775),
    (65, 101, 0.765), (33, 66, 0.770), (31, 69, 0.775), (24, 69, 0.785),
    (69, 103, 0.775), (38, 65, 0.740), (20, 65, 0.735), (65, 99, 0.730),
    (66, 99, 0.725), (24, 66, 0.745), (31, 66, 0.735), (40, 69, 0.730),
    (69, 101, 0.735), (22, 69, 0.730), (65, 103, 0.710), (66, 103, 0.720),

    # alpha3 (86I lower, 90L mid, 93L top right before beta4 99C!) onto beta1-beta4 Face A
    (93, 99, 0.805), (93, 101, 0.790), (20, 93, 0.780), (22, 93, 0.775),
    (90, 101, 0.775), (22, 90, 0.770), (90, 103, 0.760), (24, 90, 0.755),
    (90, 99, 0.750), (86, 103, 0.755), (24, 86, 0.745), (86, 101, 0.735),
    (20, 90, 0.725), (22, 86, 0.720), (33, 93, 0.710), (31, 90, 0.705),
    (93, 114, 0.715), (90, 114, 0.695),

    # alpha2p (78C, 79V, 80V, 83L) onto beta1-beta4-beta2 Face A
    (24, 79, 0.745), (24, 80, 0.750), (79, 103, 0.755), (80, 103, 0.760),
    (80, 101, 0.745), (79, 101, 0.740), (22, 80, 0.740), (22, 79, 0.735),
    (83, 103, 0.740), (83, 101, 0.730), (24, 83, 0.730), (78, 103, 0.725),
    (31, 79, 0.715), (31, 80, 0.715), (78, 101, 0.710), (22, 83, 0.710),

    # Helix-helix packing within the Face A helical cap (alpha2 - alpha2p - alpha3 - alpha1)
    (69, 79, 0.755), (69, 80, 0.760), (69, 83, 0.745), (66, 90, 0.750),
    (65, 90, 0.745), (66, 93, 0.745), (65, 93, 0.740), (69, 86, 0.735),
    (69, 90, 0.730), (66, 80, 0.725), (66, 79, 0.715), (56, 93, 0.705),
    (56, 90, 0.700), (53, 79, 0.695), (53, 80, 0.695), (53, 83, 0.690),

    # Loop anchors on Face A: V46/V48 (beta3-alpha1 loop) and Y74 (alpha2-alpha2p loop)
    (40, 46, 0.755), (31, 46, 0.745), (31, 48, 0.750), (40, 48, 0.755),
    (24, 48, 0.725), (46, 53, 0.750), (48, 56, 0.720), (46, 56, 0.710),
    (48, 69, 0.705), (46, 69, 0.695),
    (66, 74, 0.735), (65, 74, 0.720), (69, 74, 0.745), (74, 80, 0.745),
    (74, 83, 0.735), (24, 74, 0.725), (74, 103, 0.730), (53, 74, 0.715),
    (74, 86, 0.710), (74, 90, 0.700),
]
for i, j, sc in faceA_packing:
    add(i, j, sc, "faceA")


# ---------------------------------------------------------------------------
# 6. TIER 2-3: alphaC (157-170) & loop7C (155-156) Packing on Face B
# ---------------------------------------------------------------------------
# alphaC runs from BOTTOM (157T, after beta7 149L/150K + loop 155C/156L) UP across Face B!
# Buried strip: (155C, 156L) -> 161F, 162L (lower-mid) -> 165V (upper-mid) -> 168C (top).
# Packs alongside alpha4 (antiparallel!) and onto Face B of beta6-beta7-beta5-beta4
# (and onto curved beta1-beta2-beta3 Face B in single-domain cradle).

alphaC_packing = [
    # alphaC against beta6-beta7 Face B (closest in sequence, invariant across topologies!)
    (144, 161, 0.785), (144, 162, 0.785), (142, 165, 0.785), (136, 165, 0.780),
    (134, 161, 0.780), (134, 162, 0.780), (142, 168, 0.765), (136, 168, 0.760),
    (144, 165, 0.765), (134, 165, 0.760), (147, 161, 0.755), (149, 161, 0.760),
    (149, 155, 0.755), (149, 156, 0.760), (147, 155, 0.750), (147, 156, 0.750),
    (144, 156, 0.745), (144, 155, 0.740), (134, 156, 0.735), (149, 162, 0.745),
    (147, 162, 0.740), (142, 161, 0.735), (136, 161, 0.735), (146, 161, 0.715),
    (132, 161, 0.700), (132, 159, 0.710), (132, 160, 0.705), (148, 160, 0.710),

    # alphaC against alpha4 (antiparallel helix-helix packing on Face B!)
    # alpha4 runs TOP->BOTTOM (121L, 123V top; 126L, 127I bottom)
    # alphaC runs BOTTOM->TOP (161F, 162L bottom; 165V, 168C top)
    (127, 161, 0.790), (126, 162, 0.790), (126, 161, 0.780), (127, 162, 0.780),
    (123, 165, 0.785), (123, 168, 0.765), (121, 168, 0.765), (121, 165, 0.765),
    (123, 162, 0.755), (126, 165, 0.755), (127, 156, 0.745), (126, 156, 0.740),
    (127, 155, 0.735), (123, 161, 0.730), (121, 162, 0.720),
    # alpha4-alphaC inter-helix salt bridges
    (128, 163, 0.745), (128, 164, 0.740), (129, 158, 0.740), (129, 163, 0.735),
    (125, 166, 0.740), (125, 167, 0.735), (125, 160, 0.725),

    # alphaC against beta4-beta5 Face B (100V, 102I, 111I, 113Y)
    (111, 161, 0.760), (111, 162, 0.760), (113, 165, 0.765), (113, 168, 0.755),
    (102, 161, 0.750), (102, 162, 0.750), (100, 165, 0.755), (100, 168, 0.745),
    (111, 165, 0.740), (113, 162, 0.735), (102, 165, 0.735), (100, 162, 0.725),
    (116, 168, 0.720), (115, 169, 0.715), (115, 170, 0.705), (109, 161, 0.700),

    # alphaC reaching beta1-beta2-beta3 Face B in curved single-domain cradle
    # Face B of beta1-beta2-beta3: TOP (21A,34H,37R), MID (23M,32M,39L), BOT (25L,30Y,41Y)
    (25, 161, 0.725), (25, 162, 0.725), (23, 165, 0.730), (23, 162, 0.720),
    (30, 161, 0.720), (30, 162, 0.720), (32, 165, 0.725), (32, 162, 0.715),
    (23, 168, 0.715), (32, 168, 0.710), (39, 165, 0.705), (41, 161, 0.705),
    (25, 165, 0.700), (30, 165, 0.700), (21, 168, 0.680), (34, 166, 0.685),
    (37, 167, 0.685), (41, 162, 0.695), (39, 162, 0.695),
]
for i, j, sc in alphaC_packing:
    add(i, j, sc, "alphaC_B")


# ---------------------------------------------------------------------------
# 7. TIER 3: N-terminal Hydrophobic Anchor (Y11, I12, F13) & Turn Anchors (F106)
# ---------------------------------------------------------------------------
# Y11-I12-F13 sits right before loop 14D-15K-16P-17R-18E-19R entering TOP of beta1 (20I)
nterm_and_loops = [
    # Y11, I12, F13 packing onto TOP of beta1-beta2-beta3 (both Face B and edge)
    (13, 20, 0.755), (13, 22, 0.750), (13, 23, 0.745), (12, 22, 0.745),
    (12, 23, 0.740), (11, 23, 0.735), (11, 22, 0.735), (13, 33, 0.740),
    (13, 32, 0.735), (12, 33, 0.735), (12, 32, 0.730), (11, 32, 0.725),
    (11, 33, 0.725), (13, 38, 0.720), (13, 39, 0.720), (12, 39, 0.715),
    (11, 39, 0.710), (13, 99, 0.715), (13, 100, 0.715), (12, 100, 0.710),
    (13, 21, 0.710), (12, 20, 0.720), (11, 20, 0.715), (11, 30, 0.695),
    (13, 34, 0.700), (14, 37, 0.715), (18, 37, 0.710), (14, 34, 0.690),
    (13, 93, 0.705), (12, 93, 0.700), (11, 93, 0.695), (13, 65, 0.685),
    (13, 56, 0.685), (12, 56, 0.680),

    # F106 in the beta4-beta5 turn (105G-106F-107Q-108D) dipping into bottom core
    (25, 106, 0.725), (24, 106, 0.720), (106, 127, 0.725), (106, 126, 0.715),
    (106, 132, 0.700), (106, 134, 0.715), (106, 114, 0.695), (106, 113, 0.705),
    (69, 106, 0.700), (86, 106, 0.695), (106, 161, 0.695), (30, 106, 0.690),

    # alpha4 reaching beta1-beta2 Face B across the curved sheet
    (23, 123, 0.705), (23, 126, 0.705), (25, 127, 0.700), (25, 126, 0.700),
    (21, 123, 0.685), (32, 123, 0.680), (30, 126, 0.680),

    # Surface / edge salt bridges & polar interactions
    (18, 34, 0.690), (19, 112, 0.685), (17, 115, 0.680), (15, 115, 0.680),
    (26, 108, 0.705), (97, 115, 0.705), (98, 112, 0.695), (108, 132, 0.700),
    (112, 143, 0.685), (115, 135, 0.690), (150, 159, 0.695), (150, 160, 0.690),
    (151, 159, 0.690), (153, 163, 0.695), (153, 164, 0.690), (44, 55, 0.690),
    (47, 70, 0.685), (50, 64, 0.685), (58, 64, 0.680), (73, 82, 0.690),
    (76, 88, 0.685), (87, 97, 0.690), (96, 115, 0.680),
]
for i, j, sc in nterm_and_loops:
    add(i, j, sc, "anchor_salt")


# ---------------------------------------------------------------------------
# 8. TIER 4 (Tail ranks > 180): Secondary core contacts & modest hedge for
#    main alternative topologies (beta1-beta4 shift D=+78, beta5-beta7 AP,
#    and two-sheet beta-sandwich Face B packing).
#    Placed strictly below primary topology contacts so top L/5 and L/2 remain pure!
# ---------------------------------------------------------------------------
# 8A. Modest shift alternatives (D=+78 for beta1-beta4; i+j=215 for beta4-beta5; i+j=280 for beta6-beta7)
for i in range(21, 26):
    add(i, i + 78, 0.640, "alt_b1b4_D78")
for i in range(99, 105):
    j = 215 - i
    if 109 <= j <= 116:
        add(i, j, 0.655, "alt_b4b5_215")
for i in range(132, 137):
    j = 280 - i
    if 142 <= j <= 149:
        add(i, j, 0.650, "alt_b6b7_280")

# 8B. Alternative sheet pairing beta5-beta7 (antiparallel, i+j=260 or 258)
for S in (260, 258):
    for i in range(110, 117):
        j = S - i
        if 142 <= j <= 150:
            add(i, j, 0.625, f"alt_b5b7_{S}")

# 8C. Alternative beta-sandwich Face B packing: beta1-beta2-beta3 Face B vs beta4-beta5-beta6-beta7 Face B
b123_B = [23, 25, 30, 32, 39, 41]
b4567_B = [100, 102, 111, 113, 134, 136, 142, 144]
for i in b123_B:
    for j in b4567_B:
        add(i, j, 0.605, "alt_sandwich")

# 8D. Additional broad core contacts to ensure > 323 physically plausible candidates
extra_core = [
    # beta3-alpha2, beta3-alpha3, alpha1-alpha3
    (38, 66, 0.655), (40, 66, 0.645), (38, 90, 0.635), (40, 90, 0.630),
    (38, 93, 0.640), (40, 86, 0.630), (31, 86, 0.635), (33, 90, 0.650),
    (33, 80, 0.635), (31, 83, 0.635), (43, 69, 0.645), (43, 74, 0.640),
    (43, 79, 0.635), (43, 80, 0.635), (20, 66, 0.660), (20, 101, 0.665),
    # alpha4-beta7 / loop7C
    (123, 155, 0.645), (123, 156, 0.650), (126, 149, 0.650), (127, 149, 0.655),
    (121, 144, 0.665), (121, 161, 0.645),
    # alphaC extended
    (142, 162, 0.665), (136, 162, 0.660), (144, 168, 0.645), (134, 168, 0.640),
    (114, 168, 0.645), (114, 165, 0.650), (99, 168, 0.640), (99, 165, 0.640),
    (103, 161, 0.630), (103, 162, 0.630),
    # N-term 1-4 (M1, Y2, V4) very low confidence tail contacts
    (2, 22, 0.590), (2, 33, 0.590), (2, 39, 0.585), (4, 22, 0.585), (4, 33, 0.585),
    (11, 38, 0.650), (12, 38, 0.655), (11, 99, 0.645), (12, 99, 0.655),
]
for i, j, sc in extra_core:
    add(i, j, sc, "extra_core")


# ---------------------------------------------------------------------------
# 9. Degree-aware soft damping & final ranking
# ---------------------------------------------------------------------------
# Prevent any single hub residue from hoarding unrealistic numbers of top-L/2 contacts
ranked_raw = sorted(contacts.items(), key=lambda kv: (-kv[1][0], kv[0]))

# Apply a gentle iterative greedy re-ranking with mild hub penalty after degree > 5
selected = []
deg = Counter()
remaining = dict(contacts)

while len(selected) < N_OUT and remaining:
    best_pair = None
    best_eff = -1e9
    for (i, j), (sc, reason) in remaining.items():
        # Mild penalty only once a residue already has >= 6 contacts in the list
        pen = 0.012 * max(0, deg[i] - 5) + 0.012 * max(0, deg[j] - 5)
        eff = sc - pen
        if eff > best_eff or (eff == best_eff and (i, j) < best_pair):
            best_eff = eff
            best_pair = (i, j)
    sc, reason = remaining.pop(best_pair)
    selected.append((best_pair[0], best_pair[1], best_eff, sc, reason))
    deg[best_pair[0]] += 1
    deg[best_pair[1]] += 1

assert len(selected) == N_OUT, f"Only generated {len(selected)} pairs, need {N_OUT}"

# Normalize heuristic rank scores monotonically into [0.1500, 0.9500]
# (strictly non-increasing, reflecting heuristic rank order, not calibrated probabilities)
eff_vals = [x[2] for x in selected]
hi, lo = max(eff_vals), min(eff_vals)
final_rows = []
prev_score = 1.0
for idx, (i, j, eff, raw_sc, reason) in enumerate(selected):
    norm = 0.15 + 0.80 * (eff - lo) / (hi - lo) if hi > lo else 0.5
    # Ensure strict monotone decreasing order by breaking ties by 1e-4
    score = round(norm, 4)
    if score >= prev_score:
        score = round(prev_score - 0.0001, 4)
    prev_score = score
    final_rows.append((i, j, score, reason))

# ---------------------------------------------------------------------------
# 10. Write output file & print diagnostics
# ---------------------------------------------------------------------------
out_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
with open(out_path, "w") as f:
    for i, j, score, _ in final_rows:
        f.write(f"{i} {j} {score:.4f}\n")

print(f"Wrote {len(final_rows)} contacts to {out_path}")

# Diagnostics across L/5 (34), L/2 (85), L (170), and N (323)
for cut, label in [(34, "Top L/5 (34)"), (85, "Top L/2 (85)"), (170, "Top L (170)"), (323, "All (323)")]:
    sub = final_rows[:cut]
    lr = sum(1 for i, j, _, _ in sub if (j - i) >= 24)
    pol = sum(1 for i, j, _, _ in sub if (SEQ[i-1] in POLAR or SEQ[j-1] in POLAR))
    both_pol = sum(1 for i, j, _, _ in sub if (SEQ[i-1] in POLAR and SEQ[j-1] in POLAR))
    gly = sum(1 for i, j, _, _ in sub if (SEQ[i-1] == "G" or SEQ[j-1] == "G"))
    d = Counter()
    for i, j, _, _ in sub:
        d[i] += 1
        d[j] += 1
    max_d = max(d.values())
    print(f"{label:14s}: LR(|i-j|>=24)={lr:3d} ({100*lr/cut:4.1f}%) | Polar>=1={pol:3d} ({100*pol/cut:4.1f}%) | BothPol={both_pol:2d} | Gly={gly} | MaxDeg={max_d}")

print("\n=== Top 50 Predicted Contacts ===")
for rank, (i, j, score, reason) in enumerate(final_rows[:50], 1):
    print(f"{rank:3d}: {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]}  (sep={j-i:3d})  {score:.4f}  [{reason}]")
