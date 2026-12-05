#!/usr/bin/env python3
"""
De novo side-chain contact prediction for protein_000550 (L = 276) from sequence alone.

Structural model inferred from sequence burial, secondary-structure propensities,
amphipathic periodicities (100 deg alpha vs 170-180 deg beta), and canonical turn motifs:
- Two-domain (or tightly linked two-subdomain) alpha/beta architecture separated by a
  Pro/Gly/acidic linker (205-218: PDPAIEDQGGEYVQ):
  * Domain 1 (1-204): 6-stranded mixed beta-sheet (b5(down)-b4(up)-b1(up)-b2(up)-b3b(down)-b3a(up))
    sandwiched by helices a1/a1b, a2, a5, a6-a7 on Face A and a3-a4 on Face B.
    - b1: 1-8 (MCIIFFKF), a1: 16-31 (NAYRLILAANRDEFYS), a1b: 35-40 (KLADFW)
    - b2: 60-67 (TWLGISTR), a2: 69-78 (KLAALTNYLQ)
    - b3a: 80-86 (QLDWQAR) -- 3:5 turn GRG (87-89) -- b3b: 90-98 (ELVTHFLTT)
    - a3: 103-112 (LSYLKKVSME) -- GHLYNG -- a4: 119-129 (FNLIAADLSTA)
    - b4: 133-137 (VICYY) -- GNRGEPDP -- b5: 146-149 (IVLT)
    - a5: 155-162 (LSNALLET), connector 164-169 (WRKLCF)
    - a6: 171-184 (KQLFLEAVERSQAL) -- PKD -- a7: 188-204 (VLIASLLDVLNNEEAQL)
  * Domain 2 (219-276): 4-stranded mixed beta-sheet (bC1(down)-bC2(up)-bC3(down)-bC4(down))
    with amphipathic helix aC1 (255-266) on the core face and capping helix a8 (219-225)
    on the back face of bC1-bC2.
    - a8: 219-225 (PMLSKYA)
    - bC1: 226-231 (AVCVRC) -- PGYGTRTN -- bC2: 240-245 (TIILVD)
    - 3:5 turn ADG (246-248) -- bC3: 249-254 (HVTFTE)
    - aC1: 255-266 (RSMMDKDLSHWE) -- bC4: 268-275 (RTYEFTLQ)

Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import math
import os
from collections import defaultdict

SEQ = (
    "MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKL"
    "AALTNYLQPQLDWQARGRGELVTHFLTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNR"
    "GEPDPIVLTPGTYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNEEAQLPDPAIE"
    "DQGGEYVQPMLSKYAAVCVRCPGYGTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS"
)
L = len(SEQ)
N_OUT = 524
assert L == 276

# Centered side-chain contact propensity (mean ~1.0 for medium/large residues).
# Gly has no side chain -> excluded (0.0); Ala/Ser/Thr penalized; bulky hydrophobics & charged favored.
SIZE_W = {
    "W": 1.07, "F": 1.06, "Y": 1.05, "I": 1.04, "L": 1.04, "M": 1.02,
    "V": 1.00, "C": 1.00, "R": 1.03, "H": 1.01, "K": 0.99, "E": 0.98,
    "Q": 0.96, "D": 0.96, "N": 0.94, "P": 0.86, "T": 0.88, "S": 0.78,
    "A": 0.80, "G": 0.00,
}

HYD = set("ILVFMFWYC")
ALIPH_SMALL = set("A")
AROM = set("FWYH")
POS = set("KRH")
NEG = set("DE")
POL = set("STNQHDEKR")
SMALL = set("AST")


def pair_chem_factor(i: int, j: int, mode: str = "core") -> float:
    """Centered multiplicative factor (~0.70 to 1.13) based on side-chain size and chemistry."""
    a, b = SEQ[i - 1], SEQ[j - 1]
    if a == "G" or b == "G":
        return 0.0
    base = math.sqrt(SIZE_W[a] * SIZE_W[b])
    if a in SMALL and b in SMALL:
        base *= 0.72
    elif a in SMALL or b in SMALL:
        base *= 0.92

    chem = 1.0
    if mode == "core":
        if a in HYD and b in HYD:
            chem = 1.04
            if a in AROM and b in AROM:
                chem = 1.06
        elif (a in HYD and b in ALIPH_SMALL) or (b in HYD and a in ALIPH_SMALL):
            chem = 0.98
        elif (a in HYD and b in {"T", "H", "R", "K"}) or (b in HYD and a in {"T", "H", "R", "K"}):
            chem = 0.97
        elif (a in POS and b in NEG) or (b in POS and a in NEG):
            chem = 1.05
        elif a in POL and b in POL:
            chem = 0.94
        else:
            chem = 0.84
    elif mode == "polar":
        if (a in POS and b in NEG) or (b in POS and a in NEG):
            chem = 1.08
        elif a in POL and b in POL:
            chem = 1.01
        elif (a in AROM and b in POS) or (b in AROM and a in POS):
            chem = 1.02
        elif (a in HYD and b in {"R", "K", "H", "T", "Q", "E"}) or (b in HYD and a in {"R", "K", "H", "T", "Q", "E"}):
            chem = 0.95
        elif a in HYD and b in HYD:
            chem = 0.98
        else:
            chem = 0.88
    elif mode == "mixed":
        if a in HYD and b in HYD:
            chem = 1.03
        elif (a in POS and b in NEG) or (b in POS and a in NEG):
            chem = 1.06
        elif a in POL and b in POL:
            chem = 0.99
        elif (a in HYD and b in {"R", "K", "H", "T"}) or (b in HYD and a in {"R", "K", "H", "T"}):
            chem = 0.97
        else:
            chem = 0.90
    return base * chem


pair_scores = defaultdict(list)


def add_pair(i: int, j: int, base_score: float, mode: str = "core", tag: str = ""):
    if i > j:
        i, j = j, i
    if j - i < 6:
        return
    if i < 1 or j > L:
        return
    if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
        return
    w = pair_chem_factor(i, j, mode)
    if w <= 0:
        return
    pair_scores[(i, j)].append((base_score * w, tag))


def add_beta_ladder(
    pairs_direct,
    base_direct: float,
    base_diag: float,
    mode_map=None,
    tag: str = "",
):
    """
    Add cross-strand side-chain contacts for a beta-sheet pairing.
    pairs_direct: list of (i, j, face_tag, is_nhb) ordered along the strands.
    Only residues on the SAME face (same face_tag) touch directly or diagonally.
    """
    if mode_map is None:
        mode_map = {}
    for idx, (i, j, face, is_nhb) in enumerate(pairs_direct):
        mode = mode_map.get(face, "core")
        nhb_boost = 1.03 if is_nhb else 0.98
        add_pair(i, j, base_direct * nhb_boost, mode=mode, tag=f"{tag}_dir")
    for idx in range(len(pairs_direct) - 2):
        i1, j1, f1, _ = pairs_direct[idx]
        i2, j2, f2, _ = pairs_direct[idx + 2]
        if f1 != f2:
            continue
        mode = mode_map.get(f1, "core")
        add_pair(i1, j2, base_diag, mode=mode, tag=f"{tag}_diag")
        add_pair(i2, j1, base_diag * 0.97, mode=mode, tag=f"{tag}_diag")


def add_helix_helix_anti(
    h1_res,
    h2_res,
    base_score: float,
    sigma_z: float = 3.2,
    tag: str = "",
):
    for i, z1, w1 in h1_res:
        for j, z2, w2 in h2_res:
            dz = abs(z1 - z2)
            if dz > 6.5:
                continue
            geom = math.exp(-0.5 * (dz / sigma_z) ** 2)
            a, b = SEQ[i - 1], SEQ[j - 1]
            mode = "polar" if ((a in POS and b in NEG) or (b in POS and a in NEG)) else "core"
            add_pair(i, j, base_score * w1 * w2 * geom, mode=mode, tag=tag)


def add_helix_sheet(
    h_res,
    s_res,
    base_score: float,
    sigma_z: float = 4.2,
    tag: str = "",
):
    for i, z1, w1 in h_res:
        for j, z2, w2 in s_res:
            dz = abs(z1 - z2)
            if dz > 7.5:
                continue
            geom = math.exp(-0.5 * (dz / sigma_z) ** 2)
            a, b = SEQ[i - 1], SEQ[j - 1]
            mode = "polar" if ((a in POS and b in NEG) or (b in POS and a in NEG)) else "core"
            add_pair(i, j, base_score * w1 * w2 * geom, mode=mode, tag=tag)


# =============================================================================
# TIER 1A: DOMAIN 2 INVARIANT CORE (bC2-bC3 hairpin, bC1-bC2 sheet, aC1 packing)
# =============================================================================

# 1. bC2 (240-245) -- ADG (3:5 turn) -- bC3 (249-254) antiparallel hairpin (HIGHEST CONFIDENCE)
bC2_bC3 = [
    (245, 249, "back", False),
    (244, 250, "core", True),
    (243, 251, "back", False),
    (242, 252, "core", True),
    (241, 253, "back", False),
    (240, 254, "core", True),
]
add_beta_ladder(
    bC2_bC3,
    base_direct=0.98,
    base_diag=0.87,
    mode_map={"core": "core", "back": "mixed"},
    tag="D2_bC2_bC3",
)
add_pair(243, 249, 0.88, mode="mixed", tag="D2_bC2_bC3_diag")
add_pair(240, 254, 0.86, mode="polar", tag="D2_bC2_bC3_polar")

# 2. bC1 (226-231) -- PGYGTRTN -- bC2 (240-245) antiparallel sheet (TIER 1A)
bC1_bC2 = [
    (226, 245, "back", False),
    (227, 244, "core", True),
    (228, 243, "back", False),
    (229, 242, "core", True),
    (230, 241, "back", False),
    (231, 240, "core", True),
]
add_beta_ladder(
    bC1_bC2,
    base_direct=0.92,
    base_diag=0.80,
    mode_map={"core": "core", "back": "mixed"},
    tag="D2_bC1_bC2",
)
for r, sc in [(227, 0.64), (228, 0.68), (241, 0.68), (242, 0.72), (240, 0.56)]:
    add_pair(234, r, sc, mode="core", tag="D2_Y234_loop")

# 3. aC1 (255-266: RSMMDKDLSHWE) packed onto core face of bC2-bC3-bC4 (and bC1) (TIER 1A)
aC1_ridge = [
    (257, 3.0, 0.92),   # M257
    (258, 4.5, 1.00),   # M258
    (261, 9.0, 0.62),   # D261
    (262, 10.5, 1.00),  # L262
    (264, 13.5, 0.84),  # H264
    (265, 15.0, 1.00),  # W265
]
bC3_core = [(250, 12.5, 1.0), (252, 6.0, 1.0), (249, 15.0, 0.70)]
bC2_core = [(244, 12.5, 1.0), (242, 6.0, 1.0), (240, 0.0, 0.65), (245, 15.0, 0.72)]
bC4_core = [(270, 12.5, 1.0), (272, 6.5, 1.0), (274, 1.0, 0.96), (268, 16.0, 0.58)]
bC1_core = [(227, 12.5, 0.96), (229, 6.0, 0.96), (231, 0.0, 0.86)]

add_helix_sheet(aC1_ridge, bC3_core, base_score=0.92, sigma_z=4.2, tag="D2_aC1_bC3")
add_helix_sheet(aC1_ridge, bC2_core, base_score=0.90, sigma_z=4.2, tag="D2_aC1_bC2")
add_helix_sheet(aC1_ridge, bC4_core, base_score=0.91, sigma_z=4.2, tag="D2_aC1_bC4")
add_helix_sheet(aC1_ridge, bC1_core, base_score=0.76, sigma_z=4.2, tag="D2_aC1_bC1")
add_pair(245, 264, 0.82, mode="polar", tag="D2_sb_D245_H264")
add_pair(261, 268, 0.70, mode="polar", tag="D2_sb_D261_R268")
add_pair(259, 268, 0.62, mode="polar", tag="D2_sb_D259_R268")
add_pair(260, 271, 0.60, mode="polar", tag="D2_sb_K260_E271")

# 4. bC3 (249-254) // bC4 (268-275) parallel beta-sheet (TIER 1B-2A)
bC3_bC4_reg1 = [
    (249, 269, "back", False),
    (250, 270, "core", True),
    (251, 271, "back", False),
    (252, 272, "core", True),
    (253, 273, "back", False),
    (254, 274, "core", True),
]
add_beta_ladder(
    bC3_bC4_reg1,
    base_direct=0.83,
    base_diag=0.71,
    mode_map={"core": "core", "back": "polar"},
    tag="D2_bC3_bC4_r1",
)
bC3_bC4_reg2 = [
    (249, 271, "back", False),
    (250, 272, "core", True),
    (251, 273, "back", False),
    (252, 274, "core", True),
    (253, 275, "back", False),
]
add_beta_ladder(
    bC3_bC4_reg2,
    base_direct=0.75,
    base_diag=0.62,
    mode_map={"core": "core", "back": "polar"},
    tag="D2_bC3_bC4_r2",
)
add_pair(249, 271, 0.82, mode="polar", tag="D2_sb_H249_E271")

# 5. a8 (219-225: PMLSKYA) capping back face of bC1-bC2 (TIER 2A)
a8_ridge = [(220, 4.0, 0.96), (221, 5.5, 0.98), (223, 8.5, 0.78), (224, 10.0, 0.96), (225, 11.5, 0.72)]
bC1C2_back = [(228, 9.0, 0.96), (230, 3.0, 0.74), (243, 9.0, 1.00), (241, 3.0, 0.96), (245, 13.5, 0.80), (227, 12.0, 0.72)]
add_helix_sheet(a8_ridge, bC1C2_back, base_score=0.78, sigma_z=4.8, tag="D2_a8_back")
add_pair(223, 245, 0.77, mode="polar", tag="D2_sb_K223_D245")

# 6. Alternative Domain 2 topology hedge (D2-B: bC4 // bC1, TIER 4)
bC1_bC4_alt = [
    (227, 270, "core", True),
    (228, 271, "back", False),
    (229, 272, "core", True),
    (230, 273, "back", False),
    (231, 274, "core", True),
]
add_beta_ladder(
    bC1_bC4_alt,
    base_direct=0.52,
    base_diag=0.44,
    mode_map={"core": "core", "back": "polar"},
    tag="D2_alt_bC1_bC4",
)
add_pair(230, 271, 0.54, mode="polar", tag="D2_alt_sb")


# =============================================================================
# TIER 1A-1B: DOMAIN 1 TIGHT HAIRPINS (a6-a7, b3a-b3b, b4-b5, a3-a4)
# =============================================================================

# 7. a6 (171-184) -- PKD (185-187) -- a7 (188-204) antiparallel helical hairpin (TIER 1A)
a6_iface = [
    (184, 0.0, 1.00),
    (183, 1.5, 0.76),
    (181, 4.5, 0.60),
    (180, 6.0, 0.80),
    (178, 9.0, 1.00),
    (177, 10.5, 0.90),
    (175, 13.5, 0.97),
    (174, 15.0, 1.00),
    (173, 16.5, 0.97),
    (171, 19.5, 0.76),
]
a7_iface = [
    (188, 0.0, 0.86),
    (189, 1.5, 0.96),
    (190, 3.0, 1.00),
    (191, 4.5, 0.72),
    (193, 7.5, 1.00),
    (194, 9.0, 1.00),
    (195, 10.5, 0.74),
    (196, 12.0, 0.97),
    (197, 13.5, 1.00),
    (200, 18.0, 0.76),
    (201, 19.5, 0.76),
    (204, 24.0, 0.65),
]
add_helix_helix_anti(a6_iface, a7_iface, base_score=0.92, sigma_z=3.4, tag="D1_a6_a7")
add_pair(180, 195, 0.84, mode="polar", tag="D1_sb_R180_D195")
add_pair(171, 200, 0.78, mode="polar", tag="D1_sb_K171_E200")
add_pair(171, 201, 0.80, mode="polar", tag="D1_sb_K171_E201")

# 8. b3a (80-86: QLDWQAR) -- GRG (87-89) -- b3b (90-98: ELVTHFLTT) hairpin (TIER 1B)
b3a_b3b_r1 = [
    (86, 90, "solv", False),
    (85, 91, "core", True),
    (84, 92, "solv", False),
    (83, 93, "core", True),
    (82, 94, "solv", False),
    (81, 95, "core", True),
    (80, 96, "solv", False),
]
add_beta_ladder(
    b3a_b3b_r1,
    base_direct=0.89,
    base_diag=0.77,
    mode_map={"core": "core", "solv": "polar"},
    tag="D1_b3a_b3b_r1",
)
add_pair(82, 94, 0.88, mode="polar", tag="D1_sb_D82_H94")
add_pair(84, 94, 0.79, mode="polar", tag="D1_pol_Q84_H94")
# Register 2 hedge (4-res turn GRGE)
b3a_b3b_r2 = [
    (86, 91, "solv", False),
    (85, 92, "core", True),
    (84, 93, "solv", False),
    (83, 94, "core", True),
    (82, 95, "solv", False),
    (81, 96, "core", True),
    (80, 97, "solv", False),
]
add_beta_ladder(
    b3a_b3b_r2,
    base_direct=0.60,
    base_diag=0.49,
    mode_map={"core": "core", "solv": "polar"},
    tag="D1_b3a_b3b_r2",
)

# 9. b4 (133-137: VICYY) -- GNRGEPDP -- b5 (146-149: IVLT) antiparallel hairpin (TIER 1B)
b4_b5_rA = [
    (137, 146, "faceA", True),
    (136, 147, "faceB", False),
    (135, 148, "faceA", True),
    (134, 149, "faceB", False),
]
add_beta_ladder(
    b4_b5_rA,
    base_direct=0.88,
    base_diag=0.76,
    mode_map={"faceA": "core", "faceB": "core"},
    tag="D1_b4_b5_rA",
)
b4_b5_rB = [
    (136, 146, "faceB", False),
    (135, 147, "faceA", True),
    (134, 148, "faceB", False),
    (133, 149, "faceA", True),
]
add_beta_ladder(
    b4_b5_rB,
    base_direct=0.72,
    base_diag=0.60,
    mode_map={"faceA": "core", "faceB": "core"},
    tag="D1_b4_b5_rB",
)

# 10. a3 (103-112: LSYLKKVSME) -- GHLYNG -- a4 (119-129: FNLIAADLSTA) hairpin (TIER 1B)
a3_iface = [
    (111, 1.5, 0.92),
    (109, 4.5, 1.00),
    (108, 6.0, 0.68),
    (107, 7.5, 0.68),
    (106, 9.0, 1.00),
    (105, 10.5, 0.96),
    (103, 13.5, 0.92),
]
a4_iface = [
    (119, 0.0, 0.98),
    (121, 3.0, 0.92),
    (122, 4.5, 1.00),
    (123, 6.0, 0.84),
    (125, 9.0, 0.72),
    (126, 10.5, 1.00),
    (129, 15.0, 0.72),
]
add_helix_helix_anti(a3_iface, a4_iface, base_score=0.86, sigma_z=3.6, tag="D1_a3_a4")
add_pair(107, 125, 0.76, mode="polar", tag="D1_sb_K107_D125")
add_pair(108, 125, 0.78, mode="polar", tag="D1_sb_K108_D125")
for r1, r2, sc in [
    (109, 115, 0.72), (109, 116, 0.73), (115, 122, 0.72), (116, 122, 0.74),
    (106, 115, 0.60), (106, 116, 0.62), (115, 121, 0.66), (114, 122, 0.60),
]:
    add_pair(r1, r2, sc, mode="core", tag="D1_loop_GHLYNG")


# =============================================================================
# TIER 2A: DOMAIN 1 CENTRAL BETA-SHEET (LONG-RANGE)
# Sheet: b5(down) - b4(up) - b1(up) - b2(up) - b3b(down) - b3a(up)
# =============================================================================

# 11a. b1 (1-8) // b2 (60-67) parallel
b1_b2_r1 = [
    (2, 60, "faceA", True),
    (3, 61, "faceB", False),
    (4, 62, "faceA", True),
    (5, 63, "faceB", False),
    (6, 64, "faceA", True),
    (7, 65, "faceB", False),
    (8, 66, "faceA", True),
]
add_beta_ladder(
    b1_b2_r1,
    base_direct=0.82,
    base_diag=0.70,
    mode_map={"faceA": "core", "faceB": "mixed"},
    tag="D1_b1_b2_r1",
)
b1_b2_r2 = [
    (1, 60, "faceB", False),
    (2, 61, "faceA", True),
    (3, 62, "faceB", False),
    (4, 63, "faceA", True),
    (5, 64, "faceB", False),
    (6, 65, "faceA", True),
    (7, 66, "faceB", False),
    (8, 67, "faceA", True),
]
add_beta_ladder(
    b1_b2_r2,
    base_direct=0.61,
    base_diag=0.50,
    mode_map={"faceA": "core", "faceB": "mixed"},
    tag="D1_b1_b2_r2",
)

# 11b. b2 (60-67) <-> b3b (90-98) antiparallel
b2_b3b = [
    (60, 97, "faceA", True),
    (61, 96, "faceB", False),
    (62, 95, "faceA", True),
    (63, 94, "faceB", False),
    (64, 93, "faceA", True),
    (65, 92, "faceB", False),
    (66, 91, "faceA", True),
    (67, 90, "faceB", False),
]
add_beta_ladder(
    b2_b3b,
    base_direct=0.82,
    base_diag=0.69,
    mode_map={"faceA": "core", "faceB": "mixed"},
    tag="D1_b2_b3b",
)
add_pair(67, 90, 0.85, mode="polar", tag="D1_sb_R67_E90")

# 11c. b1 (1-8) // b4 (133-137) parallel
b1_b4_r1 = [
    (2, 133, "faceA", True),
    (3, 134, "faceB", False),
    (4, 135, "faceA", True),
    (5, 136, "faceB", False),
    (6, 137, "faceA", True),
]
add_beta_ladder(
    b1_b4_r1,
    base_direct=0.79,
    base_diag=0.67,
    mode_map={"faceA": "core", "faceB": "core"},
    tag="D1_b1_b4_r1",
)
b1_b4_r2 = [
    (3, 133, "faceB", False),
    (4, 134, "faceA", True),
    (5, 135, "faceB", False),
    (6, 136, "faceA", True),
    (7, 137, "faceB", False),
]
add_beta_ladder(
    b1_b4_r2,
    base_direct=0.61,
    base_diag=0.50,
    mode_map={"faceA": "core", "faceB": "core"},
    tag="D1_b1_b4_r2",
)


# =============================================================================
# TIER 2A-3: DOMAIN 1 LOCAL & LONG-RANGE HELIX-SHEET AND HELIX-HELIX PACKING
# =============================================================================

b1_faceA = [(2, 0.0, 0.95), (4, 6.0, 1.00), (6, 12.0, 1.00), (8, 18.0, 0.96)]
b2_faceA = [(60, 0.0, 0.65), (62, 6.0, 1.00), (64, 12.0, 1.00), (66, 18.0, 0.74)]
b3b_faceA = [(95, 6.0, 1.00), (93, 12.0, 0.80), (91, 18.0, 0.95), (97, 0.0, 0.60)]
b3a_faceA = [(81, 6.0, 1.00), (83, 12.0, 1.00), (85, 18.0, 0.80)]
b4_faceA = [(133, 0.0, 0.95), (135, 6.0, 1.00), (137, 12.0, 1.00)]
b5_faceA = [(148, 6.0, 1.00), (146, 12.0, 1.00)]

b1_faceB = [(1, 0.0, 0.85), (3, 3.0, 1.00), (5, 9.0, 1.00), (7, 15.0, 0.68)]
b2_faceB = [(61, 3.0, 1.00), (65, 15.0, 0.60), (67, 18.0, 0.65)]
b3b_faceB = [(96, 3.0, 1.00), (94, 9.0, 0.90), (92, 15.0, 0.98), (90, 18.0, 0.65)]
b4_faceB = [(134, 3.0, 1.00), (136, 9.0, 1.00)]
b5_faceB = [(149, 3.0, 0.75), (147, 9.0, 1.00)]

# 12. a2 (69-78) on Face A over b2-b3b-b3a
a2_ridge = [
    (70, 16.5, 1.00),
    (71, 15.0, 0.68),
    (73, 12.0, 1.00),
    (74, 10.5, 0.68),
    (76, 7.5, 0.90),
    (77, 6.0, 1.00),
]
add_helix_sheet(a2_ridge, b2_faceA, base_score=0.81, sigma_z=4.2, tag="D1_a2_b2")
add_helix_sheet(a2_ridge, b3a_faceA, base_score=0.81, sigma_z=4.2, tag="D1_a2_b3a")
add_helix_sheet(a2_ridge, b3b_faceA, base_score=0.79, sigma_z=4.2, tag="D1_a2_b3b")

# 13. a3 (103-112) on Face B over b3b-b2-b1
a3_sheet = [
    (103, 3.0, 0.95),
    (105, 6.0, 0.95),
    (106, 7.5, 1.00),
    (109, 12.0, 1.00),
    (111, 15.0, 0.90),
]
add_helix_sheet(a3_sheet, b3b_faceB, base_score=0.80, sigma_z=4.4, tag="D1_a3_b3b")
add_helix_sheet(a3_sheet, b2_faceB, base_score=0.72, sigma_z=4.6, tag="D1_a3_b2")
add_helix_sheet(a3_sheet, b1_faceB, base_score=0.60, sigma_z=4.6, tag="D1_a3_b1")
add_pair(95, 103, 0.68, mode="core", tag="D1_a3_b3b_loc")
add_pair(95, 106, 0.66, mode="core", tag="D1_a3_b3b_loc")
add_pair(100, 106, 0.62, mode="core", tag="D1_V100_L106")

# 14. a4 (119-129) on Face B over b4-b1-b2-b5
a4_sheet = [
    (119, 14.0, 0.98),
    (121, 11.0, 0.90),
    (122, 9.5, 1.00),
    (123, 8.0, 0.80),
    (126, 3.5, 1.00),
    (129, 0.0, 0.68),
]
add_helix_sheet(a4_sheet, b4_faceB, base_score=0.81, sigma_z=4.4, tag="D1_a4_b4")
add_helix_sheet(a4_sheet, b1_faceB, base_score=0.73, sigma_z=4.5, tag="D1_a4_b1")
add_helix_sheet(a4_sheet, b2_faceB, base_score=0.67, sigma_z=4.5, tag="D1_a4_b2")
add_helix_sheet(a4_sheet, b5_faceB, base_score=0.62, sigma_z=4.5, tag="D1_a4_b5")
add_pair(126, 133, 0.72, mode="core", tag="D1_a4_b4_loc")
add_pair(126, 135, 0.70, mode="core", tag="D1_a4_b4_loc")

# 15. a1 (16-31) on Face A over b1-b2-b4 + lateral a1-a2
a1_ridge = [
    (18, 16.5, 0.96),
    (20, 13.5, 0.92),
    (21, 12.0, 1.00),
    (22, 10.5, 1.00),
    (23, 9.0, 0.75),
    (24, 7.5, 0.80),
    (29, 2.0, 0.98),
    (30, 0.5, 0.92),
]
add_helix_sheet(a1_ridge, b1_faceA, base_score=0.80, sigma_z=4.4, tag="D1_a1_b1")
add_helix_sheet(a1_ridge, b2_faceA, base_score=0.73, sigma_z=4.5, tag="D1_a1_b2")
add_helix_sheet(a1_ridge, b4_faceA, base_score=0.65, sigma_z=4.5, tag="D1_a1_b4")
add_helix_helix_anti(a1_ridge, a2_ridge, base_score=0.68, sigma_z=4.0, tag="D1_a1_a2")
add_pair(6, 13, 0.58, mode="core", tag="D1_V13_loc")
add_pair(13, 20, 0.58, mode="core", tag="D1_V13_loc")
add_pair(13, 21, 0.56, mode="core", tag="D1_V13_loc")
# Surface salt bridges around a1-a2/b3a/b1
add_pair(19, 78, 0.58, mode="polar", tag="D1_pol_a1_a2")
add_pair(26, 82, 0.58, mode="polar", tag="D1_sb_R26_D82")
add_pair(27, 67, 0.56, mode="polar", tag="D1_sb_D27_R67")

# 16. a1b (35-40: KLADFW) near bottom of a1 / b1 / b2
for i, j, sc in [
    (29, 36, 0.68), (29, 39, 0.70), (29, 40, 0.70),
    (30, 36, 0.67), (30, 39, 0.69), (30, 40, 0.69),
    (22, 39, 0.62), (22, 40, 0.63),
    (2, 39, 0.59), (2, 40, 0.61), (4, 39, 0.63), (4, 40, 0.65),
    (39, 62, 0.61), (40, 62, 0.63), (40, 61, 0.57),
    (39, 46, 0.55), (39, 47, 0.57), (40, 46, 0.57), (40, 47, 0.59),
    (46, 52, 0.55), (50, 61, 0.57), (52, 61, 0.59), (50, 62, 0.57), (52, 62, 0.59),
]:
    add_pair(i, j, sc, mode="core", tag="D1_a1b_loc")
add_pair(35, 51, 0.55, mode="polar", tag="D1_sb_K35_D51")

# 17. a5 (155-162) + connector (164-169) packing against b5-b4 and a6
a5_ridge = [(155, 3.0, 0.98), (158, 7.5, 0.80), (159, 9.0, 1.00), (160, 10.5, 0.96)]
add_helix_sheet(a5_ridge, b5_faceA, base_score=0.78, sigma_z=4.2, tag="D1_a5_b5")
add_helix_sheet(a5_ridge, b5_faceB, base_score=0.69, sigma_z=4.2, tag="D1_a5_b5B")
add_helix_sheet(a5_ridge, b4_faceA, base_score=0.72, sigma_z=4.4, tag="D1_a5_b4")
for r, sc in [(146, 0.65), (147, 0.65), (159, 0.67), (160, 0.67)]:
    add_pair(153, r, sc, mode="core", tag="D1_Y153_loc")
for i, j, sc in [
    (155, 164, 0.67), (159, 167, 0.71), (159, 168, 0.70), (159, 169, 0.71),
    (160, 167, 0.70), (160, 168, 0.69), (160, 169, 0.71),
    (164, 173, 0.70), (164, 174, 0.72), (164, 175, 0.68),
    (167, 173, 0.71), (167, 174, 0.73), (168, 174, 0.72), (168, 175, 0.71),
    (169, 175, 0.71), (169, 177, 0.66), (169, 178, 0.68),
    (164, 197, 0.63), (167, 197, 0.65), (168, 197, 0.65), (169, 197, 0.67),
    (168, 196, 0.63), (169, 196, 0.64),
    (135, 168, 0.60), (137, 168, 0.61), (137, 169, 0.62), (146, 167, 0.61),
    (146, 169, 0.63), (148, 167, 0.61), (148, 168, 0.61),
]:
    add_pair(i, j, sc, mode="core", tag="D1_conn164")
add_pair(165, 176, 0.70, mode="polar", tag="D1_sb_R165_E176")
add_pair(166, 176, 0.68, mode="polar", tag="D1_sb_K166_E176")

# 18. a6-a7 hairpin packing against b5-b4-b1 & a5
a6_sheet = [(173, 13.5, 0.95), (174, 12.0, 1.00), (175, 10.5, 0.95), (177, 7.5, 0.85), (178, 6.0, 0.98), (184, 0.0, 0.90)]
a7_sheet = [(188, 1.5, 0.85), (189, 3.0, 0.95), (190, 4.5, 1.00), (193, 9.0, 1.00), (194, 10.5, 1.00), (196, 13.5, 0.95), (197, 15.0, 0.95)]
add_helix_sheet(a6_sheet, b5_faceA, base_score=0.69, sigma_z=4.5, tag="D1_a6_b5")
add_helix_sheet(a6_sheet, b4_faceA, base_score=0.66, sigma_z=4.5, tag="D1_a6_b4")
add_helix_sheet(a7_sheet, b5_faceA, base_score=0.68, sigma_z=4.5, tag="D1_a7_b5")
add_helix_sheet(a7_sheet, b4_faceA, base_score=0.65, sigma_z=4.5, tag="D1_a7_b4")
add_helix_sheet(a7_sheet, b1_faceA, base_score=0.59, sigma_z=4.5, tag="D1_a7_b1")
add_helix_sheet(a6_sheet, b1_faceA, base_score=0.58, sigma_z=4.5, tag="D1_a6_b1")
add_helix_helix_anti(a5_ridge, a6_sheet, base_score=0.66, sigma_z=4.0, tag="D1_a5_a6")
add_helix_helix_anti(a5_ridge, a7_sheet, base_score=0.63, sigma_z=4.0, tag="D1_a5_a7")

# 19. Alternative topology hedges (TIER 4)
b5_b6_alt = [
    (146, 188, "faceA", True),
    (147, 189, "faceB", False),
    (148, 190, "faceA", True),
    (149, 191, "faceB", False),
]
add_beta_ladder(
    b5_b6_alt,
    base_direct=0.56,
    base_diag=0.47,
    mode_map={"faceA": "core", "faceB": "core"},
    tag="D1_alt_b5_b6",
)
b2_b4_alt = [
    (60, 133, "faceA", True),
    (61, 134, "faceB", False),
    (62, 135, "faceA", True),
    (64, 137, "faceA", True),
]
add_beta_ladder(
    b2_b4_alt,
    base_direct=0.52,
    base_diag=0.44,
    mode_map={"faceA": "core", "faceB": "core"},
    tag="D1_alt_b2_b4",
)
for i, j, sc in [(216, 224, 0.56), (217, 224, 0.55), (216, 227, 0.52), (217, 227, 0.52)]:
    add_pair(i, j, sc, mode="core", tag="D2_link_loc")


# =============================================================================
# AGGREGATE SCORES + SOFT DEGREE REGULARIZATION (NO PREMATURE CLIPPING!)
# =============================================================================
raw_candidates = []
for (i, j), entries in pair_scores.items():
    entries.sort(reverse=True)
    best_sc, best_tag = entries[0]
    bonus = 0.0
    seen_roots = {"_".join(best_tag.split("_")[:2])}
    for sc, tg in entries[1:]:
        root = "_".join(tg.split("_")[:2])
        if root not in seen_roots:
            bonus += 0.03 * sc
            seen_roots.add(root)
    score = best_sc + min(0.04, bonus)
    raw_candidates.append((score, i, j, best_tag))

raw_candidates.sort(reverse=True)

selected = []
deg = defaultdict(int)
remaining = list(raw_candidates)


def deg_cap(res_idx: int) -> int:
    aa = SEQ[res_idx - 1]
    if aa in "WFYILVM":
        return 7
    if aa in "CRKHQEDN":
        return 5
    return 4


while len(selected) < N_OUT and remaining:
    best_idx = -1
    best_eff = -1e9
    for idx, (sc, i, j, tag) in enumerate(remaining):
        over_i = max(0, deg[i] - deg_cap(i))
        over_j = max(0, deg[j] - deg_cap(j))
        eff = sc - 0.010 * (deg[i] + deg[j]) - 0.045 * (over_i + over_j)
        if eff > best_eff:
            best_eff = eff
            best_idx = idx
    sc, i, j, tag = remaining.pop(best_idx)
    deg[i] += 1
    deg[j] += 1
    selected.append((best_eff, sc, i, j, tag))

selected.sort(key=lambda x: (-x[0], x[2], x[3]))
assert len(selected) == N_OUT, f"Expected {N_OUT} pairs, got {len(selected)}"

eff_max = selected[0][0]
eff_min = selected[-1][0]

os.makedirs("protein_000550", exist_ok=True)
out_path = os.path.join("protein_000550", "protein_000550_contacts.txt")
with open(out_path, "w") as f:
    for rank, (eff, sc, i, j, tag) in enumerate(selected):
        norm = 0.08 + 0.90 * (eff - eff_min) / max(1e-9, eff_max - eff_min)
        norm = max(0.01, min(0.99, norm))
        f.write(f"{i} {j} {norm:.4f}\n")

print(f"Wrote {len(selected)} pairs to {out_path}")

for cut_name, cut in [("L/5 (55)", 55), ("L/2 (138)", 138), ("L (276)", 276), ("All (524)", 524)]:
    sub = selected[:cut]
    lr = sum(1 for _, _, i, j, _ in sub if j - i >= 24)
    mr = cut - lr
    pol = sum(1 for _, _, i, j, _ in sub if (SEQ[i - 1] in POL or SEQ[j - 1] in POL))
    both_pol = sum(1 for _, _, i, j, _ in sub if (SEQ[i - 1] in POL and SEQ[j - 1] in POL))
    gly = sum(1 for _, _, i, j, _ in sub if (SEQ[i - 1] == "G" or SEQ[j - 1] == "G"))
    d2 = sum(1 for _, _, i, j, _ in sub if i >= 215)
    d1 = cut - d2
    print(
        f"{cut_name:10s}: LR={lr:3d} ({100*lr/cut:4.1f}%), MR={mr:3d} ({100*mr/cut:4.1f}%), "
        f"D1={d1:3d}, D2={d2:3d}, anyPol={pol:3d} ({100*pol/cut:4.1f}%), bothPol={both_pol:2d}, Gly={gly}"
    )

print("\nTop 55 (L/5) predicted contacts:")
for k, (eff, sc, i, j, tag) in enumerate(selected[:55], 1):
    print(f"{k:2d}. {SEQ[i-1]}{i:3d} - {SEQ[j-1]}{j:3d} (sep={j-i:3d}) | eff={eff:.3f} raw={sc:.3f} | {tag}")
