#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_4da4f5 based on its GH16
(ConA-like beta-jelly roll) fold architecture, burial periodicity,
intra-sheet ladders, sheet-to-sheet hydrophobic core packing, and
conserved polar/cleft/cysteine interactions.

Scores are heuristic confidence ranks, not calibrated probabilities.
"""

import math
import os

PROTEIN_ID = "protein_4da4f5"
SEQ = (
    "MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGK"
    "KLNEERWFPNNPKWKGRQPTFFAKENTTFEDGCCVMRTYKPEAGSLPEGY"
    "THTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNERNWWTLIDICE"
    "NCPGNPANRHDLNSNVHVFKAPADKGDIKKHINFPAKYYIPFELQKDFHV"
    "WGLDWSKEYIRLYIDGVLYREIENKYWHQPLRINLNNESNKWFGALPDDN"
    "NMDSEYLIDYVRVWYKK"
)
N_PAIRS = 507
L = len(SEQ)
assert L == 267, f"Expected length 267, got {L}"

# Side-chain size / pyconfind contact propensity weights
SC_SIZE = {
    "W": 1.26, "F": 1.22, "Y": 1.20, "I": 1.18, "L": 1.18, "M": 1.15,
    "V": 1.08, "C": 1.08, "R": 1.16, "K": 1.06, "H": 1.10, "E": 1.06,
    "Q": 1.04, "D": 1.02, "N": 0.98, "T": 0.80, "S": 0.72, "A": 0.72,
    "P": 0.78, "G": 0.00,
}

# Effective side-chain extension length (Angstroms from C-alpha along side-chain vector)
SC_LEN = {
    "W": 3.7, "F": 3.4, "Y": 3.5, "I": 2.6, "L": 2.8, "M": 3.0,
    "V": 2.1, "C": 2.2, "R": 3.7, "K": 3.3, "H": 3.0, "E": 2.9,
    "Q": 2.9, "D": 2.4, "N": 2.4, "T": 2.0, "S": 1.8, "A": 1.5,
    "P": 1.9, "G": 0.0,
}

CORE_HYDRO = set("ILVFMWYC")
AROMATIC = set("FWY")
POS = set("KRH")
NEG = set("DE")
POLAR = set("STNQHDEKRWY")


def pair_chem_bonus(a, b, mode):
    """Chemical compatibility multiplier for side-chain contact types."""
    if a == "G" or b == "G":
        return 0.0
    if mode == "core":
        if a in CORE_HYDRO and b in CORE_HYDRO:
            return 1.16
        if (a in CORE_HYDRO and b in "AT") or (b in CORE_HYDRO and a in "AT"):
            return 0.90
        if a in "AT" and b in "AT":
            return 0.65
        return 0.68
    elif mode == "surface":
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return 1.30  # Salt bridge / ionic H-bond
        if (a in POS and b in POS) or (a in NEG and b in NEG):
            if "H" in (a, b):
                return 0.72
            return 0.25  # Like-charge repulsion
        if (a in AROMATIC and b in POS) or (b in AROMATIC and a in POS):
            return 1.12  # Cation-pi
        if a in AROMATIC and b in AROMATIC:
            return 1.14  # Aromatic stacking
        if (a in AROMATIC and b in "ILVFM") or (b in AROMATIC and a in "ILVFM"):
            return 1.06
        if a in POLAR and b in POLAR:
            return 1.06  # Cross-strand polar H-bond
        return 0.85
    return 1.0


# ---------------------------------------------------------------------------
# 1. Explicit 3D Coordinate Scaffold of the GH16 Beta-Jelly Roll
# ---------------------------------------------------------------------------
# Sheet A (Concave / Active-site Cleft): b3(↑) - b12(↓) - b5(↑) - b6(↓) - b7(↑) - b8(↓) - b9(↑)
# Sheet B (Convex / Back):               b2(↓) - b14(↑) - b4(↓) - b11(↑) - b10(↓)
#
# Gentle Chothia aligned beta-sandwich crossing angle Omega = -14 deg (+7 / -7)
# keeps opposing core strands directly aligned without over-sliding edges.

STRANDS = {
    # --- SHEET A (Concave / Active-site Cleft) ---
    "b3": {
        "sheet": "A", "s_idx": 0.0, "dir": +1, "conf": 0.70,
        "res": [
            (70, -1.0, -1), (71, 0.0, +1), (72, 1.0, -1),
            (73, 2.0, +1), (74, 3.0, -1),
        ],
    },
    "b12": {
        "sheet": "A", "s_idx": 1.0, "dir": -1, "conf": 0.94,
        "res": [
            (231, 2.0, +1), (232, 1.0, -1), (233, 0.0, +1),
            (234, -1.0, -1), (235, -2.0, +1), (236, -3.0, -1),
        ],
    },
    "b5": {
        "sheet": "A", "s_idx": 2.0, "dir": +1, "conf": 0.96,
        "res": [
            (112, -6.0, +1), (113, -5.0, -1), (114, -4.0, +1),
            (115, -3.0, -1), (116, -2.0, +1), (117, -1.0, -1),
            (118, 0.0, +1), (119, 1.0, -1), (120, 2.0, +1),
            (121, 3.0, -1), (122, 4.0, +1), (123, 5.0, -1),
        ],
    },
    "b6": {
        "sheet": "A", "s_idx": 3.0, "dir": -1, "conf": 0.97,
        "res": [
            (129, 5.0, -1), (130, 4.0, +1), (131, 3.0, -1),
            (132, 2.5, -1), (133, 2.0, +1), (134, 1.0, -1),
            (135, 0.0, +1),
        ],
    },
    "b7": {
        "sheet": "A", "s_idx": 4.0, "dir": +1, "conf": 1.00,
        "res": [
            (142, -2.0, +1), (143, -1.0, -1), (144, 0.0, +1),
            (145, 1.0, -1), (146, 2.0, +1), (147, 3.0, -1),
            (148, 4.0, +1), (149, 4.4, +1), (150, 5.0, -1),
        ],
    },
    "b8": {
        "sheet": "A", "s_idx": 5.0, "dir": -1, "conf": 0.99,
        "res": [
            (165, 5.0, -1), (166, 4.0, +1), (167, 3.0, -1),
            (168, 2.0, +1), (169, 1.0, -1), (170, 0.0, -1),
        ],
    },
    "b9": {
        "sheet": "A", "s_idx": 6.0, "dir": +1, "conf": 0.93,
        "res": [
            (178, -0.5, +1), (179, -0.2, -1), (180, 0.1, -1),
            (181, 1.0, -1), (182, 2.0, +1), (183, 3.0, -1),
            (184, 4.0, +1),
        ],
    },

    # --- SHEET B (Convex / Outer Back) ---
    "b2": {
        "sheet": "B", "s_idx": 1.5, "dir": -1, "conf": 0.76,
        "res": [
            (37, 4.0, +1), (38, 3.0, -1), (39, 2.0, +1),
            (40, 1.0, -1), (41, 0.0, -1),
        ],
    },
    "b14": {
        "sheet": "B", "s_idx": 2.5, "dir": +1, "conf": 0.94,
        "res": [
            (256, -2.0, -1), (257, -1.5, +1), (258, -1.0, +1),
            (259, 0.0, -1), (260, 0.7, -1), (261, 1.5, +1),
            (262, 2.5, -1), (263, 3.5, +1), (264, 4.5, -1),
            (265, 5.5, +1), (266, 6.5, -1),
        ],
    },
    "b4": {
        "sheet": "B", "s_idx": 3.5, "dir": -1, "conf": 0.97,
        "res": [
            (83, 4.5, -1), (84, 3.5, +1), (85, 2.5, -1),
            (86, 1.5, +1), (87, 0.5, -1), (88, -0.5, +1),
            (89, -1.5, -1), (90, -2.5, -1),
        ],
    },
    "b11": {
        "sheet": "B", "s_idx": 4.5, "dir": +1, "conf": 0.99,
        "res": [
            (209, -4.5, -1), (210, -3.5, +1), (211, -2.5, -1),
            (212, -1.5, +1), (213, -0.5, -1), (214, 0.5, +1),
            (215, 1.5, -1), (216, 2.2, +1), (217, 2.8, +1),
            (218, 3.5, +1), (219, 4.5, -1), (220, 5.5, -1),
        ],
    },
    "b10": {
        "sheet": "B", "s_idx": 5.5, "dir": -1, "conf": 0.97,
        "res": [
            (198, 3.0, +1), (199, 1.5, -1), (200, 0.5, +1),
            (201, -0.5, -1), (202, -1.0, -1), (203, -1.5, +1),
            (204, -2.5, -1), (205, -3.5, +1),
        ],
    },
}

DX = 4.7
DY = 3.25
DZ_HALF = 4.9

res_info = {}
for sname, sdata in STRANDS.items():
    sheet = sdata["sheet"]
    s_idx = sdata["s_idx"]
    conf = sdata["conf"]
    angle_deg = 7.0 if sheet == "A" else -7.0
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    for r, y_slot, face in sdata["res"]:
        aa = SEQ[r - 1]
        x0 = (s_idx - 3.0) * DX
        y0 = (y_slot - 1.0) * DY
        x = x0 * cos_a + y0 * sin_a
        y = -x0 * sin_a + y0 * cos_a
        z_curve = 0.04 * (x0 ** 2)
        if sheet == "A":
            z = DZ_HALF + z_curve
            nz = -1.0 if face == +1 else +1.0
        else:
            z = -DZ_HALF + 0.5 * z_curve
            nz = +1.0 if face == +1 else -1.0

        sc_l = SC_LEN[aa]
        sc_pos = (x, y, z + nz * sc_l)
        res_info[r] = {
            "aa": aa, "ca": (x, y, z), "sc": sc_pos,
            "sheet": sheet, "strand": sname, "s_idx": s_idx,
            "y_slot": y_slot, "face": face, "conf": conf,
        }


def dist3(p, q):
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)


scores = {}


def add_pair(i, j, score, reason):
    if i > j:
        i, j = j, i
    if j - i < 6:
        return
    if i <= 12 or j <= 12:
        return  # Exclude N-terminal His6 expression tag
    ai, aj = SEQ[i - 1], SEQ[j - 1]
    if ai == "G" or aj == "G":
        return  # Glycine has no side chain
    prev = scores.get((i, j))
    if prev is None or score > prev[0]:
        scores[(i, j)] = (score, reason)


# ---------------------------------------------------------------------------
# 2. Geometric Intra-Sheet & Sheet-to-Sheet Contact Scoring
# ---------------------------------------------------------------------------
strand_res = sorted(res_info.keys())

for idx_a in range(len(strand_res)):
    i = strand_res[idx_a]
    ri = res_info[i]
    ai = ri["aa"]
    if ai == "G":
        continue
    for idx_b in range(idx_a + 1, len(strand_res)):
        j = strand_res[idx_b]
        if j - i < 6:
            continue
        rj = res_info[j]
        aj = rj["aa"]
        if aj == "G":
            continue
        if ri["strand"] == rj["strand"]:
            continue

        d_sc = dist3(ri["sc"], rj["sc"])
        d_ca = dist3(ri["ca"], rj["ca"])
        size_factor = math.sqrt(SC_SIZE[ai] * SC_SIZE[aj])
        conf_factor = math.sqrt(ri["conf"] * rj["conf"])

        if ri["sheet"] == rj["sheet"]:
            ds = abs(ri["s_idx"] - rj["s_idx"])
            dy = abs(ri["y_slot"] - rj["y_slot"])
            if abs(ds - 1.0) < 0.05 and ri["face"] == rj["face"]:
                mode = "core" if ri["face"] == +1 else "surface"
                chem = pair_chem_bonus(ai, aj, mode)
                pair_strands = {ri["strand"], rj["strand"]}
                if dy <= 0.65:
                    base = 0.80 if mode == "core" else 0.75
                    if pair_strands in (
                        {"b10", "b11"}, {"b6", "b7"}, {"b5", "b6"},
                        {"b7", "b8"}, {"b8", "b9"},
                    ):
                        base += 0.04
                    if pair_strands in ({"b4", "b11"}, {"b5", "b12"}):
                        base += 0.03
                    # Slight caution on bulge-adjacent residues (201, 131, 129, 123, 260)
                    bulge_pen = 0.90 if (i in (123, 129, 131, 201, 260) or j in (123, 129, 131, 201, 260)) else 1.0
                    sc = base * size_factor * chem * conf_factor * bulge_pen * math.exp(-0.20 * dy)
                    add_pair(i, j, sc, f"sheet{ri['sheet']}_direct_{ri['strand']}-{rj['strand']}_{mode}")
                elif dy <= 1.6:
                    base = 0.56 if mode == "core" else 0.49
                    sc = base * size_factor * chem * conf_factor * math.exp(-0.35 * (dy - 0.6))
                    add_pair(i, j, sc, f"sheet{ri['sheet']}_shift1_{ri['strand']}-{rj['strand']}_{mode}")
                elif dy <= 2.35:
                    base = 0.44 if mode == "core" else 0.36
                    sc = base * size_factor * chem * conf_factor * math.exp(-0.30 * (dy - 1.6))
                    add_pair(i, j, sc, f"sheet{ri['sheet']}_diag_{ri['strand']}-{rj['strand']}_{mode}")
            elif abs(ds - 2.0) < 0.05 and ri["face"] == rj["face"] and dy <= 1.5:
                # Next-nearest strand (e.g. concave cleft curvature)
                mode = "core" if ri["face"] == +1 else "surface"
                chem = pair_chem_bonus(ai, aj, mode)
                curv_boost = 1.15 if (ri["sheet"] == "A" and ri["face"] == -1) else 0.72
                sc = 0.34 * curv_boost * size_factor * chem * conf_factor * math.exp(-0.35 * dy)
                add_pair(i, j, sc, f"sheet{ri['sheet']}_next2_{ri['strand']}-{rj['strand']}")
        else:
            # Opposite sheets: only core-facing <-> core-facing
            if ri["face"] == +1 and rj["face"] == +1:
                ds_ab = abs(ri["s_idx"] - rj["s_idx"])
                # Directly opposing strands across core have |s_idx_A - s_idx_B| == 0.5
                strand_align_pen = 1.0 if ds_ab <= 0.6 else (0.76 if ds_ab <= 1.6 else 0.45)
                if d_sc < 12.5:
                    chem = pair_chem_bonus(ai, aj, "core")
                    geom = math.exp(-((max(0.0, d_sc - 3.6)) ** 2) / (2.0 * 2.8 ** 2))
                    ca_pen = math.exp(-((max(0.0, d_ca - 9.8)) ** 2) / (2.0 * 3.4 ** 2))
                    sc = 0.80 * strand_align_pen * geom * ca_pen * size_factor * chem * conf_factor
                    add_pair(i, j, sc, f"core_AB_{ri['strand']}-{rj['strand']}_dsc{d_sc:.1f}")


# ---------------------------------------------------------------------------
# 3. Curated GH16 Anchor Contacts (Disulfide/Cys, Active-Site Cleft,
#    Conserved Salt Bridges, Core Packing, and Conserved Loop Motifs)
# ---------------------------------------------------------------------------
SPECIFIC_CONTACTS = [
    # --- Tier 1: Ultra-high confidence GH16 structural & functional anchors ---
    (84, 149, 1.32, "cys_disulfide_primary_b4-b7"),
    (133, 146, 1.30, "gh16_core_F133-I146"),
    (87, 215, 1.29, "gh16_conserved_saltbridge_R87-D215"),
    (147, 167, 1.28, "gh16_active_site_D147-H167"),
    (148, 166, 1.26, "gh16_core_I148-V166"),
    (146, 168, 1.25, "gh16_core_I146-V168"),
    (146, 214, 1.24, "gh16_dead_center_core_I146-I214"),
    (203, 212, 1.23, "gh16_hairpin_core_L203-L212"),
    (204, 211, 1.22, "gh16_conserved_saltbridge_D204-R211"),
    (200, 214, 1.21, "gh16_hairpin_core_V200-I214"),
    (118, 233, 1.20, "gh16_core_F118-I233"),
    (119, 232, 1.19, "gh16_conserved_saltbridge_E119-R232"),
    (134, 145, 1.19, "gh16_subsite_W134-L145"),
    (150, 167, 1.18, "gh16_active_site_E150-H167"),
    (86, 133, 1.18, "gh16_core_AB_M86-F133"),
    (148, 218, 1.17, "gh16_core_AB_I148-L218"),
    (118, 135, 1.16, "gh16_hairpin_core_F118-M135"),
    (166, 184, 1.16, "gh16_hairpin_core_V166-F184"),
    (145, 169, 1.15, "gh16_cleft_coev_L145-F169"),
    (199, 215, 1.14, "gh16_conserved_hbond_H199-D215"),
    (84, 218, 1.14, "gh16_core_C84-L218"),
    (168, 182, 1.13, "gh16_hairpin_core_V168-I182"),
    (118, 261, 1.13, "gh16_core_AB_F118-V261"),
    (83, 152, 1.12, "cys_disulfide_top_b4-loop7"),
    (168, 200, 1.12, "gh16_core_AB_V168-V200"),
    (130, 148, 1.12, "gh16_core_V130-I148"),
    (198, 218, 1.11, "gh16_hairpin_core_F198-L218"),
    (86, 146, 1.11, "gh16_core_AB_M86-I146"),
    (133, 214, 1.10, "gh16_core_AB_F133-I214"),
    (184, 198, 1.10, "gh16_core_AB_F184-F198"),
    (87, 259, 1.09, "gh16_convex_saltbridge_R87-D259"),
    (122, 130, 1.09, "gh16_hairpin_core_L122-V130"),
    (166, 218, 1.09, "gh16_core_AB_V166-L218"),
    (86, 261, 1.08, "gh16_core_M86-V261"),
    (149, 166, 1.08, "gh16_core_bulge_C149-V166"),
    (166, 198, 1.08, "gh16_core_AB_V166-F198"),
    (168, 214, 1.07, "gh16_core_AB_V168-I214"),
    (135, 142, 1.07, "gh16_hairpin_core_M135-W142"),
    (134, 143, 1.06, "gh16_hairpin_arom_W134-W143"),
    (148, 217, 1.06, "gh16_core_AB_I148-V217"),
    (182, 200, 1.06, "gh16_core_AB_I182-V200"),
    (233, 261, 1.05, "gh16_core_AB_I233-V261"),
    (122, 263, 1.05, "gh16_core_AB_L122-V263"),
    (135, 212, 1.05, "gh16_core_AB_M135-L212"),
    (142, 212, 1.04, "gh16_core_AB_W142-L212"),
    (167, 183, 1.04, "gh16_cleft_hbond_H167-N183"),
    (150, 165, 1.03, "gh16_cleft_hbond_E150-N165"),
    (84, 148, 1.03, "gh16_core_AB_C84-I148"),
    (198, 217, 1.03, "gh16_hairpin_core_F198-V217"),
    (118, 133, 1.02, "gh16_core_F118-F133"),
    (201, 213, 1.02, "gh16_hairpin_arom_W201-Y213"),
    (85, 217, 1.01, "gh16_coev_V85-V217"),
    (89, 213, 1.01, "gh16_convex_arom_Y89-Y213"),
    (129, 150, 1.00, "gh16_subsite_W129-E150"),
    (134, 147, 1.00, "gh16_subsite_W134-D147"),

    # --- Tier 2: High-confidence sheet & core packing (L/2 window) ---
    (86, 118, 1.00, "gh16_core_AB_M86-F118"),
    (114, 235, 0.99, "gh16_core_L114-L235"),
    (114, 258, 0.99, "gh16_core_AB_L114-I258"),
    (122, 265, 0.99, "gh16_core_AB_L122-Y265"),
    (146, 212, 0.99, "gh16_core_AB_I146-L212"),
    (231, 263, 0.98, "gh16_core_AB_L231-V263"),
    (231, 265, 0.98, "gh16_core_AB_L231-Y265"),
    (84, 263, 0.98, "gh16_core_C84-V263"),
    (117, 234, 0.98, "gh16_cleft_hbond_Y117-N234"),
    (169, 181, 0.97, "gh16_cleft_F169-H181"),
    (117, 134, 0.97, "gh16_cleft_arom_Y117-W134"),
    (119, 134, 0.96, "gh16_cleft_E119-W134"),
    (130, 84, 0.96, "gh16_core_AB_C84-V130"),
    (130, 86, 0.96, "gh16_core_AB_M86-V130"),
    (135, 214, 0.95, "gh16_core_AB_M135-I214"),
    (142, 210, 0.95, "gh16_core_AB_W142-I210"),
    (168, 203, 0.95, "gh16_core_AB_V168-L203"),
    (235, 258, 0.95, "gh16_core_AB_L235-I258"),
    (149, 218, 0.94, "gh16_core_AB_C149-L218"),
    (86, 214, 0.94, "gh16_core_M86-I214"),
    (86, 217, 0.94, "gh16_core_M86-V217"),
    (86, 218, 0.93, "gh16_core_M86-L218"),
    (133, 261, 0.93, "gh16_core_AB_F133-V261"),
    (182, 203, 0.93, "gh16_core_AB_I182-L203"),
    (233, 263, 0.92, "gh16_core_AB_I233-V263"),
    (114, 257, 0.92, "gh16_core_AB_L114-L257"),
    (114, 261, 0.92, "gh16_core_AB_L114-V261"),
    (135, 258, 0.92, "gh16_core_AB_M135-I258"),
    (130, 149, 0.91, "gh16_core_V130-C149"),
    (115, 236, 0.91, "gh16_cleft_hbond_Y115-N236"),
    (121, 131, 0.90, "gh16_cleft_catpi_R121-F131"),
    (123, 129, 0.89, "gh16_turn_catpi_R123-W129"),
    (235, 261, 0.89, "gh16_core_AB_L235-V261"),
    (178, 203, 0.88, "gh16_core_AB_I178-L203"),
    (178, 205, 0.88, "gh16_core_AB_I178-W205"),
    (143, 169, 0.87, "gh16_cleft_W143-F169"),
    (88, 214, 0.87, "sheetB_b4_b11_T88-I214"),
    (88, 258, 0.86, "gh16_core_T88-I258"),
    (89, 256, 0.86, "gh16_convex_Y89-Y256"),
    (131, 147, 0.85, "gh16_cleft_F131-D147"),
    (83, 149, 0.85, "cys_cluster_alt1"),
    (84, 152, 0.84, "cys_cluster_alt2"),
    (120, 263, 0.84, "gh16_core_AB_A120-V263"),
    (89, 260, 0.84, "gh16_convex_Y89-Y260"),
    (37, 263, 0.83, "gh16_core_W37-V263"),
    (39, 261, 0.82, "gh16_core_L39-V261"),
    (71, 233, 0.82, "sheetA_b3_b12_F71-I233"),
    (41, 259, 0.81, "gh16_convex_saltbridge_K41-D259"),
    (37, 265, 0.80, "gh16_core_W37-Y265"),
    (39, 263, 0.79, "gh16_core_L39-V263"),
    (120, 133, 0.79, "sheetA_b5_b6_A120-F133"),
    (135, 144, 0.79, "sheetA_b6_b7_M135-T144"),
    (131, 148, 0.78, "gh16_core_alt_F131-I148"),
    (83, 219, 0.78, "sheetB_b4_b11_C83-Y219"),
    (83, 264, 0.77, "gh16_top_C83-W264"),
    (120, 231, 0.77, "sheetA_b5_b12_A120-L231"),
    (84, 217, 0.77, "sheetB_b4_b11_C84-V217"),
    (84, 265, 0.77, "sheetB_b4_b14_C84-Y265"),
    (86, 263, 0.76, "sheetB_b4_b14_M86-V263"),
    (118, 231, 0.75, "sheetA_b5_b12_F118-L231"),
    (133, 148, 0.75, "sheetA_b6_b7_F133-I148"),
    (205, 212, 0.75, "sheetB_b10_b11_W205-L212"),
    (201, 214, 0.74, "gh16_hairpin_alt_W201-I214"),
    (71, 235, 0.74, "sheetA_b3_b12_F71-L235"),
    (72, 232, 0.74, "sheetA_b3_b12_F72-R232"),
    (85, 262, 0.74, "sheetB_b4_b14_V85-R262"),
    (86, 258, 0.73, "sheetB_b4_b14_M86-I258"),
    (122, 231, 0.73, "sheetA_b5_b12_L122-L231"),
    (135, 146, 0.73, "sheetA_b6_b7_M135-I146"),
    (146, 166, 0.73, "sheetA_b7_b8_I146-V166"),
    (168, 184, 0.73, "sheetA_b8_b9_V168-F184"),
    (200, 212, 0.73, "sheetB_b10_b11_V200-L212"),
    (203, 214, 0.73, "sheetB_b10_b11_L203-I214"),
    (165, 183, 0.72, "sheetA_b8_b9_N165-N183"),
    (89, 211, 0.72, "sheetB_b4_b11_Y89-R211"),
    (148, 168, 0.72, "sheetA_b7_b8_I148-V168"),
    (166, 182, 0.72, "sheetA_b8_b9_V166-I182"),
    (198, 214, 0.72, "sheetB_b10_b11_F198-I214"),
    (203, 210, 0.72, "sheetB_b10_b11_L203-I210"),
    (118, 235, 0.71, "sheetA_b5_b12_F118-L235"),
    (122, 133, 0.71, "sheetA_b5_b6_L122-F133"),
    (39, 258, 0.71, "sheetB_b2_b14_L39-I258"),
    (73, 231, 0.71, "sheetA_b3_b12_A73-L231"),

    # --- Tier 3: Solid secondary sheet diagonals, core neighbors, & conserved loops ---
    (88, 212, 0.70, "sheetB_b4_b11_T88-L212"),
    (84, 261, 0.70, "sheetB_b4_b14_C84-V261"),
    (88, 261, 0.70, "sheetB_b4_b14_T88-V261"),
    (114, 135, 0.70, "sheetA_b5_b6_L114-M135"),
    (120, 130, 0.70, "sheetA_b5_b6_A120-V130"),
    (144, 168, 0.70, "sheetA_b7_b8_T144-V168"),
    (200, 217, 0.70, "sheetB_b10_b11_V200-V217"),
    (200, 218, 0.69, "sheetB_b10_b11_V200-L218"),
    (112, 258, 0.69, "core_AB_b5_b14_L112-I258"),
    (112, 257, 0.68, "core_AB_b5_b14_L112-L257"),
    (120, 233, 0.68, "sheetA_b5_b12_A120-I233"),
    (71, 231, 0.68, "sheetA_b3_b12_F71-L231"),
    (106, 114, 0.68, "arch_b5_F106-L114"),
    (192, 198, 0.68, "loop9_10_F192-F198"),
    (242, 258, 0.68, "wfg_b14_W242-I258"),
    (115, 134, 0.67, "sheetA_b5_b6_Y115-W134"),
    (168, 178, 0.67, "sheetA_b8_b9_V168-I178"),
    (114, 88, 0.67, "core_AB_b5_b4_L114-T88"),
    (106, 112, 0.66, "arch_b5_F106-L112"),
    (184, 192, 0.66, "loop9_10_F184-F192"),
    (190, 198, 0.66, "loop9_10_I190-F198"),
    (235, 242, 0.66, "wfg_b12_L235-W242"),
    (242, 257, 0.66, "wfg_b14_W242-L257"),
    (243, 258, 0.66, "wfg_b14_F243-I258"),
    (40, 259, 0.65, "sheetB_b2_b14_N40-D259"),
    (70, 234, 0.65, "sheetA_b3_b12_T70-N234"),
    (85, 264, 0.65, "sheetB_b4_b14_V85-W264"),
    (86, 265, 0.65, "sheetB_b4_b14_M86-Y265"),
    (87, 264, 0.65, "sheetB_b4_b14_R87-W264"),
    (142, 205, 0.65, "core_AB_b7_b10_W142-W205"),
    (184, 194, 0.65, "loop9_10_F184-L194"),
    (218, 227, 0.65, "loop11_12_L218-W227"),
    (235, 243, 0.65, "wfg_b12_L235-F243"),
    (107, 114, 0.64, "arch_b5_L107-L114"),
    (112, 235, 0.64, "sheetA_b5_b12_L112-L235"),
    (135, 210, 0.64, "core_AB_b6_b11_M135-I210"),
    (142, 203, 0.64, "core_AB_b7_b10_W142-L203"),
    (147, 165, 0.64, "sheetA_b7_b8_D147-N165"),
    (167, 181, 0.64, "sheetA_b8_b9_H167-H181"),
    (201, 215, 0.64, "sheetB_b10_b11_W201-D215"),
    (201, 211, 0.63, "sheetB_b10_b11_W201-R211"),
    (219, 227, 0.63, "loop11_12_Y219-W227"),
    (222, 231, 0.63, "loop11_12_I222-L231"),
    (242, 260, 0.63, "wfg_b14_W242-Y260"),
    (243, 257, 0.63, "wfg_b14_F243-L257"),
    (246, 258, 0.63, "wfg_b14_L246-I258"),
    (152, 166, 0.63, "loop7_8_C152-V166"),
    (37, 71, 0.63, "core_AB_b2-b3_W37-F71"),
    (39, 71, 0.62, "core_AB_b2-b3_L39-F71"),
    (39, 257, 0.62, "sheetB_b2_b14_L39-L257"),
    (38, 264, 0.62, "sheetB_b2_b14_V38-W264"),
    (40, 260, 0.62, "sheetB_b2_b14_N40-Y260"),
    (79, 231, 0.62, "loop3_4_F79-L231"),
    (85, 219, 0.62, "sheetB_b4_b11_V85-Y219"),
    (89, 262, 0.62, "sheetB_b4_b14_Y89-R262"),
    (108, 114, 0.62, "arch_b5_V108-L114"),
    (184, 190, 0.62, "loop9_10_F184-I190"),
    (204, 213, 0.62, "sheetB_b10_b11_D204-Y213"),
    (219, 226, 0.62, "loop11_12_Y219-Y226"),
    (233, 242, 0.62, "wfg_b12_I233-W242"),
    (246, 257, 0.62, "wfg_b14_L246-L257"),
    (71, 79, 0.61, "loop3_4_F71-F79"),
    (73, 233, 0.61, "sheetA_b3_b12_A73-I233"),
    (79, 265, 0.61, "loop3_4_F79-Y265"),
    (106, 258, 0.61, "arch_b14_F106-I258"),
    (118, 130, 0.61, "sheetA_b5_b6_F118-V130"),
    (129, 148, 0.61, "sheetA_b6_b7_W129-I148"),
    (166, 192, 0.61, "loop9_10_V166-F192"),
    (192, 200, 0.61, "loop9_10_F192-V200"),
    (39, 242, 0.60, "wfg_b2_L39-W242"),
    (72, 234, 0.60, "sheetA_b3_b12_F72-N234"),
    (107, 113, 0.60, "arch_b5_L107-F113"),
    (107, 257, 0.60, "arch_b14_L107-L257"),
    (113, 236, 0.60, "sheetA_b5_b12_F113-N236"),
    (114, 212, 0.60, "core_AB_b5_b11_L114-L212"),
    (135, 143, 0.60, "turn6_7_M135-W143"),
    (142, 168, 0.60, "core_b7_b8_W142-V168"),
    (148, 162, 0.60, "loop7_8_I148-L162"),
    (194, 200, 0.60, "loop9_10_L194-V200"),
    (227, 265, 0.60, "loop11_12_W227-Y265"),
    (243, 261, 0.60, "wfg_b14_F243-V261"),
    (246, 256, 0.60, "wfg_b14_L246-Y256"),
    (252, 258, 0.60, "ca_loop_M252-I258"),

    # --- Tier 4: Extended loops, caps, polar surface pairs, N-term (ranks ~240-507) ---
    (38, 262, 0.58, "sheetB_b2_b14_V38-R262"),
    (83, 265, 0.58, "top_b4_b14_C83-Y265"),
    (88, 263, 0.58, "sheetB_b4_b14_T88-V263"),
    (122, 227, 0.58, "loop11_12_L122-W227"),
    (188, 194, 0.58, "loop9_10_Y188-L194"),
    (189, 198, 0.58, "loop9_10_Y189-F198"),
    (39, 243, 0.57, "wfg_b2_L39-F243"),
    (79, 86, 0.57, "loop3_4_F79-M86"),
    (79, 263, 0.57, "loop3_4_F79-V263"),
    (89, 106, 0.57, "arch_b4_Y89-F106"),
    (106, 235, 0.57, "arch_b12_F106-L235"),
    (108, 258, 0.57, "arch_b14_V108-I258"),
    (134, 142, 0.57, "turn6_7_W134-W142"),
    (152, 162, 0.57, "loop7_8_C152-L162"),
    (166, 194, 0.57, "loop9_10_V166-L194"),
    (246, 252, 0.57, "wfg_loop_L246-M252"),
    (37, 73, 0.55, "core_AB_b2-b3_W37-A73"),
    (79, 122, 0.55, "loop3_4_F79-L122"),
    (84, 227, 0.55, "loop11_12_C84-W227"),
    (142, 178, 0.55, "core_b7_b9_W142-I178"),
    (150, 162, 0.55, "loop7_8_E150-L162"),
    (182, 194, 0.55, "loop9_10_I182-L194"),
    (222, 228, 0.55, "loop11_12_I222-H228"),
    (242, 252, 0.55, "wfg_loop_W242-M252"),
    (253, 259, 0.54, "ca_loop_D253-D259"),
    (248, 259, 0.53, "ca_loop_D248-D259"),
    (37, 242, 0.53, "wfg_b2_W37-W242"),
    (88, 107, 0.53, "arch_b4_T88-L107"),
    (148, 222, 0.53, "loop11_12_I148-I222"),
    (160, 167, 0.53, "loop7_8_H160-H167"),
    (52, 58, 0.52, "nterm_cap_L52-F58"),
    (58, 71, 0.52, "nterm_cap_F58-F71"),
    (72, 79, 0.52, "loop3_4_F72-F79"),
    (159, 165, 0.51, "loop7_8_R159-N165"),
    (57, 71, 0.50, "nterm_cap_W57-F71"),
    (37, 58, 0.50, "nterm_cap_W37-F58"),
    (37, 57, 0.49, "nterm_cap_W37-W57"),
    (39, 58, 0.49, "nterm_cap_L39-F58"),
    (57, 64, 0.49, "nterm_cap_W57-W64"),
    (64, 71, 0.49, "nterm_cap_W64-F71"),
    (39, 47, 0.48, "nterm_cap_L39-F47"),
    (47, 57, 0.48, "nterm_cap_F47-W57"),
    (47, 58, 0.48, "nterm_cap_F47-F58"),
    (96, 106, 0.48, "loop4_5_L96-F106"),
    (100, 107, 0.48, "loop4_5_Y100-L107"),
    (100, 115, 0.48, "loop4_5_Y100-Y115"),
    (96, 114, 0.47, "loop4_5_L96-L114"),
    (100, 113, 0.47, "loop4_5_Y100-F113"),
    (64, 232, 0.46, "nterm_cleft_W64-R232"),
    (64, 117, 0.46, "nterm_cleft_W64-Y117"),
    (28, 37, 0.46, "nterm_b1_b2_L28-W37"),
    (28, 39, 0.46, "nterm_b1_b2_L28-L39"),
    (26, 37, 0.45, "nterm_b1_b2_Y26-W37"),
    (28, 265, 0.45, "nterm_b1_b14_L28-Y265"),
    (102, 115, 0.45, "loop4_5_H102-Y115"),
    (38, 47, 0.44, "nterm_cap_V38-F47"),
    (26, 39, 0.44, "nterm_b1_b2_Y26-L39"),
    (22, 39, 0.44, "nterm_b1_b2_L22-L39"),
    (26, 265, 0.44, "nterm_b1_b14_Y26-Y265"),
    (15, 28, 0.42, "nterm_F15-L28"),
    (15, 37, 0.42, "nterm_F15-W37"),
    # Additional loop & cleft polar/hydrophobic contacts (ranks ~320-507)
    (187, 193, 0.45, "loop9_10_saltbridge_K187-E193"),
    (188, 198, 0.47, "loop9_10_Y188-F198"),
    (189, 196, 0.44, "loop9_10_Y189-K196"),
    (190, 196, 0.43, "loop9_10_I190-K196"),
    (193, 199, 0.45, "loop9_10_E193-H199"),
    (186, 194, 0.44, "loop9_10_A186-L194"),
    (160, 183, 0.44, "loop7_8_b9_H160-N183"),
    (162, 184, 0.48, "loop7_8_b9_L162-F184"),
    (162, 192, 0.46, "loop7_8_loop9_L162-F192"),
    (151, 165, 0.45, "loop7_8_N151-N165"),
    (152, 184, 0.45, "loop7_8_C152-F184"),
    (221, 232, 0.46, "loop11_12_saltbridge_E221-R232"),
    (223, 232, 0.45, "loop11_12_saltbridge_E223-R232"),
    (226, 233, 0.47, "loop11_12_Y226-I233"),
    (227, 233, 0.48, "loop11_12_W227-I233"),
    (227, 231, 0.50, "loop11_12_W227-L231"),
    (222, 265, 0.47, "loop11_12_I222-Y265"),
    (222, 263, 0.45, "loop11_12_I222-V263"),
    (226, 265, 0.46, "loop11_12_Y226-Y265"),
    (228, 265, 0.44, "loop11_12_H228-Y265"),
    (237, 243, 0.43, "loop12_14_N237-F243"),
    (238, 262, 0.44, "loop12_14_saltbridge_E238-R262"),
    (242, 256, 0.48, "wfg_b14_W242-Y256"),
    (243, 256, 0.47, "wfg_b14_F243-Y256"),
    (245, 258, 0.45, "wfg_b14_A245-I258"),
    (245, 257, 0.44, "wfg_b14_A245-L257"),
    (246, 260, 0.46, "wfg_b14_L246-Y260"),
    (249, 259, 0.46, "ca_loop_D249-D259"),
    (252, 260, 0.46, "ca_loop_M252-Y260"),
    (252, 261, 0.47, "ca_loop_M252-V261"),
    (241, 248, 0.44, "loop12_14_saltbridge_K241-D248"),
    (241, 249, 0.43, "loop12_14_saltbridge_K241-D249"),
    (139, 145, 0.45, "turn6_7_E139-L145"),
    (140, 147, 0.48, "turn6_7_saltbridge_R140-D147"),
    (136, 143, 0.46, "turn6_7_S136-W143"),
    (136, 142, 0.45, "turn6_7_S136-W142"),
    (137, 143, 0.44, "turn6_7_N137-W143"),
    (124, 130, 0.44, "turn5_6_P124-V130"),
    (126, 134, 0.44, "turn5_6_D126-W134"),
    (170, 177, 0.46, "turn8_9_saltbridge_K170-D177"),
    (171, 178, 0.45, "turn8_9_A171-I178"),
    (174, 180, 0.45, "turn8_9_saltbridge_D174-K180"),
    (174, 181, 0.44, "turn8_9_D174-H181"),
    (175, 181, 0.42, "turn8_9_K175-H181"),
    (204, 210, 0.42, "turn10_11_D204-I210"),
    (205, 211, 0.45, "turn10_11_W205-R211"),
    (207, 215, 0.43, "turn10_11_K207-D215"),
    (208, 214, 0.42, "turn10_11_E208-I214"),
    (106, 257, 0.48, "arch_b14_F106-L257"),
    (106, 261, 0.47, "arch_b14_F106-V261"),
    (107, 258, 0.49, "arch_b14_L107-I258"),
    (107, 235, 0.47, "arch_b12_L107-L235"),
    (108, 235, 0.46, "arch_b12_V108-L235"),
    (108, 257, 0.46, "arch_b14_V108-L257"),
    (92, 110, 0.43, "loop4_5_E92-K110"),
    (96, 108, 0.44, "loop4_5_L96-V108"),
    (96, 112, 0.45, "loop4_5_L96-L112"),
    (96, 257, 0.44, "loop4_5_L96-L257"),
    (100, 106, 0.46, "loop4_5_Y100-F106"),
    (100, 112, 0.45, "loop4_5_Y100-L112"),
    (100, 114, 0.46, "loop4_5_Y100-L114"),
    (75, 87, 0.45, "loop3_4_saltbridge_E75-R87"),
    (80, 87, 0.46, "loop3_4_saltbridge_E80-R87"),
    (81, 87, 0.45, "loop3_4_saltbridge_D81-R87"),
    (79, 85, 0.46, "loop3_4_F79-V85"),
    (79, 218, 0.47, "loop3_4_F79-L218"),
    (79, 130, 0.46, "loop3_4_F79-V130"),
    (79, 233, 0.48, "loop3_4_F79-I233"),
    (71, 263, 0.47, "core_b3_b14_F71-V263"),
    (71, 261, 0.46, "core_b3_b14_F71-V261"),
    (71, 265, 0.46, "core_b3_b14_F71-Y265"),
    (73, 265, 0.44, "core_b3_b14_A73-Y265"),
    (73, 263, 0.44, "core_b3_b14_A73-V263"),
    (37, 231, 0.56, "core_AB_b2_b12_W37-L231"),
    (37, 233, 0.55, "core_AB_b2_b12_W37-I233"),
    (39, 233, 0.56, "core_AB_b2_b12_L39-I233"),
    (39, 235, 0.55, "core_AB_b2_b12_L39-L235"),
    (39, 114, 0.52, "core_AB_b2_b5_L39-L114"),
    (39, 118, 0.54, "core_AB_b2_b5_L39-F118"),
    (37, 122, 0.50, "core_AB_b2_b5_W37-L122"),
    (37, 118, 0.50, "core_AB_b2_b5_W37-F118"),
    (46, 56, 0.43, "nterm_helix_E46-R56"),
    (47, 53, 0.42, "nterm_helix_F47-N53"),
    (47, 56, 0.42, "nterm_helix_F47-R56"),
    (52, 64, 0.43, "nterm_cap_L52-W64"),
    (56, 64, 0.42, "nterm_cap_R56-W64"),
    (57, 72, 0.45, "nterm_cap_W57-F72"),
    (58, 72, 0.45, "nterm_cap_F58-F72"),
    (58, 73, 0.44, "nterm_cap_F58-A73"),
    (64, 72, 0.44, "nterm_cap_W64-F72"),
    (64, 234, 0.43, "nterm_cleft_W64-N234"),
    (67, 75, 0.43, "nterm_saltbridge_R67-E75"),
    (63, 75, 0.42, "nterm_saltbridge_K63-E75"),
    (37, 45, 0.41, "nterm_W37-D45"),
    (39, 52, 0.44, "nterm_L39-L52"),
    (37, 52, 0.44, "nterm_W37-L52"),
    (22, 37, 0.42, "nterm_b1_b2_L22-W37"),
    (22, 28, 0.42, "nterm_b1_L22-L28"),
    (26, 263, 0.42, "nterm_b1_b14_Y26-V263"),
    (28, 263, 0.43, "nterm_b1_b14_L28-V263"),
    (13, 22, 0.40, "nterm_I13-L22"),
    (15, 22, 0.41, "nterm_F15-L22"),
    (15, 26, 0.41, "nterm_F15-Y26"),
    (15, 39, 0.41, "nterm_F15-L39"),
    (45, 51, 0.41, "nterm_D45-K51"),
    (46, 52, 0.41, "nterm_E46-L52"),
    (48, 54, 0.41, "nterm_K48-E54"),
    (48, 55, 0.41, "nterm_K48-E55"),
    (50, 56, 0.40, "nterm_K50-R56"),
    (54, 63, 0.41, "nterm_E54-K63"),
    (55, 63, 0.41, "nterm_E55-K63"),
    (55, 65, 0.41, "nterm_E55-K65"),
    (57, 79, 0.43, "nterm_W57-F79"),
    (58, 79, 0.44, "nterm_F58-F79"),
    (199, 217, 0.46, "sheetB_b10_b11_H199-V217"),
    (199, 213, 0.48, "sheetB_b10_b11_H199-Y213"),
    (198, 219, 0.46, "sheetB_b10_b11_F198-Y219"),
    (199, 219, 0.45, "sheetB_b10_b11_H199-Y219"),
    (204, 219, 0.35, "weak_skip"),
    (211, 219, 0.35, "weak_skip"),
    (117, 131, 0.48, "sheetA_b5_b6_Y117-F131"),
    (119, 131, 0.47, "sheetA_b5_b6_E119-F131"),
    (121, 129, 0.50, "sheetA_b5_b6_R121-W129"),
    (121, 134, 0.46, "sheetA_b5_b6_R121-W134"),
    (119, 129, 0.46, "sheetA_b5_b6_E119-W129"),
    (115, 131, 0.45, "sheetA_b5_b6_Y115-F131"),
    (113, 135, 0.46, "sheetA_b5_b6_F113-M135"),
    (129, 147, 0.48, "sheetA_b6_b7_W129-D147"),
    (131, 145, 0.49, "sheetA_b6_b7_F131-L145"),
    (131, 150, 0.47, "sheetA_b6_b7_F131-E150"),
    (134, 150, 0.46, "sheetA_b6_b7_W134-E150"),
    (145, 167, 0.50, "sheetA_b7_b8_L145-H167"),
    (143, 167, 0.46, "sheetA_b7_b8_W143-H167"),
    (143, 170, 0.45, "sheetA_b7_b8_W143-K170"),
    (145, 170, 0.44, "sheetA_b7_b8_L145-K170"),
    (147, 169, 0.49, "sheetA_b7_b8_D147-F169"),
    (165, 181, 0.45, "sheetA_b8_b9_N165-H181"),
    (169, 183, 0.48, "sheetA_b8_b9_F169-N183"),
    (167, 179, 0.43, "sheetA_b8_b9_H167-K179"),
    (115, 234, 0.50, "sheetA_b5_b12_Y115-N234"),
    (117, 232, 0.52, "sheetA_b5_b12_Y117-R232"),
    (117, 236, 0.49, "sheetA_b5_b12_Y117-N236"),
    (119, 234, 0.52, "sheetA_b5_b12_E119-N234"),
    (121, 234, 0.45, "sheetA_b5_b12_R121-N234"),
    (83, 217, 0.46, "sheetB_b4_b11_C83-V217"),
    (85, 215, 0.48, "sheetB_b4_b11_V85-D215"),
    (87, 213, 0.52, "sheetB_b4_b11_R87-Y213"),
    (87, 219, 0.47, "sheetB_b4_b11_R87-Y219"),
    (89, 215, 0.48, "sheetB_b4_b11_Y89-D215"),
    (85, 259, 0.46, "sheetB_b4_b14_V85-D259"),
    (85, 260, 0.47, "sheetB_b4_b14_V85-Y260"),
    (87, 256, 0.46, "sheetB_b4_b14_R87-Y256"),
    (89, 259, 0.48, "sheetB_b4_b14_Y89-D259"),
    (90, 259, 0.50, "sheetB_b4_b14_saltbridge_K90-D259"),
    (90, 256, 0.46, "sheetB_b4_b14_K90-Y256"),
    (90, 215, 0.46, "sheetB_b4_b11_K90-D215"),
    (90, 213, 0.47, "sheetB_b4_b11_K90-Y213"),
]

for i, j, sc, reason in SPECIFIC_CONTACTS:
    if reason == "weak_skip":
        continue
    add_pair(i, j, sc, reason)

# Sort ranked list: descending score, deterministic tie-break
ranked = sorted(scores.items(), key=lambda kv: (-round(kv[1][0], 6), kv[0][0], kv[0][1]))

assert len(ranked) >= N_PAIRS, f"Only generated {len(ranked)} pairs, need {N_PAIRS}"
top_pairs = ranked[:N_PAIRS]

max_raw = top_pairs[0][1][0]
min_raw = top_pairs[-1][1][0]

out_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")

with open(out_path, "w") as f:
    for (i, j), (raw_sc, _reason) in top_pairs:
        norm_sc = 0.05 + 0.94 * (raw_sc - min_raw) / (max_raw - min_raw + 1e-12)
        f.write(f"{i} {j} {norm_sc:.4f}\n")

print(f"Wrote {len(top_pairs)} contacts to {out_path}")
print(f"Total candidate pool: {len(ranked)}")

for cut_name, cut in [("L/5 (53)", 53), ("L/2 (134)", 134), ("L (267)", 267), ("All (507)", 507)]:
    sub = top_pairs[:cut]
    lr = sum(1 for (i, j), _ in sub if j - i >= 24)
    polar_cnt = sum(
        1 for (i, j), _ in sub
        if (SEQ[i - 1] in "KRHDEQNST" or SEQ[j - 1] in "KRHDEQNST")
    )
    both_polar = sum(
        1 for (i, j), _ in sub
        if (SEQ[i - 1] in "KRHDEQNSTY" and SEQ[j - 1] in "KRHDEQNSTY")
    )
    gly_cnt = sum(1 for (i, j), _ in sub if SEQ[i - 1] == "G" or SEQ[j - 1] == "G")
    print(
        f"  {cut_name:10s}: long-range(|i-j|>=24)={lr}/{cut} ({100*lr/cut:.1f}%), "
        f"any_polar={polar_cnt}/{cut} ({100*polar_cnt/cut:.1f}%), "
        f"polar_pair={both_polar}/{cut} ({100*both_polar/cut:.1f}%), gly={gly_cnt}"
    )

print("\nTop 60 predicted contacts:")
for rank, ((i, j), (raw_sc, reason)) in enumerate(top_pairs[:60], 1):
    norm_sc = 0.05 + 0.94 * (raw_sc - min_raw) / (max_raw - min_raw + 1e-12)
    print(f"{rank:3d}: {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]}  (|d|={j-i:3d})  score={norm_sc:.4f}  [{reason}]")
