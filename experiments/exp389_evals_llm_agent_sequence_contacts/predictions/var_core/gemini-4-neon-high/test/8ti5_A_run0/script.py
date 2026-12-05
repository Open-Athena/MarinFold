#!/usr/bin/env python3
"""
Predict ranked residue-residue side-chain contacts for protein_3e3875
from sequence alone, using secondary-structure/burial analysis combined
with a 3D geometric model of the canonical profilin fold.

Note: Output scores are heuristic confidence ranks, NOT calibrated probabilities.
"""

import math
import os

PROTEIN_ID = "protein_3e3875"
SEQ = (
    "SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSN"
    "PNSFLEGGIHLGGEKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNN"
    "VVEKLGDYLKANNY"
)
N_PAIRS = 255
L = len(SEQ)
assert L == 134


# ---------------------------------------------------------------------------
# Basic 3D vector helpers
# ---------------------------------------------------------------------------
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def unit(a):
    n = norm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 1.0)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dist(a, b):
    return norm(sub(a, b))


# ---------------------------------------------------------------------------
# Side-chain size / chemistry weights tailored to pyconfind side-chain contacts
# ---------------------------------------------------------------------------
# Glycine has no side chain and is excluded. Ala/Ser/Thr form noticeably fewer
# contacts than large hydrophobic, aromatic, and long polar/charged side chains.
SIZE_WEIGHT = {
    "W": 1.14, "F": 1.12, "Y": 1.11, "I": 1.10, "L": 1.10, "M": 1.08,
    "V": 1.06, "C": 1.04, "R": 1.08, "K": 1.04, "H": 1.03, "Q": 1.00,
    "E": 0.99, "N": 0.93, "D": 0.92, "P": 0.88, "T": 0.82, "S": 0.72,
    "A": 0.70, "G": 0.00,
}

HYDRO = set("IVLFMWYC")
AROM = set("WYF")
POS = set("KR")
NEG = set("DE")
POLAR = set("QNHSTDEKR")


def pair_chem_factor(a, b):
    aa, bb = SEQ[a - 1], SEQ[b - 1]
    if aa == "G" or bb == "G":
        return 0.0
    w = math.sqrt(SIZE_WEIGHT[aa] * SIZE_WEIGHT[bb])
    if aa in "AST" and bb in "AST":
        w *= 0.62
    if aa in HYDRO and bb in HYDRO:
        w *= 1.08
        if aa in AROM and bb in AROM:
            w *= 1.04
    elif (aa in POS and bb in NEG) or (aa in NEG and bb in POS):
        w *= 1.15  # Salt bridge
    elif (aa in POS and bb in POS) or (aa in NEG and bb in NEG):
        w *= 0.50  # Same-charge repulsion
    elif (aa in AROM and bb in POS) or (aa in POS and bb in AROM):
        w *= 1.08  # Cation-pi
    elif (aa in HYDRO and bb in "RKQEHN") or (bb in HYDRO and aa in "RKQEHN"):
        w *= 1.01  # Aliphatic stem packing / amphipathic contact
    elif (aa in HYDRO and bb in "DS") or (bb in HYDRO and aa in "DS"):
        w *= 0.88
    elif aa in POLAR and bb in POLAR:
        w *= 1.05  # Polar H-bond pair
    return w


# ---------------------------------------------------------------------------
# 1. Build 3D geometric model of the canonical profilin fold for protein_3e3875
# ---------------------------------------------------------------------------
# Secondary structure elements (1-based):
#   1-5    : SGSGS (disordered N-terminal tag; excluded)
#   6-15   : alpha1 (N-terminal helix, FRONT face, runs BOTTOM -> TOP)
#   16-17  : QH (alpha1-beta1 turn)
#   18-26  : beta1 (central strand, runs TOP -> BOTTOM)
#   27-31  : GLQDG (beta1-beta2 hairpin turn, BOTTOM)
#   32-37  : beta2 (edge strand, runs BOTTOM -> TOP)
#   38-44  : EKDLPKQ (beta2-alpha2 loop/linker on BACK face, L41 core anchor)
#   45-58  : alpha2 (BACK face helix, I45-T46-Q47-Q48-E49-L50 capping box)
#   59-67  : SNPNSFLEG (alpha2-beta3 loop on BACK face, F64-L65 core anchor)
#   68-71  : beta3 (edge strand, runs BOTTOM -> TOP)
#   72-75  : GGEK (beta3-beta4 hairpin turn, TOP)
#   76-81  : beta4 (interior strand, runs TOP -> BOTTOM)
#   82-83  : DN (tight 2:2 beta4-beta5 hairpin turn, BOTTOM)
#   84-87  : beta5 (interior strand, runs BOTTOM -> TOP)
#   88-93  : GRKGSS (beta5-beta6 basic loop, TOP)
#   94-100 : beta6 (interior strand, runs TOP -> BOTTOM)
#   101-102: NT (tight 2:2 beta6-beta7 hairpin turn, BOTTOM)
#   103-110: beta7 (central strand, runs BOTTOM -> TOP)
#   111-116: DGFPPG (beta7-alpha4 loop, TOP, F113 core anchor)
#   117-134: alpha4 (C-terminal helix, FRONT face, runs TOP -> BOTTOM)
#
# 7-stranded antiparallel beta-sheet order (left to right):
#   beta2(up) - beta1(dn) - beta7(up) - beta6(dn) - beta5(up) - beta4(dn) - beta3(up)

SHEET_STRANDS = {
    0: [(11, 32), (10, 33), (9, 34), (8, 35), (7, 36), (6, 37)],                             # beta2
    1: [(3, 18), (4, 19), (5, 20), (6, 21), (7, 22), (8, 23), (9, 24), (10, 25), (11, 26)],  # beta1
    2: [(10, 103), (9, 104), (8, 105), (7, 106), (6, 107), (5, 108), (4, 109), (3, 110)],    # beta7
    3: [(4, 94), (5, 95), (6, 96), (7, 97), (8, 98), (9, 99), (10, 100)],                    # beta6
    4: [(7, 84), (6, 85), (5, 86), (4, 87)],                                                 # beta5
    5: [(2, 76), (3, 77), (4, 78), (5, 79), (6, 80), (7, 81)],                               # beta4
    6: [(5, 68), (4, 69), (3, 70), (2, 71)],                                                 # beta3
}

# Map residue -> (strand_idx, row, face) where face=+1 (FRONT, odd row), -1 (BACK, even row)
SHEET_INFO = {}
for s_idx, rlist in SHEET_STRANDS.items():
    for row, r in rlist:
        SHEET_INFO[r] = (s_idx, row, 1 if (row % 2 == 1) else -1)


def build_3d_model():
    ca = {}
    cb = {}

    # 1. Curved antiparallel beta-sheet (concave toward FRONT +z)
    R_sheet = 19.5
    for s_idx, rlist in SHEET_STRANDS.items():
        arc = (s_idx - 2.2) * 4.75
        theta = arc / R_sheet
        for row, r in rlist:
            y = (6.5 - row) * 3.35
            x = R_sheet * math.sin(theta)
            z = R_sheet * (1.0 - math.cos(theta))
            nx, ny, nz = -math.sin(theta), 0.0, math.cos(theta)
            face = 1.0 if (row % 2 == 1) else -1.0
            p_ca = (x, y, z)
            p_cb = add(p_ca, scale((nx, ny, nz), 1.53 * face))
            ca[r] = p_ca
            cb[r] = p_cb

    def add_helix(res_nums, axis_start, axis_dir, ref_dir, angle0_deg):
        u = unit(axis_dir)
        r0 = sub(ref_dir, scale(u, dot(ref_dir, u)))
        v = unit(r0)
        w = cross(u, v)
        R_ca = 2.30
        R_cb = 3.55
        for k, r in enumerate(res_nums):
            ang = math.radians(angle0_deg + k * 100.0)
            axial = scale(u, k * 1.50)
            radial = add(scale(v, math.cos(ang)), scale(w, math.sin(ang)))
            ca[r] = add(add(axis_start, axial), scale(radial, R_ca))
            cb[r] = add(add(axis_start, axial), scale(radial, R_cb))

    # 2. alpha1 (6..15): FRONT-LEFT, running BOTTOM->TOP over beta1/beta2/beta7
    add_helix(range(6, 16), (-5.8, -7.2, 10.2), (0.06, 0.96, -0.25), (0.0, 0.0, -1.0), -20.0)

    # 3. alpha4 (117..134): FRONT-RIGHT, antiparallel over beta7/beta6, converging slightly toward alpha1 at bottom
    add_helix(range(117, 135), (3.0, 8.8, 9.6), (-0.12, -0.99, 0.03), (0.0, 0.0, -1.0), -80.0)

    # 4. alpha2 (45..58): BACK face, diagonal from beta2/beta1 across beta7/beta6 toward beta5/beta4
    add_helix(range(45, 59), (-6.8, -4.2, -10.0), (0.93, 0.32, 0.15), (0.0, 0.0, 1.0), -130.0)

    # 5. Key buried loop/turn anchors
    anchors = {
        113: ((-2.2, 9.6, 5.8), (-2.4, 8.6, 4.6)),     # F113 in DGFPPG loop (TOP-FRONT core)
        17: ((-5.6, 9.6, 4.8), (-4.7, 9.4, 3.6)),      # H17 in alpha1-beta1 turn
        16: ((-6.0, 7.6, 7.0), (-5.2, 7.6, 5.8)),      # Q16 in alpha1-beta1 turn
        28: ((-7.5, -14.8, 0.5), (-6.8, -13.5, 0.0)),  # L28 in GLQDG turn
        38: ((-11.2, 4.2, 1.2), (-10.0, 3.8, 0.2)),    # E38 after beta2 (near R21)
        41: ((-8.2, -1.0, -5.8), (-7.2, -1.5, -4.6)),  # L41 on BACK core
        64: ((8.2, -1.5, -5.5), (7.5, -0.8, -4.2)),    # F64 on BACK core
        65: ((10.5, 0.5, -3.5), (9.8, 1.2, -2.3)),     # L65 on BACK core
    }
    for r, (p_ca, p_cb) in anchors.items():
        ca[r] = p_ca
        cb[r] = p_cb

    return ca, cb


# ---------------------------------------------------------------------------
# 2. Score all candidate residue pairs
# ---------------------------------------------------------------------------
def generate_contacts():
    ca, cb = build_3d_model()
    geo_scores = {}   # (i, j) -> float from 3D geometric model
    cur_scores = {}   # (i, j) -> float from structural motif / sheet-register rules
    reasons = {}

    def valid(i, j):
        if i > j:
            i, j = j, i
        return (6 <= i < j <= L) and (j - i >= 6) and SEQ[i - 1] != "G" and SEQ[j - 1] != "G"

    def set_cur(i, j, val, tag):
        if i > j:
            i, j = j, i
        if not valid(i, j):
            return
        if val > cur_scores.get((i, j), 0.0):
            cur_scores[(i, j)] = val
            reasons[(i, j)] = tag

    def set_geo(i, j, val, tag):
        if i > j:
            i, j = j, i
        if not valid(i, j):
            return
        if val > geo_scores.get((i, j), 0.0):
            geo_scores[(i, j)] = val
            if (i, j) not in reasons:
                reasons[(i, j)] = tag

    # -----------------------------------------------------------------------
    # Tier A: Same-face cross-strand beta-sheet contacts (highest certainty)
    # -----------------------------------------------------------------------
    narrow_face_for_pair = {
        (0, 1): -1,  # beta2-beta1: BACK narrow (33V-25I, 35A-23A, 37F-21R)
        (1, 2): +1,  # beta1-beta7: FRONT narrow (24V-104L, 22L-106A, 20C-108A, 18V-110V)
        (2, 3): -1,  # beta7-beta6: BACK narrow (103C-100T, 105L-98V, 107A-96C, 109T-94A)
        (3, 4): +1,  # beta6-beta5: FRONT narrow (97I-84S, 95L-86V)
        (4, 5): +1,  # beta5-beta4: FRONT narrow (84S-81A, 86V-79I)
        (5, 6): -1,  # beta4-beta3: BACK narrow (76Y-71L, 78C-69I)
    }

    sheet_res = sorted(SHEET_INFO.keys())
    for idx1, i in enumerate(sheet_res):
        s1, row1, f1 = SHEET_INFO[i]
        for j in sheet_res[idx1 + 1:]:
            s2, row2, f2 = SHEET_INFO[j]
            if f1 != f2:
                continue
            ds = abs(s1 - s2)
            drow = abs(row1 - row2)
            if ds == 1:
                spair = (min(s1, s2), max(s1, s2))
                chem = pair_chem_factor(i, j)
                if drow == 0:
                    is_narrow = (f1 == narrow_face_for_pair.get(spair, 0))
                    base = 0.96 if is_narrow else 0.92
                    # Slight penalty for very terminal residue 18V at top edge of beta1
                    if i == 18 or j == 18:
                        base -= 0.08
                    set_cur(i, j, base * (0.45 + 0.55 * chem), f"sheet_direct_{spair}")
                elif drow == 2:
                    # Same-face diagonal across adjacent strands (medium-high for bulky pairs)
                    base = 0.67
                    if SEQ[i - 1] in "WYFIVLC" and SEQ[j - 1] in "WYFIVLC":
                        base = 0.72
                    # Penalize terminal 110V diagonals slightly
                    if i in (18, 110) or j in (18, 110):
                        base -= 0.05
                    set_cur(i, j, base * (0.35 + 0.65 * chem), f"sheet_diag_{spair}")
            elif ds == 2 and drow == 0:
                if f1 == +1 and SEQ[i - 1] in "WYFLIV" and SEQ[j - 1] in "WYFLIV":
                    chem = pair_chem_factor(i, j)
                    set_cur(i, j, 0.44 * chem, "sheet_skip1")

    # -----------------------------------------------------------------------
    # Tier B: 3D Geometric Helix-Sheet, Helix-Helix, and Anchor-Core contacts
    # -----------------------------------------------------------------------
    elem_of = {}
    for r in range(6, 16):
        elem_of[r] = "a1"
    for r in (16, 17):
        elem_of[r] = "L_a1b1"
    for r in SHEET_INFO:
        elem_of[r] = f"b{SHEET_INFO[r][0]}"
    elem_of[28] = "L_b1b2"
    elem_of[38] = "L_b2a2"
    elem_of[41] = "L_b2a2"
    for r in range(45, 59):
        elem_of[r] = "a2"
    elem_of[64] = "L_a2b3"
    elem_of[65] = "L_a2b3"
    elem_of[113] = "L_b7a4"
    for r in range(117, 135):
        elem_of[r] = "a4"

    front_elems = {"a1", "a4", "L_b7a4", "L_a1b1"}
    back_elems = {"a2", "L_a2b3", "L_b2a2"}

    def elem_pair_weight(e1, e2):
        s = {e1, e2}
        if s == {"a1", "a4"}:
            return 0.85
        if "a1" in s and any(e.startswith("b") for e in s):
            return 0.84
        if "a4" in s and any(e.startswith("b") for e in s):
            return 0.84
        if "L_b7a4" in s and (("a1" in s) or ("a4" in s) or any(e.startswith("b") for e in s)):
            return 0.74
        if "a2" in s and any(e.startswith("b") for e in s):
            return 0.68  # Moderate weight: a2 has a ~1.5-turn insertion vs canonical plant profilin
        if "L_a2b3" in s and (("a2" in s) or any(e.startswith("b") for e in s)):
            return 0.66
        if "L_b2a2" in s and (("a2" in s) or any(e.startswith("b") for e in s)):
            return 0.65
        if "L_a1b1" in s or "L_b1b2" in s:
            return 0.60
        return 0.55

    all_modeled = sorted(cb.keys())
    for idx1, i in enumerate(all_modeled):
        e1 = elem_of[i]
        for j in all_modeled[idx1 + 1:]:
            if not valid(i, j):
                continue
            e2 = elem_of[j]
            if e1 == e2:
                continue
            if e1.startswith("b") and e2.startswith("b"):
                continue
            if (e1 in front_elems and e2 in back_elems) or (e2 in front_elems and e1 in back_elems):
                continue
            if e1.startswith("b") and e2 in front_elems and SHEET_INFO[i][2] != +1:
                continue
            if e2.startswith("b") and e1 in front_elems and SHEET_INFO[j][2] != +1:
                continue
            if e1.startswith("b") and e2 in back_elems and SHEET_INFO[i][2] != -1:
                continue
            if e2.startswith("b") and e1 in back_elems and SHEET_INFO[j][2] != -1:
                continue

            d_cb = dist(cb[i], cb[j])
            if d_cb > 11.8:
                continue
            v1 = unit(sub(cb[i], ca[i]))
            v2 = unit(sub(cb[j], ca[j]))
            ij = unit(sub(cb[j], cb[i]))
            f1 = dot(v1, ij)
            f2 = dot(v2, scale(ij, -1.0))
            if f1 < -0.30 or f2 < -0.30:
                continue

            d_eff = max(0.0, d_cb - 4.7)
            dist_score = math.exp(-(d_eff / 3.8) ** 2)
            face_score = 0.55 + 0.45 * max(0.0, 0.5 * (f1 + f2))
            ep_w = elem_pair_weight(e1, e2)
            chem = pair_chem_factor(i, j)
            val = ep_w * dist_score * face_score * (0.35 + 0.65 * chem)
            if val > 0.12:
                set_geo(i, j, val, f"geo_{e1}_{e2}_d{d_cb:.1f}")

    # -----------------------------------------------------------------------
    # Tier C: Canonical Profilin Core, Poly-Pro Pocket, BACK Core & Polar Pairs
    # -----------------------------------------------------------------------
    # Organized into explicit confidence tiers reflecting structural invariance
    # across eukaryotic profilins (1A0K, 1CQA, 1ACF, 1YPR, 1PFL):
    #   0.85-0.90 : Invariant FRONT hydrophobic core & poly-Proline pocket
    #   0.77-0.84 : Secondary FRONT core, top loop anchor F113, key polar/cation-pi pairs
    #   0.69-0.76 : BACK core (alpha2-sheet, F64/L65-sheet, L41/I45-sheet) & surface salt bridges
    #   0.58-0.68 : Secondary surface polar/turn contacts
    canonical_pairs = [
        # --- Invariant FRONT hydrophobic core & poly-Proline pocket ---
        (97, 125, 0.90, "core_I97_L125"),
        (10, 22, 0.89, "core_V10_L22"),
        (104, 129, 0.89, "core_L104_L129"),
        (104, 128, 0.88, "core_L104_Y128"),
        (95, 121, 0.88, "core_L95_V121"),
        (95, 122, 0.88, "core_L95_V122"),
        (6, 24, 0.88, "core_W6_V24"),
        (10, 125, 0.88, "a1a4_V10_L125"),
        (10, 104, 0.87, "core_V10_L104"),
        (14, 121, 0.87, "a1a4_I14_V121"),
        (14, 20, 0.87, "core_I14_C20"),
        (86, 122, 0.87, "core_V86_V122"),
        (6, 34, 0.86, "polyPro_W6_W34"),
        (9, 128, 0.86, "polyPro_Y9_Y128"),
        (104, 125, 0.86, "core_L104_L125"),
        (14, 113, 0.85, "core_I14_F113"),
        # --- Secondary FRONT core & helix-helix interface ---
        (6, 104, 0.84, "core_W6_L104"),
        (10, 24, 0.84, "core_V10_V24"),
        (9, 125, 0.84, "core_Y9_L125"),
        (6, 128, 0.83, "polyPro_W6_Y128"),
        (97, 129, 0.83, "core_I97_L129"),
        (10, 128, 0.83, "a1a4_V10_Y128"),
        (95, 118, 0.81, "core_L95_L118"),
        (14, 110, 0.82, "core_I14_V110"),
        (79, 122, 0.82, "core_I79_V122"),
        (9, 124, 0.81, "a1a4_Y9_K124"),
        (13, 121, 0.81, "a1a4_Q13_V121"),
        (106, 125, 0.81, "core_A106_L125"),
        (108, 121, 0.81, "core_A108_V121"),
        (95, 125, 0.81, "core_L95_L125"),
        (14, 22, 0.81, "core_I14_L22"),
        (14, 118, 0.80, "a1a4_I14_L118"),
        (110, 118, 0.80, "core_V110_L118"),
        (6, 129, 0.80, "core_W6_L129"),
        (9, 104, 0.80, "core_Y9_L104"),
        (9, 24, 0.79, "core_Y9_V24"),
        (10, 106, 0.79, "core_V10_A106"),
        (86, 118, 0.79, "core_V86_L118"),
        (97, 122, 0.79, "core_I97_V122"),
        (24, 128, 0.79, "core_V24_Y128"),
        (34, 128, 0.75, "polyPro_W34_Y128"),
        (13, 124, 0.78, "a1a4_Q13_K124"),
        (13, 125, 0.78, "a1a4_Q13_L125"),
        (13, 20, 0.78, "core_Q13_C20"),
        (14, 108, 0.78, "core_I14_A108"),
        (99, 129, 0.78, "core_A99_L129"),
        (18, 113, 0.78, "loop_V18_F113"),
        (113, 121, 0.77, "loop_F113_V121"),
        (20, 113, 0.76, "loop_C20_F113"),
        (86, 125, 0.77, "core_V86_L125"),
        (22, 125, 0.77, "core_L22_L125"),
        (9, 34, 0.76, "polyPro_Y9_W34"),
        (10, 121, 0.75, "a1a4_V10_V121"),
        (10, 36, 0.74, "a1b2_V10_K36"),
        (20, 121, 0.74, "core_C20_V121"),
        (79, 125, 0.74, "core_I79_L125"),
        (108, 118, 0.74, "core_A108_L118"),
        (79, 118, 0.73, "core_I79_L118"),
        (14, 122, 0.72, "a1a4_I14_V122"),
        (95, 113, 0.72, "loop_L95_F113"),
        (13, 108, 0.72, "core_Q13_A108"),
        # --- High-confidence surface salt bridges, H-bonds & polar contacts ---
        (11, 36, 0.77, "sb_D11_K36"),
        (21, 38, 0.76, "sb_R21_E38"),
        (7, 34, 0.76, "pol_Q7_W34"),
        (12, 124, 0.73, "pol_N12_K124"),
        (110, 117, 0.73, "cap_V110_Q117"),
        (7, 36, 0.71, "pol_Q7_K36"),
        (12, 120, 0.69, "pol_N12_N120"),
        (17, 113, 0.69, "pol_H17_F113"),
        (95, 117, 0.69, "pol_L95_Q117"),
        (95, 119, 0.69, "pol_L95_N119"),
        (17, 110, 0.68, "pol_H17_V110"),
        (86, 119, 0.67, "pol_V86_N119"),
        (87, 119, 0.66, "pol_R87_N119"),
        (104, 132, 0.67, "cCap_L104_N132"),
        (6, 132, 0.65, "cCap_W6_N132"),
        (58, 76, 0.66, "pol_R58_Y76"),
        (58, 80, 0.65, "pol_R58_Q80"),
        (55, 87, 0.65, "sb_D55_R87"),
        (49, 21, 0.64, "sb_E49_R21"),
        (66, 75, 0.65, "sb_E66_K75"),
        (74, 87, 0.65, "sb_E74_R87"),
        (30, 36, 0.62, "sb_D30_K36"),
        # --- BACK core: alpha2-sheet, F64/L65-sheet, L41/I45-sheet ---
        (50, 105, 0.76, "back_L50_L105"),
        (53, 96, 0.75, "back_I53_C96"),
        (53, 98, 0.75, "back_I53_V98"),
        (57, 85, 0.74, "back_I57_L85"),
        (50, 98, 0.74, "back_L50_V98"),
        (50, 103, 0.74, "back_L50_C103"),
        (53, 105, 0.74, "back_I53_L105"),
        (57, 96, 0.73, "back_I57_C96"),
        (50, 25, 0.73, "back_L50_I25"),
        (57, 78, 0.73, "back_I57_C78"),
        (64, 78, 0.74, "back_F64_C78"),
        (64, 76, 0.74, "back_F64_Y76"),
        (64, 85, 0.73, "back_F64_L85"),
        (64, 71, 0.72, "back_F64_L71"),
        (57, 64, 0.73, "back_I57_F64"),
        (53, 64, 0.73, "back_I53_F64"),
        (45, 25, 0.73, "back_I45_I25"),
        (45, 105, 0.73, "back_I45_L105"),
        (45, 37, 0.72, "back_I45_F37"),
        (45, 33, 0.71, "back_I45_V33"),
        (54, 98, 0.71, "back_A54_V98"),
        (65, 76, 0.72, "back_L65_Y76"),
        (65, 78, 0.72, "back_L65_C78"),
        (65, 71, 0.71, "back_L65_L71"),
        (65, 85, 0.71, "back_L65_L85"),
        (57, 65, 0.71, "back_I57_L65"),
        (57, 69, 0.71, "back_I57_I69"),
        (64, 96, 0.71, "back_F64_C96"),
        (64, 98, 0.70, "back_F64_V98"),
        (45, 103, 0.70, "back_I45_C103"),
        (41, 25, 0.71, "back_L41_I25"),
        (41, 33, 0.70, "back_L41_V33"),
        (41, 50, 0.71, "back_L41_L50"),
        (41, 105, 0.70, "back_L41_L105"),
        (53, 85, 0.70, "back_I53_L85"),
        (50, 23, 0.69, "back_L50_A23"),
        # --- Turn & C-terminal contacts ---
        (28, 34, 0.66, "turn_L28_W34"),
        (28, 104, 0.65, "turn_L28_L104"),
        (28, 103, 0.64, "turn_L28_C103"),
        (80, 100, 0.62, "pol_Q80_T100"),
        (104, 134, 0.62, "cTerm_L104_Y134"),
        (6, 134, 0.61, "cTerm_W6_Y134"),
        (101, 25, 0.59, "turn_N101_I25"),
    ]
    for i, j, base, tag in canonical_pairs:
        chem = pair_chem_factor(i, j)
        val = base * (0.45 + 0.55 * chem)
        set_cur(i, j, val, tag)

    # -----------------------------------------------------------------------
    # Combine curated structural scores and 3D geometric scores cleanly
    # -----------------------------------------------------------------------
    # If both curated and geometric models support a pair, take the curated score
    # plus a modest geometric corroboration bonus (never penalizing a conserved
    # pair for small rigid-helix tilt differences).
    all_pairs = set(cur_scores.keys()) | set(geo_scores.keys())
    combined = {}
    for pair in all_pairs:
        cs = cur_scores.get(pair, 0.0)
        gs = geo_scores.get(pair, 0.0)
        if cs > 0.0:
            combined[pair] = cs + 0.06 * gs
        else:
            combined[pair] = 0.85 * gs

    # Sort descending and select top N_PAIRS
    ranked = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    assert len(ranked) >= N_PAIRS, f"Only generated {len(ranked)} pairs, need {N_PAIRS}"
    ranked = ranked[:N_PAIRS]

    max_s = ranked[0][1]
    min_s = ranked[-1][1]
    out = []
    for rank_idx, ((i, j), raw_s) in enumerate(ranked):
        if max_s > min_s:
            norm_s = 0.100 + 0.890 * (raw_s - min_s) / (max_s - min_s)
        else:
            norm_s = 0.500
        norm_s = max(0.050, min(0.995, norm_s - rank_idx * 1e-6))
        out.append((i, j, norm_s, reasons.get((i, j), "")))
    return out


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = generate_contacts()
    with open(out_path, "w") as f:
        for i, j, s, _ in contacts:
            f.write(f"{i} {j} {s:.4f}\n")
    print(f"Wrote {len(contacts)} contacts to {out_path}")

    for cut_name, k in [("L/5", L // 5), ("L/2", L // 2), ("L", L), ("All", len(contacts))]:
        sub_c = contacts[:k]
        lr = sum(1 for i, j, _, _ in sub_c if (j - i) >= 24)
        pol = sum(1 for i, j, _, _ in sub_c if (SEQ[i - 1] in POLAR or SEQ[j - 1] in POLAR))
        gly = sum(1 for i, j, _, _ in sub_c if (SEQ[i - 1] == "G" or SEQ[j - 1] == "G"))
        print(f"  Top {cut_name:3s} ({k:3d}): LR(|i-j|>=24)={lr:3d} ({100*lr/k:4.1f}%), polar_any={pol:3d} ({100*pol/k:4.1f}%), Gly={gly}")

    print("\nTop 45 ranked pairs:")
    for idx, (i, j, s, r) in enumerate(contacts[:45], 1):
        print(f"  {idx:3d}. {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]} (sep={j-i:3d})  score={s:.4f}  [{r}]")


if __name__ == "__main__":
    main()
