#!/usr/bin/env python3
"""
Sequence-only residue-contact predictor for protein_116a9d (L = 248, N = 471).

Approach:
1. Internal repeat detection & alignment:
   Self-comparison of the 248-aa sequence reveals a clear internal tandem duplication
   of an ~95-100 residue alpha+beta domain:
     - Domain 1 (residues 1-104):
         alpha0A (4-22) - loop (23-32, with M26/W31 core plug) -
         3-stranded antiparallel beta-meander [beta1A (33-40) - turn (41-43, GKG) -
         beta2A (44-55) - turn (56-58, GLG) - beta3A (59-64)] -
         buried central helix alpha1A (71-87) - conserved PPSPE N-cap turn (88-92) -
         amphipathic C-helix alpha2A (91-104).
     - Middle helical connector (residues 105-156):
         antiparallel amphipathic helical hairpin [alphaM1 (110-126) - turn (127-133) -
         alphaM2 (134-149)] at the inter-domain junction.
     - Domain 2 (residues 157-248):
         alpha0B (157-180) - turn (181-182) -
         3-stranded antiparallel beta-meander [beta1B (183-188) - turn (189-191, NKD) -
         beta2B (192-201) - turn (202-205, KKDE) - beta3B (206-212)] -
         buried central helix alpha1B (214-230) - conserved PPSPE N-cap turn (231-235) -
         amphipathic C-helix alpha2B (234-248).

2. Burial & strand/helix register from joint repeat periodicity:
   - Alternating i,i+2 hydrophobicity across both repeats fixes the buried vs solvent
     faces of beta1-beta2-beta3 and the exact antiparallel hairpin registers
     (Domain 1: b1A-b2A i+j=85, b2A-b3A i+j=113; Domain 2: b1B-b2B i+j=380, b2B-b3B i+j=406).
   - Helical wheel periodicity fixes the buried faces of alpha0, alpha1, alpha2,
     alphaM1, and alphaM2, corroborated by a coevolved buried H-bond pair (Y198-H224 in
     Domain 2 replacing F52-A81 in Domain 1), conserved C170-C192 core packing, and
     conserved K42-E71 / K190-E214 turn-to-helix N-cap salt bridges.

3. 3D coarse-grained packing, physico-chemical scoring (hydrophobic core, cross-beta
   polar ladders, surface/cap salt bridges, Cys/His pairs), homologous-repeat consistency
   boosting, and per-residue contact valency regularization to rank the top 471 contacts.
"""

import math
import os
from collections import Counter

PROTEIN_ID = "protein_116a9d"
SEQ = (
    "DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVS"
    "EVLDSKFLSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMD"
    "GTKKSVLKNPDSQSQDKDRLEAGFQELHDCFRSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILG"
    "TVKEPLIGKLLFAHYLAAVDPPSPEARKEVIDALVSLS"
)
L = len(SEQ)
N_CONTACTS = 471  # round(1.9 * L)


def norm(v):
    m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / m, v[1] / m, v[2] / m) if m > 1e-9 else (0.0, 0.0, 0.0)


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# Effective side-chain centroid reach from C-alpha (Angstroms)
SC_REACH = {
    "G": 0.00, "A": 1.55, "S": 2.15, "T": 2.25, "P": 2.00, "C": 2.45, "V": 2.45,
    "D": 2.80, "N": 2.75, "I": 2.95, "L": 3.05, "M": 3.30, "E": 3.35, "Q": 3.30,
    "H": 3.30, "F": 3.60, "Y": 3.85, "W": 4.00, "K": 3.80, "R": 4.15,
}

# Side-chain contact propensity weight (Gly excluded; Ala/Ser/Thr down-weighted; bulky favored)
AA_WEIGHT = {
    "G": -99.0,
    "A": -0.52, "S": -0.38, "T": -0.28, "P": -0.26,
    "C":  0.30, "V":  0.26, "D":  0.15, "N":  0.10,
    "E":  0.26, "Q":  0.22, "K":  0.26, "R":  0.32, "H":  0.26,
    "M":  0.36, "I":  0.42, "L":  0.44, "F":  0.52, "Y":  0.48, "W":  0.56,
}

HYDRO_CORE = set("LIVMFYWC")
ALIPH_PURE = set("LIVMFAC")
POS = set("KRH")
POS_STRONG = set("KR")
NEG = set("DE")
NEUTRAL_POLAR = set("QNSTY")


def build_model():
    # Homologous residue correspondence between Repeat 1 (1..104) and Repeat 2 (157..248)
    homolog_map = {}

    def map_range(s1, e1, s2):
        for k in range(e1 - s1 + 1):
            r1, r2 = s1 + k, s2 + k
            homolog_map[r1] = r2
            homolog_map[r2] = r1

    map_range(4, 22, 159)
    for r1, r2 in [(34, 183), (35, 184), (36, 185), (37, 186), (38, 187), (39, 188), (42, 190)]:
        homolog_map[r1] = r2
        homolog_map[r2] = r1
    map_range(46, 55, 192)
    map_range(59, 64, 206)
    map_range(69, 104, 212)

    elem_id = {}
    elem_type = {}

    def mark_elem(s, e, eid, etype):
        for r in range(s, e + 1):
            elem_id[r] = eid
            elem_type[r] = etype

    # Secondary structure assignment
    mark_elem(1,   3, "D1_N0", "L")
    mark_elem(4,  22, "D1_a0", "H")
    mark_elem(23, 32, "D1_L0", "L")
    mark_elem(33, 40, "D1_b1", "E")
    mark_elem(41, 43, "D1_t1", "T")
    mark_elem(44, 55, "D1_b2", "E")
    mark_elem(56, 58, "D1_t2", "T")
    mark_elem(59, 64, "D1_b3", "E")
    mark_elem(65, 70, "D1_L3", "L")
    mark_elem(71, 87, "D1_a1", "H")
    mark_elem(88, 90, "D1_cap", "T")
    mark_elem(91, 104, "D1_a2", "H")

    mark_elem(105, 109, "M_L0", "L")
    mark_elem(110, 126, "M_a1", "H")
    mark_elem(127, 133, "M_t1", "L")
    mark_elem(134, 149, "M_a2", "H")
    mark_elem(150, 156, "M_L2", "L")

    mark_elem(157, 180, "D2_a0", "H")
    mark_elem(181, 182, "D2_L0", "T")
    mark_elem(183, 188, "D2_b1", "E")
    mark_elem(189, 191, "D2_t1", "T")
    mark_elem(192, 201, "D2_b2", "E")
    mark_elem(202, 205, "D2_t2", "T")
    mark_elem(206, 212, "D2_b3", "E")
    mark_elem(213, 213, "D2_L3", "T")
    mark_elem(214, 230, "D2_a1", "H")
    mark_elem(231, 233, "D2_cap", "T")
    mark_elem(234, 248, "D2_a2", "H")

    ca = {}
    uvec = {}

    def place_strand_curved(res_list, origin, x0, y_base, z_start, z_dir, core_mod2, inward_tilt=0.0):
        for idx, r in enumerate(res_list):
            z = z_start + z_dir * idx * 3.22
            is_core = (r % 2 == core_mod2)
            y = y_base + (0.45 if is_core else -0.45)
            ca[r] = add(origin, (x0, y, z))
            if is_core:
                uvec[r] = norm((inward_tilt, 1.0, 0.0))
            else:
                uvec[r] = norm((-0.5 * inward_tilt, -1.0, 0.0))

    def place_helix_z(s, e, p_start, p_end, t0_deg):
        diff = sub(p_end, p_start)
        ax = norm(diff)
        t0 = math.radians(t0_deg)
        raw_e1 = (math.cos(t0), math.sin(t0), 0.0)
        if abs(dot(raw_e1, ax)) > 0.95:
            raw_e1 = (0.0, math.sin(t0), math.cos(t0))
        e1 = norm(sub(raw_e1, scale(ax, dot(raw_e1, ax))))
        e2 = norm((
            ax[1] * e1[2] - ax[2] * e1[1],
            ax[2] * e1[0] - ax[0] * e1[2],
            ax[0] * e1[1] - ax[1] * e1[0],
        ))
        step = 1.50
        for k, r in enumerate(range(s, e + 1)):
            ang = math.radians(100.0 * k)
            radial = add(scale(e1, math.cos(ang)), scale(e2, math.sin(ang)))
            center = add(p_start, scale(ax, step * k))
            ca[r] = add(center, scale(radial, 2.30))
            uvec[r] = norm(add(radial, scale(ax, -0.18)))

    def place_loop_arc(res_list, p_from, p_to, bulge_vec):
        n = len(res_list)
        for idx, r in enumerate(res_list):
            t = (idx + 1.0) / (n + 1.0)
            arc = math.sin(math.pi * t)
            base = add(scale(p_from, 1.0 - t), scale(p_to, t))
            ca[r] = add(base, scale(bulge_vec, arc))
            if SEQ[r - 1] in HYDRO_CORE:
                uvec[r] = norm(scale(bulge_vec, -1.0)) if dist(bulge_vec, (0.0, 0.0, 0.0)) > 0.1 else (0.0, 1.0, 0.0)
            else:
                uvec[r] = norm(bulge_vec) if dist(bulge_vec, (0.0, 0.0, 0.0)) > 0.1 else (0.0, -1.0, 0.0)

    # ---------------- DOMAIN 1 (1..104) ----------------
    O1 = (0.0, 0.0, 0.0)
    place_strand_curved(list(range(33, 41)), O1, x0=-4.6, y_base=0.85, z_start=6.44,  z_dir=+1.0, core_mod2=1, inward_tilt=+0.22)
    place_strand_curved(list(range(44, 56)), O1, x0=0.0,  y_base=0.00, z_start=32.20, z_dir=-1.0, core_mod2=0, inward_tilt=0.0)
    place_strand_curved(list(range(59, 65)), O1, x0=+4.6, y_base=0.85, z_start=0.00,  z_dir=+1.0, core_mod2=1, inward_tilt=-0.22)

    place_helix_z(71, 87, (0.6, 9.2, 25.0), (-0.2, 9.2, 1.0), t0_deg=218.0)
    place_helix_z(4,  22, (-8.4, 7.2, 31.5), (-7.8, 7.0, 4.5), t0_deg=355.0)
    place_helix_z(91, 104, (8.8, 8.8, 2.0), (8.4, 8.4, 21.5), t0_deg=155.0)

    # Polar N-cap / helix-end snorkeling for E71 and D74
    uvec[71] = norm((-0.35, -0.35, 0.87))
    uvec[74] = norm((0.25, -0.30, 0.92))

    place_loop_arc([1, 2, 3], (-10.0, 9.0, 36.0), ca[4], (-1.2, 1.5, 1.5))
    place_loop_arc(list(range(23, 33)), ca[22], ca[33], (-1.8, 2.5, -2.5))
    ca[26] = (-7.6, 5.0, 5.2)
    uvec[26] = norm((0.55, -0.55, 0.35))
    ca[31] = (-3.4, 5.0, 3.2)
    uvec[31] = norm((0.45, -0.75, 0.35))

    place_loop_arc([41, 42, 43], ca[40], ca[44], (-1.5, 1.2, 2.6))
    ca[42] = (-2.2, 4.2, 31.2)
    uvec[42] = norm((0.35, 0.72, -0.60))  # K42 reaches toward E71 N-cap

    place_loop_arc([56, 57, 58], ca[55], ca[59], (2.2, 0.5, -2.8))
    place_loop_arc([65, 66, 67, 68, 69, 70], ca[64], ca[71], (2.8, 1.8, 2.2))
    ca[68] = (3.4, 5.0, 19.8)
    uvec[68] = norm((-0.35, -0.82, -0.15))
    ca[69] = (1.8, 5.6, 23.5)
    uvec[69] = norm((-0.20, -0.88, -0.15))
    place_loop_arc([88, 89, 90], ca[87], ca[91], (1.5, 1.8, -2.2))

    # ---------------- DOMAIN 2 (157..248) ----------------
    O2 = (23.2, 0.0, 0.0)
    place_strand_curved(list(range(183, 189)), O2, x0=-4.6, y_base=0.85, z_start=9.66,  z_dir=+1.0, core_mod2=0, inward_tilt=+0.22)
    place_strand_curved(list(range(192, 202)), O2, x0=0.0,  y_base=0.00, z_start=25.76, z_dir=-1.0, core_mod2=0, inward_tilt=0.0)
    place_strand_curved(list(range(206, 213)), O2, x0=+4.6, y_base=0.85, z_start=0.00,  z_dir=+1.0, core_mod2=0, inward_tilt=-0.22)

    place_helix_z(214, 230, add(O2, (0.6, 9.2, 24.5)), add(O2, (-0.2, 9.2, 0.5)), t0_deg=218.0)
    place_helix_z(157, 180, add(O2, (-8.2, 7.2, 43.2)), add(O2, (-7.6, 6.8, 8.7)), t0_deg=195.0)
    place_helix_z(234, 248, add(O2, (8.8, 8.8, 1.5)), add(O2, (8.4, 8.4, 22.5)), t0_deg=285.0)

    # Polar N-cap snorkeling for E214 (homolog of E71)
    uvec[214] = norm((-0.35, -0.35, 0.87))

    place_loop_arc([181, 182], ca[180], ca[183], (-2.0, -1.2, -1.5))
    place_loop_arc([189, 190, 191], ca[188], ca[192], (-1.5, 1.2, 2.6))
    ca[190] = add(O2, (-2.2, 4.2, 28.2))
    uvec[190] = norm((0.35, 0.72, -0.60))  # K190 reaches toward E214 N-cap

    place_loop_arc([202, 203, 204, 205], ca[201], ca[206], (2.2, -1.0, -3.0))
    ca[205] = add(O2, (4.2, 2.4, -2.0))
    uvec[205] = norm((0.55, 0.75, 0.25))
    ca[213] = add(O2, (3.2, 5.0, 22.8))
    uvec[213] = norm((0.4, 0.8, 0.3))
    place_loop_arc([231, 232, 233], ca[230], ca[234], (1.5, 1.8, -2.2))

    # ---------------- MIDDLE HELICAL CONNECTOR (105..156) ----------------
    place_helix_z(110, 126, (7.8,  15.0, 23.5), (8.2,  15.0, 49.0), t0_deg=65.0)
    place_helix_z(134, 149, (17.2, 15.0, 47.0), (16.8, 15.0, 24.5), t0_deg=305.0)
    place_loop_arc([105, 106, 107, 108, 109], ca[104], ca[110], (1.5, 2.0, 1.0))
    place_loop_arc([127, 128, 129, 130, 131, 132, 133], ca[126], ca[134], (0.0, 2.0, 3.2))
    ca[130] = (12.5, 13.8, 49.5)
    uvec[130] = norm((0.0, -0.25, -0.95))
    place_loop_arc(list(range(150, 157)), ca[149], ca[157], (1.8, 2.2, 1.5))

    return ca, uvec, elem_id, elem_type, homolog_map


def predict_contacts():
    ca, uvec, elem_id, elem_type, homolog_map = build_model()
    raw_scores = {}

    for i in range(1, L + 1):
        if SEQ[i - 1] == "G":
            continue
        for j in range(i + 6, L + 1):
            if SEQ[j - 1] == "G":
                continue
            # Exclude intra-element pairs along the same continuous helix or strand
            if elem_id[i] == elem_id[j] and elem_type[i] in ("H", "E"):
                continue

            mod_i = 1 if i <= 104 else (2 if i <= 156 else 3)
            mod_j = 1 if j <= 104 else (2 if j <= 156 else 3)

            ai, aj = SEQ[i - 1], SEQ[j - 1]
            pi, pj = ca[i], ca[j]
            ui, uj = uvec[i], uvec[j]
            cbi = add(pi, scale(ui, 1.53))
            cbj = add(pj, scale(uj, 1.53))
            tipi = add(pi, scale(ui, SC_REACH[ai]))
            tipj = add(pj, scale(uj, SC_REACH[aj]))

            d_ca = dist(pi, pj)
            d_cb = dist(cbi, cbj)
            d_tip = dist(tipi, tipj)

            is_beta_pair = (elem_type[i] == "E" and elem_type[j] == "E" and mod_i == mod_j)
            is_salt = ((ai in POS and aj in NEG) or (ai in NEG and aj in POS))
            is_like_charge = ((ai in NEG and aj in NEG) or (ai in POS_STRONG and aj in POS_STRONG))
            if is_like_charge:
                continue

            u_ij = norm(sub(pj, pi))
            ci = dot(ui, u_ij)
            cj = dot(uj, scale(u_ij, -1.0))
            u_dot = dot(ui, uj)

            if is_beta_pair:
                # Only same-face cross-strand pairs touch; opposite-face side chains point 180 deg apart
                if u_dot < 0.45:
                    continue
                is_core_sheet = (ui[1] > 0.4 and uj[1] > 0.4)
                if d_ca <= 5.8:
                    geom = 3.22 - 0.40 * abs(d_cb - 4.7)
                elif is_core_sheet and d_ca <= 8.4 and (ai in HYDRO_CORE and aj in HYDRO_CORE) and (SC_REACH[ai] + SC_REACH[aj] >= 6.0):
                    geom = 1.55 - 0.30 * abs(d_cb - 7.8)
                elif (not is_core_sheet) and d_ca <= 8.4 and (is_salt or (ai in (NEUTRAL_POLAR | POS | NEG) and aj in (NEUTRAL_POLAR | POS | NEG))):
                    geom = (2.55 if is_salt else 1.40) - 0.25 * abs(d_cb - 7.8)
                else:
                    continue
            else:
                max_cb = 11.4 if is_salt else 10.8
                max_tip = 9.6 if is_salt else 9.0
                if d_cb > max_cb or d_tip > max_tip:
                    continue
                min_ci = -0.25 if is_salt else -0.18
                min_sum = 0.05 if is_salt else 0.14
                if ci < min_ci or cj < min_ci or (ci + cj) < min_sum:
                    continue

                clash_pen = 1.65 * max(0.0, 3.85 - d_cb)
                cb_opt = 5.6 if is_salt else 5.1
                cb_pen = (0.31 if is_salt else 0.43) * max(0.0, d_cb - cb_opt)
                tip_pen = (0.33 if is_salt else 0.45) * max(0.0, d_tip - 2.9)
                orient_bonus = 0.48 * (ci + cj - 0.55)
                geom = 3.50 - clash_pen - cb_pen - tip_pen + orient_bonus

            # Physico-chemical scoring
            chem = AA_WEIGHT[ai] + AA_WEIGHT[aj]
            if ai == "C" and aj == "C":
                chem += 1.65
            elif (ai == "Y" and aj == "H") or (ai == "H" and aj == "Y"):
                chem += 1.25
            elif is_salt:
                chem += 1.08 if ((ai in POS_STRONG and aj in NEG) or (aj in POS_STRONG and ai in NEG)) else 0.82
            elif ai in HYDRO_CORE and aj in HYDRO_CORE:
                chem += 0.68
            elif (ai in HYDRO_CORE and aj == "A") or (aj in HYDRO_CORE and ai == "A"):
                chem += 0.20
            elif (ai in "YW" and aj in POS_STRONG) or (aj in "YW" and ai in POS_STRONG):
                chem += 0.58  # Tyr/Trp cation-pi
            elif is_beta_pair and ((ai == "F" and aj in POS_STRONG) or (aj == "F" and ai in POS_STRONG)):
                chem += 0.35
            elif (ai in "YW" and aj in "DEQNHST") or (aj in "YW" and ai in "DEQNHST"):
                chem += 0.35
            elif ai in (NEUTRAL_POLAR | POS | NEG) and aj in (NEUTRAL_POLAR | POS | NEG):
                chem += 0.40 if is_beta_pair else 0.25
            elif (ai in ALIPH_PURE and aj in "KRDE") or (aj in ALIPH_PURE and ai in "KRDE"):
                if is_beta_pair:
                    chem += 0.10
                else:
                    chem -= 2.35  # penalize burying uncompensated charge against pure aliphatic
            elif (ai in ALIPH_PURE and aj in "QN") or (aj in ALIPH_PURE and ai in "QN"):
                if not is_beta_pair:
                    chem -= 0.70  # mild desolvation penalty for amide against pure aliphatic

            if ai in "AST" and aj in "AST":
                chem -= 0.55

            # Loop flexibility discount (except core hydrophobic plugs)
            anchored_loops = {26, 31, 68, 69, 130}
            semi_anchored_turns = {42, 190, 205}
            loop_pen = 0.0
            if elem_type[i] in ("L", "T") and i not in anchored_loops:
                loop_pen -= 0.30 if i in semi_anchored_turns else 0.50
            if elem_type[j] in ("L", "T") and j not in anchored_loops:
                loop_pen -= 0.30 if j in semi_anchored_turns else 0.50

            # Inter-module orientation uncertainty discount
            mod_adj = 0.0
            if mod_i != mod_j:
                mod_adj = -0.52 if abs(mod_i - mod_j) == 1 else -1.35

            # Sequence separation prior (~75% of native contacts have |i - j| >= 24)
            sep = j - i
            if sep >= 24:
                sep_adj = 0.65
            elif sep >= 12:
                sep_adj = 0.12
            else:
                sep_adj = -0.08

            tot = geom + chem + loop_pen + mod_adj + sep_adj
            if tot > -3.0:
                raw_scores[(i, j)] = tot

    # Boost contacts conserved across homologous Repeat 1 and Repeat 2 positions
    boosted = {}
    for (i, j), sc in raw_scores.items():
        bonus = 0.0
        if i in homolog_map and j in homolog_map:
            hi, hj = homolog_map[i], homolog_map[j]
            p2 = (min(hi, hj), max(hi, hj))
            if p2 != (i, j) and p2 in raw_scores and raw_scores[p2] > 1.2:
                bonus = min(0.85, 0.17 * raw_scores[p2])
        boosted[(i, j)] = sc + bonus

    # Greedy per-residue valency regularization to avoid second-shell hub crowding
    deg = Counter()
    remaining = dict(boosted)
    ranked = []
    while len(ranked) < N_CONTACTS and remaining:
        best_pair = None
        best_eff = -1e9
        for p, sc in remaining.items():
            i, j = p
            di, dj = deg[i], deg[j]
            pen_i = 0.0 if di < 3 else (0.26 * (di - 2) if di < 6 else 0.78 + 0.50 * (di - 5))
            pen_j = 0.0 if dj < 3 else (0.26 * (dj - 2) if dj < 6 else 0.78 + 0.50 * (dj - 5))
            eff = sc - pen_i - pen_j
            if eff > best_eff:
                best_eff = eff
                best_pair = p
        if best_pair is None:
            break
        ranked.append((best_eff, best_pair[0], best_pair[1]))
        deg[best_pair[0]] += 1
        deg[best_pair[1]] += 1
        del remaining[best_pair]

    # Map heuristic rank scores smoothly onto a positive monotonic scale [0.0500, 0.9900]
    s_max = ranked[0][0]
    s_min = ranked[-1][0]
    span = max(1e-6, s_max - s_min)
    formatted = []
    for idx, (raw_s, i, j) in enumerate(ranked):
        norm_s = 0.05 + 0.94 * ((raw_s - s_min) / span)
        # Enforce strict monotonic non-increasing heuristic rank score
        if formatted and norm_s > formatted[-1][2]:
            norm_s = formatted[-1][2]
        formatted.append((i, j, norm_s, raw_s))
    return formatted


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = predict_contacts()
    assert len(contacts) == N_CONTACTS, f"Expected {N_CONTACTS} contacts, got {len(contacts)}"

    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, sc, _ in contacts:
            assert 1 <= i < j <= L and (j - i) >= 6
            fh.write(f"{i} {j} {sc:.4f}\n")

    print(f"Wrote {len(contacts)} ranked contacts to {out_path}")


if __name__ == "__main__":
    main()
