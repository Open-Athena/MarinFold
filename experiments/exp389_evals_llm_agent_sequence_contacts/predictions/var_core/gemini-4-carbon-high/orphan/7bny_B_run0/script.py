#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_36765b (L = 140, N = 266 pairs).

Approach (sequence-only):
1. Self-similarity & motif analysis identifies an internal tandem duplication of two
   homologous beta-alpha-beta-beta (SHS2 / GyrI-like) modules:
   - Module 1 (1-56): N-strap (1-11), beta1 (12-21), alpha1 (24-31), beta2 (33-44), beta3 (49-56)
   - Linker (57-83): coil/cap (57-69) + amphipathic linker helix alphaL (70-81) + turn (82-83)
   - Module 2 (84-140): beta4 (84-96), loop (97-100), alpha2 (101-115), beta5 (117-125), beta6 (128-139)
   Both modules conserve active-site Histidines on beta1/beta4 and an E-T-H motif on beta2/beta5.
2. Primary 3D topology: 6-stranded all-antiparallel curved beta-sheet
   beta2(UP) - beta3(DN) - beta1(UP) - beta4(DN) - beta6(UP) - beta5(DN)
   with alpha1, alphaL, and alpha2 packed across the convex hydrophobic face and a catalytic/metal
   cleft on the concave face.
3. Combines antiparallel beta-ladder registers, 3D side-chain-oriented helix-sheet core packing
   across an ensemble of sheet curvature/register micro-states, concave active-site pairs,
   low-weight hedging for an alternative VOC-like meander/barrel topology, and degree regularization.
4. Outputs heuristic rank scores (normalized to (0, 1], strictly decreasing), NOT calibrated probabilities.
"""

import math
from collections import Counter
from pathlib import Path

SEQ = (
    "PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYP"
    "SMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHV"
    "FETHYAGYFSDLLIHDVETN"
)
L = len(SEQ)
N_RETURN = 266

# Effective side-chain centroid extension from C-alpha (Angstroms) and contact radius
SC_EXT = {
    "G": 0.00, "A": 1.53, "S": 1.85, "T": 1.95, "P": 1.85, "C": 2.10, "V": 2.10,
    "D": 2.35, "N": 2.40, "I": 2.50, "L": 2.60, "H": 2.65, "M": 2.80,
    "E": 2.75, "Q": 2.80, "F": 2.95, "Y": 3.10, "K": 3.00, "R": 3.25, "W": 3.35,
}
SC_RAD = {
    "G": 0.00, "A": 1.58, "S": 1.68, "T": 1.78, "P": 1.78, "C": 1.98, "V": 2.08,
    "D": 1.95, "N": 1.95, "I": 2.24, "L": 2.26, "H": 2.20, "M": 2.30,
    "E": 2.10, "Q": 2.10, "F": 2.46, "Y": 2.48, "K": 2.12, "R": 2.28, "W": 2.68,
}
# Empirical side-chain contact propensity (Gly=0; Ala/Ser/Thr low; bulky aromatics/aliphatics/charged high)
AA_PRIOR = {
    "G": 0.00, "A": 0.26, "S": 0.32, "T": 0.42, "P": 0.38, "C": 0.88,
    "D": 0.76, "N": 0.68, "V": 0.94, "I": 1.08, "L": 1.10, "M": 1.08,
    "H": 0.96, "E": 0.86, "Q": 0.84, "K": 0.78, "R": 0.90,
    "F": 1.18, "Y": 1.14, "W": 1.22,
}

HYD_CORE = set("FILMVWCY")
PURE_NONPOLAR = set("FILMVWC")
POS_CHG = set("KRH")
NEG_CHG = set("DE")
HARD_CHG = set("KRDE")
STRAND_ENDS = {12, 21, 33, 44, 49, 56, 84, 94, 95, 117, 125, 128, 136, 137, 138}


def vec_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_norm(a):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 1.0)


def dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def chem_compatibility(ci, cj, is_core):
    """Side-chain physicochemical pairing factor for core vs concave/polar environments."""
    chem = AA_PRIOR[ci] * AA_PRIOR[cj]
    if (ci in POS_CHG and cj in POS_CHG) and not (ci == "H" and cj == "H"):
        return chem * 0.22
    if ci == "H" and cj == "H":
        return chem * (0.85 if not is_core else 0.55)
    if ci in NEG_CHG and cj in NEG_CHG:
        return chem * (0.76 if not is_core else 0.20)

    if is_core:
        if ci in HYD_CORE and cj in HYD_CORE:
            chem *= 1.40
        elif (ci in POS_CHG and cj in NEG_CHG) or (ci in NEG_CHG and cj in POS_CHG):
            chem *= 1.28
        elif (ci == "H" and cj in "YWC") or (cj == "H" and ci in "YWC"):
            chem *= 1.15
        elif (ci in PURE_NONPOLAR and cj in HARD_CHG) or (cj in PURE_NONPOLAR and ci in HARD_CHG):
            chem *= 0.24
        elif (ci == "Y" and cj in "KR") or (cj == "Y" and ci in "KR"):
            chem *= 0.65
    else:
        if (ci in POS_CHG and cj in NEG_CHG) or (ci in NEG_CHG and cj in POS_CHG):
            chem *= 1.62
        elif ci in HYD_CORE and cj in HYD_CORE:
            chem *= 1.26
        elif (ci == "H" and cj in "YWQNST") or (cj == "H" and ci in "YWQNST"):
            chem *= 1.28
        elif ci in "QNSTYW" and cj in "QNSTYWEDR":
            chem *= 1.18
        elif (ci in PURE_NONPOLAR and cj in HARD_CHG) or (cj in PURE_NONPOLAR and ci in HARD_CHG):
            chem *= 0.32
    return chem


def predict_contacts():
    assert len(SEQ) == 140
    raw = Counter()

    # 1. Antiparallel beta-sheet ladders (primary GyrI-like 6-stranded sheet: b2-b3-b1-b4-b6-b5)
    ladder_specs = [
        ((117, 125), (128, 137), 253, 1.06, 1),  # beta5-beta6 canonical G127 hairpin
        ((12, 21),   (49, 56),    70, 1.05, 1),  # beta1-beta3 antiparallel ladder
        ((33, 44),   (49, 56),    93, 0.74, 0),  # beta2-beta3 hairpin (register 93)
        ((33, 44),   (49, 56),    95, 0.30, 0),  # beta2-beta3 hairpin (register 95 micro-shift)
        ((84, 95),   (128, 136), 220, 0.66, 0),  # beta4-beta6 antiparallel ladder (register 220)
        ((84, 95),   (128, 136), 222, 0.38, 0),  # beta4-beta6 antiparallel ladder (register 222)
        ((12, 21),   (84, 95),   103, 0.68, 1),  # central beta1-beta4 dyad ladder (register 103)
        ((12, 21),   (84, 95),   105, 0.40, 1),  # central beta1-beta4 dyad ladder (register 105)
    ]

    for (a1, b1), (a2, b2), reg, wt, core_parity_1 in ladder_specs:
        for i in range(a1, b1 + 1):
            ci = SEQ[i - 1]
            if ci == "G":
                continue
            is_core_i = (i % 2) == core_parity_1
            for delta in (0, -2, 2):  # 0 = in-register; +/-2 = same-face twisted diagonal
                j = reg - i + delta
                if not (a2 <= j <= b2):
                    continue
                lo, hi = (i, j) if i < j else (j, i)
                if hi - lo < 6:
                    continue
                cj = SEQ[j - 1]
                if cj == "G":
                    continue
                reach_sum = (SC_EXT[ci] - 1.53) + (SC_EXT[cj] - 1.53) + SC_RAD[ci] + SC_RAD[cj]
                if delta == 0:
                    g = 1.12 if is_core_i else 0.98
                    if reach_sum < 4.4:
                        g *= 0.50
                else:
                    if reach_sum < 5.3:
                        continue
                    g = (0.60 if is_core_i else 0.44) * min(1.18, (reach_sum - 4.6) / 2.0)

                end_f = (0.84 if lo in STRAND_ENDS else 1.0) * (0.84 if hi in STRAND_ENDS else 1.0)
                raw[(lo, hi)] += wt * g * end_f * chem_compatibility(ci, cj, is_core_i)

    # 2. Concave active-site cleft (shared metal/catalytic clusters) & sheet-edge salt bridges
    active_and_edge_pairs = [
        (124, 131, 0.90),  # His124-Asp131 active-site pair across beta5-beta6 hairpin
        (14,  89,  0.32),  # His14-Asp89 central active-site bridge reinforcement
        (14,  37,  0.64),  # His14-Glu37 Module 1 active-site metal chelation
        (14,  39,  0.55),  # His14-His39 Module 1 active-site coordination
        (14,  35,  0.50),  # His14-Trp35 Module 1 active-site aromatic wall
        (18,  41,  0.44),  # Gln18-Glu41 Module 1 concave pocket H-bond
        (89, 124,  0.60),  # Asp89-His124 Module 2 active-site coordination
        (89, 122,  0.54),  # Asp89-Glu122 Module 2 active-site coordination
        (91, 124,  0.48),  # Tyr91-His124 Module 2 active-site wall
        (85, 118,  0.45),  # Arg85-Tyr118 Module 2 concave pocket
        (85, 138,  0.58),  # Arg85-Glu138 top edge salt bridge
        (93, 131,  0.64),  # Lys93-Asp131 bottom concave salt bridge
        (72,  89,  0.52),  # Lys72-Asp89 linker/strand salt bridge
        (80,  89,  0.44),  # Arg80-Asp89 turn/strand salt bridge
    ]
    for i, j, w_act in active_and_edge_pairs:
        ci, cj = SEQ[i - 1], SEQ[j - 1]
        raw[(i, j)] += w_act * chem_compatibility(ci, cj, False)

    # 3. 3D parametric ensemble for helix-to-sheet, cap-to-core, and inter-helix packing
    def add_3d_packing(b14_reg, b46_reg, r_sheet, twist_per_y, h_gap, lat_shift, wt_cfg):
        ca_map, cb_map, sc_map, udir_map, role_map, elem_map = {}, {}, {}, {}, {}, {}
        arc_step = 4.45

        def set_res(idx, ca, u_dir, role, elem):
            c = SEQ[idx - 1]
            ca_map[idx] = ca
            udir_map[idx] = u_dir
            cb_map[idx] = vec_add(ca, vec_scale(u_dir, 1.53))
            sc_map[idx] = vec_add(ca, vec_scale(u_dir, SC_EXT[c]))
            role_map[idx] = role
            elem_map[idx] = elem

        def place_strand_res(res_idx, s_slot, y_val, ename):
            is_core = (y_val % 2) == 1
            y_coord = (y_val - 4.0) * 3.25
            theta = (s_slot * arc_step) / r_sheet + (y_val - 4.0) * twist_per_y
            er = (math.sin(theta), 0.0, math.cos(theta))
            r_ca = r_sheet + (0.32 if is_core else -0.32)
            ca = (r_ca * math.sin(theta), y_coord, r_ca * math.cos(theta))
            set_res(res_idx, ca, er if is_core else vec_scale(er, -1.0), "CORE" if is_core else "CAVE", ename)

        for i in range(12, 22):
            place_strand_res(i, -0.5, i - 12, "b1")
        for j in range(49, 57):
            place_strand_res(j, -1.5, 58 - j, "b3")
        for i in range(33, 45):
            place_strand_res(i, -2.5, i - 35, "b2")
        for j in range(84, 96):
            place_strand_res(j, +0.5, b14_reg - 12 - j, "b4")
        for i in range(128, 137):
            place_strand_res(i, +1.5, b14_reg - 12 - b46_reg + i, "b6")
        y_136 = b14_reg - 12 - b46_reg + 136
        y137 = (y_136 + 0.7 - 4.0) * 3.25
        th137 = (1.65 * arc_step) / r_sheet + (y_136 + 0.7 - 4.0) * twist_per_y
        er137 = (math.sin(th137), 0.0, math.cos(th137))
        set_res(137, ((r_sheet + 0.35) * math.sin(th137), y137, (r_sheet + 0.35) * math.cos(th137)), er137, "CORE", "b6")
        for j in range(117, 126):
            place_strand_res(j, +2.5, b14_reg - 12 - b46_reg + (253 - j), "b5")

        def place_helix(start_res, end_res, s_start, s_end, y_start, y_end, phi_inward_deg, ename):
            n = end_res - start_res + 1
            for k in range(n):
                res_idx = start_res + k
                frac = k / max(1, n - 1)
                s_cur = s_start + frac * (s_end - s_start)
                y_cur = y_start + frac * (y_end - y_start)
                y_coord = (y_cur - 4.0) * 3.25
                theta = (s_cur * arc_step) / r_sheet + (y_cur - 4.0) * twist_per_y
                er = (math.sin(theta), 0.0, math.cos(theta))
                inward = (-er[0], 0.0, -er[2])
                y_n = y_start + ((k + 0.5) / max(1, n - 1)) * (y_end - y_start)
                s_n = s_start + ((k + 0.5) / max(1, n - 1)) * (s_end - s_start)
                th_n = (s_n * arc_step) / r_sheet + (y_n - 4.0) * twist_per_y
                ax = vec_norm((
                    (r_sheet + h_gap) * (math.sin(th_n) - math.sin(theta)),
                    0.5 * (y_end - y_start) / max(1, n - 1) * 3.25,
                    (r_sheet + h_gap) * (math.cos(th_n) - math.cos(theta)),
                ))
                proj = dot(inward, ax)
                u1 = vec_norm(vec_sub(inward, vec_scale(ax, proj)))
                u2 = vec_norm((
                    ax[1] * u1[2] - ax[2] * u1[1],
                    ax[2] * u1[0] - ax[0] * u1[2],
                    ax[0] * u1[1] - ax[1] * u1[0],
                ))
                ang = math.radians(k * 100.0 - phi_inward_deg)
                # Schellman C-cap / N-cap rotamer adjustments
                if res_idx == 29:
                    ang = math.radians(10.0)
                elif res_idx == 115:
                    ang = math.radians(18.0)
                elif res_idx == 102:
                    ang = math.radians(-32.0)
                elif res_idx == 79:
                    ang = math.radians(26.0)
                rad_dir = vec_norm(vec_add(vec_scale(u1, math.cos(ang)), vec_scale(u2, math.sin(ang))))
                axis_pt = ((r_sheet + h_gap) * math.sin(theta), y_coord, (r_sheet + h_gap) * math.cos(theta))
                ca = vec_add(axis_pt, vec_scale(rad_dir, 2.25))
                cb_dir = vec_norm(vec_add(rad_dir, vec_scale(ax, -0.15)))
                c_in = math.cos(ang)
                role = "HELIX_IN" if c_in > 0.30 else ("HELIX_SIDE" if c_in > -0.25 else "SURF")
                set_res(res_idx, ca, cb_dir, role, ename)

        place_helix(24, 31, -1.15 + lat_shift, -1.80 + lat_shift, 6.8, 3.5, 22.0, "a1")
        place_helix(70, 81, +0.02 + 0.5 * lat_shift, +0.38 + 0.5 * lat_shift, 1.5, 6.6, 112.0, "aL")
        y_top_b5 = b14_reg - 12 - b46_reg + (253 - 117)
        place_helix(101, 115, +1.25 + lat_shift, +2.05 + lat_shift, y_top_b5 - 6.8, y_top_b5 - 0.35, 205.0, "a2")

        y_bot_b4 = b14_reg - 12 - 95
        for idx, s_c, y_c, r_off in [
            (98,  +0.95, y_bot_b4 + 1.0, 6.8),
            (100, +1.15, y_bot_b4 + 1.8, 6.7),
            (4,   -0.65, 2.0, 7.0),
            (6,   -1.05, 1.5, 6.9),
            (10,  -1.75, 0.2, 6.6),
            (59,  -1.35, 1.2, 7.0),
            (62,  -0.75, 0.8, 7.2),
            (68,  -0.20, 0.9, 7.0),
        ]:
            y_coord = (y_c - 4.0) * 3.25
            th = (s_c * arc_step) / r_sheet + (y_c - 4.0) * twist_per_y
            er = (math.sin(th), 0.0, math.cos(th))
            ca = ((r_sheet + r_off) * math.sin(th), y_coord, (r_sheet + r_off) * math.cos(th))
            set_res(idx, ca, vec_scale(er, -1.0), "CAP_IN", "cap")

        for i in range(1, L + 1):
            if i not in cb_map or SEQ[i - 1] == "G":
                continue
            ci, ri, ei = SEQ[i - 1], role_map[i], elem_map[i]
            for j in range(i + 6, L + 1):
                if j not in cb_map or SEQ[j - 1] == "G":
                    continue
                cj, rj, ej = SEQ[j - 1], role_map[j], elem_map[j]
                if ei == ej:
                    continue
                if ei.startswith("b") and ej.startswith("b"):
                    continue
                d_cb = dist(cb_map[i], cb_map[j])
                d_sc = dist(sc_map[i], sc_map[j])
                if d_cb > 9.4 and d_sc > 7.4:
                    continue
                ui, uj = udir_map[i], udir_map[j]
                rij = vec_norm(vec_sub(ca_map[j], ca_map[i]))
                c_ij, c_ji = dot(ui, rij), -dot(uj, rij)
                if c_ij < 0.14 or c_ji < 0.14:
                    continue
                if ri in ("CAVE", "SURF") or rj in ("CAVE", "SURF"):
                    continue

                gap = d_sc - (SC_RAD[ci] + SC_RAD[cj])
                tier_w = 0.96
                if ei == "aL" or ej == "aL":
                    tier_w = 0.84 if (ei == "b4" or ej == "b4") else 0.65
                if ei == "cap" or ej == "cap":
                    tier_w = 0.34
                if "HELIX" in ri and "HELIX" in rj:
                    tier_w *= 0.58

                end_f = (0.85 if i in STRAND_ENDS else 1.0) * (0.85 if j in STRAND_ENDS else 1.0)
                geom_q = (
                    tier_w
                    * end_f
                    * ((c_ij * c_ji) ** 0.28)
                    * math.exp(-max(0.0, gap + 0.5) ** 2 / 2.6)
                    * math.exp(-max(0.0, d_cb - 5.2) ** 2 / 3.6)
                )
                if geom_q < 0.004:
                    continue

                raw[(i, j)] += wt_cfg * geom_q * chem_compatibility(ci, cj, True)

    ensemble_configs = [
        (0.24, 103, 220, 10.1, 0.055, 8.3,  0.00),
        (0.16, 103, 220, 10.1, 0.055, 8.3, +0.32),
        (0.16, 103, 220, 10.1, 0.055, 8.3, -0.32),
        (0.16, 103, 222, 10.3, 0.050, 8.4,  0.00),
        (0.16, 105, 220, 10.1, 0.055, 8.3,  0.00),
        (0.12, 105, 222, 10.3, 0.050, 8.4, +0.20),
    ]
    for wt_c, b14, b46, rs, tw, hg, ls in ensemble_configs:
        add_3d_packing(b14, b46, rs, tw, hg, ls, wt_c)

    # 4. Low-weight hedging for alternative VOC-like meander / barrel-closed topology
    alt_ladders = [
        ((12, 21), (33, 44),   57, 0.14, 1),
        ((12, 21), (33, 44),   51, 0.12, 1),
        ((84, 95), (117, 125), 208, 0.14, 0),
        ((49, 56), (84, 95),  141, 0.14, 1),
        ((12, 21), (128, 136), 149, 0.13, 1),
        ((33, 44), (117, 125), 160, 0.12, 0),
        ((71, 81), (84, 95),  165, 0.15, 1),
    ]
    for (a1, b1), (a2, b2), reg, wt, core_parity_1 in alt_ladders:
        for i in range(a1, b1 + 1):
            ci = SEQ[i - 1]
            if ci == "G":
                continue
            is_core_i = (i % 2) == core_parity_1
            j = reg - i
            if not (a2 <= j <= b2):
                continue
            lo, hi = (i, j) if i < j else (j, i)
            if hi - lo < 6:
                continue
            cj = SEQ[j - 1]
            if cj == "G":
                continue
            raw[(lo, hi)] += wt * chem_compatibility(ci, cj, is_core_i)

    assert len(raw) >= N_RETURN, f"Expected >= {N_RETURN} candidates, got {len(raw)}"

    # 5. Degree-regularized greedy ranking to prevent over-saturating single hub residues
    deg = Counter()
    remaining = dict(raw)
    ranked = []
    while remaining and len(ranked) < N_RETURN:
        best_pair = None
        best_adj = -1.0
        for pair, sc in remaining.items():
            i, j = pair
            adj = sc / ((1.0 + 0.15 * deg[i]) * (1.0 + 0.15 * deg[j]))
            if adj > best_adj or (adj == best_adj and (best_pair is None or pair < best_pair)):
                best_adj = adj
                best_pair = pair
        i, j = best_pair
        ranked.append((i, j, best_adj))
        deg[i] += 1
        deg[j] += 1
        del remaining[best_pair]

    # Normalize heuristic scores to (0, 1] and enforce strict monotonic decrease
    max_sc = ranked[0][2]
    formatted = []
    prev_val = 1.0001
    for i, j, sc in ranked:
        norm_sc = sc / max_sc
        val = round(min(norm_sc, prev_val - 0.0001), 4)
        val = max(val, 0.0001)
        prev_val = val
        formatted.append((i, j, val))

    return formatted


def main():
    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / "protein_36765b_contacts.txt"
    contacts = predict_contacts()
    assert len(contacts) == N_RETURN
    with out_file.open("w", encoding="utf-8") as fh:
        for i, j, score in contacts:
            assert 1 <= i < j <= L and (j - i) >= 6
            fh.write(f"{i} {j} {score:.4f}\n")
    print(f"Wrote {len(contacts)} ranked contacts to {out_file}")


if __name__ == "__main__":
    main()
