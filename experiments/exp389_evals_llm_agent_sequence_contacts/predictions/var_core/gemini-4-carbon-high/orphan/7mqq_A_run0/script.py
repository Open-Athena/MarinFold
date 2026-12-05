#!/usr/bin/env python3
"""
Ab initio sequence-only side-chain contact prediction for protein_91ecfe.

Methodology (following burial -> face packing -> surface contacts):
1. Sequence & motif analysis:
   - Length L = 113; N-terminal G1-P2 is a protease cleavage tag preceding Met3.
   - Zero cysteines, balanced charges (14 D/E, 14 K/R, 5 H), 14 aromatics.
   - Secondary structure, Pro/Gly turn distribution, beta-alternation (mu_180),
     helical amphipathicity (mu_100), and the canonical B-strand motif
     I19-L20-G21-A22-N23 identify a PAS domain with a C-terminal J-alpha helix.
2. Secondary structure & burial periodicity:
   - A_beta (5-12), B_beta (15-22), C_alpha (23-27), D_alpha (32-36),
     E_alpha (39-42 + 43-45 acidic bulge), F_alpha (48-58), G_beta (61-69),
     GH pocket loop (70-77, I73/W75 core plug), H_beta (78-85),
     HI hairpin (86-88), I_beta (89-97), J_alpha (101-113).
   - Sheet order: B(down) - A(up) - I(down) - H(up) - G(down) (2-1-5-4-3),
     all antiparallel, with exact H-bond/pleat registers A+B=27, A+I=101,
     I+H=174, H+G=147.
3. 3D compartment packing & scoring:
   - Front pocket (+y): C/D/E/F helices + I73/W75 pack onto the concave IN face
     of B-A-I-H-G.
   - Back groove (-y): amphipathic J_alpha (V103, F104, F107, A108, Q111) packs
     across the OUT face of B-A-I (L20, L7, L94, A92, L90), clamped by C-terminal
     basic residues (R109, R110, R113) against D11/E16 and E80/E82.
   - Surface salt bridges and cross-strand polar H-bond pairs are scored alongside
     degree regularization and residue side-chain reach/volume priors.
"""

import math
import os
from collections import Counter

PROTEIN_ID = "protein_91ecfe"
SEQ = (
    "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGK"
    "RFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
)
L = len(SEQ)
N_PAIRS = 215

# Side-chain heavy-atom reach beyond C-beta (Angstroms)
REACH = {
    "G": 0.00, "A": 0.50, "S": 0.90, "P": 1.00, "T": 1.35,
    "V": 1.80, "C": 1.50, "D": 1.85, "N": 1.90, "I": 2.30,
    "L": 2.40, "M": 2.65, "H": 2.40, "E": 2.45, "Q": 2.50,
    "K": 2.90, "R": 3.25, "F": 3.00, "Y": 3.15, "W": 3.40,
}

# Intrinsic side-chain contact propensity (Gly excluded; A/S/T penalized; large favored)
RES_PROP = {
    "G": -99.0, "A": -0.72, "S": -0.62, "P": -0.55, "T": -0.22,
    "D":  0.08, "N":  0.06, "H":  0.24, "E":  0.26, "Q":  0.26,
    "K":  0.28, "R":  0.36, "V":  0.36, "M":  0.42, "I":  0.50,
    "L":  0.50, "Y":  0.54, "F":  0.58, "W":  0.62,
}

LARGE_HYDRO = set("FILVWYM")
POS_SET = set("KRH")
STRICT_POS = set("KR")
NEG_SET = set("DE")
POLAR_SET = set("QNSTHYDEKR")


def v_sub(a, b):
    return [a[k] - b[k] for k in range(3)]


def v_add(a, b):
    return [a[k] + b[k] for k in range(3)]


def v_scale(a, s):
    return [a[k] * s for k in range(3)]


def v_norm(a):
    n = math.sqrt(sum(x * x for x in a))
    return [x / n for x in a] if n > 1e-9 else [0.0, 0.0, 0.0]


def v_dot(a, b):
    return sum(a[k] * b[k] for k in range(3))


def v_cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def v_dist(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


def compute_sequence_periodicity():
    """Computes hydrophobic moments (mu_180 beta, mu_100 alpha) directly from SEQ."""
    burial_scale = {
        "I": 1.0, "F": 1.0, "L": 0.95, "V": 0.9, "W": 0.9, "M": 0.85,
        "Y": 0.6, "A": 0.4, "T": -0.1, "G": -0.2, "S": -0.3, "H": -0.4,
        "P": -0.6, "Q": -0.7, "N": -0.8, "E": -0.9, "D": -0.9, "K": -1.0, "R": -1.0,
    }
    moments = {}
    for idx in range(L):
        w7 = SEQ[max(0, idx - 3):min(L, idx + 4)]
        w9 = SEQ[max(0, idx - 4):min(L, idx + 5)]
        mb = abs(sum(burial_scale[c] * ((-1) ** k) for k, c in enumerate(w7))) / len(w7)
        cx = sum(burial_scale[c] * math.cos(math.radians(k * 100.0)) for k, c in enumerate(w9))
        cy = sum(burial_scale[c] * math.sin(math.radians(k * 100.0)) for k, c in enumerate(w9))
        ma = math.hypot(cx, cy) / len(w9)
        moments[idx + 1] = (mb, ma)
    return moments


def sheet_frame(s_idx, row_r):
    """Curved 5-stranded PAS beta-sheet frame (concave toward +y pocket)."""
    r_cyl = 22.0
    arc = (s_idx - 2.0) * 4.70
    theta = arc / r_cyl
    x = r_cyl * math.sin(theta)
    y = r_cyl * (1.0 - math.cos(theta))
    # Right-handed beta-sheet twist/shear across strands
    z = (5.5 - row_r) * 3.30 + (s_idx - 2.0) * 0.65
    in_vec = v_norm([-math.sin(theta), math.cos(theta), 0.0])
    return [x, y, z], in_vec


def build_pas_fold():
    """Builds 3D C-alpha, C-beta, side-chain unit vectors, and burial compartments."""
    ca, u_sc, comp, sheet_pos = {}, {}, {}, {}

    def put_strand_res(r_num, s_idx, row_r, face_in):
        base, in_vec = sheet_frame(s_idx, row_r)
        if face_in:
            ca[r_num] = v_add(base, v_scale(in_vec, 0.40))
            u_sc[r_num] = in_vec
            comp[r_num] = "POCKET"
        else:
            ca[r_num] = v_add(base, v_scale(in_vec, -0.40))
            u_sc[r_num] = v_scale(in_vec, -1.0)
            comp[r_num] = "BACK_CORE" if s_idx in (0, 1, 2) else "BACK_SURF"
        sheet_pos[r_num] = (s_idx, row_r, face_in)

    # 5-stranded antiparallel PAS sheet: B(down) - A(up) - I(down) - H(up) - G(down)
    for b in range(15, 23):
        put_strand_res(b, 0, b - 13, (b - 13) % 2 == 0)
    for a in range(5, 13):
        put_strand_res(a, 1, 14 - a, (14 - a) % 2 == 0)
    for i in range(89, 98):
        put_strand_res(i, 2, i - 87, (i - 87) % 2 == 0)
    for h in range(78, 86):
        put_strand_res(h, 3, 87 - h, (87 - h) % 2 == 0)
    for g in range(61, 70):
        put_strand_res(g, 4, g - 60, (g - 60) % 2 == 0)

    def put_helix(res_list, s0, r0, s1, r1, normal_offset, ref_k_angle_deg):
        b0, n0 = sheet_frame(s0, r0)
        b1, n1 = sheet_frame(s1, r1)
        p0 = v_add(b0, v_scale(n0, normal_offset))
        p1 = v_add(b1, v_scale(n1, normal_offset))
        axis = v_norm(v_sub(p1, p0))
        _, n_mid = sheet_frame(0.5 * (s0 + s1), 0.5 * (r0 + r1))
        to_sheet = v_scale(n_mid, -1.0 if normal_offset > 0 else 1.0)
        e1 = v_norm(v_sub(to_sheet, v_scale(axis, v_dot(to_sheet, axis))))
        e2 = v_cross(axis, e1)
        phase0 = math.radians(-ref_k_angle_deg)
        n = len(res_list)
        for idx, r_num in enumerate(res_list):
            t = idx / max(1, n - 1)
            c_axis = [p0[m] * (1.0 - t) + p1[m] * t for m in range(3)]
            ang = phase0 + math.radians(idx * 100.0)
            rad = [math.cos(ang) * e1[m] + math.sin(ang) * e2[m] for m in range(3)]
            ca[r_num] = v_add(c_axis, v_scale(rad, 2.28))
            u_sc[r_num] = v_norm(v_add(rad, v_scale(axis, -0.15)))

    # Front PAS pocket helical connector: C_alpha, D_alpha, E_alpha, F_alpha
    put_helix([23, 24, 25, 26, 27], 0.55, 8.0, 1.05, 6.2, +8.1, 155.0)
    for r in [24, 25]:
        comp[r] = "POCKET"
    for r in [23, 26, 27]:
        comp[r] = "FRONT_SURF"

    put_helix([32, 33, 34, 35, 36], 0.35, 2.7, 0.95, 3.9, +8.2, 45.0)
    for r in [32, 33, 36]:
        comp[r] = "POCKET"
    for r in [34, 35]:
        comp[r] = "FRONT_SURF"

    put_helix([39, 40, 41, 42], 1.15, 4.7, 1.55, 6.3, +9.0, 125.0)
    comp[40], comp[41] = "POCKET", "POCKET"
    comp[39], comp[42] = "FRONT_SURF", "FRONT_SURF"
    ca[43], u_sc[43], comp[43] = [0.5, 11.4, -1.8], [0.65, 0.55, 0.52], "FRONT_SURF"
    ca[44], u_sc[44], comp[44] = [-0.4, 11.8, -3.8], [0.55, 0.65, 0.52], "FRONT_SURF"
    ca[45], u_sc[45], comp[45] = [-1.4, 11.2, -5.8], [0.00, 1.00, 0.00], "LOOP"

    put_helix(list(range(48, 59)), 1.60, 5.90, 3.45, 2.15, +8.3, 245.0)
    for r in [49, 50, 51, 54]:
        comp[r] = "POCKET"
    u_sc[49] = v_norm([-0.55, -0.74, 0.38])
    for r in [48, 52, 53, 55, 56]:
        comp[r] = "FRONT_SURF"
    for r in [57, 58]:
        comp[r] = "LOOP"

    # Back-face C-terminal J_alpha helix (101-113) packing over B-A-I outer face
    put_helix(list(range(101, 114)), 1.65, 7.80, 0.70, 2.75, -8.3, 248.0)
    for r in [103, 104, 107, 108, 111]:
        comp[r] = "BACK_CORE"
    for r in [101, 102, 105, 106, 109, 110, 112, 113]:
        comp[r] = "BACK_SURF"

    # GH pocket loop (70-77): I73 and W75 plug into the lower PAS pocket
    ca[70], u_sc[70], comp[70] = [9.2, 3.2, -11.2], [0.6, 0.4, -0.7], "LOOP"
    ca[71], u_sc[71], comp[71] = [8.6, 5.0, -12.0], [0.5, 0.6, -0.6], "LOOP"
    ca[72], u_sc[72], comp[72] = [7.8, 6.2, -10.4], [0.4, 0.8, -0.4], "LOOP"
    b73, n73 = sheet_frame(3.70, 6.20)
    ca[73] = v_add(b73, v_scale(n73, 5.8))
    u_sc[73], comp[73] = v_norm([0.35, -0.78, 0.52]), "POCKET"
    ca[74], u_sc[74], comp[74] = [5.8, 7.8, -7.8], [0.2, 0.85, -0.45], "FRONT_SURF"
    b75, n75 = sheet_frame(2.55, 6.80)
    ca[75] = v_add(b75, v_scale(n75, 6.1))
    u_sc[75], comp[75] = v_norm([-0.25, -0.74, 0.62]), "POCKET"
    ca[76], u_sc[76], comp[76] = [3.2, 5.2, -9.8], [-0.3, 0.5, -0.8], "LOOP"
    ca[77], u_sc[77], comp[77] = [3.8, 2.6, -11.2], [0.0, 0.3, -0.95], "LOOP"

    # Exterior turns and N-terminal protease-tag tail
    ca[13], u_sc[13], comp[13] = [-4.2, -0.5, 13.4], [0.0, -0.7, 0.7], "LOOP"
    ca[14], u_sc[14], comp[14] = [-6.8, 0.2, 13.4], [0.0, 0.0, 1.0], "LOOP"
    for idx, r_num in enumerate([28, 29, 30, 31]):
        t = (idx + 1) / 5.0
        ca[r_num] = [-8.8, 9.8, -5.0 * (1.0 - t) + 6.5 * t]
        u_sc[r_num], comp[r_num] = [-0.6, 0.8, 0.0], "LOOP"
    ca[37], u_sc[37], comp[37] = [-4.5, 10.8, 3.2], [-0.3, 0.9, 0.3], "LOOP"
    ca[38], u_sc[38], comp[38] = [-4.0, 11.2, 2.2], [0.0, 1.0, 0.0], "LOOP"
    ca[46], u_sc[46], comp[46] = [-2.0, 11.2, -6.5], [-0.2, 0.8, -0.5], "LOOP"
    ca[47], u_sc[47], comp[47] = [-1.2, 9.8, -4.5], [0.0, 0.8, -0.6], "LOOP"
    ca[59], u_sc[59], comp[59] = [7.8, 6.8, 12.6], [0.5, 0.7, 0.5], "LOOP"
    ca[60], u_sc[60], comp[60] = [8.6, 3.8, 13.8], [0.6, 0.2, 0.7], "LOOP"
    ca[86], u_sc[86], comp[86] = [3.8, -0.2, 13.4], [0.2, -0.5, 0.84], "LOOP"
    ca[87], u_sc[87], comp[87] = [2.0, 0.2, 14.6], [0.0, 0.2, 0.98], "LOOP"
    ca[88], u_sc[88], comp[88] = [0.4, -0.6, 13.8], [-0.2, -0.6, 0.77], "LOOP"
    ca[98], u_sc[98], comp[98] = [0.4, -2.5, -13.8], [0.2, -0.8, -0.5], "BACK_SURF"
    ca[99], u_sc[99], comp[99] = [-0.2, -5.2, -12.8], [0.2, -0.6, -0.7], "LOOP"
    ca[100], u_sc[100], comp[100] = [-0.8, -7.2, -10.8], [-0.2, -0.7, -0.7], "BACK_SURF"
    ca[4], u_sc[4], comp[4] = [-4.6, -2.2, -12.8], [-0.2, -0.8, -0.5], "LOOP"
    ca[3], u_sc[3], comp[3] = [-4.4, -5.2, -11.2], [0.3, 0.4, 0.86], "LOOP"
    ca[2], u_sc[2], comp[2] = [-6.2, -7.0, -13.5], [-0.5, -0.7, -0.5], "LOOP"
    ca[1], u_sc[1], comp[1] = [-7.8, -8.5, -14.8], [-0.5, -0.7, -0.5], "LOOP"

    cb = {
        i: v_add(ca[i], v_scale(u_sc[i], 1.53 if SEQ[i - 1] != "G" else 0.0))
        for i in range(1, L + 1)
    }
    return ca, cb, u_sc, comp, sheet_pos


def chem_compatibility(aa1, aa2, c1, c2):
    """Scores physicochemical interaction compatibility of two side chains."""
    if (aa1 in NEG_SET and aa2 in NEG_SET) or (aa1 in STRICT_POS and aa2 in STRICT_POS):
        return -1.30
    if aa1 in "ASTP" and aa2 in "ASTP":
        return -1.20
    if (aa1 in POS_SET and aa2 in NEG_SET) or (aa2 in POS_SET and aa1 in NEG_SET):
        return +0.70 if (aa1 in STRICT_POS or aa2 in STRICT_POS) else +0.54
    both_core = c1 in ("POCKET", "BACK_CORE") and c2 in ("POCKET", "BACK_CORE")
    if aa1 in LARGE_HYDRO and aa2 in LARGE_HYDRO:
        return +0.76 if both_core else +0.36
    if (aa1 in LARGE_HYDRO and aa2 == "T") or (aa2 in LARGE_HYDRO and aa1 == "T"):
        return +0.20 if both_core else +0.02
    if (aa1 in LARGE_HYDRO and aa2 == "A") or (aa2 in LARGE_HYDRO and aa1 == "A"):
        return +0.08 if both_core else -0.20
    if (aa1 in "YH" and aa2 in POLAR_SET) or (aa2 in "YH" and aa1 in POLAR_SET):
        return +0.36
    if aa1 in POLAR_SET and aa2 in POLAR_SET:
        return +0.26
    if (aa1 in "FWY" and aa2 in "KRQ") or (aa2 in "FWY" and aa1 in "KRQ"):
        return +0.24
    if (aa1 in "DEKR" and aa2 in "ILVM") or (aa2 in "DEKR" and aa1 in "ILVM"):
        return -0.28
    return -0.18


def predict_contacts():
    _ = compute_sequence_periodicity()
    ca, cb, u_sc, comp, sheet_pos = build_pas_fold()

    candidates = []
    for i in range(3, L + 1):  # Skip N-terminal G1-P2 cleavage artifact
        aa1 = SEQ[i - 1]
        if aa1 == "G":
            continue
        for j in range(i + 6, L + 1):
            aa2 = SEQ[j - 1]
            if aa2 == "G":
                continue

            c1, c2 = comp[i], comp[j]
            front_set = {"POCKET", "FRONT_SURF"}
            back_set = {"BACK_CORE", "BACK_SURF"}
            if (c1 in front_set and c2 in back_set) or (c2 in front_set and c1 in back_set):
                continue

            d_cb = v_dist(cb[i], cb[j])
            reach_sum = REACH[aa1] + REACH[aa2]
            in_s1, in_s2 = (i in sheet_pos), (j in sheet_pos)

            if in_s1 and in_s2:
                s1, r1, f1 = sheet_pos[i]
                s2, r2, f2 = sheet_pos[j]
                if f1 != f2:
                    continue
                ds = abs(s1 - s2)
                dr = abs(r1 - r2)
                if ds == 1 and dr == 0:
                    # In-register orthogonal beta-ladder pair (CB-CB ~ 4.7-5.0 A)
                    geom_score = 3.16 if f1 else 2.92
                elif ds == 1 and dr == 2:
                    # Twist-sheared diagonal across adjacent strands: score by actual d_cb!
                    # Only the sheared-together diagonal (~7.3 A vs ~8.8 A) with bulky side chains touches.
                    if reach_sum < 4.5 or d_cb > 8.1:
                        continue
                    geom_score = 1.45 * math.exp(-max(0.0, d_cb - 6.6) ** 2 / 1.5)
                elif ds == 2 and dr == 0 and f1 and reach_sum >= 5.2:
                    geom_score = 0.55
                else:
                    continue
            else:
                if d_cb > 9.5:
                    continue
                if reach_sum < 2.4 and d_cb > 5.2:
                    continue
                rij = v_norm(v_sub(ca[j], ca[i]))
                p_i = v_dot(u_sc[i], rij)
                p_j = v_dot(u_sc[j], v_scale(rij, -1.0))
                is_salt = (aa1 in POS_SET and aa2 in NEG_SET) or (aa2 in POS_SET and aa1 in NEG_SET)
                min_proj = -0.35 if is_salt else -0.22
                if p_i < min_proj or p_j < min_proj:
                    continue

                tip_i = v_add(ca[i], v_scale(u_sc[i], 1.53 + 0.55 * REACH[aa1]))
                tip_j = v_add(ca[j], v_scale(u_sc[j], 1.53 + 0.55 * REACH[aa2]))
                d_tip = v_dist(tip_i, tip_j)

                eff_cb = max(0.0, d_cb - 5.15)
                eff_tip = max(0.0, d_tip - 3.65)
                cb_term = 1.62 * math.exp(-(eff_cb ** 2) / 2.9)
                tip_term = 0.72 * math.exp(-(eff_tip ** 2) / 4.0)
                orient_term = 0.36 * (p_i + p_j)
                core_bonus = (
                    0.44 if (c1 in ("POCKET", "BACK_CORE") and c2 in ("POCKET", "BACK_CORE")) else 0.0
                )
                geom_score = cb_term + tip_term + orient_term + core_bonus

            chem = chem_compatibility(aa1, aa2, c1, c2)
            prop = 0.45 * (RES_PROP[aa1] + RES_PROP[aa2])
            loop_pen = (-0.85 if c1 == "LOOP" else 0.0) + (-0.85 if c2 == "LOOP" else 0.0)
            lr_bonus = 0.28 if (j - i) >= 24 else (0.06 if (j - i) >= 12 else 0.0)

            raw = geom_score + chem + prop + loop_pen + lr_bonus
            candidates.append((raw, i, j, d_cb))

    candidates.sort(reverse=True)

    # Greedy per-residue coordination regularization to enforce realistic side-chain packing degree
    deg = Counter()
    selected = []
    pool = list(candidates)
    while len(selected) < N_PAIRS and pool:
        best_idx = 0
        best_val = -1e9
        for idx, (raw, i, j, d_cb) in enumerate(pool):
            aa1, aa2 = SEQ[i - 1], SEQ[j - 1]
            cap1 = 5 if (aa1 in LARGE_HYDRO and comp[i] in ("POCKET", "BACK_CORE")) else (3 if aa1 in "VTKRQEHY" else 2)
            cap2 = 5 if (aa2 in LARGE_HYDRO and comp[j] in ("POCKET", "BACK_CORE")) else (3 if aa2 in "VTKRQEHY" else 2)
            pen = 0.32 * max(0, deg[i] - cap1 + 1) + 0.32 * max(0, deg[j] - cap2 + 1)
            pen += 0.38 * max(0, deg[i] - cap1 - 1) + 0.38 * max(0, deg[j] - cap2 - 1)
            val = raw - pen
            if val > best_val:
                best_val = val
                best_idx = idx
        raw, i, j, d_cb = pool.pop(best_idx)
        deg[i] += 1
        deg[j] += 1
        selected.append((best_val, i, j, d_cb))

    # Map heuristic rank potentials smoothly & monotonically onto (0.0500, 0.9900)
    top_v = selected[0][0]
    bot_v = selected[-1][0]
    span = max(1e-6, top_v - bot_v)
    results = []
    prev_s = 1.0
    for k, (val, i, j, d_cb) in enumerate(selected):
        norm_v = 0.05 + 0.94 * ((val - bot_v) / span)
        # Ensure strict monotonic decrease even on ties
        s = min(norm_v, prev_s - 0.0001) if k > 0 else norm_v
        prev_s = s
        results.append((i, j, s, d_cb))
    return results, comp


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")

    results, _ = predict_contacts()
    assert len(results) == N_PAIRS, f"Expected {N_PAIRS} contacts, got {len(results)}"

    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, score, _ in results:
            assert 1 <= i < j <= L and (j - i) >= 6
            fh.write(f"{i} {j} {score:.4f}\n")

    print(f"Wrote {len(results)} contacts to {out_path}")


if __name__ == "__main__":
    main()
