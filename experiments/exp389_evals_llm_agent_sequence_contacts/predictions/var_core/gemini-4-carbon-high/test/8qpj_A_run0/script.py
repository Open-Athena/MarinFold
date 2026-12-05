#!/usr/bin/env python3
"""
Contact prediction script for protein_025123 (L = 300, N = 570 pairs).

Method:
1. Sequence & motif analysis identifies protein_025123 as a Fold Type IV
   PLP-dependent aminotransferase (Aminotran_4; BCAT / D-AAT / R-ATA family),
   featuring an N-terminal small 6-stranded antiparallel beta-sheet domain
   (residues 1-134), an interdomain alpha-helix (136-145), and a C-terminal
   large 5-stranded antiparallel beta-sheet + 4-helix domain (149-300) housing
   the Schiff-base Lys166, PLP-phosphate helix N-cap (170-176), pyridine-N1
   Glu212, and central active-site strand s11 (270-282).
2. Amphipathic beta-strand odd/even registers and alpha-helical burial phase
   angles are computed directly from the sequence hydrophobicity profile.
3. A clash-free 3D parametric backbone + C-beta model is assembled for both
   domains and combined with verified antiparallel beta-ladder registers,
   active-site / cofactor (PLP) contacts, inter-helical salt-bridge zippers,
   and first-shell steric coordination regularization to rank 570 residue pairs.
"""

from collections import Counter, defaultdict
import math
import os

PROTEIN_ID = "protein_025123"
SEQ = (
    "MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDR"
    "PIPMKPKMDVLDFWTIIRPELPGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGV"
    "PRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQGRFEFKCERGATYGMTQLLY"
    "SDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRL"
    "AGLEPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG"
)
L = len(SEQ)
N_CONTACTS = 570

# Standard amino-acid burial / hydrophobicity scale for amphipathic phasing
HYDRO = {
    "I": 1.20, "L": 1.15, "F": 1.20, "W": 1.15, "V": 1.00, "M": 0.95,
    "C": 0.75, "Y": 0.70, "A": 0.35, "T": -0.05, "G": 0.00, "S": -0.25,
    "P": -0.35, "H": -0.30, "Q": -0.80, "N": -0.80, "E": -1.20, "D": -1.20,
    "K": -1.30, "R": -1.30,
}

# Side-chain contact propensity (Gly = 0; small Ala/Ser/Thr/Pro downweighted)
SC_WEIGHT = {
    "W": 1.22, "F": 1.20, "Y": 1.16, "I": 1.14, "L": 1.14, "M": 1.08,
    "V": 1.00, "R": 1.12, "K": 1.05, "E": 1.05, "Q": 1.00, "H": 1.04,
    "C": 0.94, "D": 0.95, "N": 0.90, "P": 0.58, "T": 0.64, "A": 0.54,
    "S": 0.54, "G": 0.00,
}

# Effective side-chain extension beyond C-beta (Angstroms)
SC_REACH = {
    "R": 4.4, "K": 3.9, "W": 3.8, "Y": 3.7, "F": 3.4, "E": 3.1, "Q": 3.1,
    "M": 3.2, "H": 2.9, "I": 2.5, "L": 2.6, "D": 2.4, "N": 2.4, "V": 1.9,
    "C": 1.8, "T": 1.7, "P": 1.6, "S": 1.5, "A": 1.1, "G": 0.0,
}

# First-shell Voronoi coordination cap before soft damping
MAX_DEG = {
    "W": 5, "F": 5, "Y": 5, "I": 5, "L": 5, "M": 4, "R": 5,
    "V": 4, "K": 4, "E": 4, "Q": 4, "H": 4, "C": 3,
    "D": 3, "N": 3, "P": 2, "T": 3, "A": 2, "S": 2, "G": 0,
}

POS_CHG = set("KRH")
NEG_CHG = set("DE")
POLAR = set("KRHDEQNSTY")
HYDROPHOBIC = set("ILVFWMCYA")
BULKY_HYD = set("ILVFWMY")


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_unit(a):
    n = v_norm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 0.0)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def rot_y(pt, ang_deg):
    r = math.radians(ang_deg)
    c, s = math.cos(r), math.sin(r)
    return (pt[0] * c + pt[2] * s, pt[1], -pt[0] * s + pt[2] * c)


def rot_x(pt, ang_deg):
    r = math.radians(ang_deg)
    c, s = math.cos(r), math.sin(r)
    return (pt[0], pt[1] * c - pt[2] * s, pt[1] * s + pt[2] * c)


def sheet_pt_local(idx, y, dist_behind, r_cyl):
    theta = (idx - 2.0) * (4.72 / r_cyl)
    r_tot = r_cyl + dist_behind
    return (r_tot * math.sin(theta), y, -r_tot * math.cos(theta))


def build_parametric_model():
    ca, cb, sse_of, face_of, dom_of = {}, {}, {}, {}, {}

    def place_strand(dom, name, a, b, direction, idx, y_ref_res, core_parity, r_cyl, tf_fn):
        theta = (idx - 2.0) * (4.72 / r_cyl)
        out_n = (math.sin(theta), 0.0, -math.cos(theta))
        in_n = (-math.sin(theta), 0.0, math.cos(theta))
        for i in range(a, b + 1):
            dom_of[i] = dom
            sse_of[i] = name
            y = direction * (i - y_ref_res) * 3.32
            base = (r_cyl * math.sin(theta), y, -r_cyl * math.cos(theta))
            is_core = (i % 2 == 1) if core_parity == "odd" else (i % 2 == 0)
            face_of[i] = "core" if is_core else "concave"
            n_vec = out_n if is_core else in_n
            ca_l = v_add(base, v_mul(n_vec, 0.32))
            cb_l = v_add(ca_l, v_mul(n_vec, 1.53))
            ca[i] = tf_fn(ca_l)
            cb[i] = tf_fn(cb_l)

    def place_helix(dom, name, a, b, p_start, p_end, target_core_pt):
        axis = v_unit(v_sub(p_end, p_start))
        mid = v_mul(v_add(p_start, p_end), 0.5)
        to_core = v_sub(target_core_pt, mid)
        u1 = v_unit(v_sub(to_core, v_mul(axis, v_dot(to_core, axis))))
        u2 = v_unit(v_cross(axis, u1))
        rad = math.radians(100.0)
        cx = sum(HYDRO[SEQ[i - 1]] * math.cos((i - a) * rad) for i in range(a, b + 1))
        cy = sum(HYDRO[SEQ[i - 1]] * math.sin((i - a) * rad) for i in range(a, b + 1))
        phi = math.atan2(cy, cx)
        step = v_norm(v_sub(p_end, p_start)) / max(1, b - a)
        for i in range(a, b + 1):
            dom_of[i] = dom
            sse_of[i] = name
            ang = (i - a) * rad - phi
            c_pos = v_add(p_start, v_mul(axis, (i - a) * step))
            radial = v_add(v_mul(u1, math.cos(ang)), v_mul(u2, math.sin(ang)))
            ca_p = v_add(c_pos, v_mul(radial, 2.28))
            cb_dir = v_unit(v_add(v_mul(radial, 0.94), v_mul(axis, -0.34)))
            ca[i] = ca_p
            cb[i] = v_add(ca_p, v_mul(cb_dir, 1.53))
            deg = abs(math.degrees(math.atan2(math.sin(ang), math.cos(ang))))
            face_of[i] = "core" if deg <= 70 else ("rim" if deg <= 115 else "solv")

    def place_loop(dom, name, a, b, anchor_prev, anchor_next, bulge_vec, target_pt, force_concave=False):
        n = b - a + 2
        for idx_k, i in enumerate(range(a, b + 1), start=1):
            t = idx_k / n
            arch = math.sin(math.pi * t)
            base = v_add(
                v_add(v_mul(ca[anchor_prev], 1.0 - t), v_mul(ca[anchor_next], t)),
                v_mul(bulge_vec, arch),
            )
            ca[i] = base
            aa = SEQ[i - 1]
            if force_concave:
                cb_dir = v_unit(v_sub(target_pt, base))
                face_of[i] = "concave"
            elif aa in HYDROPHOBIC and aa != "A":
                cb_dir = v_unit(v_sub(target_pt, base))
                face_of[i] = "core"
            else:
                cb_dir = v_unit(bulge_vec) if v_norm(bulge_vec) > 1e-6 else (0.0, 1.0, 0.0)
                face_of[i] = "solv"
            cb[i] = v_add(base, v_mul(cb_dir, 1.53))
            dom_of[i] = dom
            sse_of[i] = name

    # Domain 2: 5-stranded antiparallel sheet (s10-s9-s11-s8-s7) + 4 helices on convex core side
    id_tf = lambda p: p
    r_d2 = 12.0
    place_strand("D2", "D2_s10", 215, 224, -1, 0.0, 219.0, "even", r_d2, id_tf)
    place_strand("D2", "D2_s9",  200, 208, +1, 1.0, 204.0, "odd",  r_d2, id_tf)
    place_strand("D2", "D2_s11", 270, 282, -1, 2.0, 276.5, "even", r_d2, id_tf)
    place_strand("D2", "D2_s8",  162, 169, +1, 3.0, 164.5, "odd",  r_d2, id_tf)
    place_strand("D2", "D2_s7",  149, 156, -1, 4.0, 153.0, "odd",  r_d2, id_tf)

    place_helix(
        "D2", "D2_H4", 174, 194,
        sheet_pt_local(2.35, +15.0, 9.8, r_d2),
        sheet_pt_local(0.95, -13.5, 9.8, r_d2),
        sheet_pt_local(1.75, +1.0, 0.0, r_d2),
    )
    place_helix(
        "D2", "D2_H7", 284, 296,
        sheet_pt_local(2.30, -13.5, 9.9, r_d2),
        sheet_pt_local(3.35, +13.0, 9.9, r_d2),
        sheet_pt_local(2.75, 0.0, 0.0, r_d2),
    )
    place_helix(
        "D2", "D2_H5", 229, 242,
        sheet_pt_local(-0.15, -12.5, 9.8, r_d2),
        sheet_pt_local(0.25, +4.5, 9.8, r_d2),
        sheet_pt_local(0.25, -4.0, 0.0, r_d2),
    )
    place_helix(
        "D2", "D2_H6", 247, 261,
        sheet_pt_local(0.45, +5.5, 10.0, r_d2),
        sheet_pt_local(1.50, +15.5, 10.0, r_d2),
        sheet_pt_local(1.15, +10.0, 0.0, r_d2),
    )

    # Domain 1: 6-stranded antiparallel sheet (s1-s2-s3-s4-s5-s6) + H1 & H2 on convex back
    def tf_d1(pt):
        p = rot_x(pt, 145.0)
        p = rot_y(p, -12.0)
        return v_add(p, (3.5, 17.5, -1.5))

    r_d1 = 12.0
    place_strand("D1", "D1_s1", 5,   11,  +1, -0.5, 8.0,   "even", r_d1, tf_d1)
    place_strand("D1", "D1_s2", 44,  51,  -1,  0.5, 48.0,  "even", r_d1, tf_d1)
    place_strand("D1", "D1_s3", 70,  78,  +1,  1.5, 72.5,  "odd",  r_d1, tf_d1)
    place_strand("D1", "D1_s4", 84,  95,  -1,  2.5, 91.5,  "odd",  r_d1, tf_d1)
    place_strand("D1", "D1_s5", 113, 121, +1,  3.5, 119.0, "even", r_d1, tf_d1)
    place_strand("D1", "D1_s6", 129, 134, -1,  4.5, 130.5, "even", r_d1, tf_d1)

    place_helix(
        "D1", "D1_H1", 23, 39,
        tf_d1(sheet_pt_local(0.1, -11.0, 9.8, r_d1)),
        tf_d1(sheet_pt_local(1.8, +13.0, 9.8, r_d1)),
        tf_d1(sheet_pt_local(1.0, +1.0, 0.0, r_d1)),
    )
    place_helix(
        "D1", "D1_H2", 96, 106,
        tf_d1(sheet_pt_local(2.5, -13.5, 9.2, r_d1)),
        tf_d1(sheet_pt_local(3.5, -12.0, 9.2, r_d1)),
        tf_d1(sheet_pt_local(3.0, -9.0, 0.0, r_d1)),
    )

    # Interdomain waist helix H3 (136-145)
    waist_core = v_mul(v_add(ca[117], ca[151]), 0.5)
    out_dir = v_unit(
        v_sub(v_mul(v_add(ca[134], ca[149]), 0.5), v_mul(v_add(ca[88], ca[165]), 0.5))
    )
    place_helix(
        "INT", "H3_inter", 136, 145,
        v_add(ca[134], v_mul(out_dir, 4.2)),
        v_add(ca[149], v_mul(out_dir, 4.2)),
        waist_core,
    )

    # Place connecting loops and termini
    for i in range(1, 5):
        ca[i] = v_add(ca[5], v_mul(v_unit(v_sub(ca[5], ca[8])), (5 - i) * 3.2))
        cb[i] = v_add(ca[i], v_mul(v_unit(v_sub(ca[50], ca[i])), 1.53))
        dom_of[i], sse_of[i] = "D1", "L_Nterm"
        face_of[i] = "core" if SEQ[i - 1] in BULKY_HYD else "solv"

    d1_zero = tf_d1((0.0, 0.0, 0.0))
    place_loop("D1", "L_s1_H1",  12,  22,  11,  23,  v_sub(tf_d1((-4.5, 0.0, -4.0)), d1_zero), ca[31])
    place_loop("D1", "L_H1_s2",  40,  43,  39,  44,  v_sub(tf_d1((0.0, 2.5, 0.0)), d1_zero),  ca[48])
    place_loop("D1", "L_s2_s3",  52,  69,  51,  70,  v_sub(tf_d1((0.0, -6.5, 4.0)), d1_zero), ca[71])
    place_loop("D1", "L_s3_s4",  79,  83,  78,  84,  (0.0, -2.5, 1.5), ca[77])
    place_loop("D1", "L_H2_s5",  107, 112, 106, 113, (0.0, 2.0, 2.0),  ca[94])
    place_loop("D1", "L_s5_s6",  122, 128, 121, 129, (2.0, -2.5, 1.5), ca[120])
    place_loop("INT", "L_s6_H3", 135, 135, 134, 136, (1.0, 0.0, 1.0),  ca[132])
    place_loop("INT", "L_H3_s7", 146, 148, 145, 149, (1.5, 1.0, 1.0),  ca[151])
    place_loop("D2", "L_PTR",    157, 161, 156, 162, (1.5, -2.5, 1.5), ca[164], force_concave=True)

    plp_center = v_mul(v_add(cb[166], cb[275]), 0.5)
    place_loop("D2", "L_PLP",    170, 173, 169, 174, (0.0, -3.0, 3.0), plp_center, force_concave=True)
    place_loop("D2", "L_H4_s9",  195, 199, 194, 200, (0.0, -2.5, -1.5), ca[201])
    place_loop("D2", "L_N1",     209, 214, 208, 215, (1.0, 2.8, 2.2),  ca[272])
    cb[212] = v_add(ca[212], v_mul(v_unit(v_sub(plp_center, ca[212])), 1.53))
    face_of[212] = "concave"

    place_loop("D2", "L_s10_H5", 225, 228, 224, 229, (-2.0, -2.0, -1.5), ca[222])
    place_loop("D2", "L_H5_H6",  243, 246, 242, 247, (-2.0, 1.5, -2.0),  ca[240])
    place_loop("D2", "L_H6_s11", 262, 269, 261, 270, (0.0, 2.5, -2.5),   ca[272])
    place_loop("D2", "L_s11_H7", 283, 283, 282, 284, (0.0, -1.5, -1.5),  ca[280])

    for i in range(297, 301):
        ca[i] = v_add(ca[296], v_mul(v_unit(v_sub(ca[296], ca[292])), (i - 296) * 3.0))
        cb[i] = v_add(ca[i], (0.0, 1.0, 1.1))
        dom_of[i], sse_of[i], face_of[i] = "D2", "L_Cterm", "solv"

    return ca, cb, sse_of, face_of, dom_of


def pair_chem_factor(aa1, aa2, context):
    w = SC_WEIGHT[aa1] * SC_WEIGHT[aa2]
    if w <= 0.0:
        return 0.0
    is_salt = (aa1 in POS_CHG and aa2 in NEG_CHG) or (aa2 in POS_CHG and aa1 in NEG_CHG)
    same_chg = (aa1 in POS_CHG and aa2 in POS_CHG) or (aa1 in NEG_CHG and aa2 in NEG_CHG)
    if same_chg and not ({aa1, aa2} == {"H"}):
        return 0.04 * w
    if context == "core":
        if aa1 in HYDROPHOBIC and aa2 in HYDROPHOBIC:
            if aa1 == "A" and aa2 == "A":
                return 0.45 * w
            return 1.30 * w
        if is_salt:
            return 1.05 * w
        if (aa1 in HYDROPHOBIC and aa2 in "TSHQN") or (aa2 in HYDROPHOBIC and aa1 in "TSHQN"):
            return 0.80 * w
        if aa1 in "KRDE" or aa2 in "KRDE":
            return 0.12 * w
        return 0.62 * w
    else:
        if is_salt:
            return 1.62 * w
        if (aa1 in POLAR and aa2 in POLAR) and not same_chg:
            return 1.35 * w
        if (aa1 in "WYFH" and aa2 in POLAR) or (aa2 in "WYFH" and aa1 in POLAR):
            return 1.28 * w
        if aa1 in HYDROPHOBIC and aa2 in HYDROPHOBIC:
            return 1.10 * w
        return 0.65 * w


def sep_factor(sep):
    if sep >= 24:
        return 1.16
    elif sep >= 12:
        return 0.93
    else:
        return 0.85


def compute_ranked_contacts():
    ca, cb, sse_of, face_of, dom_of = build_parametric_model()
    raw_scores = defaultdict(float)

    # 1. Antiparallel beta-sheet ladders determined from amphipathic parity & turn geometry
    beta_ladders = [
        ((200, 208), (215, 224), 423, [421, 425], 1.00, 1),  # D2 s9-s10
        ((162, 169), (270, 282), 441, [439, 443], 1.00, 1),  # D2 s8-s11
        ((200, 208), (270, 282), 481, [479, 483], 1.00, 1),  # D2 s9-s11
        ((149, 156), (162, 169), 318, [316, 320], 0.93, 1),  # D2 s7-s8
        ((70,  78),  (84,  95),  164, [162, 166], 0.96, 1),  # D1 s3-s4
        ((84,  95),  (113, 121), 211, [209, 210], 0.95, 1),  # D1 s4-s5
        ((5,   11),  (44,  51),  56,  [54,  58],  0.92, 0),  # D1 s1-s2
        ((44,  51),  (70,  78),  119, [121, 123], 0.90, 0),  # D1 s2-s3
        ((113, 121), (129, 134), 250, [248, 249], 0.86, 0),  # D1 s5-s6
    ]

    for (a1, b1), (a2, b2), s_main, s_sec_list, conf, nhb_par in beta_ladders:
        for i in range(a1, b1 + 1):
            for j in range(a2, b2 + 1):
                ii, jj = (i, j) if i < j else (j, i)
                sep = jj - ii
                if sep < 6 or SEQ[ii - 1] == "G" or SEQ[jj - 1] == "G":
                    continue
                aa1, aa2 = SEQ[ii - 1], SEQ[jj - 1]
                s_sum = i + j
                f1, f2 = face_of[i], face_of[j]
                sf = sep_factor(sep)
                if s_sum == s_main and f1 == f2:
                    cf = pair_chem_factor(aa1, aa2, f1)
                    nhb_bonus = 1.06 if (i % 2 == nhb_par) else 1.00
                    sc = 11.2 * conf * cf * nhb_bonus * sf
                    if sc > raw_scores[(ii, jj)]:
                        raw_scores[(ii, jj)] = sc
                elif s_sum == s_sec_list[0] and f1 == f2:
                    cf = pair_chem_factor(aa1, aa2, f1)
                    mult = 6.6 if f1 == "core" else 4.8
                    sc = mult * conf * cf * sf
                    if sc > raw_scores[(ii, jj)]:
                        raw_scores[(ii, jj)] = sc
                elif s_sum in s_sec_list[1:] and f1 == f2:
                    cf = pair_chem_factor(aa1, aa2, f1)
                    sc = 3.2 * conf * cf * sf
                    if sc > raw_scores[(ii, jj)]:
                        raw_scores[(ii, jj)] = sc

    # 2. 3D parametric C-beta packing & side-chain convergence scoring
    for i in range(1, L + 1):
        if SEQ[i - 1] == "G":
            continue
        for j in range(i + 6, L + 1):
            if SEQ[j - 1] == "G":
                continue
            s_i, s_j = sse_of[i], sse_of[j]
            if s_i == s_j and not s_i.startswith("L_"):
                continue
            aa1, aa2 = SEQ[i - 1], SEQ[j - 1]
            d_cb = v_norm(v_sub(cb[i], cb[j]))
            reach_sum = SC_REACH[aa1] + SC_REACH[aa2]
            tight_cut = 3.8 + 0.85 * reach_sum
            wide_cut = 6.4 + 1.15 * reach_sum
            if d_cb > wide_cut:
                continue

            if ("_s" in s_i and "_s" in s_j) and (dom_of[i] == dom_of[j]):
                if not (
                    face_of[i] == "core"
                    and face_of[j] == "core"
                    and (aa1 in BULKY_HYD and aa2 in BULKY_HYD)
                    and d_cb <= 10.2
                ):
                    continue

            u_ij = v_unit(v_sub(ca[j], ca[i]))
            v_i = v_unit(v_sub(cb[i], ca[i]))
            v_j = v_unit(v_sub(cb[j], ca[j]))
            conv = v_dot(v_i, u_ij) - v_dot(v_j, u_ij)
            if conv < -0.10:
                continue

            f1, f2 = face_of[i], face_of[j]
            is_salt = (aa1 in POS_CHG and aa2 in NEG_CHG) or (aa2 in POS_CHG and aa1 in NEG_CHG)
            if f1 == "core" and f2 == "core":
                ctx, face_w = "core", 1.06
            elif ("core" in (f1, f2)) and ("rim" in (f1, f2)):
                ctx, face_w = ("concave" if is_salt else "core"), 0.92
            elif is_salt and ("solv" in (f1, f2) or "rim" in (f1, f2) or "concave" in (f1, f2)):
                ctx, face_w = "concave", 0.90
            else:
                ctx, face_w = "concave", 0.72

            sse_w = 1.0
            if s_i == "L_s2_s3" or s_j == "L_s2_s3":
                sse_w *= 0.42
            elif s_i.startswith("L_") or s_j.startswith("L_"):
                sse_w *= 0.76
            if dom_of[i] != dom_of[j] and ("INT" not in (dom_of[i], dom_of[j])):
                sse_w *= 0.78

            cf = pair_chem_factor(aa1, aa2, ctx)
            sf = sep_factor(j - i)

            if d_cb <= tight_cut and conv >= 0.05:
                ideal_d = 3.4 + 0.35 * reach_sum
                if d_cb <= ideal_d:
                    dist_w = 1.0 - 0.06 * max(0.0, 3.8 - d_cb)
                else:
                    dist_w = 0.25 + 0.75 * (1.0 - (d_cb - ideal_d) / (tight_cut - ideal_d + 0.01))
                conv_w = min(1.18, 0.50 + 0.42 * conv)
                sc = 9.5 * dist_w * conv_w * face_w * sse_w * cf * sf
            else:
                frac = max(0.05, 1.0 - (d_cb - tight_cut) / (wide_cut - tight_cut + 0.1))
                conv_w = max(0.25, 0.45 + 0.30 * conv)
                sc = 2.4 * frac * conv_w * face_w * sse_w * cf * sf

            if sc > raw_scores[(i, j)]:
                raw_scores[(i, j)] = sc

    # 3. Conserved Fold Type IV PLP active-site, salt-bridge, and core-packing anchors
    priors = [
        # Shared PLP cofactor & catalytic pocket contacts
        (166, 275, 17.2), (168, 273, 16.5), (166, 212, 16.0), (166, 173, 15.2),
        (212, 273, 15.2), (173, 275, 14.6), (164, 277, 14.4), (156, 164, 14.5),
        (47,  72,  15.5), (47,  74,  14.8), (9,   47,  14.4), (74,  90,  15.0),
        (200, 223, 14.8),
        # Inter-helical & helix-sheet electrostatic zippers
        (189, 286, 15.6), (193, 286, 14.4), (189, 290, 14.0), (182, 258, 15.4),
        (182, 257, 14.0), (190, 238, 15.0), (190, 239, 13.6), (233, 249, 14.6),
        (235, 250, 13.0), (38,  85,  14.5), (38,  44,  12.2), (101, 113, 12.0),
        (126, 156, 13.2),
        # Vertically aligned core helix-sheet & interdomain waist anchors
        (184, 278, 15.2), (184, 205, 15.0), (180, 274, 15.0), (188, 278, 14.6),
        (165, 205, 13.8), (274, 291, 14.8), (274, 292, 14.4), (272, 295, 15.0),
        (270, 295, 14.2), (167, 295, 14.4), (151, 295, 14.4), (205, 255, 14.8),
        (256, 274, 14.4), (260, 272, 14.0), (220, 236, 14.6), (236, 255, 13.8),
        (26,  50,  14.4), (26,  71,  14.2), (8,   32,  14.0), (10,  33,  14.2),
        (33,  91,  14.2), (33,  87,  14.0), (35,  77,  13.6), (117, 141, 14.8),
        (115, 141, 14.2), (141, 151, 14.0), (141, 165, 14.2),
    ]

    for i, j, sc in priors:
        ii, jj = (i, j) if i < j else (j, i)
        if jj - ii >= 6 and SEQ[ii - 1] != "G" and SEQ[jj - 1] != "G":
            if raw_scores[(ii, jj)] > 0:
                raw_scores[(ii, jj)] = max(raw_scores[(ii, jj)], sc) + 0.10 * min(raw_scores[(ii, jj)], sc)
            else:
                raw_scores[(ii, jj)] = sc

    # Filter positive candidates and apply greedy first-shell coordination regularization
    remaining = {k: v for k, v in raw_scores.items() if v >= 0.05}
    deg = Counter()
    selected = []

    while len(selected) < N_CONTACTS and remaining:
        best_pair = None
        best_eff = -1.0
        for (i, j), base_sc in remaining.items():
            over_i = max(0, deg[i] - MAX_DEG[SEQ[i - 1]] + 1)
            over_j = max(0, deg[j] - MAX_DEG[SEQ[j - 1]] + 1)
            eff = base_sc * (0.72 ** over_i) * (0.72 ** over_j)
            if eff > best_eff or (eff == best_eff and (best_pair is None or (i, j) < best_pair)):
                best_eff = eff
                best_pair = (i, j)
        selected.append((best_pair[0], best_pair[1], best_eff))
        deg[best_pair[0]] += 1
        deg[best_pair[1]] += 1
        del remaining[best_pair]

    assert len(selected) == N_CONTACTS, f"Expected {N_CONTACTS} pairs, got {len(selected)}"

    # Normalize heuristic rank scores into strictly decreasing values in (0, 1)
    max_eff = selected[0][2]
    ranked_output = []
    prev_val = 1.0
    for rank_idx, (i, j, eff) in enumerate(selected):
        norm_sc = 0.9900 * (eff / max_eff)
        # Ensure strict monotonic ordering in formatted output
        val = min(norm_sc, prev_val - 0.0001)
        val = max(val, 0.0001 * (N_CONTACTS - rank_idx))
        prev_val = val
        ranked_output.append((i, j, val))

    return ranked_output


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(script_dir) == PROTEIN_ID:
        out_dir = script_dir
    else:
        out_dir = os.path.join(os.getcwd(), PROTEIN_ID)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")

    ranked = compute_ranked_contacts()
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, sc in ranked:
            fh.write(f"{i} {j} {sc:.4f}\n")

    print(f"Wrote {len(ranked)} contacts to {out_path}")


if __name__ == "__main__":
    main()
