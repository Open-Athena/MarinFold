#!/usr/bin/env python3
"""
Heuristic side-chain contact prediction for protein_731470 from sequence alone.

Method:
1. Periodicity & burial analysis:
   - Identifies amphipathic beta-strands (period 2) vs doubly-buried central
     beta-strands, Pro/Gly turn boundaries, and amphipathic alpha-helices
     (period 3.6, N-cap boxes, and helical-wheel phase continuity across P119).
2. 3-layer beta/beta/alpha globular fold model (Rg ~ 12 A) + topological ensemble:
   - Outer Sheet A: antiparallel meander beta1(6-15) - beta2(20-28) - beta3(35-42),
     solvent-exposed on one face and hydrophobic on the inner Core-1 face.
   - Central Sheet B & extensions: antiparallel meander beta4(53-59) - beta5(65-70)
     - beta6(73-78) - beta7(84-90), parallel beta8(103-107), antiparallel edge
     beta9(137-142) and hairpin beta10a(164-167)-beta10b(172-175), buried on both
     faces between Sheet A / flank helices and the main helical layer.
   - Helical layer: 25-residue P119-kinked diagonal crossover helix alpha1(108-132),
     packing helix alpha2(145-156), and C-terminal capping helix alpha3(176-186).
   - Includes ensemble weights for the main alternative topologies (shifted Sheet A/B
     packing with beta2-beta3 sum=62, and parallel beta8-beta9 Rossmannoid placement).
3. Heuristic ranking (not calibrated probabilities):
   - Combines straight-across beta-ladder H-bond/pleat geometry (both hydrophobic
     core rungs and solvent-face polar/salt-bridge rungs), 3D head-on knobs-into-holes
     side-chain packing (CB-CB tightness and CA->CB inward orientation), and rim
     salt bridges, regularized by per-residue coordination capacity.
"""

import math
import os

PROTEIN_ID = "protein_731470"
SEQ = (
    "GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLD"
    "DSLPFCSIVVPSKLFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQ"
    "EMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQ"
    "KLSALK"
)
L = len(SEQ)
N_CONTACTS = 353

# Empirical pyconfind side-chain contact propensities (G excluded; A/S/T low; large high)
SC_PROP = {
    "G": 0.00,
    "A": 0.20, "S": 0.32, "T": 0.40, "P": 0.35,
    "N": 0.58, "D": 0.74, "C": 0.78, "H": 0.84,
    "V": 0.86, "Q": 0.84, "E": 0.86, "K": 0.85, "R": 0.95,
    "M": 0.92, "I": 0.97, "L": 0.98, "F": 1.00, "Y": 0.98, "W": 1.00,
}

# Approximate side-chain reach beyond CB (Angstroms)
SC_REACH = {
    "G": 0.0, "A": 1.5, "S": 2.0, "C": 2.2, "P": 1.9, "T": 2.1, "D": 2.5,
    "N": 2.5, "V": 2.3, "E": 3.1, "Q": 3.1, "H": 3.0, "M": 3.2, "I": 2.8,
    "L": 2.9, "K": 3.7, "R": 4.1, "F": 3.4, "Y": 3.6, "W": 3.7,
}

# Typical upper comfort coordination degree before hub saturation penalty
MAX_COMFORT_DEG = {
    "G": 0.0, "A": 1.3, "S": 1.8, "T": 2.1, "P": 1.6,
    "N": 2.2, "D": 2.7, "C": 3.2, "H": 3.5, "V": 3.4,
    "E": 3.1, "Q": 3.0, "K": 3.0, "R": 3.6,
    "M": 3.8, "I": 4.2, "L": 4.2, "F": 4.5, "Y": 4.4, "W": 4.6,
}

HYD_SET = set("FILMVWCY")
ALK_SET = set("FILMVW")
POS_SET = set("KRH")
NEG_SET = set("DE")
POL_SET = set("KRHDESTNQ")


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_len(a):
    return math.sqrt(v_dot(a, a))


def v_norm(a):
    length = v_len(a)
    return (a[0] / length, a[1] / length, a[2] / length) if length > 1e-8 else (0.0, 0.0, 1.0)


def rot_z(pt, deg, cx=0.0, cy=0.0):
    rad = math.radians(deg)
    dx, dy = pt[0] - cx, pt[1] - cy
    return (
        cx + dx * math.cos(rad) - dy * math.sin(rad),
        cy + dx * math.sin(rad) + dy * math.cos(rad),
        pt[2],
    )


def build_state(variant="primary"):
    """Construct coarse-grained CA, CB, side-chain unit vectors, and burial roles."""
    ca = [None] * (L + 1)
    usc = [None] * (L + 1)
    elem = ["loop"] * (L + 1)
    role = ["solv"] * (L + 1)
    conf_elem = [0.58] * (L + 1)

    def place_strand(
        res_start, res_end, x0, y_start, y_dir, z_base, n_vec,
        tag, odd_role, even_role, c_el=0.95, rot_xy=0.0, shift_x=0.0, shift_y=0.0
    ):
        nv = v_norm(n_vec)
        for idx, r in enumerate(range(res_start, res_end + 1)):
            y = y_start + y_dir * idx * 3.20
            p = (x0, y, z_base)
            if abs(rot_xy) > 1e-4:
                p = rot_z(p, rot_xy, cx=0.0, cy=0.0)
            p = (p[0] + shift_x, p[1] + shift_y, p[2])
            ca[r] = p
            sgn = 1.0 if (idx % 2 == 0) else -1.0
            u = v_scale(nv, sgn)
            if abs(rot_xy) > 1e-4:
                u = rot_z(u, rot_xy, cx=0.0, cy=0.0)
            usc[r] = v_norm(u)
            elem[r] = tag
            raw_role = odd_role if (idx % 2 == 0) else even_role
            # Charged residues on edge/rim snorkel rather than acting as pure alkane core
            if SEQ[r - 1] in "KRDE" and raw_role in ("core1", "core2"):
                role[r] = "rim"
            else:
                role[r] = raw_role
            conf_elem[r] = c_el

    # Outer Sheet A: antiparallel beta1 - beta2 - beta3
    rot_a = -20.0 if variant != "alt_sheet" else +16.0
    sh_x = +0.4 if variant != "alt_sheet" else +1.8
    sh_y = -1.2 if variant != "alt_sheet" else +0.4

    place_strand(
        6, 15, x0=+4.2, y_start=-12.0, y_dir=+1, z_base=+7.4, n_vec=(+0.20, 0.0, +0.98),
        tag="beta1", odd_role="solv", even_role="core1", c_el=0.95,
        rot_xy=rot_a, shift_x=sh_x, shift_y=sh_y,
    )
    place_strand(
        20, 28, x0=-0.5, y_start=+16.8, y_dir=-1, z_base=+7.9, n_vec=(0.0, 0.0, -1.0),
        tag="beta2", odd_role="core1", even_role="solv", c_el=0.97,
        rot_xy=rot_a, shift_x=sh_x, shift_y=sh_y,
    )
    if variant == "alt_sheet":
        place_strand(
            34, 42, x0=-5.2, y_start=-8.8, y_dir=+1, z_base=+7.3, n_vec=(-0.22, 0.0, -0.97),
            tag="beta3", odd_role="core1", even_role="solv", c_el=0.92,
            rot_xy=rot_a, shift_x=sh_x, shift_y=sh_y,
        )
    else:
        place_strand(
            35, 42, x0=-5.2, y_start=-12.0, y_dir=+1, z_base=+7.3, n_vec=(-0.22, 0.0, +0.97),
            tag="beta3", odd_role="solv", even_role="core1", c_el=0.95,
            rot_xy=rot_a, shift_x=sh_x, shift_y=sh_y,
        )

    # Central Sheet B (beta4..beta8)
    place_strand(
        53, 59, x0=-6.8, y_start=+9.6, y_dir=-1, z_base=-0.2, n_vec=(-0.15, 0.0, +0.99),
        tag="beta4", odd_role="core1", even_role="core2", c_el=0.96,
    )
    place_strand(
        65, 70, x0=-2.2, y_start=-6.4, y_dir=+1, z_base=+0.2, n_vec=(0.0, 0.0, -1.0),
        tag="beta5", odd_role="core2", even_role="core1", c_el=0.97,
    )
    place_strand(
        73, 78, x0=+2.4, y_start=+9.6, y_dir=-1, z_base=+0.2, n_vec=(0.0, 0.0, +1.0),
        tag="beta6", odd_role="core1", even_role="core2", c_el=0.96,
    )
    place_strand(
        84, 90, x0=+7.0, y_start=-9.6, y_dir=+1, z_base=-0.2, n_vec=(+0.18, 0.0, +0.98),
        tag="beta7", odd_role="core1", even_role="core2", c_el=0.96,
    )
    place_strand(
        103, 107, x0=+10.4, y_start=-3.2, y_dir=+1, z_base=-2.2, n_vec=(+0.45, 0.0, +0.89),
        tag="beta8", odd_role="core1", even_role="core2", c_el=0.94,
    )

    # Edge segment seg8 (92..100) crossing +X/+Z flank from Top of beta7 to Bottom of beta8
    for idx, r in enumerate(range(92, 101)):
        y = +8.8 - idx * 1.75
        x = +9.0 + math.sin(idx * 0.4) * 1.1
        z = +4.4
        ca[r] = (x, y, z)
        elem[r] = "seg8"
        conf_elem[r] = 0.70
        if r in (92, 93, 96, 97, 99, 100):
            usc[r] = v_norm((-0.45, 0.0, -0.89))
            role[r] = "core1"
        else:
            usc[r] = v_norm((+0.55, 0.0, +0.83))
            role[r] = "solv"

    def place_helix(
        res_start, res_end, p_start, p_end, core_target_vec,
        ref_res, ref_angle_deg=0.0, tag="alpha", c_el=0.92
    ):
        axis = v_norm(v_sub(p_end, p_start))
        proj = v_sub(core_target_vec, v_scale(axis, v_dot(core_target_vec, axis)))
        e1 = v_norm(proj)
        e2 = (
            axis[1] * e1[2] - axis[2] * e1[1],
            axis[2] * e1[0] - axis[0] * e1[2],
            axis[0] * e1[1] - axis[1] * e1[0],
        )
        n = res_end - res_start
        for idx, r in enumerate(range(res_start, res_end + 1)):
            frac = idx / max(1, n)
            center = (
                p_start[0] + frac * (p_end[0] - p_start[0]),
                p_start[1] + frac * (p_end[1] - p_start[1]),
                p_start[2] + frac * (p_end[2] - p_start[2]),
            )
            ang = math.radians((r - ref_res) * 100.0 + ref_angle_deg)
            radial = v_norm(v_add(v_scale(e1, math.cos(ang)), v_scale(e2, math.sin(ang))))
            ca[r] = v_add(center, v_scale(radial, 2.25))
            usc[r] = radial
            elem[r] = tag
            if SEQ[r - 1] in "KRDENQP":
                role[r] = "solv"
            else:
                role[r] = "core2" if math.cos(ang) > 0.18 else "solv"
            conf_elem[r] = c_el

    if variant != "alt_rossmann":
        place_strand(
            137, 142, x0=-10.2, y_start=-6.4, y_dir=+1, z_base=-1.8, n_vec=(+0.42, 0.0, -0.91),
            tag="beta9", odd_role="core2", even_role="core1", c_el=0.90,
        )
        place_strand(
            164, 167, x0=-11.4, y_start=-3.2, y_dir=+1, z_base=+2.2, n_vec=(+0.88, 0.0, -0.47),
            tag="beta10a", odd_role="core1", even_role="core2", c_el=0.89,
        )
        place_strand(
            172, 175, x0=-10.6, y_start=+6.4, y_dir=-1, z_base=+6.2, n_vec=(+0.78, 0.0, -0.62),
            tag="beta10b", odd_role="core1", even_role="solv", c_el=0.90,
        )

        place_helix(
            108, 118, p_start=(+8.8, +6.5, -8.1), p_end=(+0.6, +0.4, -8.3),
            core_target_vec=(-0.1, 0.0, +1.0), ref_res=111, ref_angle_deg=-12.0,
            tag="alpha1", c_el=0.94,
        )
        place_helix(
            119, 132, p_start=(-0.1, +0.0, -8.3), p_end=(-7.8, -6.0, -8.1),
            core_target_vec=(+0.1, 0.0, +1.0), ref_res=129, ref_angle_deg=+10.0,
            tag="alpha1", c_el=0.93,
        )
        place_helix(
            145, 156, p_start=(-9.5, +6.2, -7.8), p_end=(-11.8, -5.2, -7.2),
            core_target_vec=(+0.68, -0.10, +0.72), ref_res=151, ref_angle_deg=-10.0,
            tag="alpha2", c_el=0.91,
        )
        role[127] = "core2"
        role[130] = "core2"
        place_helix(
            176, 186, p_start=(-14.8, -4.2, -1.2), p_end=(-13.2, +6.8, +0.5),
            core_target_vec=(+0.96, 0.0, +0.28), ref_res=182, ref_angle_deg=-8.0,
            tag="alpha3", c_el=0.90,
        )
    else:
        place_strand(
            137, 142, x0=+12.2, y_start=-3.2, y_dir=+1, z_base=+1.8, n_vec=(-0.85, 0.0, -0.52),
            tag="beta9", odd_role="core1", even_role="core2", c_el=0.86,
        )
        place_strand(
            164, 167, x0=+11.5, y_start=-3.2, y_dir=+1, z_base=+5.8, n_vec=(-0.75, 0.0, -0.66),
            tag="beta10a", odd_role="core2", even_role="core1", c_el=0.86,
        )
        place_strand(
            172, 175, x0=+8.8, y_start=+6.4, y_dir=-1, z_base=+7.4, n_vec=(-0.55, 0.0, -0.83),
            tag="beta10b", odd_role="core1", even_role="solv", c_el=0.86,
        )

        place_helix(
            108, 118, p_start=(+8.8, +6.5, -8.1), p_end=(+0.5, -0.5, -8.3),
            core_target_vec=(0.0, 0.0, +1.0), ref_res=111, ref_angle_deg=-12.0,
            tag="alpha1", c_el=0.92,
        )
        place_helix(
            119, 132, p_start=(+1.2, -1.0, -8.3), p_end=(+9.5, -6.2, -7.9),
            core_target_vec=(-0.2, 0.0, +0.98), ref_res=129, ref_angle_deg=+10.0,
            tag="alpha1", c_el=0.90,
        )
        place_helix(
            145, 156, p_start=(+11.5, +6.2, -6.8), p_end=(+12.8, -5.2, -6.2),
            core_target_vec=(-0.72, 0.0, +0.69), ref_res=151, ref_angle_deg=-10.0,
            tag="alpha2", c_el=0.86,
        )
        role[127] = "core2"
        role[130] = "core2"
        place_helix(
            176, 186, p_start=(+15.2, -4.2, +1.5), p_end=(+14.0, +6.8, +2.5),
            core_target_vec=(-0.95, 0.0, -0.31), ref_res=182, ref_angle_deg=-8.0,
            tag="alpha3", c_el=0.86,
        )

    b3_start = 34 if variant == "alt_sheet" else 35
    loop_ranges = [
        (1, 5, (4.5, -14.8, +7.5), ca[6]),
        (16, 19, ca[15], ca[20]),
        (29, b3_start - 1, ca[28], ca[b3_start]),
        (43, 52, ca[42], ca[53]),
        (60, 64, ca[59], ca[65]),
        (71, 72, ca[70], ca[73]),
        (79, 83, ca[78], ca[84]),
        (91, 91, ca[90], ca[92]),
        (101, 102, ca[100], ca[103]),
        (133, 136, ca[132], ca[137]),
        (143, 144, ca[142], ca[145]),
        (157, 163, ca[156], ca[164]),
        (168, 171, ca[167], ca[172]),
    ]
    for s, e, p0, p1 in loop_ranges:
        n = e - s + 2
        for idx, r in enumerate(range(s, e + 1), start=1):
            f = idx / n
            mid = math.sin(math.pi * f)
            y_bulge = 1.4 * mid if (p0[1] > 0 and p1[1] > 0) else (-1.4 * mid if (p0[1] < 0 and p1[1] < 0) else 0.0)
            pos = (
                p0[0] + f * (p1[0] - p0[0]),
                p0[1] + f * (p1[1] - p0[1]) + y_bulge,
                p0[2] + f * (p1[2] - p0[2]),
            )
            ca[r] = pos
            conf_elem[r] = 0.56
            if SEQ[r - 1] in HYD_SET:
                usc[r] = v_norm(v_sub((0.0, pos[1] * 0.35, 0.0), pos))
                role[r] = "edge"
            else:
                usc[r] = v_norm(v_sub(pos, (0.0, pos[1] * 0.35, 0.0)))
                role[r] = "solv"

    cb = [None] * (L + 1)
    for r in range(1, L + 1):
        cb[r] = v_add(ca[r], v_scale(usc[r], 1.53))
    return ca, cb, usc, elem, role, conf_elem


def chem_compat(aa, bb, same_ladder=False, both_buried=False):
    """Chemical compatibility factor for tight side-chain contacts."""
    is_sb = (aa in POS_SET and bb in NEG_SET) or (bb in POS_SET and aa in NEG_SET)
    if is_sb:
        return 1.38 if same_ladder else 1.26
    if aa in HYD_SET and bb in HYD_SET:
        return 1.18 if both_buried else 1.05
    # Cys-His or Cys-Ser/Thr buried polar/thiol packing
    if ("C" in (aa, bb)) and any(x in (aa, bb) for x in "HST"):
        return 1.04 if (same_ladder or both_buried) else 0.85
    hb_set = set("HSTNQYDEKR")
    if aa in hb_set and bb in hb_set:
        if (aa in POS_SET and bb in POS_SET and not (aa == "H" and bb == "H")) or (aa in NEG_SET and bb in NEG_SET):
            return 0.10
        if same_ladder:
            return 1.18
        if both_buried and any(x in (aa, bb) for x in "HYSTQ"):
            return 1.04
        return 0.90
    if (aa in (ALK_SET | {"C"}) and bb in set("DN")) or (bb in (ALK_SET | {"C"}) and aa in set("DN")):
        return 0.32
    if (aa in (ALK_SET | {"C"}) and bb in set("KRQE")) or (bb in (ALK_SET | {"C"}) and aa in set("KRQE")):
        return 0.54
    return 0.72


def generate_contacts():
    states = [
        ("primary", 0.74, build_state("primary")),
        ("alt_sheet", 0.14, build_state("alt_sheet")),
        ("alt_rossmann", 0.12, build_state("alt_rossmann")),
    ]

    # Straight-across beta-ladder definitions: (s1, e1, s2, e2, mode, param, conf)
    ladders = [
        (6, 15, 20, 28, "anti", 35, 1.00),      # beta1 x beta2 hairpin
        (20, 28, 35, 42, "anti", 64, 0.97),     # beta2 x beta3 meander (primary)
        (20, 28, 34, 42, "anti", 62, 0.70),     # beta2 x beta3 meander (alt)
        (53, 59, 65, 70, "anti", 123, 1.00),    # beta4 x beta5 hairpin
        (65, 70, 73, 78, "anti", 143, 0.98),    # beta5 x beta6 hairpin (2-aa PS turn)
        (73, 78, 84, 90, "anti", 163, 0.99),    # beta6 x beta7 hairpin (PTQPT turn)
        (85, 90, 102, 107, "para", 17, 0.91),   # beta7 x beta8 parallel ladder
        (96, 100, 103, 107, "anti", 203, 0.76), # seg8 x beta8 crossover
        (53, 59, 137, 142, "anti", 195, 0.90),  # beta4 x beta9 antiparallel edge
        (103, 107, 137, 142, "para", 34, 0.70), # beta8 x beta9 alt Rossmannoid
        (138, 142, 164, 167, "para", 26, 0.82), # beta9 x beta10a
        (164, 167, 172, 175, "anti", 339, 0.95),# beta10a x beta10b hairpin
    ]

    ladder_bonus = {}
    for s1, e1, s2, e2, mode, param, lconf in ladders:
        for i in range(s1, e1 + 1):
            j = (param - i) if mode == "anti" else (i + param)
            if s2 <= j <= e2:
                a, b = min(i, j), max(i, j)
                if b - a >= 6 and SEQ[a - 1] != "G" and SEQ[b - 1] != "G":
                    ladder_bonus[(a, b)] = max(ladder_bonus.get((a, b), 0.0), lconf)

    def score_pair_in_state(i, j, state_data):
        ca, cb, usc, elem, role, conf_elem = state_data
        aa, bb = SEQ[i - 1], SEQ[j - 1]
        if elem[i] == elem[j] and elem[i] != "loop":
            return 0.0

        prop = math.sqrt(SC_PROP[aa] * SC_PROP[bb])
        if aa in "ASTP" and bb in "ASTP":
            prop *= 0.42

        both_buried = (role[i] in ("core1", "core2") and role[j] in ("core1", "core2"))
        dca = v_len(v_sub(ca[i], ca[j]))
        dcb = v_len(v_sub(cb[i], cb[j]))
        if dca > 13.8 or dcb > 9.5:
            return 0.0

        v_ij = v_norm(v_sub(ca[j], ca[i]))
        v_ji = (-v_ij[0], -v_ij[1], -v_ij[2])
        d1 = v_dot(usc[i], v_ij)
        d2 = v_dot(usc[j], v_ji)
        same_dir = v_dot(usc[i], usc[j])

        best = 0.0
        # 1. Core & interface knobs-into-holes packing
        if (d1 > 0.14 and d2 > 0.14) or (abs(d1) < 0.35 and abs(d2) < 0.35 and same_dir > 0.65 and dcb <= 5.8):
            orient = 1.0 if (d1 > 0.44 and d2 > 0.44) else (0.90 if (d1 > 0.24 and d2 > 0.24) else 0.78)
            reach_adj = (SC_REACH[aa] + SC_REACH[bb] - 4.8) * 0.36
            d_eff = dcb - reach_adj
            if d_eff <= 7.2:
                if d_eff <= 5.1:
                    dist_s = 1.00
                elif d_eff <= 6.3:
                    dist_s = 1.00 - 0.33 * ((d_eff - 5.1) / 1.2)
                else:
                    dist_s = 0.67 * (1.0 - (d_eff - 6.3) / 0.95)
                if dist_s > 0:
                    cc = chem_compat(aa, bb, same_ladder=False, both_buried=both_buried)
                    c_pair = math.sqrt(conf_elem[i] * conf_elem[j])
                    lr_mult = 1.15 if (j - i >= 24 and both_buried) else (1.08 if j - i >= 24 else 0.90)
                    best = max(best, 0.98 * dist_s * orient * prop * cc * c_pair * lr_mult)

        # 2. Surface / rim salt bridges & polar H-bonds
        is_sb = (aa in POS_SET and bb in NEG_SET) or (bb in POS_SET and aa in NEG_SET)
        is_hb = (aa in POL_SET and bb in POL_SET) and not (
            (aa in POS_SET and bb in POS_SET) or (aa in NEG_SET and bb in NEG_SET)
        )
        if (is_sb or is_hb) and dca <= 10.8 and dcb <= 9.0:
            if d1 > -0.20 and d2 > -0.20 and same_dir > -0.32:
                reach_sum = SC_REACH[aa] + SC_REACH[bb]
                gap = dcb - reach_sum
                if gap <= 2.3:
                    sb_dist = 1.0 if gap <= 0.5 else max(0.0, 1.0 - (gap - 0.5) / 1.8)
                    mult = 1.12 if is_sb else 0.86
                    c_pair = math.sqrt(conf_elem[i] * conf_elem[j])
                    lr_m = 1.10 if j - i >= 24 else 0.98
                    best = max(best, mult * sb_dist * prop * c_pair * lr_m)

        return best

    role_primary = states[0][2][4]
    candidates = []
    for i in range(1, L + 1):
        aa = SEQ[i - 1]
        if aa == "G":
            continue
        for j in range(i + 6, L + 1):
            bb = SEQ[j - 1]
            if bb == "G":
                continue

            ens_pack = 0.0
            max_single = 0.0
            for sname, w, sdata in states:
                sp = score_pair_in_state(i, j, sdata)
                ens_pack += w * sp
                max_single = max(max_single, (0.88 if sname == "primary" else 0.50) * sp)

            score = max(ens_pack, max_single)

            # High-certainty straight-across beta-ladder contacts
            if (i, j) in ladder_bonus:
                lconf = ladder_bonus[(i, j)]
                prop = math.sqrt(SC_PROP[aa] * SC_PROP[bb])
                if aa in "ASTP" and bb in "ASTP":
                    prop *= 0.42
                both_bur = (role_primary[i] in ("core1", "core2") and role_primary[j] in ("core1", "core2"))
                cc = chem_compat(aa, bb, same_ladder=True, both_buried=both_bur)
                bur_mult = 1.10 if both_bur else 1.01
                l_score = 1.04 * lconf * prop * cc * bur_mult
                score = max(score, l_score) + 0.07 * min(score, l_score)

            if score > 0.05:
                candidates.append((score, i, j))

    candidates.sort(reverse=True)
    selected = []
    deg = [0] * (L + 1)
    pool = list(candidates)

    while len(selected) < N_CONTACTS and pool:
        best_idx = -1
        best_adj = -1.0
        for idx, (raw_s, i, j) in enumerate(pool):
            if raw_s <= best_adj:
                break
            mi = MAX_COMFORT_DEG[SEQ[i - 1]]
            mj = MAX_COMFORT_DEG[SEQ[j - 1]]
            pi = 1.0 if deg[i] < mi else (0.80 ** (deg[i] - mi + 1.0))
            pj = 1.0 if deg[j] < mj else (0.80 ** (deg[j] - mj + 1.0))
            adj_s = raw_s * pi * pj
            if adj_s > best_adj:
                best_adj = adj_s
                best_idx = idx
        _, bi, bj = pool.pop(best_idx)
        selected.append((best_adj, bi, bj))
        deg[bi] += 1
        deg[bj] += 1

    # Rescale heuristic rank scores monotonically into (0.1000, 0.9900)
    s_max = selected[0][0]
    s_min = selected[-1][0]
    ranked_output = []
    prev_val = 1.0
    for raw_val, i, j in selected:
        norm_val = 0.1000 + 0.8900 * ((raw_val - s_min) / max(1e-9, s_max - s_min))
        if norm_val >= prev_val:
            norm_val = prev_val - 0.0001
        norm_val = round(norm_val, 4)
        if norm_val >= prev_val:
            norm_val = round(prev_val - 0.0001, 4)
        prev_val = norm_val
        ranked_output.append((i, j, norm_val))

    return ranked_output


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    ranked = generate_contacts()
    assert len(ranked) == N_CONTACTS, f"Expected {N_CONTACTS} contacts, got {len(ranked)}"
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, sc in ranked:
            assert 1 <= i < j <= L and (j - i) >= 6
            fh.write(f"{i} {j} {sc:.4f}\n")
    print(f"Wrote {len(ranked)} ranked heuristic contacts to {out_path}")


if __name__ == "__main__":
    main()
