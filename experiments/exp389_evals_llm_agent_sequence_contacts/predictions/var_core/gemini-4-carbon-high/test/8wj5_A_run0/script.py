#!/usr/bin/env python3
"""
Contact prediction from sequence alone for protein_8dd5eb.

Approach:
1. Sequence & burial periodicity analysis:
   - Residues 1-4 (GSHM) are a thrombin-cleavage N-terminal vector tag followed
     by a polar low-complexity N-terminal leader (5-11: ADNNSNS).
   - Residues 12-140 (129 aa) form a compact globular alpha+beta domain with an
     Asn/Ile/Lys/Tyr-rich composition typical of an AT-rich organism.
   - Alternating beta-strand amphipathicity (period 2), central all-hydrophobic
     beta-strands, and N/C-capped amphipathic alpha-helices (period 3.6,
     including S29-E30 N-cap + G46 Schellman turn on alpha1, N83 N-cap on
     alpha2, and N126 N-cap + G137-K138-W139 Schellman C-cap on alpha3) define
     eight beta-strands (beta1..beta8) and three alpha-helices (alpha1..alpha3).
2. 3D fold & ensemble packing model:
   - Primary topology (65% weight): compact flattened elliptical 8-stranded
     beta-sandwich/barrel (Sheet A: beta2-beta1-beta3-beta4-beta5; Sheet B:
     beta6-beta7-beta8) where alpha1 packs against the outer hydrophobic patch
     of beta1-beta3 (V14, Y16, F50, M54), alpha2 caps the +x cleft, and the
     Trp-rich C-terminal helix alpha3 (L128, V132, F133, W135, I136, W139) plugs
     the -x sandwich mouth into the central core.
   - Alternative topology (35% weight): open curved 2-layer alpha+beta cradle
     with the same 8-stranded mixed sheet (beta2-beta1-beta3-beta4-beta5-beta6-
     beta7-beta8) backed on one concave core face by parallel helices alpha1,
     alpha2, and alpha3.
3. Side-chain contact scoring:
   - Evaluates clash-free 3D C-alpha, C-beta, and side-chain centroid geometry,
     enforcing side-chain directional convergence, same-face beta-ladder rules,
     first-shell Gabriel steric screening, pyconfind residue-size propensities
     (no Gly, strong penalty on Ala/Ser/Thr, bonus for bulky aromatics/aliphatics
     and cross-strand/helical salt bridges), and soft degree regularization.
   - Outputs heuristic ranking scores (not calibrated probabilities).
"""

import math
import os
from collections import Counter

PROTEIN_ID = "protein_8dd5eb"
SEQ = (
    "GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRT"
    "HCGVVDINLNFFNDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYD"
    "VDYYDNNLKNEVFDWIGKWS"
)
N_CONTACTS = 266


def vec_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vec_norm(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def vec_unit(a):
    n = vec_norm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 0.0)


def vec_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


# Effective side-chain centroid reach from C-alpha along side-chain axis (Angstroms)
SC_REACH = {
    "W": 3.25, "F": 3.00, "Y": 3.15, "R": 3.25, "K": 3.05,
    "I": 2.50, "L": 2.60, "M": 2.80, "V": 2.10, "C": 2.15,
    "H": 2.65, "E": 2.70, "Q": 2.75, "D": 2.30, "N": 2.30,
    "P": 1.85, "T": 1.95, "S": 1.85, "A": 1.50, "G": 0.00,
}

# Effective side-chain interaction radius around centroid (Angstroms)
SC_RAD = {
    "W": 2.50, "F": 2.35, "Y": 2.35, "R": 2.30, "K": 2.20,
    "I": 2.15, "L": 2.15, "M": 2.20, "V": 1.98, "C": 1.90,
    "H": 2.08, "E": 2.10, "Q": 2.10, "D": 1.95, "N": 1.95,
    "P": 1.75, "T": 1.65, "S": 1.55, "A": 1.35, "G": 0.00,
}

# Empirical pyconfind side-chain contact propensity weights by residue size/type
AA_WEIGHT = {
    "W": 1.32, "F": 1.28, "Y": 1.18, "I": 1.18, "L": 1.16, "M": 1.14, "V": 1.08,
    "R": 1.16, "K": 1.06, "E": 1.04, "Q": 1.02, "H": 1.04, "C": 0.96,
    "D": 0.98, "N": 0.92, "P": 0.60, "T": 0.46, "S": 0.42, "A": 0.36, "G": 0.00,
}


def pair_chem_factor(a, b):
    """Physicochemical compatibility multiplier for side-chain contact pairs."""
    hyd_set = set("WFYILMVC")
    pos_set = set("KRH")
    neg_set = set("DE")
    pol_set = set("NQSTHY")

    # Like-charge electrostatic repulsion
    if (a in "KR" and b in "KR") or (a in "DE" and b in "DE"):
        return 0.18
    # Opposite-charge salt bridges
    if (a in "KR" and b in "DE") or (b in "KR" and a in "DE"):
        return 1.50
    if (a == "H" and b in "DE") or (b == "H" and a in "DE"):
        return 1.24
    if a == "H" and b == "H":
        return 1.22
    # Hydrophobic / aromatic core packing
    if a in hyd_set and b in hyd_set:
        return 1.30
    # Cation-pi interaction
    if (a in "KR" and b in "WFY") or (b in "KR" and a in "WFY"):
        return 1.15
    # Tyrosine phenolic H-bond with polar/acidic side chains
    if (a in "DEQN" and b == "Y") or (b in "DEQN" and a == "Y"):
        return 1.08
    # Polar-polar H-bonding (e.g. across solvent face of a beta-ladder)
    if a in (pol_set | pos_set | neg_set) and b in (pol_set | pos_set | neg_set):
        return 1.02
    # Unfavorable burial of charged/polar group against pure aliphatic/Trp side chain
    if (a in "ILVFWM" and b in "DEKRNQ") or (b in "ILVFWM" and a in "DEKRNQ"):
        return 0.24
    return 0.80


def elem_confidence(e_i, e_j):
    """Relative structural confidence of regular secondary-structure elements vs loops."""
    def w(e):
        if e in ("b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "a1", "a2", "a3"):
            return 1.00
        if e == "a3c":  # Schellman C-cap W139
            return 0.94
        if e in ("a1c", "a2c"):
            return 0.76
        return 0.66
    return w(e_i) * w(e_j)


def place_tilted_helix(ca, cb, sc, u_sc, role, elem, nm, s, e, p_start, p_end, target_pt, core_res_list):
    """Place an ideal alpha-helix from p_start to p_end oriented with core_res_list facing target_pt."""
    axis_vec = vec_sub(p_end, p_start)
    h_axis = vec_unit(axis_vec)
    mid = vec_scale(vec_add(p_start, p_end), 0.5)
    to_target = vec_sub(target_pt, mid)
    v_in = vec_unit(vec_sub(to_target, vec_scale(h_axis, vec_dot(to_target, h_axis))))
    v_lat = vec_cross(h_axis, v_in)

    rad = math.radians(100.0)
    sx = sum(math.cos((r - s) * rad) for r in core_res_list)
    sy = sum(math.sin((r - s) * rad) for r in core_res_list)
    phi0 = math.atan2(sy, sx)

    step_len = vec_norm(axis_vec) / max(1, (e - s))
    for r in range(s, e + 1):
        ang = (r - s) * rad - phi0
        base = vec_add(p_start, vec_scale(h_axis, step_len * (r - s)))
        radial = vec_add(vec_scale(v_in, math.cos(ang)), vec_scale(v_lat, math.sin(ang)))
        p_ca = vec_add(base, vec_scale(radial, 2.28))
        tang_h = vec_add(vec_scale(v_in, -math.sin(ang)), vec_scale(v_lat, math.cos(ang)))
        u = vec_unit(
            vec_add(
                vec_add(vec_scale(radial, 0.90), vec_scale(tang_h, -0.26)),
                vec_scale(h_axis, -0.26),
            )
        )
        aa = SEQ[r - 1]
        ca[r], u_sc[r] = p_ca, u
        cb[r] = vec_add(p_ca, vec_scale(u, 1.53 if aa != "G" else 0.0))
        sc[r] = vec_add(p_ca, vec_scale(u, SC_REACH[aa]))
        role[r] = "core" if (r in core_res_list or math.cos(ang) > 0.32) else "solv"
        elem[r] = nm


def place_pt(ca, cb, sc, u_sc, role, elem, r, px, py, pz, tx, ty, tz, r_role="core", nm="loop"):
    """Place a single structured cap/loop anchor residue aiming towards (tx, ty, tz)."""
    u = vec_unit((tx - px, ty - py, tz - pz))
    aa = SEQ[r - 1]
    ca[r], u_sc[r] = (px, py, pz), u
    cb[r] = vec_add((px, py, pz), vec_scale(u, 1.53 if aa != "G" else 0.0))
    sc[r] = vec_add((px, py, pz), vec_scale(u, SC_REACH[aa]))
    role[r], elem[r] = r_role, nm


def build_sandwich_model(y_half=4.48, shift_b34=0, shift_b45=0, shift_b6=0, z_slide=0.0):
    """
    Primary topology: Compact flattened elliptical 8-stranded beta-sandwich/barrel
    (Sheet A: b2-b1-b3-b4-b5; Sheet B: b6-b7-b8) with alpha1 packing on outer Face 2
    of b1-b3, alpha2 capping the +x cleft, and Trp-rich alpha3 plugging the -x mouth.
    """
    ca, cb, sc, u_sc, role, elem, lgrp = {}, {}, {}, {}, {}, {}, {}
    z_67 = -shift_b34
    z_79 = z_67 + shift_b45
    z_99 = shift_b6
    z_112 = z_99
    z_119 = z_112

    strand_specs = [
        ("b2", 1, +2, -5.6, +y_half,  0.0, -1.0, 23, 28, -1, 26,  0,    -1),
        ("b1", 1, +1, -1.0, +y_half,  0.0, -1.0, 12, 16, +1, 15,  0,    -1),
        ("b3", 1,  0, +3.6, +y_half,  0.0, -1.0, 49, 56, -1, 53,  0,    -1),
        ("b4", 1, -1, +7.6, +3.1,    -0.55, -0.83, 64, 72, +1, 67, z_67, -1),
        ("b5", 1, -2, +7.9, -1.3,    -0.85, +0.52, 75, 82, -1, 79, z_79, -1),
        ("b6", 2, -3, +3.6, -y_half,  0.0, +1.0, 97, 102, -1, 99,  z_99, -1),
        ("b7", 2, -4, -1.0, -y_half,  0.0, +1.0, 108, 113, +1, 112, z_112, -1),
        ("b8", 2, -5, -5.6, -y_half,  0.0, +1.0, 118, 125, -1, 119, z_119, -1),
    ]
    for nm, sh_id, x_i, cx, cy, nx, ny, s, e, d_sign, a_res, a_z, a_f in strand_specs:
        n_core = vec_unit((nx, ny, 0.0))
        for r in range(s, e + 1):
            z_step = a_z + d_sign * (r - a_res)
            f = a_f if ((r - a_res) % 2 == 0) else -a_f
            dir_vec = n_core if f == -1 else vec_scale(n_core, -1.0)
            u = vec_unit(vec_add(dir_vec, (0.0, 0.0, d_sign * f * 0.14)))
            p_ca = vec_add((cx, cy, 3.20 * z_step), vec_scale(u, 0.65))
            aa = SEQ[r - 1]
            ca[r], u_sc[r] = p_ca, u
            cb[r] = vec_add(p_ca, vec_scale(u, 1.53 if aa != "G" else 0.0))
            sc[r] = vec_add(p_ca, vec_scale(u, SC_REACH[aa]))
            if nm in ("b1", "b3") and r in (14, 16, 50, 54):
                role[r] = "core2"
            elif nm == "b2" and r == 27:
                role[r] = "core2"
            else:
                role[r] = "core" if f == -1 else "solv"
            elem[r] = nm
            lgrp[r] = (sh_id, x_i, z_step, f)

    # alpha1 (29..39 + I43) across outer Face 2 of b2-b1-b3
    place_tilted_helix(
        ca, cb, sc, u_sc, role, elem, "a1", 29, 39,
        (-4.0, +y_half + 9.0, -6.2 + z_slide),
        (+2.5, +y_half + 9.0, +6.2 + z_slide),
        (-0.2, +y_half, 0.0),
        [33, 34, 37, 38],
    )
    place_pt(ca, cb, sc, u_sc, role, elem, 43, +3.2, +y_half + 7.2, +6.8 + z_slide, +3.4, +y_half, +5.0, "core2", "a1c")

    # alpha2 (82..90 + F92, C93) capping the +x cleft
    place_tilted_helix(
        ca, cb, sc, u_sc, role, elem, "a2", 82, 90,
        (+11.8, -5.0, -6.5 + z_slide),
        (+9.8, -5.4, +4.2 + z_slide),
        (+4.2, -0.5, -1.0),
        [84, 87, 90],
    )
    place_pt(ca, cb, sc, u_sc, role, elem, 92, +6.0, -0.4, +6.2 + z_slide, +3.0, +1.0, +4.0, "core", "a2c")
    place_pt(ca, cb, sc, u_sc, role, elem, 93, +5.4, +0.8, +7.8 + z_slide, +3.5, +3.5, +6.5, "core", "a2c")

    # alpha3 (126..136 + Schellman W139) plugging the -x sandwich mouth (tethered to b8)
    place_tilted_helix(
        ca, cb, sc, u_sc, role, elem, "a3", 126, 136,
        (-10.8, -2.4, -6.5 + z_slide),
        (-9.0, -1.0, +5.2 + z_slide),
        (-2.8, -0.4, 0.0),
        [128, 132, 135, 136],
    )
    place_pt(ca, cb, sc, u_sc, role, elem, 139, -6.8, -1.0, +4.6 + z_slide, -1.5, +0.2, +2.0, "core", "a3c")

    # Structured loop anchors
    place_pt(ca, cb, sc, u_sc, role, elem, 18, +1.2, +y_half + 0.6, +8.8, +3.2, +y_half, +9.8, "loop", "l12")
    place_pt(ca, cb, sc, u_sc, role, elem, 58, +4.8, +1.5, -8.8, +3.0, +2.5, -5.8, "core", "l34")
    place_pt(ca, cb, sc, u_sc, role, elem, 59, +6.2, +6.8, -8.2, +7.5, +4.5, -4.5, "solv", "l34")
    place_pt(ca, cb, sc, u_sc, role, elem, 62, +5.8, +1.0, -8.4, +5.5, +2.5, -5.5, "core", "l34")
    place_pt(ca, cb, sc, u_sc, role, elem, 107, -2.2, -y_half - 1.2, -9.8 + 3.2 * z_112, -5.0, -y_half - 2.0, -9.5 + 3.2 * z_112, "solv", "l67")
    place_pt(ca, cb, sc, u_sc, role, elem, 114, -3.2, -y_half - 1.2, +6.0 + 3.2 * z_112, -5.0, -y_half - 1.5, +4.5 + 3.2 * z_112, "solv", "l78")
    place_pt(ca, cb, sc, u_sc, role, elem, 115, -4.5, -2.0, +5.8 + 3.2 * z_112, -2.5, +0.5, +3.5 + 3.2 * z_112, "core", "l78")

    return ca, cb, sc, u_sc, role, elem, lgrp


def build_cradle_model(R_barrel=13.6, shift_b34=0, shift_b45=0, shift_b56=2, z_slide=0.0):
    """
    Alternative topology: Open curved 2-layer alpha+beta cradle where the single
    8-stranded sheet (b2-b1-b3-b4-b5-b6-b7-b8) cradles parallel helices a1, a2, a3
    on its concave core face without steric clashes.
    """
    ca, cb, sc, u_sc, role, elem, lgrp = {}, {}, {}, {}, {}, {}, {}
    z_67 = -shift_b34
    z_79 = z_67 + shift_b45
    z_99 = z_79 + shift_b56
    z_112 = z_99
    z_119 = z_112

    strand_defs = [
        ("b2", +2, 23, 28, -1, 26,  0,    -1),
        ("b1", +1, 12, 16, +1, 15,  0,    -1),
        ("b3",  0, 49, 56, -1, 53,  0,    -1),
        ("b4", -1, 64, 72, +1, 67,  z_67, -1),
        ("b5", -2, 75, 82, -1, 79,  z_79, -1),
        ("b6", -3, 97, 102, -1, 99, z_99, -1),
        ("b7", -4, 108, 113, +1, 112, z_112, -1),
        ("b8", -5, 118, 125, -1, 119, z_119, -1),
    ]
    for nm, x_i, s, e, d_sign, a_res, a_z, a_f in strand_defs:
        theta = (x_i + 1.5) * (4.60 / R_barrel)
        cx = R_barrel * math.sin(theta)
        cy = R_barrel * math.cos(theta)
        n_core = (-math.sin(theta), -math.cos(theta), 0.0)
        for r in range(s, e + 1):
            z_step = a_z + d_sign * (r - a_res)
            f = a_f if ((r - a_res) % 2 == 0) else -a_f
            dir_vec = n_core if f == -1 else vec_scale(n_core, -1.0)
            u = vec_unit(vec_add(dir_vec, (0.0, 0.0, d_sign * f * 0.14)))
            p_ca = vec_add((cx, cy, 3.20 * z_step), vec_scale(u, 0.65))
            aa = SEQ[r - 1]
            ca[r], u_sc[r] = p_ca, u
            cb[r] = vec_add(p_ca, vec_scale(u, 1.53 if aa != "G" else 0.0))
            sc[r] = vec_add(p_ca, vec_scale(u, SC_REACH[aa]))
            role[r] = "core" if f == -1 else "solv"
            elem[r] = nm
            lgrp[r] = (1, x_i, z_step, f)

    # Keep helix axes >= 8.5 A apart at all z so no spurious inter-helix solvent clashes occur
    place_tilted_helix(
        ca, cb, sc, u_sc, role, elem, "a1", 29, 39,
        (+8.6, +0.2, -6.5 + z_slide),
        (+7.8, +2.0, +6.5 + z_slide),
        (+7.8, +10.5, 0.0),
        [33, 34, 37, 38],
    )
    place_pt(ca, cb, sc, u_sc, role, elem, 43, +5.4, +5.2, +7.2 + z_slide, +6.0, +11.2, +5.5, "core", "a1c")

    place_tilted_helix(
        ca, cb, sc, u_sc, role, elem, "a2", 82, 90,
        (0.0, +3.5, -7.2 + 1.2 * z_79 + z_slide),
        (-0.4, +3.8, +3.8 + 1.2 * z_79 + z_slide),
        (-0.5, +13.0, -1.0),
        [84, 87, 90],
    )
    place_pt(ca, cb, sc, u_sc, role, elem, 92, -3.5, +6.0, +6.0 + 1.2 * z_79, -4.5, +11.5, +4.8, "core", "a2c")
    place_pt(ca, cb, sc, u_sc, role, elem, 93, -0.5, +6.2, +7.5 + 1.2 * z_79, +0.5, +12.5, +6.2, "core", "a2c")

    place_tilted_helix(
        ca, cb, sc, u_sc, role, elem, "a3", 126, 136,
        (-8.8, +0.2, -6.5 + 1.2 * z_119 + z_slide),
        (-7.6, +1.8, +5.8 + 1.2 * z_119 + z_slide),
        (-7.5, +10.2, +0.5),
        [128, 132, 135, 136],
    )
    place_pt(ca, cb, sc, u_sc, role, elem, 139, -4.6, +4.2, +5.8 + 1.2 * z_119 + z_slide, -4.2, +10.2, +3.5, "core", "a3c")

    place_pt(ca, cb, sc, u_sc, role, elem, 18, +8.4, +8.8, +8.8, +7.0, +11.2, +9.8, "loop", "l12")
    place_pt(ca, cb, sc, u_sc, role, elem, 58, +4.2, +7.2, -8.8, +5.5, +10.2, -6.0, "core", "l34")
    place_pt(ca, cb, sc, u_sc, role, elem, 59, +4.5, +14.2, -8.2, +2.5, +14.5, -4.5, "solv", "l34")
    place_pt(ca, cb, sc, u_sc, role, elem, 62, +1.5, +7.4, -8.5, +1.8, +11.8, -5.8, "core", "l34")
    place_pt(ca, cb, sc, u_sc, role, elem, 107, -11.4, +7.2, -9.8 + 3.2 * z_112, -13.2, +4.4, -9.5 + 3.2 * z_112, "solv", "l67")
    place_pt(ca, cb, sc, u_sc, role, elem, 114, -11.0, +7.2, +6.2 + 3.2 * z_112, -12.8, +4.4, +5.0 + 3.2 * z_112, "solv", "l78")
    place_pt(ca, cb, sc, u_sc, role, elem, 115, -9.2, +5.2, +6.0 + 3.2 * z_112, -6.4, +6.8, +3.5 + 3.2 * z_112, "core", "l78")

    return ca, cb, sc, u_sc, role, elem, lgrp


def generate_contacts():
    # Ensemble: 65% compact flattened elliptical beta-sandwich/barrel + 35% curved 2-layer cradle
    # Primary hairpin registers (K_34=120, K_45=146) receive ~75% weight; +2 pleat shifts ~25%
    ensemble = [
        (0.28, "sand", dict(y_half=4.45, shift_b34=0, shift_b45=0, shift_b6=0,  z_slide=0.0)),
        (0.15, "sand", dict(y_half=4.55, shift_b34=0, shift_b45=0, shift_b6=+2, z_slide=-0.4)),
        (0.12, "sand", dict(y_half=4.60, shift_b34=2, shift_b45=0, shift_b6=0,  z_slide=+0.4)),
        (0.10, "sand", dict(y_half=4.50, shift_b34=0, shift_b45=2, shift_b6=0,  z_slide=0.0)),
        (0.18, "crad", dict(R_barrel=13.6, shift_b34=0, shift_b45=0, shift_b56=2, z_slide=0.0)),
        (0.10, "crad", dict(R_barrel=13.4, shift_b34=0, shift_b45=0, shift_b56=0, z_slide=-0.4)),
        (0.07, "crad", dict(R_barrel=13.8, shift_b34=2, shift_b45=2, shift_b56=2, z_slide=+0.4)),
    ]

    pair_scores = Counter()

    for wt, kind, cfg in ensemble:
        if kind == "sand":
            ca, cb, sc, u_sc, role, elem, lgrp = build_sandwich_model(**cfg)
        else:
            ca, cb, sc, u_sc, role, elem, lgrp = build_cradle_model(**cfg)

        # Exclude N-terminal tag/disordered leader (1..10) and Glycines
        res_list = [r for r in sorted(sc.keys()) if SEQ[r - 1] != "G" and r >= 11]

        for idx_i, i in enumerate(res_list):
            ai = SEQ[i - 1]
            for j in res_list[idx_i + 1 :]:
                if j - i < 6:
                    continue
                aj = SEQ[j - 1]
                d_cb = vec_norm(vec_sub(cb[j], cb[i]))
                d_sc = vec_norm(vec_sub(sc[j], sc[i]))
                if d_cb > 8.8 and d_sc > 6.4:
                    continue

                is_adj_ladder = False
                is_diag_ladder = False
                if i in lgrp and j in lgrp:
                    shi, xi, zi, fi = lgrp[i]
                    shj, xj, zj, fj = lgrp[j]
                    if shi == shj:
                        if fi != fj:
                            continue  # Opposite sides of a beta-sheet never touch
                        if abs(xi - xj) == 1:
                            if zi == zj:
                                is_adj_ladder = True
                            elif abs(zi - zj) == 2:
                                is_diag_ladder = True
                    else:
                        # Between opposing sheets of the beta-sandwich, only inner core faces touch
                        if not (fi == -1 and fj == -1):
                            continue

                r_sum = SC_RAD[ai] + SC_RAD[aj]
                gap = d_sc - r_sum
                if gap > 2.2 and not is_adj_ladder:
                    continue

                v_ij = vec_unit(vec_sub(ca[j], ca[i]))
                di = vec_dot(u_sc[i], v_ij)
                dj = vec_dot(u_sc[j], vec_scale(v_ij, -1.0))
                if not is_adj_ladder and not is_diag_ladder:
                    if di < -0.15 or dj < -0.15:
                        continue

                # First-shell Gabriel steric screening check
                screened = 0.0
                d2_ij = d_sc * d_sc
                if not is_adj_ladder:
                    for k in res_list:
                        if k == i or k == j:
                            continue
                        d2_ik = vec_norm(vec_sub(sc[k], sc[i])) ** 2
                        if d2_ik >= d2_ij:
                            continue
                        d2_kj = vec_norm(vec_sub(sc[j], sc[k])) ** 2
                        if d2_ik + d2_kj < 0.88 * d2_ij:
                            screened += 1.0
                    if screened >= 2.0:
                        continue

                if is_adj_ladder:
                    geom = 0.92 if role[i].startswith("core") else 0.80
                elif is_diag_ladder:
                    geom = 0.50 if role[i].startswith("core") else 0.32
                else:
                    geom = math.exp(-max(0.0, gap + 0.35) ** 2 / 2.1) * math.exp(
                        -max(0.0, d_cb - 5.7) ** 2 / 4.0
                    )
                    if screened > 0:
                        geom *= 0.54

                # Globular tertiary separation prior (~70% of true contacts have |i-j| >= 24)
                sep_factor = 1.24 if (j - i >= 24) else (1.04 if j - i >= 13 else 0.94)
                chem = pair_chem_factor(ai, aj)
                prop = math.sqrt(AA_WEIGHT[ai] * AA_WEIGHT[aj])
                econf = elem_confidence(elem[i], elem[j])

                pair_scores[(i, j)] += wt * geom * sep_factor * chem * prop * econf

    # Soft degree regularization so buried aromatics/aliphatics form realistic 4-7 first-shell contacts
    raw_ranked = sorted(pair_scores.items(), key=lambda x: x[1], reverse=True)
    deg = Counter()
    selected = []
    pool = list(raw_ranked)

    while len(selected) < N_CONTACTS and pool:
        best_idx = 0
        best_adj = -1.0
        for idx, ((i, j), sc_val) in enumerate(pool):
            pen_i = 1.0 / (1.0 + 0.16 * max(0, deg[i] - 3))
            pen_j = 1.0 / (1.0 + 0.16 * max(0, deg[j] - 3))
            adj = sc_val * pen_i * pen_j
            if adj > best_adj:
                best_adj = adj
                best_idx = idx
        (bi, bj), _ = pool.pop(best_idx)
        deg[bi] += 1
        deg[bj] += 1
        selected.append((bi, bj, best_adj))

    # Normalize heuristic ranking scores cleanly into (0, 1] strictly decreasing
    max_s = selected[0][2] if selected else 1.0
    final_output = []
    prev_val = 1.0001
    for i, j, raw_s in selected:
        norm_s = round(raw_s / max_s, 4)
        if norm_s >= prev_val:
            norm_s = round(prev_val - 0.0001, 4)
        norm_s = max(0.0001, norm_s)
        prev_val = norm_s
        final_output.append((i, j, norm_s))

    return final_output


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = generate_contacts()
    assert len(contacts) == N_CONTACTS, f"Expected {N_CONTACTS}, got {len(contacts)}"
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, sc_val in contacts:
            assert 1 <= i < j <= len(SEQ) and (j - i) >= 6
            fh.write(f"{i} {j} {sc_val:.4f}\n")


if __name__ == "__main__":
    main()
