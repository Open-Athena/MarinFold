#!/usr/bin/env python3
"""
De novo sequence-only side-chain contact prediction for protein_2afe93.

Approach:
1. Identify N-terminal cloning scar (1-3: SNA) before M4 and compute single-sequence
   hydrophobicity, desolvation, alpha-helical (100 deg) and beta-strand (180 deg)
   amphipathic moments, and Pro/Gly boundary signals.
2. Assign secondary structure elements and buried vs solvent faces:
   - Double-sided hydrophobic central strands: beta1 (9-15), beta3 (69-74), beta4 (102-109)
   - Amphipathic outer/edge strands: beta2 (34-39), beta5 (129-136), beta6 (164-172)
   - Amphipathic helices: alpha1 (18-31), alpha2 (53-68), alpha3 (86-100), alpha5 (137-152),
     plus active-site cap/flap (40-52), Gly-rich loop (75-85), and Face-B crossover (110-128).
3. Assemble a clash-free 3D parametric coarse-grained (CA, CB, side-chain centroid) model
   of the 6-stranded Flavodoxin-like alpha/beta sandwich (strand order 2-1-3-4-5 parallel +
   antiparallel edge strand 6; Face A: alpha1, alpha5; Face B: alpha2, alpha3, crossover4),
   orienting every helix around its axis strictly by its sequence desolvation moment.
   A secondary alternative model captures the main topological alternatives (Rossmann
   3-2-1-4-5 strand permutation and parallel C-terminal beta6) at lower rank weight.
4. Score candidate pairs (i < j, j - i >= 6, non-Gly) using CB-CB and side-chain centroid
   distances, side-chain pointing geometry, residue contact propensities, hydrophobic core
   packing, cross-strand polar ladders, and surface/active-site salt bridges, with degree
   regularization to reflect tight pyconfind side-chain contacts (~1 per residue).
"""

import math
import os

PROTEIN_ID = "protein_2afe93"
SEQ = (
    "SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNL"
    "RERMKNAKQVVLLGSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIP"
    "KPLLDSEHYTVSVSFQPKIIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL"
)
N_RETURN = 327

# Core burial / desolvation scale for orienting amphipathic helices and strands
DESOLV_WEIGHT = {
    "I": 1.5, "L": 1.5, "V": 1.3, "F": 1.6, "W": 1.7, "Y": 0.8, "M": 1.3, "C": 1.2, "A": 0.5,
    "T": -0.2, "S": -0.4, "G": -0.2, "P": -0.3, "H": -1.2,
    "N": -1.5, "Q": -1.5, "D": -2.8, "E": -2.8, "K": -2.8, "R": -2.8,
}

# Empirical side-chain contact propensity (pyconfind: Gly=0, Ala/Ser/Thr few, large side chains most)
CONTACT_PROP = {
    "G": 0.00,
    "A": 0.22, "P": 0.28, "S": 0.36, "T": 0.46,
    "C": 0.82, "N": 0.68, "D": 0.72, "H": 0.78,
    "V": 0.86, "Q": 0.84, "E": 0.85, "K": 0.85, "R": 0.93,
    "M": 0.95, "I": 0.98, "L": 1.00, "Y": 1.02, "F": 1.06, "W": 1.14,
}

# Effective side-chain centroid reach from CA (in Angstroms) along C_alpha -> C_beta/SC axis
SC_REACH = {
    "G": 0.0, "A": 1.55, "S": 1.95, "P": 1.90, "T": 2.05, "C": 2.15, "V": 2.15,
    "D": 2.45, "N": 2.50, "I": 2.55, "L": 2.65, "M": 2.85, "H": 2.85,
    "E": 2.95, "Q": 3.00, "F": 3.15, "Y": 3.35, "K": 3.35, "R": 3.65, "W": 3.55,
}

HYDROPHOBIC = set("FILMVWYC")
AROMATIC = set("FWY")
POS_CHARGED = set("KRH")
NEG_CHARGED = set("DE")
POLAR = set("STNQHDEKR")


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_norm(a):
    return math.sqrt(v_dot(a, a))


def v_unit(a):
    n = v_norm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-8 else (0.0, 0.0, 0.0)


def v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def fit_helix_core_angle(seq_seg):
    """Compute helical-wheel hydrophobic/desolvation center angle (deg, 100 deg/res)."""
    mx = sum(DESOLV_WEIGHT[c] * math.cos(math.radians(k * 100.0)) for k, c in enumerate(seq_seg))
    my = sum(DESOLV_WEIGHT[c] * math.sin(math.radians(k * 100.0)) for k, c in enumerate(seq_seg))
    return math.degrees(math.atan2(my, mx))


def build_parametric_model(seq, mode="flavodoxin"):
    """
    Construct 3D parametric coordinates (CA, CB, SC centroid, unit direction u, element tag)
    for all 1..L residues (1-based).
    Coordinate frame:
      x: across beta-sheet (left to right, spacing 4.75 A)
      y: normal to beta-sheet (+y = Face A [alpha1, alpha5], -y = Face B [alpha2, alpha3, loop4])
      z: along parallel strands from N-term bottom (Col 0, z=0) to C-term top (Col 7, z=23.1 A)
    """
    model = {}

    if mode == "flavodoxin":
        # Primary: beta2 - beta1 - beta3 - beta4 - beta5 - beta6(antiparallel)
        x_map = {"b2": -9.5, "b1": -4.75, "b3": 0.0, "b4": 4.75, "b5": 9.5, "b6": 14.25}
    else:
        # Alternative: Rossmann beta3 - beta2 - beta1 - beta4 - beta5 - beta6(parallel)
        x_map = {"b3": -9.5, "b2": -4.75, "b1": 0.0, "b4": 4.75, "b5": 9.5, "b6": 14.25}

    def place_strand_res(res_idx, s_name, col, twist_x=0.0):
        c = seq[res_idx - 1]
        face_sign = +1.0 if (col % 2 == 0) else -1.0  # Even cols -> +y (Face A), Odd cols -> -y (Face B)
        ca = (x_map[s_name], 0.42 * face_sign, col * 3.30)
        u = v_unit((twist_x * face_sign, face_sign, 0.06 * (3.5 - col) * face_sign))
        cb = v_add(ca, v_scale(u, 1.53 if c != "G" else 0.0))
        sc = v_add(ca, v_scale(u, SC_REACH[c]))
        buried = True
        if s_name == "b2" and face_sign < 0 and col < 7:
            buried = False  # D35, N37 on outer Face B edge of beta2
        if s_name in ("b5", "b6") and face_sign < 0:
            buried = False  # Solvent-exposed polar Face B of beta5 and beta6
        model[res_idx] = {
            "aa": c, "ca": ca, "cb": cb, "sc": sc, "u": u,
            "elem": s_name, "kind": "strand", "face": "A" if face_sign > 0 else "B",
            "col": col, "buried": buried,
        }

    # 1. Place the aligned beta-strands across Columns 0..8
    for k, r in enumerate(range(34, 40)):      # beta2 (+): Col 2..7
        place_strand_res(r, "b2", 2 + k, twist_x=0.08)
    for k, r in enumerate(range(9, 16)):       # beta1 (+): Col 1..7
        place_strand_res(r, "b1", 1 + k, twist_x=0.04)
    for k, r in enumerate(range(69, 75)):      # beta3 (+): Col 2..7
        place_strand_res(r, "b3", 2 + k, twist_x=0.0)
    for k, r in enumerate(range(102, 110)):    # beta4 (+): Col 0..7
        place_strand_res(r, "b4", 0 + k, twist_x=-0.04)
    for k, r in enumerate(range(129, 137)):    # beta5 (+): Col 0..7
        place_strand_res(r, "b5", 0 + k, twist_x=-0.07)

    if mode == "flavodoxin":
        # Primary: antiparallel beta6 (-): Col 0..7 -> 172..165
        for k, r in enumerate(range(172, 164, -1)):
            place_strand_res(r, "b6", 0 + k, twist_x=-0.10)
    else:
        # Alternative: parallel beta6 (+): Col 0..8 -> 164..172
        for k, r in enumerate(range(164, 173)):
            place_strand_res(r, "b6", 0 + k, twist_x=-0.10)

    # 2. Place right-handed alpha-helices oriented strictly by sequence desolvation moment
    def place_helix(name, start, end, fit_start, fit_end, p_start, p_end, face):
        axis_vec = v_sub(p_end, p_start)
        d = v_unit(axis_vec)  # N -> C unit axis (approx along -z)
        e_sheet = (0.0, -1.0, 0.0) if face == "A" else (0.0, +1.0, 0.0)
        e2 = v_unit(v_sub(e_sheet, v_scale(d, v_dot(e_sheet, d))))
        e1 = v_unit(v_cross(e2, d))
        if v_dot(v_cross(e1, e2), d) < 0:
            e1 = v_scale(e1, -1.0)

        core_ang = fit_helix_core_angle(seq[fit_start - 1 : fit_end])
        n_res = end - start + 1
        for idx in range(start, end + 1):
            c = seq[idx - 1]
            t = (idx - start) / max(1, n_res - 1)
            axis_pt = v_add(p_start, v_scale(axis_vec, t))
            da_deg = ((idx - fit_start) * 100.0 - core_ang + 180.0) % 360.0 - 180.0
            theta = math.radians(90.0 + da_deg)
            radial = v_unit(v_add(v_scale(e1, math.cos(theta)), v_scale(e2, math.sin(theta))))
            u = v_unit(v_add(radial, v_scale(d, -0.15)))
            ca = v_add(axis_pt, v_scale(radial, 2.28))
            cb = v_add(ca, v_scale(u, 1.53 if c != "G" else 0.0))
            sc = v_add(ca, v_scale(u, SC_REACH[c]))
            model[idx] = {
                "aa": c, "ca": ca, "cb": cb, "sc": sc, "u": u,
                "elem": name, "kind": "helix", "face": face,
                "da": da_deg, "buried": abs(da_deg) <= 88.0,
            }

    if mode == "flavodoxin":
        place_helix("a1", 18, 31, 20, 30, (-6.5, +9.1, 22.8), (-7.1, +9.0, 4.2), "A")
        place_helix("a2", 53, 68, 54, 68, (-6.8, -9.2, 23.4), (-4.4, -9.1, 2.4), "B")
        place_helix("a3", 86, 100, 86, 100, (+1.6, -9.0, 21.0), (+3.2, -8.9, 1.0), "B")
        place_helix("a5", 137, 152, 138, 152, (+10.1, +9.1, 22.2), (+10.3, +9.1, 0.8), "A")
    else:
        place_helix("a1", 18, 31, 20, 30, (-2.2, +9.1, 22.8), (-3.0, +9.0, 4.2), "A")
        place_helix("a2", 53, 68, 54, 68, (-6.8, -9.2, 23.4), (-7.8, -9.1, 2.4), "B")
        place_helix("a3", 86, 100, 86, 100, (-1.6, -9.0, 21.0), (+3.0, -8.9, 1.0), "B")
        place_helix("a5", 137, 152, 138, 152, (+10.1, +9.1, 22.2), (+10.3, +9.1, 0.8), "A")

    # 3. Place structured loops, caps, and crossover segments
    def place_custom(idx, ca, u_dir, elem, face, buried=False):
        c = seq[idx - 1]
        u = v_unit(u_dir)
        cb = v_add(ca, v_scale(u, 1.53 if c != "G" else 0.0))
        sc = v_add(ca, v_scale(u, SC_REACH[c]))
        model[idx] = {
            "aa": c, "ca": ca, "cb": cb, "sc": sc, "u": u,
            "elem": elem, "kind": "loop", "face": face, "buried": buried,
        }

    # N-terminal cloning scar (1-3: SNA) and tail (4-8: MSYRN)
    for idx in range(1, 9):
        t = idx - 8
        place_custom(idx, (-5.8 + 0.9 * t, -2.5 + 0.7 * t, 2.0 + 2.0 * t), (0.0, -1.0, -0.5), "nterm", "B", False)

    # beta1 -> alpha1 active-site N-cap turn (16-SE-17)
    place_custom(16, (-5.0, +3.8, 24.6), (0.1, +0.7, +0.7), "L_b1a1", "A", False)
    place_custom(17, (-5.2, +6.8, 24.8), (+0.7, +0.2, +0.7), "L_b1a1", "A", False)

    # alpha1 -> beta2 bottom turn (32-EK-33)
    place_custom(32, (-8.6, +6.6, 3.0), (-0.6, +0.7, -0.3), "L_a1b2", "A", False)
    place_custom(33, (-9.4, +3.4, 3.6), (-0.5, +0.6, -0.6), "L_a1b2", "A", False)

    # Active-site cap / flap after beta2 (40-DAHDLFISRDTSK-52) at TOP
    flap_coords = {
        40: ((-9.4, +2.8, 25.8), (+0.5, +0.5, +0.6), False),
        41: ((-8.8, +1.0, 27.2), (-0.4, +0.5, +0.7), False),
        42: ((-7.0, -0.8, 27.6), (+0.7, +0.2, +0.6), False),
        43: ((-7.8, -3.2, 28.0), (-0.3, -0.6, +0.7), False),
        44: ((-8.4, +4.4, 26.4), (+0.3, +0.4, -0.85), True),
        45: ((-7.4, +2.0, 26.2), (+0.2, -0.1, -0.95), True),
        46: ((-7.2, -4.4, 26.4), (+0.2, -0.4, -0.88), True),
        47: ((-8.0, -6.4, 27.4), (-0.5, -0.7, +0.5), False),
        48: ((-9.0, +1.0, 28.8), (-0.2, +0.4, -0.8), False),
        49: ((-7.0, -4.2, 29.2), (+0.2, -0.4, -0.8), False),
        50: ((-6.8, -7.2, 28.2), (-0.3, -0.8, +0.4), False),
        51: ((-6.6, -8.4, 26.8), (-0.3, -0.9, +0.3), False),
        52: ((-6.6, -9.4, 25.2), (-0.2, -0.9, +0.3), False),
    }
    for idx, (ca, u_d, bur) in flap_coords.items():
        place_custom(idx, ca, u_d, "flap2", "B", bur)

    # Gly-rich basic loop after beta3 (75-SGNTKRKGSDG-85) at TOP active-site cleft
    loop3_coords = {
        75: ((+0.2, -1.8, 25.2), (+0.2, -0.5, +0.8), False),
        76: ((+0.4, +0.4, 26.5), (0.0, +1.0, 0.0), False),
        77: ((-0.8, +2.0, 27.4), (-0.5, +0.6, +0.6), False),
        78: ((-1.8, +3.0, 27.0), (-0.6, +0.5, +0.5), False),
        79: ((-2.6, +4.5, 26.2), (-0.7, +0.4, -0.4), False),
        80: ((-1.2, -3.5, 26.8), (-0.2, -0.6, -0.7), False),
        81: ((+1.0, -4.5, 26.2), (+0.3, -0.5, -0.7), False),
        82: ((+1.5, -6.2, 26.4), (0.0, -1.0, 0.0), False),
        83: ((+1.8, -7.8, 25.6), (+0.2, -0.9, +0.3), False),
        84: ((+0.2, -8.4, 24.8), (-0.3, -0.2, -0.9), False),
        85: ((+1.2, -9.0, 23.4), (0.0, -1.0, 0.0), False),
    }
    for idx, (ca, u_d, bur) in loop3_coords.items():
        place_custom(idx, ca, u_d, "loop3", "B", bur)

    # Tight 1-residue linker between alpha3 and beta4 (101-L) at BOTTOM
    place_custom(101, (+4.2, -6.2, -0.4), (-0.2, +0.8, +0.5), "L_a3b4", "B", True)

    # Crossover loop + short turn-helix on Face B from beta4 top to beta5 bottom (110-128)
    loop4_coords = {
        110: ((+5.2, -2.8, 25.0), (0.0, -1.0, 0.0), False),
        111: ((+3.6, -4.5, 25.6), (-0.7, -0.3, +0.5), False),
        112: ((+4.6, -8.8, 23.6), (-0.7, -0.3, -0.5), False),
        113: ((+6.4, -9.8, 21.6), (+0.3, -0.9, 0.0), False),
        114: ((+7.6, -9.0, 19.2), (-0.5, +0.8, -0.2), True),
        115: ((+8.4, -10.8, 17.5), (+0.3, -0.9, -0.2), False),
        116: ((+6.8, -11.6, 15.6), (-0.7, -0.3, -0.2), False),
        117: ((+8.4, -11.0, 14.0), (+0.4, -0.9, 0.0), False),
        118: ((+8.2, -9.0, 12.6), (-0.55, +0.8, +0.1), True),
        119: ((+8.4, -8.6, 10.2), (-0.5, +0.85, 0.0), True),
        120: ((+9.2, -10.0, 8.6), (+0.5, -0.8, 0.0), False),
        121: ((+7.4, -11.4, 7.2), (-0.7, -0.3, -0.2), False),
        122: ((+9.0, -10.0, 5.8), (+0.4, -0.8, -0.2), False),
        123: ((+7.8, -8.2, 4.4), (-0.4, +0.85, -0.1), True),
        124: ((+8.0, -7.8, 2.6), (-0.3, +0.9, +0.1), True),
        125: ((+9.0, -9.2, 1.4), (+0.4, -0.9, -0.2), False),
        126: ((+9.4, -7.6, 0.4), (+0.4, -0.9, -0.2), False),
        127: ((+9.6, -5.4, -0.4), (+0.5, -0.8, -0.2), False),
        128: ((+9.8, -3.2, -0.6), (+0.3, -0.9, +0.2), False),
    }
    for idx, (ca, u_d, bur) in loop4_coords.items():
        place_custom(idx, ca, u_d, "loop4", "B", bur)

    # C-terminal linker (153..164 in primary antiparallel beta6; 153..163 in parallel beta6)
    if mode == "flavodoxin":
        cterm_coords = {
            153: ((+11.6, +8.6, -0.8), (+0.4, +0.8, -0.4), False),
            154: ((+13.2, +8.4, 0.5), (+0.6, +0.7, -0.2), False),
            155: ((+14.8, +8.2, 2.8), (+0.7, +0.7, 0.0), False),
            156: ((+15.8, +8.2, 5.6), (+0.7, +0.7, 0.0), False),
            157: ((+16.2, +8.2, 8.6), (+0.7, +0.7, 0.0), False),
            158: ((+16.4, +8.2, 11.6), (+0.7, +0.7, 0.0), False),
            159: ((+16.2, +8.0, 14.6), (+0.6, +0.8, 0.0), False),
            160: ((+15.2, +7.8, 17.2), (-0.7, -0.5, -0.2), True),
            161: ((+15.0, +7.2, 19.6), (-0.75, -0.5, 0.0), True),
            162: ((+15.2, +7.0, 21.8), (-0.65, -0.5, +0.1), True),
            163: ((+15.0, +4.6, 24.0), (+0.5, +0.7, +0.5), False),
            164: ((+14.6, +2.0, 24.8), (+0.4, +0.4, +0.8), False),
        }
    else:
        cterm_coords = {
            153: ((+11.2, +8.4, -1.2), (+0.4, +0.8, -0.4), False),
            154: ((+12.2, +8.2, -2.5), (+0.5, +0.7, -0.3), False),
            155: ((+13.2, +7.8, -3.2), (+0.6, +0.7, -0.2), False),
            156: ((+14.2, +7.2, -3.5), (+0.6, +0.7, 0.0), False),
            157: ((+15.0, +6.2, -3.2), (+0.6, +0.7, 0.0), False),
            158: ((+15.4, +5.0, -2.5), (+0.6, +0.7, 0.0), False),
            159: ((+15.2, +4.2, -1.5), (+0.5, +0.8, 0.0), False),
            160: ((+14.0, +5.8, -0.2), (-0.7, -0.4, +0.3), True),
            161: ((+13.6, +4.8, +1.2), (-0.7, -0.4, +0.2), True),
            162: ((+14.2, +3.6, +0.2), (-0.6, -0.4, +0.2), True),
            163: ((+14.4, +1.8, -0.8), (+0.4, +0.6, -0.5), False),
        }
    for idx, (ca, u_d, bur) in cterm_coords.items():
        place_custom(idx, ca, u_d, "L_cterm", "A", bur)

    return model


def score_pair(i, j, m_main, m_alt):
    """Compute heuristic contact confidence score for residue pair (i < j, j - i >= 6)."""
    ri = m_main[i]
    rj = m_main[j]
    ci, cj = ri["aa"], rj["aa"]

    # Glycine has no side chain and essentially never forms a pyconfind contact
    if ci == "G" or cj == "G":
        return 0.0
    # Exclude N-terminal cloning tag 1-3 (SNA) and flexible M4
    if i <= 4:
        return 0.0

    # Never predict intra-element pairs along the same helix or same strand (j - i >= 6 is >= 9 A)
    if ri["elem"] == rj["elem"] and ri["kind"] in ("helix", "strand"):
        return 0.0

    def geom_eval(ra, rb):
        if ra["elem"] == rb["elem"] and ra["kind"] in ("helix", "strand"):
            return 0.0
        d_cb = v_norm(v_sub(ra["cb"], rb["cb"]))
        d_sc = v_norm(v_sub(ra["sc"], rb["sc"]))

        # Case 1: Adjacent beta-strands on the SAME face of the sheet
        same_sheet_face = (
            ra["kind"] == "strand" and rb["kind"] == "strand" and ra["face"] == rb["face"]
        )
        if same_sheet_face:
            if d_cb > 6.6 or d_sc > 6.6:
                return 0.0
            d_col = abs(ra["col"] - rb["col"])
            if d_col == 0:
                orient = 1.15  # Straight across a beta-ladder (tightest, C_beta ~ 4.8 A)
            elif d_col == 2:
                orient = 0.50  # Diagonal same-face twist contact
            else:
                return 0.0
            dist_term = math.exp(-((max(0.0, d_cb - 4.8) / 1.15) ** 2)) * math.exp(
                -((max(0.0, d_sc - 4.8) / 1.25) ** 2)
            )
            return orient * dist_term

        # Reject opposite-face strand-strand pairs completely
        if ra["kind"] == "strand" and rb["kind"] == "strand" and ra["face"] != rb["face"]:
            return 0.0

        # Reject pairs separated through the beta-sheet (Face A vs Face B, unless active-site top loops)
        if ra["face"] != rb["face"] and not (ra["ca"][2] > 22.0 and rb["ca"][2] > 22.0):
            return 0.0

        # Case 2: Opposing/lateral 3D packing (helix-sheet, helix-helix, helix-loop, loop-sheet)
        if d_cb > 9.5 or d_sc > 8.5:
            return 0.0
        clash_pen = 1.0 if d_cb >= 3.6 else 0.65

        vec_ab = v_unit(v_sub(rb["sc"], ra["ca"]))
        vec_ba = v_unit(v_sub(ra["sc"], rb["ca"]))
        cos_a = v_dot(ra["u"], vec_ab)
        cos_b = v_dot(rb["u"], vec_ba)
        if cos_a < 0.04 or cos_b < 0.04:
            return 0.0

        orient = math.sqrt(cos_a * cos_b)
        cb_term = math.exp(-(((d_cb - 5.2) / 1.45) ** 2) if d_cb > 5.2 else 0.0)
        sc_term = math.exp(-(((d_sc - 4.1) / 1.40) ** 2) if d_sc > 4.1 else 0.0)
        return 1.16 * clash_pen * orient * cb_term * sc_term

    g_main = geom_eval(ri, rj)
    g_alt = geom_eval(m_alt[i], m_alt[j])

    if g_main > 0 and g_alt > 0:
        g_score = g_main * 1.12  # Invariant across both Flavodoxin & Rossmann topologies!
    elif g_main > 0:
        g_score = g_main
    elif g_alt > 0:
        g_score = g_alt * 0.34   # Low-rank hedge for Rossmann strand order / parallel beta6
    else:
        return 0.0

    # Stronger exponent (0.80) so small Ala/Ser/Thr/Pro side chains don't displace bulky core pairs
    prop = (CONTACT_PROP[ci] * CONTACT_PROP[cj]) ** 0.80

    is_hh = (ci in HYDROPHOBIC or ci == "A") and (cj in HYDROPHOBIC or cj == "A")
    is_sb = (ci in POS_CHARGED and cj in NEG_CHARGED) or (ci in NEG_CHARGED and cj in POS_CHARGED)
    is_same_chg = (
        (ci in {"K", "R"} and cj in {"K", "R"})
        or (ci in NEG_CHARGED and cj in NEG_CHARGED)
    )
    is_cross_strand_polar = (
        ri["kind"] == "strand" and rj["kind"] == "strand"
        and ri["face"] == rj["face"] and ri["col"] == rj["col"]
        and (ci in POLAR or ci == "Y") and (cj in POLAR or cj == "Y")
    )

    if is_same_chg:
        chem = 0.12
    elif is_hh:
        chem = 1.25 if (ri["buried"] and rj["buried"]) else 0.94
        if ci in AROMATIC or cj in AROMATIC:
            chem *= 1.06
    elif is_sb:
        chem = 1.18
    elif is_cross_strand_polar:
        chem = 1.15
    elif (ci in POLAR and cj in POLAR):
        chem = 0.80
    else:
        if (ci in {"Y", "W"} and cj in POLAR) or (cj in {"Y", "W"} and ci in POLAR):
            chem = 0.86
        elif (ci in {"K", "R", "E", "Q"} and cj in HYDROPHOBIC) or (
            cj in {"K", "R", "E", "Q"} and ci in HYDROPHOBIC
        ):
            chem = 0.46
        else:
            chem = 0.56

    elems = {ri["elem"], rj["elem"]}
    elem_w = 1.0
    if "b6" in elems:
        elem_w *= 0.70  # C-terminal beta6 register has higher uncertainty than beta1..beta5 core
    if "flap2" in elems or "loop3" in elems or "loop4" in elems or "L_cterm" in elems:
        elem_w *= 0.56
    if "L_b1a1" in elems or "L_a1b2" in elems or "L_a3b4" in elems:
        elem_w *= 0.70
    if "nterm" in elems:
        elem_w *= 0.28

    # Sequence separation prior (~75% of true contacts have |i - j| >= 24)
    sep = j - i
    sep_w = 1.18 if sep >= 24 else (0.94 if sep >= 12 else 0.82)

    return g_score * prop * chem * elem_w * sep_w


def generate_contacts():
    L = len(SEQ)
    m_main = build_parametric_model(SEQ, mode="flavodoxin")
    m_alt = build_parametric_model(SEQ, mode="rossmann")

    raw_candidates = []
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            sc = score_pair(i, j, m_main, m_alt)
            if sc > 1e-4:
                raw_candidates.append((sc, i, j))

    raw_candidates.sort(reverse=True)

    # Greedy selection with smooth per-residue degree regularization
    deg = [0] * (L + 1)
    selected = []
    pool = list(raw_candidates)

    while len(selected) < N_RETURN and pool:
        best_idx = -1
        best_eff = -1.0
        for idx, (base_sc, i, j) in enumerate(pool):
            pen_i = 1.0 / (1.0 + 0.20 * max(0, deg[i] - 2) ** 1.5)
            pen_j = 1.0 / (1.0 + 0.20 * max(0, deg[j] - 2) ** 1.5)
            eff = base_sc * pen_i * pen_j
            if eff > best_eff:
                best_eff = eff
                best_idx = idx
        base_sc, i, j = pool.pop(best_idx)
        deg[i] += 1
        deg[j] += 1
        selected.append((best_eff, i, j))

    if len(selected) < N_RETURN:
        used = {(i, j) for _, i, j in selected}
        fallback = []
        for i in range(5, L + 1):
            if SEQ[i - 1] == "G":
                continue
            for j in range(i + 24, L + 1):
                if SEQ[j - 1] == "G" or (i, j) in used:
                    continue
                if m_main[i]["elem"] == m_main[j]["elem"]:
                    continue
                fb_sc = 0.008 * ((CONTACT_PROP[SEQ[i - 1]] * CONTACT_PROP[SEQ[j - 1]]) ** 0.80)
                fallback.append((fb_sc, i, j))
        fallback.sort(reverse=True)
        for fb_sc, i, j in fallback:
            if len(selected) >= N_RETURN:
                break
            selected.append((fb_sc, i, j))

    out_dir = PROTEIN_ID
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")

    max_sc = selected[0][0] if selected else 1.0
    prev_val = 1.0000
    with open(out_path, "w") as f:
        for rank_idx, (eff_sc, i, j) in enumerate(selected[:N_RETURN]):
            norm_sc = min(prev_val, round(0.99 * (eff_sc / max_sc), 4))
            norm_sc = max(0.0001, norm_sc)
            prev_val = norm_sc
            f.write(f"{i} {j} {norm_sc:.4f}\n")

    return selected[:N_RETURN], m_main


if __name__ == "__main__":
    pairs, m_main = generate_contacts()
    print(f"Generated {len(pairs)} contacts.")
