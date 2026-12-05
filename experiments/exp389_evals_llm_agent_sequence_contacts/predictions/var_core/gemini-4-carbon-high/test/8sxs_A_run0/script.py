#!/usr/bin/env python3
"""
Heuristic side-chain contact prediction for protein_417273 (126 aa) from sequence alone.

Sequence analysis and fold recognition:
- Residues 1-2 (GP) and 125-126 (GS) are N- and C-terminal protease/cloning tag remnants
  flanking a compact 122-residue single-domain Nudix hydrolase (MutT-like alpha/beta/alpha
  sandwich, Pfam PF00293 / SCOP d.113.1.1).
- Residues 31-57 (GGLDVQDGGDWETCVRREAREEGGFTL) match the canonical Nudix box
  G-x(5)-[E/D]-x(7..9)-R-E-U-x-E-E-x-G-U, forming beta3b (33-37), the Nudix loop (38-45),
  catalytic helix alpha1 (46-53), and C-cap hydrophobic anchor (55-57).
- Secondary structure and burial periodicity define a 6-stranded central mixed beta-sheet
  in strand order beta3-beta2-beta1-beta4-beta6-beta5 (with beta1 and beta4 parallel and all
  other adjacent pairs antiparallel), flanked on the catalytic (+z) face by alpha1 (46-53),
  the alpha1-beta4 crossover collar (55-68), and active-site loops/beta7 (74-85, 100-112),
  and on the opposite (-z) face by amphipathic C-terminal helix alpha2 (113-124).

Note: Output scores are heuristic confidence ranks scaled to (0, 1), not calibrated probabilities.
"""

import math
from pathlib import Path
import numpy as np

PROTEIN_ID = "protein_417273"
SEQ = (
    "GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPV"
    "EYLGTFGDIVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALN"
    "AATRGS"
)
L = len(SEQ)
N_RETURN = 239

# Effective side-chain centroid reach from C-alpha along the C-alpha -> C-beta vector (Angstroms)
REACH = {
    "G": 0.00, "A": 1.55, "S": 1.90, "P": 1.95, "T": 1.95, "C": 2.15, "V": 2.15,
    "D": 2.45, "N": 2.45, "I": 2.55, "L": 2.65, "M": 2.85, "E": 2.85, "Q": 2.85,
    "H": 2.80, "F": 3.00, "K": 3.05, "Y": 3.10, "R": 3.20, "W": 3.25,
}

# Empirical side-chain contact propensity (Gly=0, small A/S/T low, bulky hydrophobics/charged high)
PROPENSITY = {
    "G": 0.00,
    "A": 0.52, "S": 0.48, "T": 0.56, "P": 0.64,
    "C": 0.78, "N": 0.68, "D": 0.78, "H": 0.82,
    "V": 0.94, "Q": 0.84, "E": 0.88, "K": 0.86, "R": 0.94,
    "M": 0.96, "I": 1.00, "L": 1.00, "Y": 1.02, "F": 1.04, "W": 1.06,
}

# Physical coordination capacity (approximate first-shell side-chain contact budget)
CAPACITY = {
    "G": 0.0, "A": 2.6, "S": 2.4, "T": 2.8, "P": 2.8, "C": 3.2,
    "D": 3.0, "N": 2.8, "V": 4.0, "E": 3.5, "Q": 3.4, "H": 3.6,
    "K": 3.4, "R": 4.0, "M": 4.2, "I": 4.5, "L": 4.5, "F": 4.8, "Y": 4.8, "W": 5.2,
}

HYDRO = set("VILMFPWYCA")
AROM = set("FWY")
LARGE_HYD = set("VILMFWY")
POS = set("RKH")
NEG = set("DE")
POLAR = set("STNQHDEKR")

TWIST_C = 0.032  # Right-handed Chothia beta-sheet saddle twist parameter


def build_structural_model():
    ca = np.zeros((L + 1, 3))
    cb = np.zeros((L + 1, 3))
    sc = np.zeros((L + 1, 3))
    u_vec = np.zeros((L + 1, 3))
    conf = np.zeros(L + 1)
    burial = np.zeros(L + 1)
    region = [""] * (L + 1)
    sheet_info = {}

    def sheet_point_and_normal(s_idx, row_y, z_sign=0):
        x0 = s_idx * 4.60
        y0 = row_y * 3.22
        n_raw = np.array([TWIST_C * y0, TWIST_C * x0, 1.0])
        n_plus = n_raw / np.linalg.norm(n_raw)
        z_mid = -TWIST_C * x0 * y0
        pt = np.array([x0, y0, z_mid]) + (z_sign * 0.42) * n_plus
        return pt, n_plus

    def set_res(idx, pos, u, reg, c_val, bur_val):
        ca[idx] = np.array(pos, dtype=float)
        un = np.linalg.norm(u)
        uv = np.array(u, dtype=float) / (un if un > 1e-8 else 1.0)
        u_vec[idx] = uv
        aa = SEQ[idx - 1]
        cb[idx] = ca[idx] + (1.53 if aa != "G" else 0.0) * uv
        sc[idx] = ca[idx] + REACH[aa] * uv
        region[idx] = reg
        conf[idx] = 0.0 if aa == "G" else c_val
        burial[idx] = bur_val

    def place_sheet_res(idx, s_idx, row_y, z_sign, reg, c_val, bur_val):
        pt, n_plus = sheet_point_and_normal(s_idx, row_y, z_sign)
        set_res(idx, pt, z_sign * n_plus, reg, c_val, bur_val)
        sheet_info[idx] = (s_idx, row_y, z_sign)

    # N-terminal tag scar (1-2: GP)
    set_res(1, [-2.5, -21.0, -3.5], [0.0, -1.0, 0.0], "ntag", 0.0, 0.0)
    set_res(2, [-1.2, -19.0, -3.0], [0.0, -1.0, -0.5], "ntag", 0.0, 0.0)

    # Strand beta1 (3-11, up, s_idx = 0.0)
    place_sheet_res(3,  0.0, -4.2, -1, "b1", 0.76, 0.70)
    place_sheet_res(4,  0.0, -3.3, -1, "b1", 0.85, 0.56)
    place_sheet_res(5,  0.0, -2.8, +1, "b1", 0.85, 0.78)
    place_sheet_res(6,  0.0, -2.4, -1, "b1", 0.00, 0.85)
    place_sheet_res(7,  0.0, -2.0, +1, "b1", 0.98, 0.96)
    place_sheet_res(8,  0.0, -1.0, -1, "b1", 0.99, 0.98)
    place_sheet_res(9,  0.0,  0.0, +1, "b1", 0.94, 0.90)
    place_sheet_res(10, 0.0, +1.0, -1, "b1", 0.99, 0.98)
    place_sheet_res(11, 0.0, +2.0, +1, "b1", 0.88, 0.56)

    # Beta1-beta2 hairpin turn (12-14: GTS)
    set_res(12, [-1.2, +8.6, +1.0], [0.0, +0.9, +0.4], "t1", 0.00, 0.20)
    set_res(13, [-2.6, +9.3, -0.2], [-0.2, +0.9, -0.3], "t1", 0.50, 0.25)
    set_res(14, [-4.0, +8.7, -0.8], [-0.4, +0.7, -0.6], "t1", 0.50, 0.25)

    # Strand beta2 (15-20, down, s_idx = -1.0)
    place_sheet_res(15, -1.0, +2.0, +1, "b2", 0.92, 0.62)
    place_sheet_res(16, -1.0, +1.0, -1, "b2", 0.97, 0.93)
    place_sheet_res(17, -1.0,  0.0, +1, "b2", 0.99, 0.98)
    place_sheet_res(18, -1.0, -1.0, -1, "b2", 0.97, 0.94)
    place_sheet_res(19, -1.0, -2.0, +1, "b2", 0.97, 0.94)
    place_sheet_res(20, -1.0, -3.0, -1, "b2", 0.70, 0.50)

    # Beta2-beta3 hairpin turn (21-25: SKESG)
    set_res(21, [-5.5, -11.5, -1.5], [-0.3, -0.8, -0.5], "t2", 0.45, 0.20)
    set_res(22, [-7.8, -10.2, -2.6], [-0.3, +0.6, -0.7], "t2", 0.62, 0.28)
    set_res(23, [-8.6, -12.0, -0.8], [-0.4, -0.8, -0.4], "t2", 0.52, 0.25)
    set_res(24, [-9.6, -10.8, +0.4], [-0.7, -0.6, +0.4], "t2", 0.45, 0.20)
    set_res(25, [-9.5, -9.2, +0.8], [-0.8, -0.4, +0.4], "t2", 0.00, 0.25)

    # Strand beta3a (26-28), PKGG bulge (29-32), and Nudix edge strand beta3b (33-37)
    place_sheet_res(26, -2.0, -2.3, +1, "b3a", 0.88, 0.82)
    place_sheet_res(27, -2.0, -1.2, -1, "b3a", 0.91, 0.86)
    place_sheet_res(28, -2.0, -0.4, +1, "b3a", 0.89, 0.85)
    set_res(29, [-12.2, -0.3, -1.2], [-0.9, 0.0, -0.4], "b3_bulge", 0.45, 0.25)
    set_res(30, [-12.2, +3.2, -2.2], [+0.5, +0.5, -0.7], "b3_bulge", 0.56, 0.25)
    set_res(31, [-12.5, +0.2, -0.6], [-0.9, 0.0, 0.0], "b3_bulge", 0.00, 0.25)
    set_res(32, [-11.0, +0.1, +0.8], [-0.8, 0.0, +0.5], "b3_bulge", 0.00, 0.30)
    place_sheet_res(33, -1.95, +0.1, +1, "b3b", 0.94, 0.90)
    place_sheet_res(34, -1.95, +0.8, -1, "b3b", 0.76, 0.32)
    place_sheet_res(35, -1.95, +1.4, +1, "b3b", 0.96, 0.92)
    place_sheet_res(36, -1.95, +2.0, -1, "b3b", 0.74, 0.32)
    place_sheet_res(37, -1.95, +2.3, +1, "b3b", 0.96, 0.74)

    # Nudix pre-helix loop (38-45) and catalytic Nudix helix alpha1 (46-53) on +z face
    pt_a1_s, n_a1_s = sheet_point_and_normal(-1.05, +1.4, 0)
    pt_a1_e, n_a1_e = sheet_point_and_normal(+0.10, -1.5, 0)
    p_a1_s = pt_a1_s + 7.8 * n_a1_s
    p_a1_e = pt_a1_e + 7.7 * n_a1_e
    ax_a1 = p_a1_e - p_a1_s
    ax_a1 /= np.linalg.norm(ax_a1)
    e1_a1 = -0.5 * (n_a1_s + n_a1_e)
    e1_a1 -= np.dot(e1_a1, ax_a1) * ax_a1
    e1_a1 /= np.linalg.norm(e1_a1)
    e2_a1 = np.cross(ax_a1, e1_a1)

    set_res(38, [-9.2, +9.4, +3.5], [-0.5, +0.8, +0.3], "nudix_lp", 0.00, 0.25)
    set_res(39, [-8.5, +10.0, +5.5], [-0.2, +0.8, +0.5], "nudix_lp", 0.00, 0.25)
    set_res(40, [-7.2, +9.2, +8.2], [+0.3, -0.4, +0.85], "nudix_lp", 0.76, 0.38)
    set_res(41, [-7.6, +6.8, +9.2], [0.0, -0.3, -0.95], "nudix_lp", 0.86, 0.82)
    set_res(42, [-6.0, +8.6, +9.8], [-0.2, +0.5, +0.8], "nudix_lp", 0.62, 0.30)
    set_res(43, [-4.8, +7.6, +9.6], [+0.1, +0.5, +0.8], "nudix_lp", 0.60, 0.35)
    set_res(44, [-6.8, +5.0, +9.0], [-0.2, +0.1, -0.97], "nudix_lp", 0.80, 0.76)
    set_res(45, [-5.8, +2.6, +8.5], [+0.1, -0.1, -0.98], "nudix_lp", 0.97, 0.95)

    for i in range(46, 54):
        th = math.radians(99.0 * (i - 49))
        u = math.cos(th) * e1_a1 + math.sin(th) * e2_a1
        pos = p_a1_s + (i - 46) * 1.5 * ax_a1
        b_val = 0.92 if i == 49 else (0.72 if i in (46, 47, 48, 52) else 0.42)
        c_val = 0.95 if i in (47, 49) else 0.88
        set_res(i, pos, u, "a1", c_val, b_val)

    # Conserved Nudix R47 salt-bridge orientation toward D37
    pos_47 = ca[37] + np.array([+2.6, -0.4, +7.1])
    set_res(47, pos_47, sc[37] - pos_47, "a1", 0.98, 0.78)

    # Alpha1-beta4 bottom crossover collar (54-68, including conserved F55/L57 and short 3_10 segment 60-63)
    set_res(54, [-0.2, -6.8, +7.8], [+0.2, -0.7, +0.6], "link", 0.00, 0.30)
    set_res(55, [-2.2, -6.4, +7.6], [0.0, +0.1, -0.99], "link", 0.95, 0.92)
    set_res(56, [-0.8, -8.8, +7.6], [+0.2, -0.7, +0.7], "link", 0.48, 0.30)
    set_res(57, [+2.2, -6.6, +7.8], [0.0, +0.1, -0.99], "link", 0.88, 0.86)
    set_res(58, [+2.8, -9.5, +6.8], [+0.3, -0.8, +0.5], "link", 0.00, 0.25)
    set_res(59, [+3.5, -11.2, +5.5], [+0.4, -0.8, +0.4], "link", 0.46, 0.30)
    set_res(60, [+1.6, -10.4, +5.2], [-0.1, +0.6, -0.8], "link", 0.72, 0.68)
    set_res(61, [+4.0, -12.2, +3.8], [+0.3, -0.8, +0.5], "link", 0.46, 0.25)
    set_res(62, [+3.6, -10.2, +6.6], [-0.1, +0.5, -0.85], "link", 0.78, 0.76)
    set_res(63, [+5.2, -10.2, +3.6], [-0.2, +0.6, -0.75], "link", 0.76, 0.74)
    set_res(64, [+6.2, -11.2, +0.5], [+0.5, -0.8, 0.0], "link", 0.00, 0.25)
    set_res(65, [+6.4, -11.4, -1.8], [+0.4, -0.7, -0.6], "link", 0.46, 0.25)
    set_res(66, [+3.5, -9.4, -5.8], [-0.2, +0.6, +0.75], "link", 0.80, 0.78)
    set_res(67, [+5.2, -10.8, -4.5], [+0.2, -0.8, -0.6], "link", 0.00, 0.25)
    place_sheet_res(68, +1.0, -3.3, -1, "b4", 0.86, 0.56)  # D68 opposite R4 (-z bottom)

    # Strand beta4 (69-73, up, s_idx = +1.0, parallel to beta1)
    place_sheet_res(69, +1.0, -2.0, +1, "b4", 0.98, 0.96)
    place_sheet_res(70, +1.0, -1.0, -1, "b4", 0.99, 0.98)
    place_sheet_res(71, +1.0,  0.0, +1, "b4", 0.98, 0.92)
    place_sheet_res(72, +1.0, +1.0, -1, "b4", 0.99, 0.98)
    place_sheet_res(73, +1.0, +2.0, +1, "b4", 0.90, 0.58)
    set_res(74, [+5.2, +8.5, +1.5], [+0.2, +0.8, +0.5], "l45", 0.00, 0.25)

    # Beta4-beta5 crossover loop (75-85: TVTHKSDPTDP) over active-site cleft
    set_res(75, [+6.2, +7.8, +4.4], [+0.2, +0.5, +0.8], "l45", 0.48, 0.30)
    set_res(76, [+6.6, +4.6, +7.2], [-0.2, -0.2, -0.95], "l45", 0.74, 0.68)
    set_res(77, [+8.2, +3.5, +8.2], [+0.3, +0.2, +0.9], "l45", 0.46, 0.25)
    set_res(78, [+8.2, +0.8, +7.4], [-0.3, 0.0, -0.95], "l45", 0.64, 0.45)
    set_res(79, [+10.5, -0.5, +8.2], [+0.4, -0.2, +0.9], "l45", 0.48, 0.20)
    set_res(80, [+11.8, -2.2, +7.6], [+0.5, -0.3, +0.8], "l45", 0.44, 0.20)
    set_res(81, [+12.8, -4.0, +6.6], [+0.5, -0.4, +0.7], "l45", 0.50, 0.20)
    set_res(82, [+13.8, -5.5, +5.2], [+0.6, -0.5, +0.6], "l45", 0.44, 0.20)
    set_res(83, [+14.5, -6.8, +3.6], [+0.6, -0.6, +0.5], "l45", 0.44, 0.20)
    set_res(84, [+15.0, -8.0, +2.0], [+0.5, -0.7, +0.5], "l45", 0.50, 0.20)
    set_res(85, [+14.6, -8.2, +0.4], [+0.6, -0.7, -0.2], "l45", 0.44, 0.25)

    # Strand beta5 (86-90, up, s_idx = +3.0), GPAK beta-turn (91-94), and strand beta6 (95-99, down, s_idx = +2.0)
    place_sheet_res(86, +3.0, -2.0, +1, "b5", 0.86, 0.48)
    place_sheet_res(87, +3.0, -1.0, -1, "b5", 0.95, 0.88)
    place_sheet_res(88, +3.0,  0.0, +1, "b5", 0.86, 0.48)
    place_sheet_res(89, +3.0, +1.0, -1, "b5", 0.93, 0.85)
    place_sheet_res(90, +3.0, +2.0, +1, "b5", 0.84, 0.45)

    set_res(91, [+13.5, +8.2, -1.8], [+0.3, +0.8, -0.5], "t56", 0.00, 0.25)
    set_res(92, [+12.2, +9.4, -2.4], [+0.2, +0.9, -0.4], "t56", 0.46, 0.25)
    set_res(93, [+10.6, +9.2, -2.2], [-0.1, +0.9, -0.4], "t56", 0.46, 0.25)
    set_res(94, [+9.8, +7.2, -5.8], [-0.1, -0.3, -0.94], "t56", 0.74, 0.42)

    place_sheet_res(95, +2.0, +2.0, +1, "b6", 0.88, 0.52)
    place_sheet_res(96, +2.0, +1.0, -1, "b6", 0.98, 0.96)
    place_sheet_res(97, +2.0,  0.0, +1, "b6", 0.90, 0.55)
    place_sheet_res(98, +2.0, -1.0, -1, "b6", 0.98, 0.96)
    place_sheet_res(99, +2.0, -2.0, +1, "b6", 0.88, 0.50)

    # Distal substrate-pocket segment / beta7 (100-112: DARGYLTGYGKKK)
    set_res(100, [+11.8, -7.8, +2.5], [+0.5, +0.4, +0.7], "t67", 0.64, 0.28)
    set_res(101, [+12.4, -8.8, -0.5], [+0.5, -0.7, -0.5], "t67", 0.46, 0.25)
    set_res(102, [+13.2, -7.2, +2.8], [+0.3, +0.5, +0.8], "t67", 0.64, 0.28)
    set_res(103, [+12.0, -5.8, -1.5], [+0.4, -0.3, -0.8], "t67", 0.00, 0.25)
    set_res(104, [+9.8, -3.8, +6.6], [-0.4, +0.2, -0.9], "b7", 0.78, 0.68)
    set_res(105, [+11.4, -3.0, -6.8], [-0.2, +0.1, +0.97], "b7", 0.85, 0.84)
    set_res(106, [+9.4, -0.2, +6.8], [-0.3, 0.0, -0.95], "b7", 0.72, 0.50)
    set_res(107, [+10.5, +1.8, +2.5], [0.0, +0.5, +0.8], "b7", 0.00, 0.30)
    set_res(108, [+10.8, +3.4, -9.2], [-0.2, -0.1, +0.97], "b7", 0.82, 0.78)
    set_res(109, [+9.8, +5.8, -6.5], [+0.2, +0.8, -0.5], "l7a2", 0.00, 0.25)
    set_res(110, [+10.2, +7.0, -7.2], [+0.4, +0.7, -0.6], "l7a2", 0.50, 0.20)
    set_res(111, [+10.2, +7.2, -8.2], [+0.4, +0.6, -0.7], "l7a2", 0.50, 0.20)
    set_res(112, [+9.2, +6.5, -9.2], [+0.2, +0.5, -0.8], "l7a2", 0.50, 0.20)

    # C-terminal helix alpha2 (113-124: DAMLEALNAATR) along the -z saddle groove
    pt_a2_s, n_a2_s = sheet_point_and_normal(+1.90, +1.30, 0)
    pt_a2_e, n_a2_e = sheet_point_and_normal(-1.12, -1.80, 0)
    p_a2_s = pt_a2_s - 7.10 * n_a2_s
    p_a2_e = pt_a2_e - 7.10 * n_a2_e
    ax_a2 = p_a2_e - p_a2_s
    ax_a2 /= np.linalg.norm(ax_a2)
    e1_a2 = 0.5 * (n_a2_s + n_a2_e)
    e1_a2 -= np.dot(e1_a2, ax_a2) * ax_a2
    e1_a2 /= np.linalg.norm(e1_a2)
    e2_a2 = np.cross(ax_a2, e1_a2)

    for i in range(113, 125):
        frac = (i - 113) / 11.0
        s_loc = +1.90 * (1.0 - frac) + (-1.12) * frac
        ry_loc = +1.30 * (1.0 - frac) + (-1.80) * frac
        pt_loc, n_loc = sheet_point_and_normal(s_loc, ry_loc, 0)
        pos = pt_loc - 7.10 * n_loc
        th = math.radians(99.0 * (i - 119) - 10.0)
        u = math.cos(th) * e1_a2 + math.sin(th) * e2_a2
        b_val = 0.98 if i in (115, 116, 119) else (0.86 if i in (118, 122, 123) else 0.40)
        c_val = 0.98 if i in (115, 116, 119) else (0.90 if i in (118, 122, 123) else 0.78)
        set_res(i, pos, u, "a2", c_val, b_val)

    # C-terminal tag scar (125-126: GS)
    set_res(125, [-5.5, -7.0, -8.0], [-0.4, -0.6, -0.7], "ctag", 0.0, 0.0)
    set_res(126, [-6.8, -8.2, -8.5], [-0.5, -0.6, -0.6], "ctag", 0.0, 0.0)

    return ca, cb, sc, u_vec, conf, burial, region, sheet_info


def rank_contacts():
    ca, cb, sc, u_vec, conf, burial, region, sheet_info = build_structural_model()
    valid_sc_idx = [k for k in range(3, 125) if SEQ[k - 1] != "G"]
    struct_regs = {"b1", "b2", "b3a", "b3b", "a1", "b4", "b5", "b6", "a2"}

    raw_candidates = []
    for i in range(3, 125):
        ai = SEQ[i - 1]
        if ai == "G" or conf[i] <= 0.0:
            continue
        for j in range(i + 6, 125):
            aj = SEQ[j - 1]
            if aj == "G" or conf[j] <= 0.0:
                continue

            d_cb = float(np.linalg.norm(cb[i] - cb[j]))
            d_sc = float(np.linalg.norm(sc[i] - sc[j]))
            if d_cb > 8.8 and d_sc > 7.8:
                continue

            is_adj_sheet = False
            is_chothia_diag = False
            sheet_bonus = 1.0
            if i in sheet_info and j in sheet_info:
                si, ryi, zi = sheet_info[i]
                sj, ryj, zj = sheet_info[j]
                if zi != zj:
                    continue
                ds = abs(si - sj)
                dry = abs(ryi - ryj)
                if ds <= 1.15:
                    is_adj_sheet = True
                    if dry < 0.65:
                        sheet_bonus = 1.50
                    elif 1.4 <= dry <= 2.3 and ((sj - si) * (ryj - ryi) * (-zi) > 0):
                        is_chothia_diag = True
                        sheet_bonus = 1.30 if (ai in LARGE_HYD and aj in LARGE_HYD) else 1.12
                    elif 1.4 <= dry <= 2.3:
                        sheet_bonus = 0.52
                else:
                    sheet_bonus = 0.35

            # First-shell Voronoi / Gabriel occlusion screening
            if is_adj_sheet and (abs(sheet_info[i][1] - sheet_info[j][1]) < 0.65 or is_chothia_diag):
                occl_factor = 1.0
            else:
                mid = 0.5 * (sc[i] + sc[j])
                rad_sq = 0.25 * (d_sc ** 2)
                occl = 0.0
                for k in valid_sc_idx:
                    if k == i or k == j:
                        continue
                    dk_sq = float(np.sum((sc[k] - mid) ** 2))
                    if dk_sq < rad_sq * 0.78:
                        occl += (rad_sq * 0.78 - dk_sq) / (rad_sq + 1e-6)
                occl_factor = math.exp(-1.5 * occl)

            rij = ca[j] - ca[i]
            rhat = rij / (np.linalg.norm(rij) + 1e-8)
            ti = float(np.dot(u_vec[i], rhat))
            tj = float(np.dot(u_vec[j], -rhat))
            par = float(np.dot(u_vec[i], u_vec[j]))

            if is_adj_sheet:
                orient = max(0.0, par)
                if is_chothia_diag:
                    orient = max(orient, 0.88)
            else:
                if ti < -0.22 or tj < -0.22:
                    if (ai in POS and aj in NEG) or (ai in NEG and aj in POS):
                        if ti > -0.35 and tj > -0.35 and par > 0.35:
                            orient = 0.68
                        else:
                            continue
                    else:
                        continue
                else:
                    orient = 0.35 + 0.65 * max(0.0, ti) * max(0.0, tj) + 0.25 * max(0.0, ti + tj)

            cb_max = 7.55 if (is_chothia_diag and ai in LARGE_HYD and aj in LARGE_HYD) else (6.9 if is_chothia_diag else 5.7)
            sc_max = 7.25 if (is_chothia_diag and ai in LARGE_HYD and aj in LARGE_HYD) else (5.6 if is_chothia_diag else 4.8)
            cb_pen = 0.0 if d_cb <= cb_max else ((d_cb - cb_max) / 1.45) ** 2
            sc_pen = 0.0 if d_sc <= sc_max else ((d_sc - sc_max) / 1.55) ** 2
            clash_pen = 0.0 if d_cb >= 3.6 else ((3.6 - d_cb) / 1.2) ** 2
            dist_score = math.exp(-(0.55 * cb_pen + 0.45 * sc_pen + clash_pen))

            # Side-chain physico-chemical interaction compatibility
            if ai in HYDRO and aj in HYDRO:
                chem = 1.18 + 0.20 * burial[i] * burial[j]
                if ai in AROM or aj in AROM:
                    chem += 0.07
            elif (ai in POS and aj in NEG) or (ai in NEG and aj in POS):
                chem = 1.38
            elif is_adj_sheet and (ai in POLAR and aj in POLAR) and not ((ai in POS and aj in POS) or (ai in NEG and aj in NEG)):
                chem = 1.22
            elif (ai in AROM and aj in POS) or (aj in AROM and ai in POS):
                chem = 1.02
            elif (ai in AROM and aj in "STNQH") or (aj in AROM and ai in "STNQH"):
                chem = 0.96
            elif (ai in POS and aj in POS) or (ai in NEG and aj in NEG):
                if (i, j) in ((15, 48), (15, 52), (15, 37), (37, 48)):
                    chem = 1.16  # Catalytic Mg2+-bridged carboxylate pair
                else:
                    chem = 0.14
            else:
                chem = 0.54

            motif_bonus = 1.0
            if (i, j) in ((37, 47), (35, 45)):
                motif_bonus = 1.45
            elif (i, j) in ((37, 46), (40, 47), (40, 46), (15, 47), (15, 46), (15, 48), (4, 68), (94, 113)):
                motif_bonus = 1.25

            # Long-range (>=24) vs medium-range sequence-separation prior
            if (j - i) >= 24:
                sep_factor = 1.28
            else:
                if is_adj_sheet or (i, j) in (
                    (37, 47), (35, 45), (33, 45), (35, 41), (35, 44),
                    (40, 47), (40, 46), (96, 115), (98, 115), (96, 116), (98, 119), (94, 113)
                ):
                    sep_factor = 0.96
                elif region[i] not in struct_regs or region[j] not in struct_regs:
                    sep_factor = 0.50
                else:
                    sep_factor = 0.84

            raw = (
                conf[i] * conf[j]
                * math.sqrt(PROPENSITY[ai] * PROPENSITY[aj])
                * (0.46 + 0.54 * 0.5 * (burial[i] + burial[j]))
                * dist_score
                * orient
                * occl_factor
                * sheet_bonus
                * chem
                * motif_bonus
                * sep_factor
            )
            raw_candidates.append([raw, i, j])

    # Low-rank hedging for +/-1 register shift on beta1 (due to Pro9 bulge) and alternative loop/sheet-II contacts
    alt_hedges = [
        (7, 70, 0.095), (8, 71, 0.095), (9, 72, 0.082), (10, 73, 0.082),
        (8, 17, 0.088), (7, 18, 0.088), (69, 76, 0.090), (72, 98, 0.090),
    ]
    existing = {(x[1], x[2]): x for x in raw_candidates}
    for i, j, w in alt_hedges:
        if (i, j) in existing:
            existing[(i, j)][0] = max(existing[(i, j)][0], w)
        else:
            raw_candidates.append([w, i, j])

    # Greedy coordination-capacity regularization so no residue exceeds physical surface packing budget
    deg = np.zeros(L + 1)
    selected = []
    pool = list(raw_candidates)
    while len(selected) < N_RETURN and pool:
        best_idx = -1
        best_val = -1.0
        for idx, (raw, i, j) in enumerate(pool):
            ri = max(0.0, deg[i] - 0.55 * CAPACITY[SEQ[i - 1]]) / (CAPACITY[SEQ[i - 1]] + 1e-6)
            rj = max(0.0, deg[j] - 0.55 * CAPACITY[SEQ[j - 1]]) / (CAPACITY[SEQ[j - 1]] + 1e-6)
            eff = raw * math.exp(-1.15 * (ri ** 1.4 + rj ** 1.4))
            if eff > best_val:
                best_val = eff
                best_idx = idx
        raw, i, j = pool.pop(best_idx)
        selected.append((best_val, i, j))
        deg[i] += 1.0
        deg[j] += 1.0

    # Rescale heuristic rank scores monotonically into (0.0500, 0.9950)
    max_s = selected[0][0]
    min_s = selected[-1][0]
    ranked = []
    prev_s = 1.0
    for rank_idx, (s, i, j) in enumerate(selected):
        norm_s = 0.0500 + 0.9450 * ((s - min_s) / (max_s - min_s + 1e-12)) ** 0.75
        if norm_s >= prev_s:
            norm_s = prev_s - 0.0001
        prev_s = round(norm_s, 4)
        ranked.append((i, j, prev_s))

    return ranked


def main():
    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / f"{PROTEIN_ID}_contacts.txt"
    ranked = rank_contacts()
    assert len(ranked) == N_RETURN, f"Expected {N_RETURN} pairs, got {len(ranked)}"

    seen = set()
    lines = []
    for i, j, score in ranked:
        assert 1 <= i < j <= L, f"Invalid indices: {i}, {j}"
        assert (j - i) >= 6, f"Separation < 6: {i}, {j}"
        assert (i, j) not in seen, f"Duplicate pair: {i}, {j}"
        seen.add((i, j))
        lines.append(f"{i} {j} {score:.4f}")

    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} contacts to {out_file}")


if __name__ == "__main__":
    main()
