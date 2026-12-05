#!/usr/bin/env python3
"""
Heuristic side-chain contact prediction for protein_fccd57 from sequence alone.

Recognised architecture:
- Residues 1-6 (GIDPFT): N-terminal pPROEX-HTa TEV-protease vector tag (unstructured).
- Residues 7-147: Soluble extracytoplasmic Thioredoxin-like thiol-disulfide
  oxidoreductase (CcmG / ResA / TlpA / StoA subfamily of the Thioredoxin fold),
  identified by:
    * N-terminal beta-hairpin + amphipathic alpha1 extension (10-35),
    * Active-site beta2 strand (39-46, LKVLVFFQ) followed by QNG and the
      catalytic dithiol C49-P50-S51-C52 at the N-terminus of kinked alpha2
      (49-66, with conserved kink Pro57 at C49+8),
    * Parallel beta3 strand (70-76, ISVYAIN) + 77-79 (SID),
    * Central ~27-residue helical insertion (80-106, alpha3a-alpha3b hairpin)
      preceding the canonical pre-cis-Pro segment (108-115, DRYAVFAT, with
      conserved Tyr110 at P116-6),
    * Conserved cis-Pro116 (115-TPT-117) facing C49/C52, followed by antiparallel
      beta4 (117-122, TTIIIK), Type I' turn D123-G124, beta5 (125-131, MIKDRIL
      with classic beta-bulge at K127-D128), G132, and C-terminal alpha4
      (135-147, PWEFFESKLISLL).

Scores produced here are heuristic ranking scores (not calibrated probabilities),
combining 3D C-alpha/C-beta/side-chain orientation geometry on the Thioredoxin
fold, Voronoi-like steric occlusion screening, burial/amphipathicity, side-chain
volume/propensity, cross-strand polar pairing, and surface salt-bridge geometry.
"""

import math
from pathlib import Path
import numpy as np

PROTEIN_ID = "protein_fccd57"
SEQ = (
    "GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKI"
    "SVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL"
)
L = len(SEQ)
N_RETURN = 279  # round(1.9 * 147) = 279

# Effective side-chain reach beyond C-beta (Angstroms)
SC_REACH = {
    "G": 0.0,
    "A": 0.7, "S": 1.2, "T": 1.4, "C": 1.5, "P": 1.5, "V": 1.6,
    "D": 2.0, "N": 2.1, "I": 2.3, "L": 2.5, "M": 2.7, "H": 2.6,
    "E": 2.6, "Q": 2.7, "F": 3.1, "Y": 3.3, "K": 3.0, "R": 3.4, "W": 3.5,
}

# Empirical side-chain contact propensity (Gly = 0; Ala/Ser/Thr small; aromatics/aliphatics/charged larger)
AA_PROPENSITY = {
    "G": 0.00,
    "A": 0.44, "S": 0.46, "T": 0.56, "P": 0.62, "C": 0.88,
    "D": 0.75, "N": 0.75, "H": 0.88,
    "V": 0.96, "E": 0.86, "Q": 0.86, "K": 0.88, "R": 0.95,
    "M": 1.02, "I": 1.08, "L": 1.08, "F": 1.15, "Y": 1.12, "W": 1.18,
}

HYDROPHOBIC = set("FMILVWCY")
POLAR = set("STNQH")
POS_CHG = set("KRH")
NEG_CHG = set("DE")


def place_helix_dir(start_res, end_res, p_start, u_dir, phase_deg_at_start, rise=1.50, ca_radius=2.28):
    """Place a right-handed alpha-helix with exact 1.50 A per-residue axial rise."""
    n = end_res - start_res + 1
    u_axis = np.array(u_dir, dtype=float)
    u_axis /= np.linalg.norm(u_axis)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(ref, u_axis)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, u_axis) * u_axis
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_axis, e1)
    out = {}
    p0 = np.array(p_start, dtype=float)
    for k in range(n):
        r = start_res + k
        center = p0 + (rise * k) * u_axis
        ang = math.radians(phase_deg_at_start + 100.0 * k)
        radial = math.cos(ang) * e1 + math.sin(ang) * e2
        ca = center + ca_radius * radial
        cb_dir = 0.94 * radial - 0.34 * u_axis
        cb_dir /= np.linalg.norm(cb_dir)
        out[r] = (ca, cb_dir)
    return out


def build_fold_model():
    coords = {}
    ss_type = {}
    face_side = {}    # +1 = BACK (alpha2/alpha4 side), -1 = FRONT (alpha1/alpha3 side), 0 = perimeter/loop
    region_conf = {}

    def set_strand_res(r, x, rung, fy, hb_x_shift=0.0, conf=1.0, label="sheet"):
        z = 3.30 * rung
        ca = np.array([x, 0.45 * fy, z], dtype=float)
        cb_dir = np.array([hb_x_shift, 0.96 * fy, 0.0], dtype=float)
        cb_dir /= np.linalg.norm(cb_dir)
        coords[r] = (ca, cb_dir)
        ss_type[r] = label
        face_side[r] = fy
        region_conf[r] = conf

    # Central mixed beta-sheet: order b0(v) - b1(^) - b3(^) - b2(^) - b4(v) - b5(^)
    # N-terminal beta0 hairpin edge strand (10..13)
    for r, rung, fy in [(10, 4, +1), (11, 3, -1), (12, 2, +1), (13, 1, -1)]:
        set_strand_res(r, -4.65, rung, fy, hb_x_shift=+0.22, conf=0.52, label="b0")

    # Beta1 (17..23), parallel to Beta3
    for idx, r in enumerate(range(17, 24)):
        fy = +1 if (idx % 2 == 0) else -1
        set_strand_res(r, 0.00, idx, fy, hb_x_shift=+0.08, conf=0.92, label="b1")

    # Beta3 (70..76) + C-terminal extension 77..79
    for idx, r in enumerate(range(70, 77)):
        fy = +1 if (idx % 2 == 0) else -1
        set_strand_res(r, 4.65, idx, fy, hb_x_shift=0.0, conf=0.99, label="b3")
    set_strand_res(77, 4.65, 6.9, -1, conf=0.78, label="b3_end")
    coords[78] = (
        np.array([3.60, -3.5, 23.2]),
        np.array([+0.25, -0.85, -0.45]) / np.linalg.norm([+0.25, -0.85, -0.45]),
    )
    coords[79] = (
        np.array([2.60, -6.2, 23.8]),
        np.array([-0.50, -0.80, +0.30]) / np.linalg.norm([-0.50, -0.80, +0.30]),
    )
    ss_type[78] = ss_type[79] = "b3_end"
    face_side[78] = face_side[79] = -1
    region_conf[78] = 0.82
    region_conf[79] = 0.72

    # Beta2 (39..46), active-site central strand, parallel to Beta3 and antiparallel to Beta4
    for idx, r in enumerate(range(39, 47)):
        fy = +1 if (idx % 2 == 0) else -1
        hb_shift = +0.22 if fy == +1 else +0.04
        set_strand_res(r, 9.30, idx, fy, hb_x_shift=hb_shift, conf=1.00, label="b2")

    # Beta4 (117..122), antiparallel to Beta2 and Beta5
    for r, rung, fy in [(122, 2, +1), (121, 3, -1), (120, 4, +1), (119, 5, -1), (118, 6, +1), (117, 7, -1)]:
        hb_shift = -0.22 if fy == +1 else +0.22
        set_strand_res(r, 13.95, rung, fy, hb_x_shift=hb_shift, conf=1.00, label="b4")

    # Conserved cis-Pro116 facing C49/C52/F45 at the active site
    coords[116] = (
        np.array([13.5, +3.2, 23.5]),
        np.array([-0.72, +0.58, -0.38]) / np.linalg.norm([-0.72, +0.58, -0.38]),
    )
    ss_type[116] = "cisP"
    face_side[116] = +1
    region_conf[116] = 1.00

    # Type I' beta-hairpin turn 123D - 124G
    coords[123] = (
        np.array([15.2, -0.8, 3.8]),
        np.array([+0.4, -0.8, -0.4]) / np.linalg.norm([0.4, -0.8, -0.4]),
    )
    coords[124] = (np.array([17.5, +0.5, 3.8]), np.array([0.0, 1.0, 0.0]))
    ss_type[123] = ss_type[124] = "turn_b4b5"
    face_side[123] = -1
    face_side[124] = +1
    region_conf[123] = 0.78
    region_conf[124] = 0.0

    # Beta5 (125..131), antiparallel to Beta4 with classic beta-bulge at K127-D128
    set_strand_res(125, 18.55, 2.0, +1, hb_x_shift=-0.18, conf=0.95, label="b5")
    set_strand_res(126, 18.60, 3.0, -1, hb_x_shift=-0.24, conf=0.98, label="b5")
    coords[127] = (
        np.array([19.15, +1.6, 12.2]),
        np.array([-0.25, +0.92, 0.0]) / np.linalg.norm([-0.25, 0.92, 0.0]),
    )
    coords[128] = (
        np.array([19.85, +3.5, 13.8]),
        np.array([-0.35, +0.90, -0.20]) / np.linalg.norm([-0.35, 0.90, -0.20]),
    )
    ss_type[127] = ss_type[128] = "b5_bulge"
    face_side[127] = face_side[128] = +1
    region_conf[127] = 0.80
    region_conf[128] = 0.82
    set_strand_res(129, 18.60, 5.0, -1, hb_x_shift=-0.22, conf=0.88, label="b5")
    set_strand_res(130, 18.55, 6.0, +1, hb_x_shift=-0.18, conf=0.96, label="b5")
    set_strand_res(131, 18.40, 7.0, -1, hb_x_shift=-0.24, conf=0.92, label="b5")

    # Alpha1 (25..35) on FRONT face over b1-b3-b2
    h1 = place_helix_dir(25, 35, [1.2, -8.8, 18.8], [6.2, +0.2, -14.3], 202.0)
    for r, val in h1.items():
        coords[r] = val
        ss_type[r] = "a1"
        face_side[r] = -1
        region_conf[r] = 0.94

    # Alpha2 (49..66) on BACK face, kinked at Pro57
    h2a = place_helix_dir(50, 56, [8.8, +8.8, 23.2], [-0.20, +0.05, -0.98], 250.0)
    for r, val in h2a.items():
        coords[r] = val
        ss_type[r] = "a2"
        face_side[r] = +1
        region_conf[r] = 0.96
    coords[49] = (
        np.array([8.8, +5.6, 24.6]),
        np.array([+0.82, -0.35, -0.45]) / np.linalg.norm([+0.82, -0.35, -0.45]),
    )
    ss_type[49] = "a2_cap"
    face_side[49] = +1
    region_conf[49] = 1.00

    h2b = place_helix_dir(57, 66, [7.6, +9.0, 14.2], [-0.14, -0.04, -0.99], 246.0)
    for r, val in h2b.items():
        coords[r] = val
        ss_type[r] = "a2"
        face_side[r] = +1
        region_conf[r] = 0.97

    # Alpha4 (135..147) on BACK face over b4-b5, parallel to Alpha2
    h4 = place_helix_dir(135, 147, [17.2, +9.0, 23.4], [-0.04, -0.01, -0.999], 14.0)
    for r, val in h4.items():
        coords[r] = val
        ss_type[r] = "a4"
        face_side[r] = +1
        region_conf[r] = 0.97

    # Canonical Alpha3c / pre-cis-Pro core segment (108..115) on FRONT face
    pre_cisp = {
        108: ([5.8, -10.8, 15.6], [-0.3, -0.9, -0.3]),
        109: ([7.0, -11.0, 14.4], [+0.2, -0.9, -0.4]),
        110: ([7.0, -8.2, 16.4], [-0.10, +0.95, -0.20]),
        111: ([9.2, -9.4, 17.4], [+0.2, -0.8, +0.5]),
        112: ([11.0, -8.1, 16.8], [+0.15, +0.95, -0.25]),
        113: ([12.8, -7.6, 19.0], [+0.25, +0.92, +0.25]),
        114: ([13.2, -5.0, 21.4], [+0.4, -0.7, +0.5]),
        115: ([13.2, -2.2, 23.2], [-0.5, -0.6, +0.6]),
    }
    for r, (p, d) in pre_cisp.items():
        coords[r] = (np.array(p, dtype=float), np.array(d, dtype=float) / np.linalg.norm(d))
        ss_type[r] = "a3c"
        face_side[r] = -1
        region_conf[r] = 0.94 if r in (110, 112, 113) else 0.76

    # Central insertion (80..106): antiparallel helix-turn-helix (Alpha3a 80-92, Alpha3b 95-106)
    # Assigned moderate region_conf (0.60) so conserved core contacts take priority in top L/5.
    p3a_start = [2.2, -10.2, 25.5]
    u3a = [0.97, -0.08, +0.22]
    p3b_start = [18.5, -11.4, 20.2]
    u3b = [-0.97, +0.06, -0.23]

    best_p3a = max(
        range(0, 360, 5),
        key=lambda deg: sum(
            (1.0 if SEQ[r - 1] in "VLAF" else -1.0)
            * np.dot(
                place_helix_dir(80, 92, p3a_start, u3a, deg)[r][1],
                (np.array([10.5, -5.5, 20.5]) - place_helix_dir(80, 92, p3a_start, u3a, deg)[r][0])
                / np.linalg.norm(np.array([10.5, -5.5, 20.5]) - place_helix_dir(80, 92, p3a_start, u3a, deg)[r][0]),
            )
            for r in range(80, 93)
        ),
    )
    for r, val in place_helix_dir(80, 92, p3a_start, u3a, best_p3a).items():
        coords[r] = val
        ss_type[r] = "a3a"
        face_side[r] = -1
        region_conf[r] = 0.60

    best_p3b = max(
        range(0, 360, 5),
        key=lambda deg: sum(
            (1.0 if SEQ[r - 1] in "VLI" else -1.0)
            * np.dot(
                place_helix_dir(95, 106, p3b_start, u3b, deg)[r][1],
                (np.array([10.5, -5.5, 25.5]) - place_helix_dir(95, 106, p3b_start, u3b, deg)[r][0])
                / np.linalg.norm(np.array([10.5, -5.5, 25.5]) - place_helix_dir(95, 106, p3b_start, u3b, deg)[r][0]),
            )
            for r in range(95, 107)
        ),
    )
    for r, val in place_helix_dir(95, 106, p3b_start, u3b, best_p3b).items():
        coords[r] = val
        ss_type[r] = "a3b"
        face_side[r] = -1
        region_conf[r] = 0.60

    coords[93] = (
        np.array([20.8, -11.5, 27.2]),
        np.array([-0.6, +0.4, -0.7]) / np.linalg.norm([-0.6, +0.4, -0.7]),
    )
    coords[94] = (
        np.array([20.8, -13.0, 23.8]),
        np.array([+0.5, -0.7, +0.5]) / np.linalg.norm([+0.5, -0.7, +0.5]),
    )
    ss_type[93] = ss_type[94] = "turn_a3"
    face_side[93] = face_side[94] = -1
    region_conf[93] = 0.58
    region_conf[94] = 0.52

    loop_defs = {
        14: ([-3.5, +0.5, 1.0], [0.0, 1.0, 0.0], 0, 0.0),
        15: ([-2.2, -1.5, 0.2], [-0.3, -0.9, -0.3], -1, 0.55),
        16: ([-0.8, +1.2, 0.2], [-0.4, +0.8, -0.4], +1, 0.55),
        24: ([0.5, -4.5, 19.8], [-0.4, -0.8, +0.4], -1, 0.72),
        36: ([7.8, -6.5, 2.8], [+0.3, -0.9, -0.3], -1, 0.68),
        37: ([8.4, -4.0, 1.2], [-0.2, -0.9, -0.4], -1, 0.68),
        38: ([9.0, -1.5, 0.2], [+0.2, -0.9, -0.3], -1, 0.70),
        47: ([8.6, +1.5, 25.2], [-0.5, +0.4, +0.7], 0, 0.72),
        48: ([8.6, +4.2, 25.8], [-0.5, +0.8, +0.3], +1, 0.0),
        67: ([5.4, +6.2, 0.2], [-0.4, +0.8, -0.4], +1, 0.70),
        68: ([4.9, +3.8, -0.6], [-0.4, +0.8, -0.4], +1, 0.70),
        69: ([3.8, +2.2, 2.2], [-0.85, +0.45, +0.25], +1, 0.78),
        107: ([4.2, -12.5, 17.2], [-0.5, -0.8, -0.2], -1, 0.58),
        132: ([18.4, +2.0, 23.8], [0.0, +1.0, 0.0], +1, 0.0),
        133: ([17.8, +5.0, 24.6], [-0.3, +0.8, +0.5], +1, 0.75),
        134: ([15.8, +7.6, 24.2], [-0.92, +0.30, -0.25], +1, 0.84),
    }
    for r, (p, d, fs, cf) in loop_defs.items():
        coords[r] = (np.array(p, dtype=float), np.array(d, dtype=float) / np.linalg.norm(d))
        ss_type[r] = "loop"
        face_side[r] = fs
        region_conf[r] = cf

    # N-terminal cloning tag 1..6 (GIDPFT) and flexible N-linker 7..9
    for r in range(1, 10):
        coords[r] = (
            np.array([-9.0 - 2.5 * (10 - r), 2.0 * (r % 2 - 0.5), 14.0 + 1.5 * (10 - r)]),
            np.array([-1.0, 0.0, 0.0]),
        )
        ss_type[r] = "tag"
        face_side[r] = 0
        region_conf[r] = 0.12 if r >= 7 else 0.01

    return coords, ss_type, face_side, region_conf


def rank_contacts():
    coords, ss_type, face_side, region_conf = build_fold_model()

    ca_pos, cb_pos, tip_pos = {}, {}, {}
    for r in range(1, L + 1):
        ca, u = coords[r]
        ca_pos[r] = ca
        cb_pos[r] = ca + (0.0 if SEQ[r - 1] == "G" else 1.53) * u
        tip_pos[r] = cb_pos[r] + 0.55 * SC_REACH[SEQ[r - 1]] * u

    def steric_occlusion(i, j):
        p1 = 0.5 * (cb_pos[i] + tip_pos[i])
        p2 = 0.5 * (cb_pos[j] + tip_pos[j])
        seg = p2 - p1
        seg_len = np.linalg.norm(seg)
        if seg_len < 2.2:
            return 1.0
        u_seg = seg / seg_len
        min_factor = 1.0
        for k in range(1, L + 1):
            if abs(k - i) <= 1 or abs(k - j) <= 1 or ss_type[k] == "tag":
                continue
            # Disulfide partner C49/C52 shares the active site with cis-Pro116 rather than blocking it
            if (i, j) == (52, 116) and k == 49:
                continue
            pts = (ca_pos[k],) if SEQ[k - 1] == "G" else (ca_pos[k], cb_pos[k])
            for pk in pts:
                rel = pk - p1
                proj = np.dot(rel, u_seg)
                if 0.18 * seg_len < proj < 0.82 * seg_len:
                    perp = np.linalg.norm(rel - proj * u_seg)
                    if perp < 2.1:
                        min_factor = min(min_factor, 0.06)
                    elif perp < 2.9:
                        min_factor = min(min_factor, 0.32)
        return min_factor

    raw_pairs = []
    for i in range(1, L + 1):
        aa_i = SEQ[i - 1]
        if aa_i == "G":
            continue
        ca_i, u_i = coords[i]
        cb_i, tip_i = cb_pos[i], tip_pos[i]
        for j in range(i + 6, L + 1):
            aa_j = SEQ[j - 1]
            if aa_j == "G":
                continue
            if face_side[i] * face_side[j] == -1:
                continue
            if ss_type[i] == ss_type[j] and ss_type[i] in ("a1", "a3a", "a3b", "a4"):
                continue
            if ss_type[i] == ss_type[j] and ss_type[i].startswith("b"):
                continue

            ca_j, u_j = coords[j]
            cb_j, tip_j = cb_pos[j], tip_pos[j]
            d_cb = np.linalg.norm(cb_j - cb_i)
            d_tip = np.linalg.norm(tip_j - tip_i)
            if d_cb > 10.5 and d_tip > 7.8:
                continue

            v_ij = ca_j - ca_i
            dist_ca = np.linalg.norm(v_ij)
            v_ij_hat = v_ij / max(dist_ca, 1e-6)
            dot_i = np.dot(u_i, v_ij_hat)
            dot_j = np.dot(u_j, -v_ij_hat)

            same_sheet_ladder = (
                ss_type[i].startswith("b")
                and ss_type[j].startswith("b")
                and abs(ca_i[0] - ca_j[0]) < 5.6
                and dist_ca < 6.5
            )

            if same_sheet_ladder:
                dz = abs(ca_i[2] - ca_j[2])
                lateral_clear = max(0.0, d_cb - (2.6 + 0.55 * (SC_REACH[aa_i] + SC_REACH[aa_j])))
                geom = math.exp(-(lateral_clear ** 2) / 3.4)
                if dz < 1.2:
                    geom *= 1.42
                elif dz < 3.6:
                    geom *= 0.62
                else:
                    continue
            else:
                if dot_i < -0.18 or dot_j < -0.18:
                    continue
                ideal_cb = 3.2 + 0.52 * (SC_REACH[aa_i] + SC_REACH[aa_j])
                geom = (
                    math.exp(-max(0.0, d_tip - 3.8) ** 2 / 4.8)
                    * math.exp(-((d_cb - ideal_cb) ** 2) / 7.5)
                    * ((max(0.04, dot_i + 0.28) * max(0.04, dot_j + 0.28)) ** 0.55)
                )
                geom *= steric_occlusion(i, j)

            chem = AA_PROPENSITY[aa_i] * AA_PROPENSITY[aa_j]
            both_hydro = aa_i in HYDROPHOBIC and aa_j in HYDROPHOBIC
            salt_bridge = (aa_i in POS_CHG and aa_j in NEG_CHG) or (aa_i in NEG_CHG and aa_j in POS_CHG)
            polar_pair = aa_i in (POLAR | POS_CHG | NEG_CHG) and aa_j in (POLAR | POS_CHG | NEG_CHG)
            hydro_charged_mismatch = (aa_i in "FILVW" and aa_j in "DEKR") or (aa_j in "FILVW" and aa_i in "DEKR")
            like_charge = (aa_i in "KR" and aa_j in "KR") or (aa_i in "DE" and aa_j in "DE")

            if both_hydro:
                chem *= 1.34
            elif salt_bridge:
                chem *= 1.44
            elif polar_pair and same_sheet_ladder:
                chem *= 1.28
            elif hydro_charged_mismatch:
                chem *= 0.65 if same_sheet_ladder else 0.35
            if like_charge:
                chem *= 0.20

            # Conserved Thioredoxin active-site contacts (C49/C52/F45 with cis-Pro116 and N76)
            if (i, j) == (49, 116):
                chem *= 2.40
            elif (i, j) in [(52, 116), (45, 116), (45, 52), (52, 76)]:
                chem *= 1.65

            conf = region_conf[i] * region_conf[j]
            lr_bonus = 1.48 if (j - i) >= 24 else (1.15 if (j - i) >= 16 else 1.00)
            raw_score = geom * chem * conf * lr_bonus
            if raw_score > 1e-5:
                raw_pairs.append((raw_score, i, j))

    raw_pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    assert len(raw_pairs) >= N_RETURN, f"Expected >= {N_RETURN} pairs, got {len(raw_pairs)}"
    top_pairs = raw_pairs[:N_RETURN]

    # Rescale heuristic rank scores smoothly into (0.0500, 0.9900] with strict monotonic ordering
    max_raw = top_pairs[0][0]
    ranked = []
    prev_sc = 1.0
    for rank_idx, (raw_sc, i, j) in enumerate(top_pairs):
        norm_sc = 0.05 + 0.94 * ((raw_sc / max_raw) ** 0.55)
        norm_sc = min(norm_sc, prev_sc - 0.0001)
        prev_sc = norm_sc
        ranked.append((i, j, norm_sc))
    return ranked


def main():
    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / f"{PROTEIN_ID}_contacts.txt"
    ranked = rank_contacts()
    lines = [f"{i} {j} {sc:.4f}" for i, j, sc in ranked]
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} contacts to {out_file}")


if __name__ == "__main__":
    main()
