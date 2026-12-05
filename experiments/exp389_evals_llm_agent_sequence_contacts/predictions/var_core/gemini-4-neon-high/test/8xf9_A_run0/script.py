#!/usr/bin/env python3
"""
Predict side-chain residue-residue contacts for protein_a1a09b (L = 283).

Fold identification from sequence:
  Type III / Cluster A-I periplasmic binding protein (PF01497 / Peripla_BP_2,
  FhuD / FhuD2 / SirA / HtsA / FeuA / BtuF superfamily), recognizable from:
    - Conserved N-beta1 motif PKRVVSLA (27-34)
    - Conserved N-beta3 motif KPDLIVVG (83-90) and C-beta3 motif GDYVVIAA (218-225)
    - Conserved Proline before beta4 (IAPVISI 102-108; SIPAV... 242-246)
    - 24-residue central amphipathic backbone helix (131-154: KAKKWLKDWKTKTAAYEKEVKAVT)
    - Strong internal N-lobe / C-lobe sequence repeat (~125 aa per lobe)
    - C-terminal beta-hairpin (250-262) followed by C-terminal alpha-helix (265-280).

Architecture modeled:
  - N-lobe (28-130): 5-stranded all-parallel beta-sheet (up-N2 - up-N1 - up-N3 - up-N4 - up-N5)
      * Back (-z) face (Face I): packed against N-a1 (40-46) and N-half of backbone helix (131-144)
      * Front (+z) face (Face II): packed against N-a2 (59-82), N-a3 (93-103), N-a4 (111-122)
  - Central backbone helix (131-154): spans the back (-z) face of both lobes
  - C-lobe (155-283): 5-stranded mixed beta-sheet (down-C2 - up-C1 - up-C3 - up-C4 - down-C5)
      * Back (-z) face (Face I): packed against C-half of backbone helix (144-154) and C-a_last (265-280)
      * Front (+z) face (Face II): packed against C-a2a/b/c (182-213) and C-a3 (232-243)

Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import math
import os
import numpy as np

SEQ = (
    "SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPI"
    "LAKTVKKAKQVAATDLEAITTLKPDLIVVGSTEENIKQLAEIAPVISIEARKRDYLQVLS"
    "DFGRIFNKEGKAKKWLKDWKTKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRG"
    "GEIIHQAFHYDAPEKVKTEVFKQGYLSLSQEVLPDYIGDYVVIAAEDDKTGSALYESKLW"
    "QSIPAVKKHHVIKVNANVFYFTDPLSLEYQLETLREAILSSEN"
)
L = len(SEQ)
N_OUT = 538

# Heuristic side-chain contact propensity (reflects pyconfind side-chain size & contact frequency)
# Gly has no side chain (~0); Ala/Ser/Thr small; aromatics/branched aliphatics/long polars large.
SC_SIZE = {
    "G": 0.02, "A": 0.50, "S": 0.56, "T": 0.72, "P": 0.66, "C": 0.80,
    "D": 0.78, "N": 0.80, "V": 0.90, "E": 0.84, "Q": 0.85, "H": 0.92,
    "K": 0.88, "R": 0.94, "I": 0.98, "L": 0.98, "M": 0.94, "F": 1.03,
    "Y": 1.02, "W": 1.05,
}

# Approximate effective side-chain length from CB (in Angstroms) for tip placement
SC_LEN = {
    "G": 0.0, "A": 0.5, "S": 1.0, "C": 1.2, "T": 1.2, "P": 1.2, "V": 1.4,
    "D": 1.6, "N": 1.6, "I": 1.8, "L": 1.9, "E": 2.1, "Q": 2.1, "M": 2.1,
    "H": 2.2, "K": 2.4, "F": 2.3, "Y": 2.5, "R": 2.6, "W": 2.6,
}

HYD = set("IVLFMWY")
SMALL_HYD = set("A")
POS = set("KRH")
NEG = set("DE")
POL = set("STNQH")
AROM = set("FWY")

HP = {
    "I": 1.0, "V": 0.95, "L": 1.0, "F": 1.0, "M": 0.85, "W": 0.9, "C": 0.8,
    "Y": 0.6, "A": 0.5, "T": -0.1, "S": -0.2, "G": -0.1, "H": -0.3,
    "P": -0.5, "Q": -0.7, "N": -0.7, "E": -0.9, "D": -0.9, "K": -0.9, "R": -0.9,
}


def pair_chem_factor(a, b, is_direct_sheet=False):
    """Heuristic chemical affinity & side-chain contactability multiplier."""
    if a == "G" or b == "G":
        return 0.02
    size_mult = math.sqrt(SC_SIZE[a] * SC_SIZE[b])

    chem = 1.0
    if a in HYD and b in HYD:
        chem = 1.12
        if (a in AROM and b in HYD) or (b in AROM and a in HYD):
            chem = 1.15
    elif (a in POS and b in NEG) or (a in NEG and b in POS):
        chem = 1.18  # salt bridge
    elif (a in POS and b in AROM) or (b in POS and a in AROM):
        chem = 1.10  # cation-pi / aliphatic stalk
    elif (a in POL and b in (POL | POS | NEG)) or (b in POL and a in (POL | POS | NEG)):
        chem = 1.06 if is_direct_sheet else 1.00
    elif (a in HYD and b in SMALL_HYD) or (b in HYD and a in SMALL_HYD):
        chem = 0.98
    elif (a in POS and b in POS) or (a in NEG and b in NEG):
        chem = 0.65
    elif (a in HYD and b in (POS | NEG)) or (b in HYD and a in (POS | NEG)):
        polar_r = b if a in HYD else a
        chem = (0.98 if is_direct_sheet else 0.88) if polar_r in "KREH" else 0.76
    elif (a in HYD and b in POL) or (b in HYD and a in POL):
        chem = 1.02 if is_direct_sheet else 0.92
    return size_mult * chem


def build_sheet_coords(sheet_spec, origin, x_dir, y_dir, z_dir):
    """
    Build ideal right-handed twisted beta-sheet CA, CB, and side-chain tip coordinates.
    Cols 1,3,5,7 -> Back (-z) face (Face I); Cols 2,4,6 -> Front (+z) face (Face II).
    """
    ca, cb, tip = {}, {}, {}
    strand_spacing = 4.75
    res_step = 3.30
    n_strands = len(sheet_spec)
    mid_s = (n_strands - 1) / 2.0

    for s_idx, col_map in enumerate(sheet_spec):
        sx = (s_idx - mid_s) * strand_spacing
        for col, res in col_map.items():
            sy = (col - 3.5) * res_step
            face = -1.0 if (col % 2 == 1) else +1.0
            sz_pleat = 0.55 * face
            # Right-handed sheet twist: dz = -0.028 * sx * sy
            sz_twist = -0.028 * sx * sy
            p_ca = origin + sx * x_dir + sy * y_dir + (sz_pleat + sz_twist) * z_dir

            local_z = z_dir + 0.028 * sx * y_dir + 0.028 * sy * x_dir
            local_z = local_z / np.linalg.norm(local_z)
            p_cb = p_ca + face * 1.53 * local_z
            aa = SEQ[res - 1]
            p_tip = p_cb + face * SC_LEN[aa] * local_z

            ca[res] = p_ca
            cb[res] = p_cb
            tip[res] = p_tip
    return ca, cb, tip


def build_helix_coords(start, end, p_start, p_end, inward_dir, peak_angle):
    """
    Build ideal alpha-helix CA, CB, and side-chain tip coordinates from p_start to p_end,
    rotating the helix so its hydrophobic moment peak_angle aligns with inward_dir.
    """
    ca, cb, tip = {}, {}, {}
    n_res = end - start + 1
    axis = p_end - p_start
    u_ax = axis / np.linalg.norm(axis)
    ideal_len = (n_res - 1) * 1.50
    mid = 0.5 * (p_start + p_end)
    p0 = mid - 0.5 * ideal_len * u_ax

    e1 = inward_dir - np.dot(inward_dir, u_ax) * u_ax
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(u_ax, e1)

    radius = 2.30
    for i in range(n_res):
        res = start + i
        theta = math.radians(i * 100.0 - peak_angle)
        radial = math.cos(theta) * e1 + math.sin(theta) * e2
        p_ca = p0 + (i * 1.50) * u_ax + radius * radial
        cb_dir = 0.94 * radial - 0.34 * u_ax
        cb_dir = cb_dir / np.linalg.norm(cb_dir)
        p_cb = p_ca + 1.53 * cb_dir
        aa = SEQ[res - 1]
        p_tip = p_cb + SC_LEN[aa] * cb_dir
        ca[res] = p_ca
        cb[res] = p_cb
        tip[res] = p_tip
    return ca, cb, tip


def build_model():
    """Construct coarse-grained 3D coordinates for N-lobe, Backbone helix, and C-lobe."""
    ca, cb, tip = {}, {}, {}

    def merge(c1, b1, t1):
        ca.update(c1)
        cb.update(b1)
        tip.update(t1)

    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])

    # =========================================================================
    # N-LOBE: 5-stranded parallel beta-sheet (up-2, up-1, up-3, up-4, up-5)
    # =========================================================================
    n_sheet = [
        {1: 47, 2: 48, 3: 49, 4: 50, 5: 51, 6: 52, 7: 53},        # N-beta2 (up)
        {1: 29, 2: 30, 3: 31, 4: 32, 5: 33, 6: 34, 7: 35},        # N-beta1 (up)
        {1: 85, 2: 86, 3: 87, 4: 88, 5: 89, 6: 90, 7: 91},        # N-beta3 (up)
        {1: 104, 2: 105, 3: 106, 4: 107, 5: 108, 6: 109},         # N-beta4 (up)
        {1: 124, 2: 125, 3: 126, 4: 127, 5: 128},                 # N-beta5 (up)
    ]
    merge(*build_sheet_coords(n_sheet, np.array([0.0, 0.0, 0.0]), ex, ey, ez))

    # N-a1 (40-46): BACK (-z) face covering N-b2 & N-b1
    merge(*build_helix_coords(
        40, 46,
        np.array([-7.2, +4.0, -8.8]),
        np.array([-8.2, -5.0, -8.8]),
        inward_dir=np.array([0.1, 0.0, +1.0]),
        peak_angle=35.0,
    ))
    # N-a2a (59-72) & N-a2b (73-82): FRONT (+z) face crossing N-b2 -> N-b1 -> N-b3
    merge(*build_helix_coords(
        59, 72,
        np.array([-10.0, +10.0, +9.0]),
        np.array([-5.2, -2.5, +9.0]),
        inward_dir=np.array([0.1, 0.0, -1.0]),
        peak_angle=191.0,
    ))
    merge(*build_helix_coords(
        73, 82,
        np.array([-4.2, +1.5, +9.0]),
        np.array([-1.5, -9.5, +8.8]),
        inward_dir=np.array([0.0, 0.0, -1.0]),
        peak_angle=240.0,
    ))
    # N-a3 (93-103): FRONT (+z) face covering N-b3 & N-b4
    merge(*build_helix_coords(
        93, 103,
        np.array([+2.5, +7.8, +9.0]),
        np.array([+3.2, -7.0, +8.8]),
        inward_dir=np.array([0.0, 0.0, -1.0]),
        peak_angle=260.0,
    ))
    # N-a4 (111-122): FRONT (+z) face covering N-b4 & N-b5
    merge(*build_helix_coords(
        111, 122,
        np.array([+9.5, +7.2, +9.0]),
        np.array([+8.8, -8.5, +8.6]),
        inward_dir=np.array([-0.2, 0.0, -1.0]),
        peak_angle=65.0,
    ))
    # Backbone helix (131-154): BACK (-z) face of N-lobe (N-half 131-144)
    bb_start = np.array([+8.5, +4.0, -9.0])
    bb_dir = np.array([+0.90, -0.30, -0.31])
    bb_dir = bb_dir / np.linalg.norm(bb_dir)
    merge(*build_helix_coords(
        131, 154,
        bb_start,
        bb_start + 23 * 1.50 * bb_dir,
        inward_dir=np.array([0.0, 0.15, +1.0]),
        peak_angle=78.0,
    ))

    # =========================================================================
    # C-LOBE (separate local coordinate frame shifted by +100 A in x)
    # 5-stranded mixed beta-sheet (down-2, up-1, up-3, up-4, down-5)
    # =========================================================================
    c_orig = np.array([100.0, 0.0, 0.0])
    c_sheet = [
        {1: 174, 2: 173, 3: 172, 4: 171, 5: 170, 6: 169},         # C-beta2 (down)
        {1: 159, 2: 160, 3: 161, 4: 162, 5: 163, 6: 164, 7: 165}, # C-beta1 (up)
        {1: 219, 2: 220, 3: 221, 4: 222, 5: 223, 6: 224, 7: 225}, # C-beta3 (up)
        {1: 250, 2: 251, 3: 252, 4: 253, 5: 254, 6: 255},         # C-beta4 (up)
        {2: 262, 3: 261, 4: 260, 5: 259, 6: 258},                 # C-beta5 (down)
    ]
    merge(*build_sheet_coords(c_sheet, c_orig, ex, ey, ez))

    # C-a2a (182-191): outer left/front of C-b2
    merge(*build_helix_coords(
        182, 191,
        c_orig + np.array([-12.0, -7.5, +7.2]),
        c_orig + np.array([-11.8, +6.5, +9.2]),
        inward_dir=np.array([+0.6, 0.0, -0.8]),
        peak_angle=168.0,
    ))
    # C-a2b (193-203): upper front helix packing against C-a2a, C-a2c, upper C-b2/C-b1
    merge(*build_helix_coords(
        193, 203,
        c_orig + np.array([-9.5, +8.8, +11.2]),
        c_orig + np.array([-3.0, +4.0, +11.6]),
        inward_dir=np.array([0.0, -0.2, -1.0]),
        peak_angle=355.0,
    ))
    # C-a2c (205-213): main front helix covering C-b2/C-b1/C-b3
    merge(*build_helix_coords(
        205, 213,
        c_orig + np.array([-6.0, +3.0, +9.0]),
        c_orig + np.array([-1.5, -8.5, +8.8]),
        inward_dir=np.array([0.0, 0.0, -1.0]),
        peak_angle=19.0,
    ))
    # C-a3 (232-243): FRONT (+z) face covering C-b3 & C-b4 (tilted slightly inward toward C-b3)
    merge(*build_helix_coords(
        232, 243,
        c_orig + np.array([+1.8, +7.8, +9.0]),
        c_orig + np.array([+2.8, -8.0, +8.8]),
        inward_dir=np.array([-0.15, 0.0, -1.0]),
        peak_angle=15.0,
    ))
    # C-a_last (265-280): BACK (-z) face covering C-b5, C-b4, C-b3
    merge(*build_helix_coords(
        265, 280,
        c_orig + np.array([+9.0, -9.5, -8.6]),
        c_orig + np.array([+2.5, +8.0, -9.0]),
        inward_dir=np.array([-0.1, 0.0, +1.0]),
        peak_angle=197.0,
    ))
    # Local Backbone-C (143-154) positioned on BACK (-z) face of C-lobe (C-b3, C-b1, C-b2)
    bb_c_ca, bb_c_cb, bb_c_tip = build_helix_coords(
        143, 154,
        c_orig + np.array([+0.5, +7.0, -9.0]),
        c_orig + np.array([-5.5, -8.5, -8.6]),
        inward_dir=np.array([0.0, 0.0, +1.0]),
        peak_angle=318.0,
    )

    return (ca, cb, tip), (bb_c_ca, bb_c_cb, bb_c_tip), n_sheet, c_sheet


def geometric_score(i, j, ca_d, cb_d, tip_d):
    """Score a residue pair from 3D coordinates (CB dist, tip dist, facing cosine)."""
    if i not in cb_d or j not in cb_d:
        return 0.0
    aa_i, aa_j = SEQ[i - 1], SEQ[j - 1]
    if aa_i == "G" or aa_j == "G":
        return 0.0

    d_cb = float(np.linalg.norm(cb_d[i] - cb_d[j]))
    d_tip = float(np.linalg.norm(tip_d[i] - tip_d[j]))
    if d_cb > 12.2:
        return 0.0

    vi = tip_d[i] - ca_d[i]
    vj = tip_d[j] - ca_d[j]
    vi /= (np.linalg.norm(vi) + 1e-9)
    vj /= (np.linalg.norm(vj) + 1e-9)
    uij = ca_d[j] - ca_d[i]
    uij /= (np.linalg.norm(uij) + 1e-9)

    facing = 0.5 * (np.dot(vi, uij) - np.dot(vj, uij))
    parallel = np.dot(vi, vj)

    # Weight CB distance heavily so distant bulky side-chain tips don't spoof tight contacts
    d_eff = 0.45 * d_tip + 0.55 * d_cb
    dist_score = math.exp(-((max(0.0, d_eff - 4.3)) / 2.7) ** 2)

    if d_cb < 6.2 and parallel > 0.55:
        orient = 1.0
    else:
        if facing < -0.10:
            return 0.0
        orient = max(0.05, min(1.0, 0.30 + 0.85 * facing))

    return dist_score * orient * pair_chem_factor(aa_i, aa_j)


def main():
    (ca, cb, tip), (bb_c_ca, bb_c_cb, bb_c_tip), n_sheet, c_sheet = build_model()

    scores = {}
    reasons = {}

    def add_score(i, j, val, reason):
        if i > j:
            i, j = j, i
        if j - i < 6:
            return
        if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
            return
        if val <= 0:
            return
        prev = scores.get((i, j), 0.0)
        if val > prev:
            scores[(i, j)] = val
            reasons[(i, j)] = reason

    # =========================================================================
    # TIER 1: DIRECT & DIAGONAL SAME-FACE BETA-SHEET CONTACTS (HIGHEST CERTAINTY)
    # =========================================================================
    def score_sheet(sheet, label, conf_map):
        for s in range(len(sheet) - 1):
            s1, s2 = sheet[s], sheet[s + 1]
            iface_conf = conf_map[s]
            # Direct cross-strand pairs (same column -> same face, CB ~ 4.8 A)
            for col in set(s1.keys()) & set(s2.keys()):
                r1, r2 = s1[col], s2[col]
                aa1, aa2 = SEQ[r1 - 1], SEQ[r2 - 1]
                if aa1 == "G" or aa2 == "G":
                    continue
                chem = pair_chem_factor(aa1, aa2, is_direct_sheet=True)
                # Compress size/chem range for direct beta-sheet pairs so true polar/Thr/Ser
                # cross-strand pairs stay cleanly ahead of less-certain helix-sheet guesses!
                chem_comp = 0.72 + 0.28 * min(1.20, chem)
                core_mult = 1.00 if col in (2, 3, 4, 5) else 0.88
                # Extra boost for conserved N-cap salt bridges (R29-D85, D219-H250)
                if (aa1 in POS and aa2 in NEG) or (aa1 in NEG and aa2 in POS):
                    core_mult = max(core_mult, 0.96)
                # Slightly downweight tiny double-small pairs (A-T, S-S, L-A at cleft tip)
                if SC_SIZE[aa1] <= 0.60 and SC_SIZE[aa2] <= 0.75:
                    core_mult *= 0.82
                val = 0.93 * iface_conf * core_mult * chem_comp
                add_score(r1, r2, val, f"{label}_direct_s{s}-{s+1}_c{col}")

            # Same-face diagonal cross-strand pairs (col vs col +/- 2)
            for c1, r1 in s1.items():
                for dc in (-2, +2):
                    c2 = c1 + dc
                    if c2 in s2:
                        r2 = s2[c2]
                        aa1, aa2 = SEQ[r1 - 1], SEQ[r2 - 1]
                        if aa1 == "G" or aa2 == "G":
                            continue
                        bulk = SC_SIZE[aa1] * SC_SIZE[aa2]
                        if bulk < 0.48:
                            continue
                        chem = pair_chem_factor(aa1, aa2)
                        core_mult = 0.96 if (c1 in (2, 3, 4, 5) and c2 in (2, 3, 4, 5)) else 0.76
                        alt_boost = 1.06 if (label == "C" and s in (0, 3)) else 1.0
                        val = 0.68 * iface_conf * core_mult * alt_boost * min(1.16, chem)
                        add_score(r1, r2, val, f"{label}_diag_s{s}-{s+1}_c{c1}-{c2}")

            # Skip-1 strand bulky same-face pairs (lower tier)
            if s + 2 < len(sheet):
                s3 = sheet[s + 2]
                for col in set(s1.keys()) & set(s3.keys()):
                    r1, r3 = s1[col], s3[col]
                    aa1, aa3 = SEQ[r1 - 1], SEQ[r3 - 1]
                    if aa1 != "G" and aa3 != "G" and SC_SIZE[aa1] >= 0.85 and SC_SIZE[aa3] >= 0.85 and col in (2, 3, 4, 5):
                        val = 0.34 * pair_chem_factor(aa1, aa3)
                        add_score(r1, r3, val, f"{label}_skip1_s{s}-{s+2}_c{col}")

    score_sheet(n_sheet, "N", {0: 0.96, 1: 1.00, 2: 0.95, 3: 0.91})
    score_sheet(c_sheet, "C", {0: 0.90, 1: 0.98, 2: 0.95, 3: 0.91})

    # =========================================================================
    # TIER 2 & 3: 3D GEOMETRIC HELIX-SHEET & HELIX-HELIX CONTACTS
    # =========================================================================
    ss_elem = {}
    for s_idx, col_map in enumerate(n_sheet):
        for r in col_map.values():
            ss_elem[r] = f"Nb{s_idx}"
    for s_idx, col_map in enumerate(c_sheet):
        for r in col_map.values():
            ss_elem[r] = f"Cb{s_idx}"
    helix_ranges = [
        (40, 46, "Na1", 0.80),
        (59, 72, "Na2a", 0.72),
        (73, 82, "Na2b", 0.80),
        (93, 103, "Na3", 0.88),
        (111, 122, "Na4", 0.82),
        (131, 154, "BB", 0.86),
        (182, 191, "Ca2a", 0.70),
        (193, 203, "Ca2b", 0.68),
        (205, 213, "Ca2c", 0.82),
        (232, 243, "Ca3", 0.85),
        (265, 280, "CaL", 0.84),
    ]
    elem_conf = {f"Nb{k}": 0.95 for k in range(5)}
    elem_conf.update({f"Cb{k}": 0.92 for k in range(5)})
    for s, e, name, conf in helix_ranges:
        elem_conf[name] = conf
        for r in range(s, e + 1):
            ss_elem[r] = name

    all_res = sorted(cb.keys())
    for idx1, i in enumerate(all_res):
        ei = ss_elem[i]
        for j in all_res[idx1 + 1 :]:
            if j - i < 6:
                continue
            ej = ss_elem[j]
            if ei == ej:
                continue
            is_n_i = ei.startswith("N") or ei == "BB"
            is_n_j = ej.startswith("N") or ej == "BB"
            if is_n_i != is_n_j:
                continue
            if (ei.startswith("Nb") and ej.startswith("Nb")) or (ei.startswith("Cb") and ej.startswith("Cb")):
                continue

            g = geometric_score(i, j, ca, cb, tip)
            if g > 0.04:
                is_hs = ("b" in ei) != ("b" in ej)
                type_w = 0.66 if is_hs else 0.58
                conf = math.sqrt(elem_conf[ei] * elem_conf[ej])
                val = min(0.73, type_w * conf * g)
                add_score(i, j, val, f"geom_{ei}_{ej}")

    c_only_res = [r for r in all_res if ss_elem[r].startswith("C")]
    bb_c_res = sorted(bb_c_cb.keys())
    comb_ca = dict(ca); comb_ca.update(bb_c_ca)
    comb_cb = dict(cb); comb_cb.update(bb_c_cb)
    comb_tip = dict(tip); comb_tip.update(bb_c_tip)
    for i in bb_c_res:
        for j in c_only_res:
            if abs(j - i) < 6:
                continue
            g = geometric_score(i, j, comb_ca, comb_cb, comb_tip)
            if g > 0.04:
                ej = ss_elem[j]
                is_hs = "b" in ej
                type_w = 0.66 if is_hs else 0.58
                conf = math.sqrt(0.84 * elem_conf[ej])
                val = min(0.73, type_w * conf * g)
                add_score(i, j, val, f"geom_BBc_{ej}")

    # =========================================================================
    # TIER 2B: CURATED CORE HELIX-SHEET, BACKBONE, HELIX-HELIX & POLAR ANCHORS
    # =========================================================================
    curated = [
        # --- N-lobe core helix-to-sheet anchors ---
        # N-a3 (N95, I96, L99, A100, I102, A103) <-> N-b3/N-b4 Front (L86, V88, V105, S107)
        (86, 102, 0.77, "core_Nb3_Na3"), (88, 99, 0.77, "core_Nb3_Na3"),
        (88, 96, 0.76, "core_Nb3_Na3"), (86, 99, 0.75, "core_Nb3_Na3"),
        (99, 105, 0.75, "core_Na3_Nb4"), (88, 102, 0.68, "core_Nb3_Na3"),
        (96, 107, 0.66, "core_Na3_Nb4"), (99, 107, 0.65, "core_Na3_Nb4"),
        (95, 107, 0.60, "pol_Na3_Nb4"), (86, 103, 0.62, "core_Nb3_Na3"),
        (97, 109, 0.56, "sb_Na3_Nb4"),
        # N-a4 (Y115, L116, V118, L119, F122) <-> N-b4/N-b5 Front (V105, S107, I125, N127)
        (105, 119, 0.75, "core_Nb4_Na4"), (105, 118, 0.74, "core_Nb4_Na4"),
        (105, 122, 0.73, "core_Nb4_Na4"), (105, 116, 0.68, "core_Nb4_Na4"),
        (119, 125, 0.75, "core_Na4_Nb5"), (118, 125, 0.74, "core_Na4_Nb5"),
        (116, 125, 0.72, "core_Na4_Nb5"), (115, 125, 0.70, "core_Na4_Nb5"),
        (107, 115, 0.65, "core_Nb4_Na4"), (107, 116, 0.63, "core_Nb4_Na4"),
        (115, 127, 0.63, "pol_Na4_Nb5"), (116, 127, 0.60, "core_Na4_Nb5"),
        # N-a3 <-> N-a4 Front packing & salt bridges
        (102, 119, 0.70, "hh_Na3_Na4"), (102, 122, 0.68, "hh_Na3_Na4"),
        (99, 119, 0.68, "hh_Na3_Na4"), (99, 116, 0.66, "hh_Na3_Na4"),
        (96, 115, 0.65, "hh_Na3_Na4"), (100, 115, 0.62, "hh_Na3_Na4"),
        (101, 112, 0.60, "sb_Na3_Na4"), (101, 111, 0.58, "sb_Na3_Na4"),
        (97, 114, 0.58, "sb_Na3_Na4"), (94, 111, 0.56, "sb_Na3_Na4"),
        (98, 117, 0.52, "pol_Na3_Na4"),
        # N-a1 (Y40, L41, L44, M46) <-> N-b1/N-b2 Back (V31, L33, V49, V51)
        (33, 41, 0.74, "core_Nb1_Na1"), (31, 44, 0.74, "core_Nb1_Na1"),
        (31, 41, 0.73, "core_Nb1_Na1"), (33, 40, 0.73, "core_Nb1_Na1"),
        (41, 51, 0.73, "core_Na1_Nb2"), (41, 49, 0.72, "core_Na1_Nb2"),
        (40, 51, 0.72, "core_Na1_Nb2"), (33, 44, 0.70, "core_Nb1_Na1"),
        (44, 51, 0.66, "core_Na1_Nb2"), (31, 46, 0.65, "core_Nb1_Na1"),
        (29, 45, 0.56, "sb_Nb1_Na1"),
        # N-a2 (L61, V65, V71, A72, L76, I79, L82) <-> N-b2/N-b1/N-b3 Front (L48, V30, S32, L86, V88)
        (79, 86, 0.75, "core_Na2_Nb3"), (76, 86, 0.74, "core_Na2_Nb3"),
        (30, 79, 0.74, "core_Nb1_Na2"), (30, 76, 0.73, "core_Nb1_Na2"),
        (79, 88, 0.72, "core_Na2_Nb3"), (76, 88, 0.71, "core_Na2_Nb3"),
        (48, 71, 0.71, "core_Nb2_Na2"), (48, 76, 0.70, "core_Nb2_Na2"),
        (30, 71, 0.70, "core_Nb1_Na2"), (30, 82, 0.68, "core_Nb1_Na2"),
        (48, 65, 0.66, "core_Nb2_Na2"), (71, 88, 0.66, "core_Na2_Nb3"),
        (32, 71, 0.60, "core_Nb1_Na2"), (32, 65, 0.58, "core_Nb1_Na2"),
        (52, 61, 0.58, "core_Nb2_Na2"), (52, 65, 0.56, "core_Nb2_Na2"),
        # N-a2 <-> N-a3 Front packing & salt bridges
        (79, 102, 0.68, "hh_Na2_Na3"), (79, 99, 0.66, "hh_Na2_Na3"),
        (82, 102, 0.66, "hh_Na2_Na3"), (76, 99, 0.64, "hh_Na2_Na3"),
        (75, 97, 0.56, "sb_Na2_Na3"), (77, 97, 0.56, "sb_Na2_Na3"),
        (69, 94, 0.54, "sb_Na2_Na3"), (69, 101, 0.52, "sb_Na2_Na3"),
        # Backbone-N (W135, L136, W139) <-> N-lobe Back (F126, I106, I108, I87, V89, V31, L33)
        (126, 135, 0.77, "core_Nb5_BB"), (108, 135, 0.76, "core_Nb4_BB"),
        (89, 139, 0.76, "core_Nb3_BB"), (126, 136, 0.76, "core_Nb5_BB"),
        (87, 139, 0.75, "core_Nb3_BB"), (106, 136, 0.75, "core_Nb4_BB"),
        (106, 135, 0.74, "core_Nb4_BB"), (108, 136, 0.74, "core_Nb4_BB"),
        (106, 139, 0.73, "core_Nb4_BB"), (108, 139, 0.72, "core_Nb4_BB"),
        (89, 135, 0.72, "core_Nb3_BB"), (87, 136, 0.70, "core_Nb3_BB"),
        (33, 139, 0.68, "core_Nb1_BB"), (31, 139, 0.66, "core_Nb1_BB"),
        (126, 132, 0.64, "core_Nb5_BB"), (126, 139, 0.64, "core_Nb5_BB"),
        (128, 138, 0.58, "sb_Nb5_BB"), (128, 135, 0.58, "core_Nb5_BB"),
        (85, 140, 0.52, "sb_Nb3_BB"), (85, 142, 0.52, "sb_Nb3_BB"),

        # --- C-lobe core helix-to-sheet anchors ---
        # C-a3 (Y235, L239, W240, I243) <-> C-b3/C-b4 Front (Y220, V222, V251, K253)
        (220, 240, 0.77, "core_Cb3_Ca3"), (220, 239, 0.77, "core_Cb3_Ca3"),
        (222, 239, 0.77, "core_Cb3_Ca3"), (220, 243, 0.76, "core_Cb3_Ca3"),
        (240, 251, 0.76, "core_Ca3_Cb4"), (222, 240, 0.75, "core_Cb3_Ca3"),
        (239, 251, 0.75, "core_Ca3_Cb4"), (222, 235, 0.74, "core_Cb3_Ca3"),
        (243, 251, 0.74, "core_Ca3_Cb4"), (235, 253, 0.66, "core_Ca3_Cb4"),
        (236, 253, 0.65, "sb_Ca3_Cb4"), (239, 253, 0.63, "core_Ca3_Cb4"),
        (227, 238, 0.54, "sb_Cb3loop_Ca3"), (228, 238, 0.54, "sb_Cb3loop_Ca3"),
        (229, 236, 0.54, "sb_Cb3loop_Ca3"),
        # C-a_last (L267, L271, L274, A277, I278) <-> C-b5/C-b4/C-b3 Back (F261, F259, I252, V254, V221, I223)
        (259, 271, 0.77, "core_Cb5_CaL"), (261, 271, 0.77, "core_Cb5_CaL"),
        (252, 271, 0.77, "core_Cb4_CaL"), (254, 274, 0.77, "core_Cb4_CaL"),
        (261, 267, 0.76, "core_Cb5_CaL"), (259, 274, 0.76, "core_Cb5_CaL"),
        (252, 267, 0.75, "core_Cb4_CaL"), (254, 271, 0.75, "core_Cb4_CaL"),
        (223, 274, 0.74, "core_Cb3_CaL"), (223, 278, 0.74, "core_Cb3_CaL"),
        (252, 274, 0.73, "core_Cb4_CaL"), (254, 278, 0.72, "core_Cb4_CaL"),
        (221, 274, 0.72, "core_Cb3_CaL"), (221, 271, 0.70, "core_Cb3_CaL"),
        (259, 278, 0.68, "core_Cb5_CaL"), (261, 274, 0.68, "core_Cb5_CaL"),
        (250, 268, 0.58, "sb_Cb4_CaL"), (250, 267, 0.60, "core_Cb4_CaL"),
        # Backbone-C (Y146, V150, V153) <-> C-lobe Back (M163, T161, V170, L172, V221, I223) & C-a_last
        (146, 223, 0.76, "core_BBc_Cb3"), (150, 163, 0.76, "core_BBc_Cb1"),
        (146, 163, 0.75, "core_BBc_Cb1"), (153, 172, 0.74, "core_BBc_Cb2"),
        (150, 172, 0.73, "core_BBc_Cb2"), (150, 221, 0.73, "core_BBc_Cb3"),
        (150, 223, 0.73, "core_BBc_Cb3"), (150, 170, 0.72, "core_BBc_Cb2"),
        (153, 163, 0.72, "core_BBc_Cb1"), (153, 221, 0.70, "core_BBc_Cb3"),
        (150, 161, 0.69, "core_BBc_Cb1"), (153, 161, 0.69, "core_BBc_Cb1"),
        (146, 278, 0.70, "hh_BBc_CaL"), (146, 274, 0.68, "hh_BBc_CaL"),
        (150, 274, 0.68, "hh_BBc_CaL"), (150, 278, 0.66, "hh_BBc_CaL"),
        (147, 275, 0.62, "sb_BBc_CaL"), (149, 275, 0.62, "sb_BBc_CaL"),
        (148, 276, 0.58, "sb_BBc_CaL"), (151, 272, 0.58, "sb_BBc_CaL"),
        # C-a2c (Y205, L206, L208, V212, L213) <-> C-b2/C-b1/C-b3 Front (F173, Y171, F160, I162, Y220, V222)
        (160, 212, 0.75, "core_Cb1_Ca2c"), (160, 213, 0.75, "core_Cb1_Ca2c"),
        (213, 220, 0.75, "core_Ca2c_Cb3"), (160, 208, 0.74, "core_Cb1_Ca2c"),
        (162, 208, 0.74, "core_Cb1_Ca2c"), (212, 220, 0.74, "core_Ca2c_Cb3"),
        (173, 208, 0.74, "core_Cb2_Ca2c"), (171, 208, 0.73, "core_Cb2_Ca2c"),
        (162, 206, 0.73, "core_Cb1_Ca2c"), (162, 205, 0.73, "core_Cb1_Ca2c"),
        (171, 205, 0.73, "core_Cb2_Ca2c"), (162, 212, 0.72, "core_Cb1_Ca2c"),
        (173, 212, 0.72, "core_Cb2_Ca2c"), (212, 222, 0.72, "core_Ca2c_Cb3"),
        (208, 220, 0.70, "core_Ca2c_Cb3"), (208, 222, 0.70, "core_Ca2c_Cb3"),
        # C-a2c <-> C-a3 Front packing & loop Y216/I217
        (213, 240, 0.68, "hh_Ca2c_Ca3"), (213, 243, 0.68, "hh_Ca2c_Ca3"),
        (212, 239, 0.66, "hh_Ca2c_Ca3"), (212, 240, 0.65, "hh_Ca2c_Ca3"),
        (160, 217, 0.64, "loop_Cb1_L217"), (160, 216, 0.62, "loop_Cb1_L216"),
        (217, 243, 0.62, "loop_L217_Ca3"), (216, 243, 0.60, "loop_L216_Ca3"),
        # C-a2a (I183, I184, F188, Y190) <-> C-a2b (V196, V200, F201) <-> C-a2c & C-b2
        (173, 184, 0.68, "core_Cb2_Ca2a"), (171, 188, 0.68, "core_Cb2_Ca2a"),
        (188, 200, 0.68, "hh_Ca2a_Ca2b"), (188, 201, 0.68, "hh_Ca2a_Ca2b"),
        (173, 183, 0.66, "core_Cb2_Ca2a"), (171, 184, 0.66, "core_Cb2_Ca2a"),
        (173, 188, 0.66, "core_Cb2_Ca2a"), (184, 201, 0.66, "hh_Ca2a_Ca2b"),
        (188, 196, 0.66, "hh_Ca2a_Ca2b"), (200, 208, 0.66, "hh_Ca2b_Ca2c"),
        (201, 208, 0.66, "hh_Ca2b_Ca2c"), (184, 200, 0.64, "hh_Ca2a_Ca2b"),
        (196, 205, 0.64, "hh_Ca2b_Ca2c"), (200, 206, 0.64, "hh_Ca2b_Ca2c"),
        (188, 205, 0.64, "hh_Ca2a_Ca2c"), (184, 208, 0.64, "hh_Ca2a_Ca2c"),
        (171, 201, 0.64, "core_Cb2_Ca2b"), (162, 201, 0.64, "core_Cb1_Ca2b"),
        (162, 200, 0.62, "core_Cb1_Ca2b"), (190, 196, 0.62, "hh_Ca2a_Ca2b"),
        # C-a2a/b/c salt bridges & polar surface contacts
        (185, 194, 0.56, "sb_Ca2a_Ca2b"), (189, 194, 0.56, "sb_Ca2a_Ca2b"),
        (191, 197, 0.56, "sb_Ca2a_Ca2b"), (197, 211, 0.56, "sb_Ca2b_Ca2c"),
        (202, 211, 0.56, "sb_Ca2b_Ca2c"), (182, 195, 0.52, "sb_Ca2a_Ca2b"),
        # Cleft loop & turn contacts
        (37, 54, 0.56, "cleft_Y37_Y54"), (37, 61, 0.52, "cleft_Y37_Na2"),
        (37, 65, 0.50, "cleft_Y37_Na2"), (54, 60, 0.54, "cleft_Y54_I60"),
        (54, 61, 0.56, "cleft_Y54_L61"), (165, 172, 0.58, "cleft_L165_L172"),
        (166, 173, 0.52, "cleft_Y166_F173"),
        # N-terminal segment (14-27) packing near N-b1 / N-b2 / N-a1 bottom
        (17, 30, 0.42, "nterm_V17_V30"), (17, 48, 0.42, "nterm_V17_L48"),
        (19, 30, 0.44, "nterm_Y19_V30"), (19, 44, 0.44, "nterm_Y19_L44"),
        (19, 46, 0.44, "nterm_Y19_M46"), (19, 48, 0.44, "nterm_Y19_L48"),
        (20, 44, 0.42, "nterm_Y20_L44"), (23, 30, 0.46, "nterm_I23_V30"),
        (23, 31, 0.46, "nterm_I23_V31"), (23, 46, 0.44, "nterm_I23_M46"),
        (23, 48, 0.44, "nterm_I23_L48"), (22, 29, 0.46, "sb_D22_R29"),
        # C-a3 -> C-b4 loop (P244 A245 V246 K247 K248 H249) packing near C-b3/C-a3 bottom
        (220, 246, 0.54, "loop_Y220_V246"), (239, 246, 0.52, "loop_L239_V246"),
        (240, 246, 0.54, "loop_W240_V246"), (219, 249, 0.52, "sb_D219_H249"),
        # Back-hinge contacts
        (108, 143, 0.52, "hinge_I108_T143"), (89, 143, 0.52, "hinge_V89_T143"),
        (33, 136, 0.58, "core_Nb1_BB"), (41, 139, 0.54, "hh_Na1_BB"),
        (44, 139, 0.56, "hh_Na1_BB"), (89, 278, 0.46, "hinge_V89_I278"),
        (108, 278, 0.46, "hinge_I108_I278"), (139, 278, 0.50, "hinge_W139_I278"),
        (143, 278, 0.54, "hinge_T143_I278"),
    ]
    for i, j, val, reason in curated:
        add_score(i, j, val, reason)

    ranked = sorted(
        scores.items(),
        key=lambda kv: (-round(kv[1], 6), -(kv[0][1] - kv[0][0]), kv[0][0], kv[0][1]),
    )
    if len(ranked) < N_OUT:
        raise RuntimeError(f"Only generated {len(ranked)} pairs, need {N_OUT}")

    top = ranked[:N_OUT]

    # Rescale heuristic scores gently to [0.10, 0.99] preserving exact strict ranking
    max_s = top[0][1]
    min_s = top[-1][1]
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_a1a09b_contacts.txt")
    with open(out_path, "w") as f:
        for (i, j), sc in top:
            norm_s = 0.10 + 0.89 * (sc - min_s) / (max_s - min_s + 1e-12)
            f.write(f"{i} {j} {norm_s:.4f}\n")

    # Diagnostics
    print(f"Wrote {len(top)} contacts to {out_path} (pool size: {len(ranked)})")
    for cut_name, k in [("L/5", round(L / 5)), ("L/2", round(L / 2)), ("L", L), ("ALL", N_OUT)]:
        sub = top[:k]
        lr = sum(1 for (i, j), _ in sub if j - i >= 24)
        gly = sum(1 for (i, j), _ in sub if SEQ[i - 1] == "G" or SEQ[j - 1] == "G")
        pol_chg = sum(
            1 for (i, j), _ in sub
            if (SEQ[i - 1] not in HYD) or (SEQ[j - 1] not in HYD)
        )
        both_pol = sum(
            1 for (i, j), _ in sub
            if (SEQ[i - 1] in (POS | NEG | POL)) and (SEQ[j - 1] in (POS | NEG | POL))
        )
        print(
            f"  Top {cut_name:3s} ({k:3d}): LR(|i-j|>=24)={lr:3d} ({100*lr/k:4.1f}%) | "
            f"Gly={gly} | any_nonHyd={pol_chg:3d} ({100*pol_chg/k:4.1f}%) | both_pol/chg={both_pol:2d}"
        )

    print("\n--- TOP 70 CONTACTS ---")
    for rank, ((i, j), sc) in enumerate(top[:70], 1):
        norm_s = 0.10 + 0.89 * (sc - min_s) / (max_s - min_s + 1e-12)
        print(f"{rank:3d}. {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]}  (|d|={j-i:3d})  {norm_s:.4f}  [{reasons[(i,j)]}]")

    print("\n--- CONTACTS 71..145 ---")
    for rank, ((i, j), sc) in enumerate(top[70:145], 71):
        norm_s = 0.10 + 0.89 * (sc - min_s) / (max_s - min_s + 1e-12)
        print(f"{rank:3d}. {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]}  (|d|={j-i:3d})  {norm_s:.4f}  [{reasons[(i,j)]}]")


if __name__ == "__main__":
    main()
