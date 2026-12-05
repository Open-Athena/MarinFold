#!/usr/bin/env python3
"""
Contact prediction script for protein_4c435d (L = 260, N = 494 pairs).

Approach:
1. Sequence-only analysis:
   - Identifies N-terminal His6 purification tag + linker (1-14: MGSSHHHHHHSQAS),
     which is disordered and excluded from structural contact predictions.
   - Identifies the four diagnostic HAD-superfamily phosphatase motifs:
       * Motif I   (27-33, DLDGVLT): catalytic Asp27/Asp29 at C-end of beta1
       * Motif II  (153-155, SSS): conserved Ser153 at C-end of beta2
       * Motif III (188-192, KPAPD): catalytic Lys188 preceding core alpha3
       * Motif IV  (212-213, ED in AAVFED, plus Gin233/Asp255): Mg2+-binding site at C-end of beta4
   - Computes residue hydrophobicity, helical (100 deg) and beta-strand (180 deg)
     hydrophobic moments to assign buried vs. solvent-exposed faces of each element.
2. Topology & 3D structural packing model:
   - Core domain: 6-stranded all-parallel Rossmannoid beta-sheet in spatial order
     beta3 - beta2 - beta1 - beta4 - beta5 - beta6, flanked by alpha1, alpha2, alpha6
     on the -z face and alpha3, alpha4, alpha5 on the +z face.
   - Cap domain (35-128): C1-type antiparallel up-down-up-down four-helix bundle
     (alphaC1, alphaC2, alphaC3, alphaC4) inserted immediately after Motif I and
     connected to the core via the two-stranded cap-core hinge (30-34, 128-134).
3. Heuristic ranking:
   - Scores buried beta-ladder registers, helix-sheet knobs-into-holes, helix-helix
     core ridges, conserved active-site/Mg2+ catalytic pairs, and surface/cleft
     salt bridges and cross-strand polar pairs, with physical side-chain coordination
     saturation so scores reflect heuristic confidence ranks.
"""

import math
import os
from collections import Counter
import numpy as np

PROTEIN_ID = "protein_4c435d"
SEQ = (
    "MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGE"
    "KFVPFDPAADYHTYVDGKKREDGVRSFLSSRAIEIPDGSPDDPGAAETVYGLGNRKNDML"
    "LKLMRDDGAQVFDGSRRYLEAVTAAGLGVAVVSSSANTRDVLATTGLDRFVQQRVDGVTL"
    "REEHIAGKPAPDSFMRAAEMLGVTPDAAAVFEDALSGVAAGRAGNFAVVVGINRTGRAAQ"
    "AAQLRRHGADVVVTDLAELL"
)
L = len(SEQ)
N_RETURN = 494  # round(1.9 * L)

# Hydrophobicity scale for sequence periodicity / amphipathicity calculations
HYDRO_SCALE = {
    "I": 4.5, "L": 4.2, "F": 4.2, "V": 4.0, "W": 3.8, "M": 3.4, "Y": 2.6,
    "C": 2.5, "A": 1.6, "T": -0.4, "G": -0.5, "S": -0.8, "P": -1.2, "H": -1.5,
    "Q": -2.8, "N": -3.0, "E": -3.5, "D": -3.5, "K": -3.8, "R": -4.0,
}

# Approximate side-chain centroid reach from C-alpha along C-beta vector (Angstroms)
SC_REACH = {
    "G": 0.00, "A": 1.55, "S": 2.10, "C": 2.35, "T": 2.20, "P": 1.95, "V": 2.35,
    "D": 2.60, "N": 2.60, "I": 2.85, "L": 2.95, "M": 3.20, "E": 3.15, "Q": 3.15,
    "H": 3.15, "F": 3.40, "Y": 3.70, "K": 3.60, "R": 3.95, "W": 3.80,
}

# Empirical pyconfind side-chain contact propensity weight
CONTACT_PROP = {
    "G": 0.00,
    "A": 0.34, "S": 0.42, "P": 0.40, "T": 0.52,
    "C": 0.78, "D": 0.76, "N": 0.76, "H": 0.86,
    "V": 0.94, "E": 0.88, "Q": 0.86, "K": 0.88,
    "I": 1.04, "L": 1.06, "M": 1.05, "R": 1.02,
    "F": 1.16, "Y": 1.13, "W": 1.20,
}

# Maximum first-shell side-chain coordination capacity before steric occlusion damping
COORD_CAP = {
    "G": 0,
    "A": 2, "S": 2, "P": 2, "T": 3,
    "C": 3, "D": 3, "N": 3, "H": 4,
    "V": 4, "E": 4, "Q": 4, "K": 4,
    "I": 5, "L": 5, "M": 5, "R": 5,
    "F": 5, "Y": 5, "W": 6,
}

HYDRO = set("VILMFYWC")
ALIPH_AROM = set("VILMFW")
HYDRO_ALA = set("VILMFYWCA")
POS_CHG = set("KRH")
NEG_CHG = set("DE")
POLAR = set("STNQDEKRHY")


def compute_periodicity_profiles(seq: str):
    """Compute local helical (100 deg) and beta (180 deg) hydrophobic moments."""
    n = len(seq)
    u_helix = np.zeros(n + 1)
    u_beta = np.zeros(n + 1)
    for idx in range(n):
        w_h = seq[max(0, idx - 4): min(n, idx + 5)]
        cx = sum(HYDRO_SCALE[c] * math.cos(k * math.radians(100.0)) for k, c in enumerate(w_h))
        cy = sum(HYDRO_SCALE[c] * math.sin(k * math.radians(100.0)) for k, c in enumerate(w_h))
        u_helix[idx + 1] = math.hypot(cx, cy) / len(w_h)

        w_b = seq[max(0, idx - 3): min(n, idx + 4)]
        bx = sum(HYDRO_SCALE[c] * ((-1) ** k) for k, c in enumerate(w_b))
        u_beta[idx + 1] = abs(bx) / len(w_b)
    return u_helix, u_beta


def build_fold_model():
    """Construct idealized 3D coordinates and burial classifications for the HAD fold."""
    ca = np.zeros((L + 1, 3), dtype=float)
    cb_dir = np.zeros((L + 1, 3), dtype=float)
    sse = ["loop"] * (L + 1)
    domain = ["core"] * (L + 1)
    burial = ["surface"] * (L + 1)
    strand_info = {}  # r -> (strand_order 0..5, row 0..6, face_sign)

    # 1. Six-stranded parallel Rossmannoid core beta-sheet:
    # Spatial strand order: beta3 (0) - beta2 (1) - beta1 (2) - beta4 (3) - beta5 (4) - beta6 (5)
    strand_defs = [
        ("beta3", 0, -9.6, {2: 178, 3: 179, 4: 180, 5: 181, 6: 182}),
        ("beta2", 1, -4.8, {2: 149, 3: 150, 4: 151, 5: 152, 6: 153}),
        ("beta1", 2,  0.0, {0: 21,  1: 22,  2: 23,  3: 24,  4: 25,  5: 26,  6: 27}),
        ("beta4", 3, +4.8, {1: 207, 2: 208, 3: 209, 4: 210, 5: 211, 6: 212}),
        ("beta5", 4, +9.6, {1: 226, 2: 227, 3: 228, 4: 229, 5: 230, 6: 231}),
        ("beta6", 5,+14.4, {1: 250, 2: 251, 3: 252, 4: 253, 5: 254, 6: 255}),
    ]

    for sname, s_ord, sx, rmap in strand_defs:
        for row, r in rmap.items():
            y = (row - 1) * 3.3
            face_sign = +1.0 if (row % 2 == 1) else -1.0
            ca[r] = np.array([sx, y, 0.35 * face_sign])
            if row == 6:
                v = np.array([0.0, 0.38, 0.925 * face_sign])
            else:
                v = np.array([0.0, 0.0, face_sign])
            cb_dir[r] = v / np.linalg.norm(v)
            sse[r] = sname
            if (sname == "beta3" and row in (3, 5, 6)) or (sname == "beta6" and row in (1, 5, 6)):
                burial[r] = "boundary"
            else:
                burial[r] = "core"
            strand_info[r] = (s_ord, row, face_sign)

    def place_helix(a, b, p_start, p_end, target_point, ref_core_res, name, dom="core"):
        axis = p_end - p_start
        u_ax = axis / np.linalg.norm(axis)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u_ax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(u_ax, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u_ax, e1)

        mid_p = 0.5 * (p_start + p_end)
        to_t = target_point - mid_p
        to_t_perp = to_t - np.dot(to_t, u_ax) * u_ax
        to_t_perp /= np.linalg.norm(to_t_perp)
        desired_angle = math.atan2(np.dot(to_t_perp, e2), np.dot(to_t_perp, e1))

        angs = [math.radians((r - a) * 100.0) for r in ref_core_res]
        mean_intr = math.atan2(sum(math.sin(x) for x in angs), sum(math.cos(x) for x in angs))
        phi0 = desired_angle - mean_intr

        n = max(1, b - a)
        for r in range(a, b + 1):
            t = (r - a) / n
            center = p_start + t * axis
            ang = phi0 + math.radians((r - a) * 100.0)
            radial = math.cos(ang) * e1 + math.sin(ang) * e2
            tang = -math.sin(ang) * e1 + math.cos(ang) * e2
            ca[r] = center + 2.28 * radial
            v_cb = 0.84 * radial - 0.35 * tang - 0.41 * u_ax
            cb_dir[r] = v_cb / np.linalg.norm(v_cb)
            sse[r] = name
            domain[r] = dom
            diff = abs(((ang - desired_angle + math.pi) % (2 * math.pi)) - math.pi)
            if diff <= math.radians(82):
                burial[r] = "core"
            elif diff <= math.radians(115):
                burial[r] = "boundary"
            else:
                burial[r] = "surface"

    # 2. Core alpha-helices on -z face (alpha1, alpha2a/b, C-terminal alpha6):
    place_helix(135, 145,
                np.array([+0.8, 15.0, -9.8]),
                np.array([-3.4,  1.5, -9.8]),
                np.array([-1.4,  8.5,  0.0]),
                [138, 139, 142, 145], "alpha1", "core")

    place_helix(158, 165,
                np.array([-5.8, 16.5, -9.8]),
                np.array([-7.2, 11.5, -9.8]),
                np.array([-6.4, 13.5,  0.0]),
                [158, 161, 162, 165], "alpha2a", "core")

    place_helix(167, 176,
                np.array([-7.0, 13.0, -9.6]),
                np.array([-8.6,  1.2, -9.6]),
                np.array([-6.8,  7.0,  0.0]),
                [167, 170, 171, 175], "alpha2b", "core")

    place_helix(256, 260,
                np.array([+13.6, 12.6, -9.4]),
                np.array([+11.2,  5.2, -9.4]),
                np.array([+11.8,  9.0,  0.0]),
                [256, 259, 260], "alpha6", "core")

    # 3. Core alpha-helices on +z face (alpha3, alpha4, alpha5):
    place_helix(191, 201,
                np.array([-2.2, 16.2, +9.8]),
                np.array([+3.0,  1.8, +9.8]),
                np.array([+0.4,  9.0,  0.0]),
                [194, 195, 198, 201], "alpha3", "core")

    place_helix(214, 220,
                np.array([+6.8, 15.0, +9.8]),
                np.array([+8.4,  5.2, +9.8]),
                np.array([+7.2, 10.0,  0.0]),
                [215, 218, 219], "alpha4", "core")

    place_helix(238, 247,
                np.array([+11.8, 14.2, +9.8]),
                np.array([+14.0,  1.5, +9.8]),
                np.array([+12.0,  8.0,  0.0]),
                [239, 241, 244], "alpha5", "core")

    # 4. C1 Four-Helix Bundle Cap (centered at x=+0.5, y=22..55, z=-2.0):
    place_helix(35, 58,
                np.array([-4.6, 22.5, -7.3]),
                np.array([-4.6, 55.5, -7.3]),
                np.array([+0.6, 37.5, -2.0]),
                [39, 42, 43, 46, 47, 50], "alphaC1", "cap")

    place_helix(67, 76,
                np.array([-4.6, 45.5, +3.3]),
                np.array([-4.6, 32.5, +3.3]),
                np.array([+0.6, 39.0, -2.0]),
                [68, 71, 74, 75], "alphaC2", "cap")

    place_helix(84, 95,
                np.array([+5.8, 31.0, +3.3]),
                np.array([+5.8, 47.0, +3.3]),
                np.array([+0.6, 39.0, -2.0]),
                [84, 87, 88, 92, 95], "alphaC3", "cap")

    place_helix(105, 112,
                np.array([+5.8, 49.0, -7.3]),
                np.array([+5.8, 39.0, -7.3]),
                np.array([+0.6, 44.0, -2.0]),
                [105, 109, 112], "alphaC4a", "cap")

    place_helix(117, 126,
                np.array([+5.4, 36.5, -7.3]),
                np.array([+4.6, 23.0, -7.3]),
                np.array([+0.6, 29.8, -2.0]),
                [119, 120, 123, 124], "alphaC4b", "cap")

    # 5. Structured hinge, cap-lid, and active-site anchors:
    ca[28]  = np.array([+0.2, 17.2, -4.4]); cb_dir[28]  = np.array([+0.0, -0.3, -0.95]); burial[28] = "core"; sse[28] = "hinge1"
    ca[29]  = np.array([-1.0, 19.4, +0.6]); cb_dir[29]  = np.array([-0.2, +0.7, +0.68]); burial[29] = "core"; sse[29] = "hinge1"
    ca[31]  = np.array([-1.6, 20.8, -5.8]); cb_dir[31]  = np.array([+0.80,-0.2, -0.56]); burial[31] = "core"; sse[31] = "hinge1"
    ca[32]  = np.array([-2.6, 19.6, -7.8]); cb_dir[32]  = np.array([+0.80,-0.3, -0.52]); burial[32] = "core"; sse[32] = "hinge1"

    ca[131] = np.array([+3.6, 20.8, -6.0]); cb_dir[131] = np.array([-0.80,-0.1, +0.58]); burial[131] = "core"; sse[131] = "hinge2"
    ca[132] = np.array([+2.6, 18.4, -8.2]); cb_dir[132] = np.array([-0.50,-0.45,-0.74]); burial[132] = "core"; sse[132] = "hinge2"

    ca[62]  = np.array([-3.0, 51.0, -3.2]); cb_dir[62]  = np.array([+0.5, -0.8, +0.3]);  burial[62] = "core"; domain[62] = "cap"
    ca[63]  = np.array([-1.0, 49.5, -1.2]); cb_dir[63]  = np.array([+0.4, -0.85,-0.3]);  burial[63] = "core"; domain[63] = "cap"
    ca[65]  = np.array([-2.6, 47.6, +1.4]); cb_dir[65]  = np.array([+0.5, -0.7, -0.5]);  burial[65] = "core"; domain[65] = "cap"

    ca[185] = np.array([-5.6, 14.5, +6.2]); cb_dir[185] = np.array([+0.45,-0.20,-0.87]); burial[185] = "core"
    ca[188] = np.array([-0.4, 18.2, +4.8]); cb_dir[188] = np.array([+0.25,-0.25,-0.93]); burial[188] = "core"

    ca[213] = np.array([+4.6, 18.4, +3.0]); cb_dir[213] = np.array([-0.65,-0.10,-0.75]); burial[213] = "core"
    ca[232] = np.array([+9.8, 17.4, -3.0]); cb_dir[232] = np.array([+0.15,-0.40,-0.90]); burial[232] = "core"
    ca[233] = np.array([+8.2, 18.8, +2.4]); cb_dir[233] = np.array([-0.85,-0.20,+0.50]); burial[233] = "core"
    ca[234] = np.array([+9.8, 19.2, +3.2]); cb_dir[234] = np.array([-0.40,-0.30,-0.86]); burial[234] = "boundary"

    ca[203] = np.array([+5.2,  1.2, +5.8]); cb_dir[203] = np.array([+0.55,+0.15,-0.82]); burial[203] = "core"
    ca[206] = np.array([+4.4, -0.2, +3.8]); cb_dir[206] = np.array([-0.82,+0.15,-0.55]); burial[206] = "boundary"
    ca[147] = np.array([-3.8,  0.4, -5.4]); cb_dir[147] = np.array([+0.35,+0.35,+0.87]); burial[147] = "core"

    # Interpolate unassigned loop segments (residues 15..260; 1..14 is unstructured His-tag)
    assigned = [r for r in range(15, L + 1) if np.linalg.norm(cb_dir[r]) > 0.1]
    for idx_pos in range(len(assigned) - 1):
        r1, r2 = assigned[idx_pos], assigned[idx_pos + 1]
        if r2 - r1 > 1:
            for r in range(r1 + 1, r2):
                t = (r - r1) / (r2 - r1)
                p = (1 - t) * ca[r1] + t * ca[r2]
                if 58 < r < 129:
                    domain[r] = "cap"
                    center_ref = np.array([+0.6, 38.5, -2.0])
                else:
                    center_ref = np.array([+2.0,  9.0,  0.0])
                out = p - center_ref
                out = out / (np.linalg.norm(out) + 1e-8)
                ca[r] = p + 2.2 * math.sin(math.pi * t) * out
                cb_dir[r] = out

    for r in range(15, 21):
        ca[r] = np.array([0.5 + (21 - r) * 1.1, -3.5 - (21 - r) * 1.6, -4.5])
        cb_dir[r] = np.array([0.2, 0.4, 0.89])
        domain[r] = "ntail"

    cb = np.zeros_like(ca)
    sc = np.zeros_like(ca)
    for r in range(15, L + 1):
        cb_dir[r] /= np.linalg.norm(cb_dir[r])
        cb[r] = ca[r] + 1.53 * cb_dir[r]
        sc[r] = ca[r] + SC_REACH[SEQ[r - 1]] * cb_dir[r]

    return ca, cb, sc, cb_dir, sse, domain, burial, strand_info


def generate_contacts():
    u_helix, u_beta = compute_periodicity_profiles(SEQ)
    ca, cb, sc, cb_dir, sse, domain, burial, strand_info = build_fold_model()

    # Non-adjacent helices occluded by intervening structure
    occluded_helix_pairs = {
        ("alpha3", "alpha5"), ("alpha5", "alpha3"),
        ("alpha1", "alpha6"), ("alpha6", "alpha1"),
        ("alpha2a", "alpha6"), ("alpha6", "alpha2a"),
        ("alpha2b", "alpha6"), ("alpha6", "alpha2b"),
    }

    # Conserved HAD catalytic, metal-binding, and specific salt-bridge network bonuses
    specific_bonuses = {
        (27, 188): 1.65,  # Motif I Asp27 - Motif III Lys188 direct catalytic salt bridge
        (27, 213): 1.35,  # Motif I Asp27 - Motif IV Asp213 shared Mg2+ coordination
        (27, 212): 0.35,  # Motif I Asp27 - Motif IV Glu212 active site
        (27, 153): 0.35,  # Motif I Asp27 - Motif II Ser153 active site
        (188, 212): 1.25, # Motif III Lys188 - Motif IV Glu212 salt bridge
        (188, 213): 1.15, # Motif III Lys188 - Motif IV Asp213 salt bridge
        (26, 188): 0.90,  # Phe26 packing beneath Motif III Lys188
        (153, 188): 0.95, # Motif II Ser153 - Motif III Lys188 oxyanion hole
        (213, 234): 1.20, # Motif IV Asp213 - Arg234 active-site rim salt bridge
        (212, 233): 1.05, # Motif IV Glu212 - Asn233 H-bond
        (213, 233): 1.05, # Motif IV Asp213 - Asn233 H-bond
        (234, 255): 1.15, # Arg234 - Asp255 salt bridge across beta5-beta6 top
        (22, 206): 1.15,  # Arg22 - Asp206 N-terminal beta1-beta4 salt bridge
        (29, 39):  0.95,  # Motif I Asp29 - Cap His39 active-site cleft pair
        (29, 153): 0.85,  # Motif I Asp29 - Motif II Ser153
        (70, 91):  1.10,  # Cap alphaC2 Asp70 - alphaC3 Arg91 salt bridge
        (76, 85):  1.05,  # Cap alphaC2 Asp76 - alphaC3 Arg85 hairpin base salt bridge
        (53, 91):  1.05,  # Cap alphaC1 Glu53 - alphaC3 Arg91 cleft salt bridge
        (54, 107): 1.00,  # Cap alphaC1 Arg54 - alphaC4a Glu107 top salt bridge
        (57, 107): 0.90,  # Cap alphaC1 Arg57 - alphaC4a Glu107 top salt bridge
        (34, 125): 1.00,  # Hinge Asp34 - alphaC4b Arg125 base salt bridge
        (41, 118): 0.95,  # Cap alphaC1 Lys41 - alphaC4b Asp118 salt bridge
        (136, 160): 0.90, # Core alpha1 Arg136 - alpha2a Asp160 salt bridge
        (137, 168): 0.95, # Core alpha1 Arg137 - alpha2b Asp168 salt bridge
        (140, 169): 1.00, # Core alpha1 Glu140 - alpha2b Arg169 salt bridge
        (140, 174): 1.00, # Core alpha1 Glu140 - alpha2b Arg174 salt bridge
        (181, 199): 0.95, # Core beta3 Arg181 - alpha3 Glu199 salt bridge
        (245, 250): 1.00, # Core alpha5 Arg245 - beta6 Asp250 turn salt bridge
        (245, 258): 1.05, # Core alpha5 Arg245 - alpha6 Glu258 C-terminal salt bridge
        (246, 258): 0.90, # Core alpha5 Arg246 - alpha6 Glu258 salt bridge
    }

    def score_pair(i: int, j: int) -> float:
        aa_i, aa_j = SEQ[i - 1], SEQ[j - 1]
        # Exclude disordered His-tag (1..14) and Glycine (no side chain)
        if i <= 14 or aa_i == "G" or aa_j == "G":
            return -1.0

        if sse[i] != "loop" and sse[i] == sse[j]:
            return -1.0
        if (sse[i], sse[j]) in occluded_helix_pairs:
            return -1.0
        # Prevent non-hinge cap residues from spuriously scoring against distant core strands
        if (domain[i] == "cap" and i in range(40, 122) and j in strand_info) or (
            domain[j] == "cap" and j in range(40, 122) and i in strand_info
        ):
            return -1.0

        bonus = specific_bonuses.get((i, j), 0.0)
        prop = CONTACT_PROP[aa_i] * CONTACT_PROP[aa_j]

        # Subtle amphipathicity reinforcement from sequence-computed moments
        per_i = u_beta[i] if i in strand_info else u_helix[i]
        per_j = u_beta[j] if j in strand_info else u_helix[j]
        per_factor = 0.94 + 0.04 * min(2.0, per_i + per_j)

        # Beta-sheet ladder scoring
        if i in strand_info and j in strand_info:
            s_i, row_i, face_i = strand_info[i]
            s_j, row_j, face_j = strand_info[j]
            ds = abs(s_i - s_j)
            drow = abs(row_i - row_j)
            if ds == 1:
                if face_i != face_j and not (row_i == 6 and row_j == 6):
                    return -1.0
                if drow == 0:
                    if aa_i == "A" and aa_j == "A":
                        base = 0.85
                    else:
                        base = 3.10 + 1.15 * prop
                    if s_i in (1, 2, 3, 4) and s_j in (1, 2, 3, 4):
                        base += 0.38
                    return base * per_factor + bonus
                elif drow == 2:
                    if max(SC_REACH[aa_i], SC_REACH[aa_j]) < 2.3:
                        return -1.0
                    return (0.95 + 0.55 * prop) * per_factor + bonus
            elif ds == 2 and drow == 0 and face_i == face_j:
                if SC_REACH[aa_i] >= 3.4 and SC_REACH[aa_j] >= 3.4:
                    return 0.22 * prop
            return -1.0

        # 3D side-chain packing & surface polar/salt-bridge scoring
        v_ca = ca[j] - ca[i]
        dca = float(np.linalg.norm(v_ca))
        dcb = float(np.linalg.norm(cb[j] - cb[i]))
        dsc = float(np.linalg.norm(sc[j] - sc[i]))

        if dcb > 11.2 or dsc > 9.6:
            return bonus if bonus > 0 else -1.0

        u_ij = v_ca / (dca + 1e-8)
        proj_i = float(np.dot(cb_dir[i], u_ij))
        proj_j = float(np.dot(cb_dir[j], -u_ij))

        # Enforce same z-face for beta-strand to core-helix contacts
        if i in strand_info and sse[j].startswith("alpha"):
            _, row_i, face_i = strand_info[i]
            if face_i * ca[j][2] < 0 and not (row_i == 6 and abs(ca[j][2]) < 7.0):
                return -1.0
        if j in strand_info and sse[i].startswith("alpha"):
            _, row_j, face_j = strand_info[j]
            if face_j * ca[i][2] < 0 and not (row_j == 6 and abs(ca[i][2]) < 7.0):
                return -1.0

        if (proj_i < -0.25 or proj_j < -0.25 or (proj_i + proj_j) < 0.05) and bonus == 0.0:
            return -1.0

        if dcb < 3.4:
            cb_term = math.exp(-(3.4 - dcb) ** 2 / 0.7)
        else:
            cb_term = math.exp(-max(0.0, dcb - 5.3) ** 2 / (2.0 * 1.65 ** 2))

        sc_term = math.exp(-max(0.0, dsc - 4.0) ** 2 / (2.0 * 1.60 ** 2))
        orient_term = max(0.15, 0.45 + 0.55 * min(1.0, 0.55 * (proj_i + proj_j)))

        is_sb = (aa_i in POS_CHG and aa_j in NEG_CHG) or (aa_i in NEG_CHG and aa_j in POS_CHG)
        is_neg_hyd = (aa_i in NEG_CHG and aa_j in ALIPH_AROM) or (aa_j in NEG_CHG and aa_i in ALIPH_AROM)
        is_pos_aliph = (aa_i in {"K", "R"} and aa_j in set("VILM")) or (aa_j in {"K", "R"} and aa_i in set("VILM"))
        is_cat_pi = (aa_i in POS_CHG and aa_j in set("FWY")) or (aa_j in POS_CHG and aa_i in set("FWY"))

        chem = 1.0
        if aa_i in HYDRO and aa_j in HYDRO:
            chem = 1.32
        elif aa_i in HYDRO_ALA and aa_j in HYDRO_ALA:
            chem = 1.08
        elif is_sb:
            chem = 1.42
        elif is_cat_pi:
            chem = 0.98
        elif aa_i in POLAR and aa_j in POLAR:
            if (aa_i in POS_CHG and aa_j in POS_CHG) or (aa_i in NEG_CHG and aa_j in NEG_CHG):
                chem = 0.55 if bonus == 0 else 1.0
            else:
                chem = 1.10
        elif is_neg_hyd and bonus == 0:
            chem = 0.55
        elif is_pos_aliph and bonus == 0:
            chem = 0.76

        dom_w = 1.0
        if domain[i] == "core" and domain[j] == "core":
            dom_w = 1.20
        elif domain[i] == "cap" and domain[j] == "cap":
            dom_w = 1.00
        elif domain[i] == "ntail" or domain[j] == "ntail":
            dom_w = 0.40
        else:
            dom_w = 0.86

        bur_w = 1.0
        if burial[i] == "core" and burial[j] == "core":
            bur_w = 1.16
        elif burial[i] == "surface" and burial[j] == "surface":
            bur_w = 0.94 if is_sb else 0.58
        if sse[i] == "loop" and sse[j] == "loop" and bonus == 0.0:
            bur_w *= 0.60

        raw = 2.25 * cb_term * sc_term * orient_term * (0.42 + 0.68 * prop) * chem * dom_w * bur_w * per_factor
        return raw + bonus

    raw_candidates = []
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            s = score_pair(i, j)
            if s > 0.001:
                raw_candidates.append((s, i, j))

    # Greedy selection with physical coordination-shell damping
    selected = []
    deg = Counter()
    remaining = list(raw_candidates)

    while len(selected) < N_RETURN and remaining:
        best_idx = -1
        best_eff = -1.0
        for idx, (s, i, j) in enumerate(remaining):
            ex_i = max(0, deg[i] - COORD_CAP[SEQ[i - 1]])
            ex_j = max(0, deg[j] - COORD_CAP[SEQ[j - 1]])
            eff = s * (0.52 ** (ex_i + ex_j))
            if eff > best_eff:
                best_eff = eff
                best_idx = idx
        _, bi, bj = remaining.pop(best_idx)
        selected.append((best_eff, bi, bj))
        deg[bi] += 1
        deg[bj] += 1

    # Rescale heuristic rank scores strictly monotonically into [0.001, 1.000]
    max_s = selected[0][0]
    ranked = []
    prev_val = 1.000001
    for s, i, j in selected:
        scaled = 0.001 + 0.999 * (s / max_s)
        val = min(scaled, prev_val - 1e-6)
        prev_val = val
        ranked.append((i, j, val))

    return ranked


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    ranked = generate_contacts()
    assert len(ranked) == N_RETURN, f"Expected {N_RETURN} pairs, got {len(ranked)}"

    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, score in ranked:
            assert 1 <= i < j <= L and (j - i) >= 6
            fh.write(f"{i} {j} {score:.6f}\n")

    print(f"Wrote {len(ranked)} ranked contacts to {out_path}")


if __name__ == "__main__":
    main()
