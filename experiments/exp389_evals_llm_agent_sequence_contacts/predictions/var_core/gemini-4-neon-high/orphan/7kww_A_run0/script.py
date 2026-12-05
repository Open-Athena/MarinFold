#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_542cc3 from sequence alone.

Sequence (L=62):
  NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK

Secondary structure elements deduced from hydrophobicity periodicity,
turn motifs (D13-G14, N25-G26, P45, S52/D53), and helix N/C-capping:
  - N-tail: 1-4   (NVSG, flexible N-terminus with G4 hinge)
  - beta1 : 5-12  (VQGFLFHT, with classic Q6-G7 beta-bulge)
  - loop  : 13-17 (DGKES, beta1-beta2 hairpin turn)
  - beta2 : 18-24 (YGYRAFI)
  - turn  : 25-26 (NG, textbook 2:2 Type I' beta-hairpin turn)
  - beta3 : 27-32 (VEIGIK)
  - loop  : 33-35 (DIE, beta3-alpha1 turn with I34 hydrophobic staple)
  - alpha1: 36-44 (TVQGFQQII, T36 N-cap, P45 C-cap; core face V37,F40,I43,I44)
  - turn  : 45    (P)
  - beta4 : 46-51 (SINISH; core face I47,I49,H51)
  - turn  : 52    (S)
  - alpha2: 53-62 (DVEAIRKAMK, D53 N-cap; core face V54,A56,I57,A60,M61)

Primary assumed topology (Topology A, OB-like curved 4-stranded antiparallel
beta-sheet cradle with two antiparallel alpha-helices packed in its concave core):
  Strand order: beta4(down) - beta1(up) - beta2(down) - beta3(up)
  Helices: alpha1 bridges beta3 C-term to beta4 N-term across the upper concave face;
           alpha2 runs antiparallel from beta4 C-term across the lower concave face.

Main alternative topology (Topology B, mixed sheet with right-handed beta3-alpha1-beta4
crossover and parallel helices):
  Strand order: beta3(up) - beta2(down) - beta4(up) - beta1(up)

Scores are heuristic confidence ranks (not calibrated probabilities) combining
idealized 3D side-chain geometry, orientation, pyconfind-like residue contact
propensities (excluding Glycine), chemical complementarity (hydrophobic core,
surface salt bridges, cross-strand polar pairs), and a modest robustness bonus
for contacts preserved in Topology B.
"""

import math
import os
import numpy as np

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ)
N_OUT = 118

HYDROPHOBIC = set("IVLFMWYA")
STRONG_CORE = set("IVLFM")
AROMATIC = set("FYW")
POS_CHARGE = set("KR")
NEG_CHARGE = set("DE")
POLAR = set("NQSTHDEKR")

# Effective side-chain reach beyond C-beta (Angstroms)
SC_REACH = {
    "G": 0.00, "A": 0.00, "S": 0.65, "T": 0.85, "P": 0.90, "V": 1.05,
    "C": 1.05, "N": 1.25, "D": 1.25, "I": 1.45, "L": 1.50, "Q": 1.75,
    "E": 1.75, "M": 1.85, "H": 1.85, "K": 2.15, "F": 2.25, "Y": 2.40,
    "R": 2.50, "W": 2.60,
}

# Relative side-chain contact propensity (pyconfind: Gly~0, Ala/Ser/Thr low, bulky high)
PROPENSITY = {
    "G": 0.00, "A": 0.60, "S": 0.58, "T": 0.68, "P": 0.70, "C": 0.85,
    "N": 0.90, "D": 0.86, "H": 0.96, "Q": 0.98, "E": 0.96, "V": 1.00,
    "K": 1.00, "M": 1.06, "L": 1.08, "I": 1.10, "R": 1.12, "Y": 1.15,
    "F": 1.16, "W": 1.20,
}

# Secondary-structure confidence factor per residue (loops/termini are less geometrically locked)
SS_CONF = {}
for _r in range(1, L + 1):
    if _r in range(5, 13) or _r in range(18, 25) or _r in range(27, 33) or _r in range(36, 45) or _r in range(46, 52) or _r in range(53, 63):
        SS_CONF[_r] = 1.00
    elif _r in (34, 35):
        SS_CONF[_r] = 0.72
    elif _r in (13, 15, 16, 17, 33, 45, 52):
        SS_CONF[_r] = 0.65
    else:  # N-terminal tail 1-4 and turn tip 25-26
        SS_CONF[_r] = 0.52


def place_helix(res_list, p0, p1, core_res, target_dir):
    """Place an idealized alpha-helix (100 deg/res, 2.3 A CA radius) oriented
    so core_res point along target_dir."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    u = p1 - p0
    u /= np.linalg.norm(u)
    ref = np.asarray(target_dir, dtype=float)
    ref /= np.linalg.norm(ref)
    v1 = ref - np.dot(ref, u) * u
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)

    best_phi, best_val = 0.0, -1e9
    for deg in range(360):
        phi0 = math.radians(deg)
        val = 0.0
        for idx, r in enumerate(res_list):
            if r in core_res:
                ang = phi0 + idx * math.radians(100.0)
                d = math.cos(ang) * v1 + math.sin(ang) * v2
                val += np.dot(d, v1)
        if val > best_val:
            best_val = val
            best_phi = phi0

    out = {}
    n = len(res_list)
    for idx, r in enumerate(res_list):
        t = idx / (n - 1) if n > 1 else 0.5
        center = p0 + t * (p1 - p0)
        ang = best_phi + idx * math.radians(100.0)
        rad_dir = math.cos(ang) * v1 + math.sin(ang) * v2
        ca = center + 2.30 * rad_dir
        cb = ca + 1.53 * rad_dir
        out[r] = (ca, cb, rad_dir)
    return out


def build_topology_a():
    """
    Primary model (Topology A): OB-like curved 4-stranded antiparallel beta-sheet
      beta4(down) - beta1(up) - beta2(down) - beta3(up)
    with antiparallel alpha1 (upper core) and alpha2 (lower core).
    """
    R = 12.2
    dtheta = 4.8 / R  # ~22.5 deg curvature per strand

    def sheet_pos(slot, y, face):
        th = slot * dtheta
        ca = np.array([R * math.sin(th), y, R * (1.0 - math.cos(th))])
        n_in = np.array([-math.sin(th), 0.0, math.cos(th)])
        ca_pleat = ca + 0.35 * face * n_in
        cb = ca_pleat + 1.53 * face * n_in
        return ca_pleat, cb, face * n_in

    coords = {}
    # beta4(down) at slot -1.5: 46S(S), 47I(C), 48N(S), 49I(C), 50S(S), 51H(C)
    for idx, r in enumerate(range(46, 52)):
        y = 13.2 - idx * 3.3
        coords[r] = sheet_pos(-1.5, y, +1 if (r % 2 == 1) else -1)

    # beta1(up) at slot -0.5 with Q6-G7 classic beta-bulge
    b1_spec = [
        (5, -3.3, +1), (6, -1.1, -1), (7, +1.0, -1),
        (8, +3.3, +1), (9, +6.6, -1), (10, +9.9, +1),
        (11, +13.2, -1), (12, +16.5, +1),
    ]
    for r, y, face in b1_spec:
        coords[r] = sheet_pos(-0.5, y, face)

    # beta2(down) at slot +0.5: 18Y(C), 19G(S), 20Y(C), 21R(S), 22A(C), 23F(S), 24I(C)
    for idx, r in enumerate(range(18, 25)):
        y = 16.5 - idx * 3.3
        coords[r] = sheet_pos(+0.5, y, +1 if (r % 2 == 0) else -1)

    # beta3(up) at slot +1.5: 27V(C), 28E(S), 29I(C), 30G(S), 31I(C), 32K(S)
    for idx, r in enumerate(range(27, 33)):
        y = -3.3 + idx * 3.3
        coords[r] = sheet_pos(+1.5, y, +1 if (r % 2 == 1) else -1)

    # alpha1 (36-44): centered over upper core row (47I-10F-20Y-31I at y~9.9)
    # Realistic ~9.2 A helix-axis-to-sheet spacing and ~8.8 A antiparallel helix-helix packing
    a1 = place_helix(
        list(range(36, 45)),
        p0=[5.4, 10.8, 9.2],
        p1=[-5.8, 8.8, 8.2],
        core_res={37, 40, 43, 44},
        target_dir=[0.0, -0.22, -1.0],
    )
    # alpha2 (53-62): centered over lower core row (49I-8F-22A-29I at y~3.3)
    a2 = place_helix(
        list(range(53, 63)),
        p0=[-6.0, 0.4, 8.6],
        p1=[6.2, 2.4, 9.2],
        core_res={54, 56, 57, 60, 61},
        target_dir=[0.0, +0.22, -1.0],
    )
    coords.update(a1)
    coords.update(a2)

    def unit(v):
        v = np.asarray(v, dtype=float)
        return v / np.linalg.norm(v)

    loop_pts = {
        1: ([-1.5, -7.2, 3.8], unit([0.3, -0.7, 0.6])),
        2: ([-3.0, -5.4, 4.6], unit([0.5, 0.6, 0.6])),
        3: ([-4.2, -5.5, 1.2], unit([-0.6, -0.5, -0.6])),
        4: ([-3.4, -4.2, 0.6], unit([0.0, -0.5, -0.8])),
        13: ([-2.0, 19.2, 2.2], unit([-0.2, 0.8, 0.5])),
        14: ([-0.6, 20.6, 2.5], unit([0.0, 0.9, 0.4])),
        15: ([+0.8, 21.0, 1.8], unit([0.2, 0.9, 0.4])),
        16: ([+2.3, 19.6, 2.0], unit([0.6, 0.7, 0.3])),
        17: ([+2.5, 18.0, 0.8], unit([0.3, 0.3, -0.9])),
        25: ([+4.5, -5.8, 1.2], unit([0.2, -0.8, -0.5])),
        26: ([+5.8, -5.2, 1.6], unit([0.5, -0.7, -0.4])),
        33: ([+6.8, 15.2, 3.8], unit([0.6, 0.6, -0.5])),
        34: ([+5.0, 14.8, 6.2], unit([-0.65, -0.55, -0.52])),
        35: ([+6.6, 13.6, 9.0], unit([0.4, 0.1, 0.9])),
        45: ([-7.0, 12.2, 5.2], unit([-0.7, 0.3, 0.6])),
        52: ([-7.4, -2.0, 5.2], unit([-0.7, -0.5, 0.5])),
    }
    for r, (ca, d) in loop_pts.items():
        ca = np.asarray(ca, dtype=float)
        coords[r] = (ca, ca + 1.53 * d, d)

    # Antiparallel beta-sheet ladders (direct opposite pairs + shorter right-handed diagonals)
    ladders = {
        "b2_b3_core_direct": [(20, 31), (22, 29)],
        "b2_b3_core_diag":   [(20, 29), (18, 31)],     # shorter RH diagonal (i+j=49)
        "b2_b3_solv_diag":   [(21, 28)],               # salt bridge R21-E28 across empty G30
        "b1_b2_core_direct": [(10, 20), (8, 22), (5, 24), (12, 18)],
        "b1_b2_core_diag":   [(10, 22), (8, 20), (8, 24), (10, 18)],
        "b1_b2_solv_direct": [(9, 21), (6, 23)],
        "b1_b2_solv_diag":   [(9, 23), (11, 21)],
        "b1_b4_core_direct": [(10, 47), (8, 49), (5, 51)],
        "b1_b4_core_diag":   [(10, 49), (8, 47), (12, 47), (5, 49)],
        "b1_b4_solv_direct": [(9, 48), (11, 46), (6, 50)],
        "b1_b4_solv_diag":   [(11, 48), (9, 50), (6, 48)],
    }
    return coords, ladders


def build_topology_b():
    """
    Alternative model (Topology B): mixed 4-stranded sheet
      beta3(up) - beta2(down) - beta4(up) - beta1(up)
    with right-handed beta3-alpha1-beta4 crossover and parallel alpha1, alpha2.
    """
    R = 14.0
    dtheta = 4.8 / R

    def sheet_pos(slot, y, face):
        th = slot * dtheta
        ca = np.array([R * math.sin(th), y, R * (1.0 - math.cos(th))])
        n_in = np.array([-math.sin(th), 0.0, math.cos(th)])
        ca_pleat = ca + 0.35 * face * n_in
        cb = ca_pleat + 1.53 * face * n_in
        return ca_pleat, cb, face * n_in

    coords = {}
    for idx, r in enumerate(range(27, 33)):
        coords[r] = sheet_pos(-1.5, -3.3 + idx * 3.3, +1 if r % 2 == 1 else -1)
    for idx, r in enumerate(range(18, 25)):
        coords[r] = sheet_pos(-0.5, 16.5 - idx * 3.3, +1 if r % 2 == 0 else -1)
    for idx, r in enumerate(range(46, 52)):
        coords[r] = sheet_pos(+0.5, 0.0 + idx * 3.3, +1 if r % 2 == 1 else -1)
    for r, y, face in [(5,-3.3,+1),(6,-1.1,-1),(7,1.0,-1),(8,3.3,+1),(9,6.6,-1),(10,9.9,+1),(11,13.2,-1),(12,16.5,+1)]:
        coords[r] = sheet_pos(+1.5, y, face)

    a1 = place_helix(
        list(range(36, 45)),
        p0=[-5.2, 13.5, 9.6],
        p1=[+1.5, 1.5, 9.4],
        core_res={37, 40, 43, 44},
        target_dir=[+0.2, 0.0, -1.0],
    )
    a2 = place_helix(
        list(range(53, 63)),
        p0=[+3.8, 14.5, 9.6],
        p1=[+7.5, 0.5, 9.6],
        core_res={54, 56, 57, 60, 61},
        target_dir=[-0.2, 0.0, -1.0],
    )
    coords.update(a1)
    coords.update(a2)
    coords[34] = (np.array([-5.8, 15.5, 5.5]), np.array([-4.6, 14.8, 4.9]), np.array([0.7, -0.4, -0.4]))
    return coords


def pair_geom_score(coords, i, j):
    """Heuristic geometric side-chain contact score from idealized CA/CB/SC coordinates."""
    if i not in coords or j not in coords:
        return 0.0
    aa_i, aa_j = SEQ[i - 1], SEQ[j - 1]
    if aa_i == "G" or aa_j == "G":
        return 0.0

    _, cb_i, d_i = coords[i]
    _, cb_j, d_j = coords[j]

    d_cb = float(np.linalg.norm(cb_j - cb_i))
    if d_cb > 10.5:
        return 0.0

    sc_i = cb_i + 0.65 * SC_REACH[aa_i] * d_i
    sc_j = cb_j + 0.65 * SC_REACH[aa_j] * d_j
    d_sc = float(np.linalg.norm(sc_j - sc_i))

    v_ij = cb_j - cb_i
    u_ij = v_ij / (float(np.linalg.norm(v_ij)) + 1e-6)
    facing_parallel = float(np.dot(d_i, d_j))
    pointing_toward = 0.5 * (float(np.dot(d_i, u_ij)) + float(np.dot(d_j, -u_ij)))

    # Reject pairs whose side chains point away on opposite faces
    if facing_parallel < -0.35 and pointing_toward < 0.0:
        return 0.0

    orient_factor = 1.0
    if pointing_toward > 0.15:
        orient_factor += 0.22 * min(1.0, pointing_toward)
    elif facing_parallel > 0.40:
        orient_factor += 0.14 * facing_parallel
    elif pointing_toward < -0.25:
        orient_factor *= max(0.15, 1.0 + pointing_toward)

    s_cb = math.exp(-((max(0.0, d_cb - 4.4)) / 2.50) ** 2)
    s_sc = math.exp(-((max(0.0, d_sc - 3.6)) / 2.70) ** 2)
    return (0.48 * s_cb + 0.52 * s_sc) * orient_factor


def chem_multiplier(aa_i, aa_j, is_core_pair, is_solv_pair):
    """Chemical affinity weight (hydrophobic core + surface salt bridges & polar ladders)."""
    hi = aa_i in HYDROPHOBIC
    hj = aa_j in HYDROPHOBIC
    if (aa_i in POS_CHARGE and aa_j in NEG_CHARGE) or (aa_i in NEG_CHARGE and aa_j in POS_CHARGE):
        return 1.38
    if (aa_i in POS_CHARGE and aa_j in POS_CHARGE) or (aa_i in NEG_CHARGE and aa_j in NEG_CHARGE):
        return 0.40
    if hi and hj:
        mult = 1.15 if (aa_i in STRONG_CORE or aa_i in AROMATIC) and (aa_j in STRONG_CORE or aa_j in AROMATIC) else 1.00
        return mult * (1.05 if is_core_pair else 0.90)
    if (aa_i in POLAR) and (aa_j in POLAR):
        return 1.16 if is_solv_pair else 0.95
    if (aa_i in set("RKQEHTN") and hj) or (aa_j in set("RKQEHTN") and hi):
        return 0.92 if (is_solv_pair or is_core_pair) else 0.72
    return 0.65


def generate_contacts():
    coordsA, laddersA = build_topology_a()
    coordsB = build_topology_b()

    core_set = {2, 5, 8, 10, 12, 18, 20, 22, 24, 27, 29, 31, 34, 37, 40, 43, 44, 47, 49, 51, 54, 56, 57, 60, 61}
    solv_set = set(range(1, L + 1)) - core_set

    ladder_bonus = {}
    for key, plist in laddersA.items():
        if "b2_b3_core_direct" in key:
            w = 0.46
        elif "b2_b3_solv_diag" in key:
            w = 0.62  # R21-E28 diagonal salt bridge across empty G30 on locked N25-G26 hairpin
        elif "b2_b3_core_diag" in key:
            w = 0.42  # shorter RH diagonals (20Y-29I, 18Y-31I) on locked N25-G26 hairpin
        elif "core_direct" in key:
            w = 0.32
        elif "solv_direct" in key:
            w = 0.34  # direct polar/ladder pairs on solvent face (9L-48N, 9L-21R, 11H-46S, 6Q-50S, 6Q-23F)
        elif "core_diag" in key:
            w = 0.16
        elif "solv_diag" in key:
            w = 0.18
        else:
            w = 0.0
        for a, b in plist:
            p = (min(a, b), max(a, b))
            ladder_bonus[p] = max(ladder_bonus.get(p, 0.0), w)

    # Structurally locked junction and core/polar anchor bonuses
    locked_bonuses = {
        # N25-G26 2:2 Type I' beta-hairpin (highest structural certainty)
        (20, 31): 0.30,
        (22, 29): 0.28,
        (20, 29): 0.36,  # shorter RH diagonal on locked N25-G26 hairpin (Y20-I29)
        (21, 28): 0.56,  # salt bridge R21-E28 across empty G30 on locked N25-G26 hairpin
        (18, 31): 0.24,  # shorter RH diagonal on locked N25-G26 hairpin (Y18-I31)
        # Tight turn junctions: beta3-DIE-alpha1, alpha1-P45-beta4, beta4-S52-alpha2
        (31, 37): 0.22,
        (31, 40): 0.24,
        (29, 40): 0.24,
        (40, 47): 0.36,  # alpha1-P45-beta4 core anchor (invariant A & B)
        (43, 49): 0.34,  # alpha1-P45-beta4 core anchor (invariant A & B)
        (40, 49): 0.24,
        (49, 57): 0.28,  # beta4-S52-alpha2 core anchor (invariant A & B)
        (47, 54): 0.24,  # beta4-alpha2 core anchor
        (47, 57): 0.20,
        # Central core packing across sheet & antiparallel helices
        (40, 57): 0.50,  # alpha1 center F40 - alpha2 center I57 (invariant A & B)
        (44, 54): 0.22,  # antiparallel alpha1-alpha2 core
        (37, 61): 0.20,  # antiparallel alpha1-alpha2 core
        (43, 54): 0.18,
        (44, 57): 0.20,
        (40, 61): 0.18,
        (20, 40): 0.24,  # beta2-alpha1 aromatic core (invariant A & B)
        (20, 37): 0.24,  # beta2-alpha1 core (invariant A & B)
        (10, 40): 0.22,  # beta1-alpha1 aromatic core
        (10, 43): 0.22,
        (10, 44): 0.16,
        (8, 57):  0.24,  # beta1-alpha2 core (invariant A & B)
        (8, 54):  0.20,
        (10, 47): 0.22,  # beta1-beta4 core ladder
        (8, 49):  0.22,  # beta1-beta4 core ladder
        (10, 49): 0.20,  # diagonal A / direct B
        (8, 47):  0.20,  # diagonal A / direct B
        (10, 20): 0.22,  # beta1-beta2 core ladder
        (8, 22):  0.18,  # beta1-beta2 core ladder
        (24, 61): 0.16,  # beta2-alpha2 lower core
        (27, 61): 0.16,  # beta3-alpha2 lower core
        # High-confidence surface polar & salt-bridge pairs
        (9, 48):  0.24,  # beta1-beta4 solvent ladder (direct in A & B)
        (9, 21):  0.20,  # beta1-beta2 solvent ladder
        (11, 46): 0.20,  # beta1-beta4 solvent polar ladder
        (11, 48): 0.22,  # beta1-beta4 solvent polar H-bond
        (41, 58): 0.24,  # alpha1-alpha2 solvent rim Q41-R58 H-bond
        (35, 58): 0.36,  # alpha1 N-term E35 to alpha2 C-term R58 salt bridge
        (35, 62): 0.30,  # alpha1 N-term E35 to alpha2 C-term K62 salt bridge
        (35, 59): 0.24,  # alpha1 N-term E35 to alpha2 C-term K59 salt bridge
        (38, 58): 0.20,  # alpha1-alpha2 polar Q38-R58
        (38, 62): 0.20,  # alpha1-alpha2 polar Q38-K62
        (42, 55): 0.18,  # alpha1-alpha2 polar Q42-E55
        (16, 32): 0.28,  # b1-b2 loop E16 to b3 C-term K32 salt bridge
        (15, 33): 0.22,  # b1-b2 loop K15 to b3-a1 loop D33 salt bridge
        (15, 35): 0.18,  # K15-E35 salt bridge
        (33, 58): 0.22,  # D33-R58 salt bridge
        (33, 62): 0.20,  # D33-K62 salt bridge
        (13, 46): 0.16,  # D13-S46 polar
        (6, 51):  0.18,  # Q6-H51 polar at bottom of b1-b4
        (11, 21): 0.18,  # H11-R21 solvent face of b1-b2
        (6, 23):  0.14,  # Q6-F23 solvent face of b1-b2
    }

    scored = []
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            aa_i, aa_j = SEQ[i - 1], SEQ[j - 1]
            # Glycine essentially never forms side-chain contacts in pyconfind
            if aa_i == "G" or aa_j == "G":
                continue

            gA = pair_geom_score(coordsA, i, j)
            gB = pair_geom_score(coordsB, i, j)
            lb = ladder_bonus.get((i, j), 0.0)
            lj = locked_bonuses.get((i, j), 0.0)

            if gA < 0.04 and lb == 0.0 and lj == 0.0:
                continue

            prop = math.sqrt(PROPENSITY[aa_i] * PROPENSITY[aa_j])
            ss_w = math.sqrt(SS_CONF[i] * SS_CONF[j])
            is_core = (i in core_set) and (j in core_set)
            is_solv = (i in solv_set) and (j in solv_set)
            chem = chem_multiplier(aa_i, aa_j, is_core, is_solv)

            # Penalize mismatched core-vs-charged-edge artifacts (e.g. buried Val/Phe vs polar N-cap Asp)
            edge_pen = 1.0
            if (is_core is False and is_solv is False) and (lj == 0.0 and lb == 0.0):
                if (aa_i in NEG_CHARGE and aa_j in STRONG_CORE) or (aa_j in NEG_CHARGE and aa_i in STRONG_CORE):
                    edge_pen = 0.20
                else:
                    edge_pen = 0.65

            raw_A = (gA * prop * chem * edge_pen + lb * prop + lj) * ss_w
            invariance = 0.18 * gB * prop * chem * ss_w
            total = raw_A + invariance
            scored.append((total, i, j, gA, gB, is_core, is_solv))

    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    top = scored[:N_OUT]

    hi = top[0][0]
    lo = top[-1][0]
    results = []
    prev_sc = 1.0000
    for val, i, j, gA, gB, is_core, is_solv in top:
        norm = 0.08 + 0.90 * ((val - lo) / (hi - lo + 1e-9))
        sc = round(norm, 4)
        if sc > prev_sc:
            sc = prev_sc
        prev_sc = sc
        results.append((i, j, sc, val, gA, gB, is_core, is_solv))
    return results


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_542cc3_contacts.txt")
    results = generate_contacts()
    assert len(results) == N_OUT, f"Expected {N_OUT} pairs, got {len(results)}"

    seen = set()
    with open(out_path, "w") as f:
        for i, j, score, *_ in results:
            assert 1 <= i < j <= L and (j - i) >= 6
            assert (i, j) not in seen
            seen.add((i, j))
            f.write(f"{i} {j} {score:.4f}\n")

    print(f"Wrote {len(results)} pairs to {out_path}")
    for cut in (12, 31, 62, 118):
        sub = results[:cut]
        lr = sum(1 for r in sub if r[1] - r[0] >= 24)
        pol = sum(1 for r in sub if (SEQ[r[0]-1] in POLAR or SEQ[r[1]-1] in POLAR))
        both_pol = sum(1 for r in sub if (SEQ[r[0]-1] in POLAR and SEQ[r[1]-1] in POLAR))
        gly = sum(1 for r in sub if (SEQ[r[0]-1] == "G" or SEQ[r[1]-1] == "G"))
        print(f"Top {cut:3d}: long-range(|i-j|>=24)={lr:2d} ({100*lr/cut:4.1f}%), "
              f"any-polar={pol:2d} ({100*pol/cut:4.1f}%), both-polar={both_pol:2d} ({100*both_pol/cut:4.1f}%), gly={gly}")

    print("\nTop 62 ranked pairs:")
    for idx, (i, j, sc, raw, gA, gB, ic, isv) in enumerate(results[:62], 1):
        tag = "CORE" if ic else ("SOLV" if isv else "EDGE")
        print(f"  {idx:3d}. {i:2d}{SEQ[i-1]} - {j:2d}{SEQ[j-1]}  sep={j-i:2d}  score={sc:.4f}  [{tag}] (gA={gA:.2f}, gB={gB:.2f})")


if __name__ == "__main__":
    main()
