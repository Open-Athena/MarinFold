#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_fba9bc (L = 116) from sequence alone.

Structural analysis summary:
- Sequence composition (41.4% A+E+L+M+K+Q, 13 Ala, 11 Glu, 0 Cys, 0 Trp, net charge -7)
  and amphipathic periodicity (hydrophobic moments uH up to 0.79) indicate an all-alpha
  globular 4-helix bundle with short capping helices and a central Gly/Pro-rich loop:
    * H0  (1-6):   SLYERL           (short N-terminal cap helix before 7G-8G hinge)
    * H1  (9-21):  EQKIARIAADIFD    (major helix 1, ~150 deg hydrophobic face)
    * H1b (27-34): PTVASRYK         (Pro-initiated top cap helix; linkers 22-26, 35-37)
    * H2  (38-50): RERVIKMVTEFLS    (major helix 2, ~160 deg hydrophobic face; C-cap 51A-52G)
    * Loop(51-64): AGTGGPQDYTGKSM   (Gly/Pro-rich bottom/functional loop)
    * H2b (65-72): PEAHRSMN         (Pro-initiated bottom cap helix; kink 72N-73I-74N)
    * H3  (75-91): EAEYLAVIDDIMVALDK(major helix 3, ~200 deg core face; 83D/84D solvent-facing)
    * Turn(92-95): NEVG             (tight 4-aa antiparallel hairpin turn; 94V core anchor)
    * H4  (96-110):DQEKQELLMIAASLK  (major helix 4, polar N-end 96-101, buried 102-109, C-cap 111G)
    * Ctm (111-116):GEIIGA          (C-terminal Schellman-like cap with 113I, 114I)

- Primary assumed topology: canonical left-handed up-down-up-down cyclic 4-helix bundle
  (H1 up, H2 down, H3 up, H4 down; clockwise H1->H2->H3->H4 viewed from H1 N-terminus,
  left-handed supercoil twist ~-20 deg), combined with a minor weight (20%) from a
  slightly compressed rhombus up-down-up-down cross-section (H3-H4 central diagonal)
  to capture core-diagonal packing.
- Scores are heuristic ranks (not calibrated probabilities) combining a Boltzmann-weighted
  3D knobs-into-holes ensemble of the 4-helix core with explicitly docked cap/turn contacts
  and pyconfind side-chain size weighting (excluding Glycine and intra-helix |i-j|>=6 pairs).
"""

import math
import os
import random
from collections import defaultdict

SEQ = (
    "SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLS"
    "AGTGGPQDYTGKSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQ"
    "ELLMIAASLKGEIIGA"
)
L = len(SEQ)
N_OUT = 220

# Secondary-structure element intervals (1-based inclusive)
HELICES_CORE = [
    ("H1", 9, 21),
    ("H2", 38, 50),
    ("H3", 75, 91),
    ("H4", 96, 110),
]
ALL_HELICES = [
    (1, 6),     # H0
    (9, 21),    # H1
    (27, 34),   # H1b
    (38, 50),   # H2
    (65, 72),   # H2b
    (75, 91),   # H3
    (96, 110),  # H4
]

BURIAL = {
    "I": 2.5, "L": 2.4, "V": 2.1, "F": 2.6, "M": 1.9, "W": 2.4, "Y": 1.3,
    "A": 0.9, "C": 1.8, "T": -0.2, "S": -0.3, "G": 0.0, "P": -0.3, "H": -0.6,
    "N": -1.2, "Q": -1.1, "K": -2.6, "R": -2.8, "D": -3.0, "E": -2.8,
}
CHG = {"K": 1, "R": 1, "D": -1, "E": -1}

# Heuristic pyconfind side-chain contact propensity (Gly=0; A/S/T low; large side chains high)
SC_PROP = {
    "F": 1.28, "W": 1.30, "Y": 1.22, "L": 1.18, "I": 1.18, "M": 1.12, "V": 1.05,
    "R": 1.15, "K": 1.05, "Q": 1.00, "E": 0.98, "H": 1.00, "D": 0.90, "N": 0.88,
    "P": 0.72, "T": 0.62, "S": 0.52, "A": 0.56, "C": 0.85, "G": 0.00,
}


def same_helix(i, j):
    for st, en in ALL_HELICES:
        if st <= i <= en and st <= j <= en:
            return True
    return False


def make_tilted_helix(st, en, Rx, Ry, theta_deg, z_mid, direction, phi_mid_deg, twist=-0.025):
    """Build ideal alpha-helix C-beta and axis coordinates with bundle supercoil twist."""
    res = []
    mid_k = 0.5 * (en - st)
    th0 = math.radians(theta_deg)
    for k in range(en - st + 1):
        pos = st + k
        dz = direction * 1.5 * (k - mid_k)
        z = z_mid + dz
        th = th0 + twist * dz
        cx = Rx * math.cos(th)
        cy = Ry * math.sin(th)
        ang = math.radians(phi_mid_deg + direction * 100.0 * (k - mid_k)) + twist * dz
        ux, uy = math.cos(ang), math.sin(ang)
        cbx = cx + 3.5 * ux
        cby = cy + 3.5 * uy
        res.append((pos, SEQ[pos - 1], cx, cy, z, cbx, cby, ux, uy))
    return res


def make_rhombus_helix(st, en, x0, y0, z_mid, direction, phi_mid_deg, step_deg=102.0):
    """Build helix on a rhombus cross-section with 102 deg/res effective supercoil phase."""
    res = []
    mid_k = 0.5 * (en - st)
    for k in range(en - st + 1):
        pos = st + k
        dz = direction * 1.5 * (k - mid_k)
        z = z_mid + dz
        ang = math.radians(phi_mid_deg + direction * step_deg * (k - mid_k))
        ux, uy = math.cos(ang), math.sin(ang)
        cbx = x0 + 3.5 * ux
        cby = y0 + 3.5 * uy
        res.append((pos, SEQ[pos - 1], x0, y0, z, cbx, cby, ux, uy))
    return res


def contact_kernel(d_cb):
    """Knobs-into-holes C-beta contact weight with steric clash penalty below 3.3 A."""
    if d_cb < 3.3:
        return -2.5 * (3.3 - d_cb)
    if d_cb < 4.2:
        return 0.55 + 0.45 * (d_cb - 3.3) / 0.9
    if d_cb <= 5.8:
        return 1.0
    if d_cb <= 7.0:
        return (7.0 - d_cb) / 1.2
    return 0.0


def eval_4bundle(coords):
    """Score 4-helix core packing and extract weighted residue-residue side-chain contacts."""
    has_sb = set()
    pair_sc = 0.0
    cts = {}

    for i in range(4):
        for j in range(i + 1, 4):
            for rA in coords[i]:
                pA, aaA, cxA, cyA, zA, xA, yA, uxA, uyA = rA
                if aaA == "G":
                    continue
                for rB in coords[j]:
                    pB, aaB, cxB, cyB, zB, xB, yB, uxB, uyB = rB
                    if aaB == "G":
                        continue
                    dx, dy, dz = xB - xA, yB - yA, zB - zA
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 > 64.0:  # 8.0 A cutoff
                        continue
                    d = math.sqrt(d2)
                    dotA = (uxA * dx + uyA * dy) / (d + 1e-6)
                    dotB = -(uxB * dx + uyB * dy) / (d + 1e-6)

                    # Opposite-charge salt bridges (longer reach along grooves)
                    if aaA in CHG and aaB in CHG and CHG[aaA] * CHG[aaB] < 0 and d <= 7.9:
                        if dotA > -0.15 and dotB > -0.15:
                            ori = (0.35 + 0.65 * max(0.0, dotA)) * (0.35 + 0.65 * max(0.0, dotB))
                            kern_sb = (
                                1.0 if (3.6 <= d <= 6.4)
                                else (max(0.0, (7.9 - d) / 1.5) if d > 6.4 else 0.7)
                            )
                            w = kern_sb * ori
                            if w > 0.12:
                                pair_sc += 2.3 * w
                                has_sb.add(pA)
                                has_sb.add(pB)
                                cts[(pA, pB)] = (w * 1.12 * SC_PROP[aaA] * SC_PROP[aaB], "SB")
                        continue

                    if d > 7.0 or dotA <= 0.02 or dotB <= 0.02:
                        continue
                    kern = contact_kernel(d)
                    if kern < 0:
                        pair_sc += kern * 2.0
                        continue
                    ori = (0.25 + 0.75 * dotA) * (0.25 + 0.75 * dotB)
                    w = kern * ori
                    if w < 0.12:
                        continue

                    if aaA in "ILVMFYA" and aaB in "ILVMFYA":
                        pair_sc += (BURIAL[aaA] + BURIAL[aaB]) * 0.45 * w
                        cts[(pA, pB)] = (w * 1.15 * SC_PROP[aaA] * SC_PROP[aaB], "HYD")
                    elif aaA in CHG and aaB in CHG:
                        pair_sc -= 3.0 * w
                    elif (aaA in CHG and aaB in "ILVMF") or (aaB in CHG and aaA in "ILVMF"):
                        pair_sc -= 1.6 * w
                        if (aaA in "KR" or aaB in "KR") and 4.2 <= d <= 6.2 and w > 0.35:
                            cts[(pA, pB)] = (w * 0.48 * SC_PROP[aaA] * SC_PROP[aaB], "MIX")
                    elif aaA in "STNQHYDEKR" and aaB in "STNQHYDEKR":
                        pair_sc += 0.4 * w
                        cts[(pA, pB)] = (w * 0.90 * SC_PROP[aaA] * SC_PROP[aaB], "POL")
                    else:
                        pair_sc += 0.15 * w
                        cts[(pA, pB)] = (w * 0.65 * SC_PROP[aaA] * SC_PROP[aaB], "MIX")

    # Burial energy term
    bur_sc = 0.0
    for i in range(4):
        n_i = len(coords[i])
        for idx, rA in enumerate(coords[i]):
            pA, aaA, cxA, cyA, zA, xA, yA, uxA, uyA = rA
            r_cb = math.hypot(xA, yA)
            min_d = 99.0
            for j in range(4):
                if i == j:
                    continue
                zmin = min(coords[j][0][4], coords[j][-1][4]) - 1.5
                zmax = max(coords[j][0][4], coords[j][-1][4]) + 1.5
                if zmin <= zA <= zmax:
                    best_r = min(coords[j], key=lambda r: abs(r[4] - zA))
                    d_ax = math.hypot(xA - best_r[2], yA - best_r[3])
                    if d_ax < min_d:
                        min_d = d_ax
            if min_d < 7.8 or r_cb < 6.2:
                bf = max((7.8 - min_d) / 2.2, (6.2 - r_cb) / 2.2)
                if aaA in CHG:
                    is_end = (idx <= 2 or idx >= n_i - 3)
                    mult = 0.3 if (is_end and pA in has_sb) else (1.0 if is_end else 2.5)
                    bur_sc += BURIAL[aaA] * bf * mult
                else:
                    bur_sc += BURIAL[aaA] * bf * 0.65
            else:
                if aaA in "ILVMF":
                    bur_sc -= BURIAL[aaA] * 0.65

    return pair_sc + bur_sc, cts


def sample_square_ensemble(seed=2026, n_samples=1600):
    """Boltzmann ensemble around canonical left-handed up-down-up-down 4-helix bundle."""
    rng = random.Random(seed)
    thetas = [135, 45, 315, 225]
    dirs = [1, -1, 1, -1]
    base_phis = [260, 280, 260, 320]
    # Sample both lower-shifted and centered H1/H4 axial registers within the UDUD basin
    base_zmids_list = [
        [-6.5, 0.0, 0.0, -1.5],
        [-3.5, 0.5, 0.0, +1.5],
    ]
    samples = []
    for s in range(n_samples):
        bz = base_zmids_list[0] if s < int(0.65 * n_samples) else base_zmids_list[1]
        Rx = rng.uniform(6.4, 7.2)
        Ry = rng.uniform(6.4, 7.2)
        twist = rng.uniform(-0.032, -0.016)
        phis = [(base_phis[m] + rng.gauss(0, 20)) % 360 for m in range(4)]
        zmids = [bz[m] + (0.0 if m == 2 else rng.gauss(0, 2.2)) for m in range(4)]
        coords = [
            make_tilted_helix(
                HELICES_CORE[m][1], HELICES_CORE[m][2],
                Rx, Ry, thetas[m], zmids[m], dirs[m], phis[m], twist
            )
            for m in range(4)
        ]
        # Enforce H3(91)-H4(96) 4-aa tight turn constraint (<= 13.5 A)
        c91, c96 = coords[2][-1], coords[3][0]
        if (c91[5] - c96[5]) ** 2 + (c91[6] - c96[6]) ** 2 + (c91[4] - c96[4]) ** 2 > 182.25:
            continue
        sc, cts = eval_4bundle(coords)
        samples.append((sc, cts))

    max_sc = max(x[0] for x in samples)
    T = 3.2
    ens = defaultdict(float)
    Z = 0.0
    for sc, cts in samples:
        if sc < max_sc - 14.0:
            continue
        bw = math.exp((sc - max_sc) / T)
        Z += bw
        for pair, (w, _tag) in cts.items():
            ens[pair] += bw * w
    return {p: v / Z for p, v in ens.items()}


def sample_rhombus_ensemble(seed=3031, n_samples=700):
    """Secondary UDUD sub-basin: slightly compressed rhombus (H3-H4 central short diagonal)."""
    rng = random.Random(seed)
    dirs = [1, -1, 1, -1]
    base_phis = [140, 280, 20, 120]
    base_zmids = [-3.5, 1.5, 0.0, 1.5]
    samples = []
    for _ in range(n_samples):
        dx34 = rng.uniform(4.7, 5.1)
        dy12 = rng.uniform(8.2, 8.8)
        centers = [(0.0, -dy12), (0.0, dy12), (-dx34, 0.0), (dx34, 0.0)]
        phis = [(base_phis[m] + rng.gauss(0, 18)) % 360 for m in range(4)]
        zmids = [base_zmids[m] + (0.0 if m == 2 else rng.gauss(0, 2.0)) for m in range(4)]
        coords = [
            make_rhombus_helix(
                HELICES_CORE[m][1], HELICES_CORE[m][2],
                centers[m][0], centers[m][1], zmids[m], dirs[m], phis[m]
            )
            for m in range(4)
        ]
        c91, c96 = coords[2][-1], coords[3][0]
        if (c91[5] - c96[5]) ** 2 + (c91[6] - c96[6]) ** 2 + (c91[4] - c96[4]) ** 2 > 182.25:
            continue
        sc, cts = eval_4bundle(coords)
        samples.append((sc, cts))

    max_sc = max(x[0] for x in samples)
    T = 3.2
    ens = defaultdict(float)
    Z = 0.0
    for sc, cts in samples:
        if sc < max_sc - 14.0:
            continue
        bw = math.exp((sc - max_sc) / T)
        Z += bw
        for pair, (w, _tag) in cts.items():
            ens[pair] += bw * w
    return {p: v / Z for p, v in ens.items()}


def add_cap_and_surface_contacts(scores):
    """
    Add physically docked contacts for capping/flanking elements (H0, H1b, H2b, turn 92-95,
    loop 51-64, C-term 111-116) and complementary surface salt bridges / polar pairs.
    """
    def boost(i, j, val):
        if i > j:
            i, j = j, i
        if j - i < 6 or same_helix(i, j):
            return
        if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
            return
        # Weight by pyconfind side-chain propensity
        w = val * math.sqrt(SC_PROP[SEQ[i - 1]] * SC_PROP[SEQ[j - 1]])
        scores[(i, j)] = max(scores[(i, j)], w) + 0.15 * min(scores[(i, j)], w)

    # 1. H3-H4 antiparallel hairpin (forced by 4-aa tight turn 92N-95G) -- invariance boost
    h3_h4_anchors = [
        (85, 102, 0.52), (86, 102, 0.44), (82, 105, 0.50), (85, 105, 0.46),
        (78, 109, 0.54), (81, 109, 0.44), (82, 109, 0.46), (86, 105, 0.36),
        (82, 102, 0.50), (82, 103, 0.40), (86, 103, 0.38),
        (89, 102, 0.40), (89, 103, 0.30), (81, 106, 0.34), (85, 106, 0.34),
        (88, 102, 0.30), (78, 106, 0.40), (79, 109, 0.38), (82, 106, 0.38),
        # H3-H4 hairpin salt bridges & polar pairs
        (75, 110, 0.68), (90, 99, 0.50), (77, 110, 0.44), (91, 98, 0.38),
        (78, 110, 0.36), (83, 99, 0.28), (89, 99, 0.28), (86, 99, 0.24),
        # Turn 92N-95G (94V hydrophobic anchor tucking into top of H3-H4)
        (86, 94, 0.26), (88, 94, 0.22), (94, 102, 0.32), (94, 103, 0.24),
        (93, 99, 0.26),  # 93E-99K salt bridge across turn
    ]
    for i, j, v in h3_h4_anchors:
        boost(i, j, v)

    # 2. H1-H2 antiparallel interface + top-end contacts (topology-invariant between A and B)
    h1_h2_anchors = [
        (19, 41, 0.48), (20, 42, 0.54), (15, 45, 0.48), (16, 45, 0.40),
        (12, 48, 0.54), (15, 48, 0.44), (19, 45, 0.42), (15, 44, 0.42),
        (12, 49, 0.40), (13, 49, 0.38), (16, 49, 0.34), (20, 45, 0.40),
        (19, 44, 0.36), (20, 41, 0.36), (16, 48, 0.32),
        # Surface salt bridges & polar pairs across H1-H2 groove
        (21, 38, 0.42), (18, 43, 0.42), (14, 47, 0.42), (11, 47, 0.38),
        (21, 40, 0.34), (18, 40, 0.34), (14, 46, 0.28), (10, 50, 0.22),
    ]
    for i, j, v in h1_h2_anchors:
        boost(i, j, v)

    # 3. H1-H4 and H2-H3 key core & surface salt bridges / polar contacts (Sq_CW_LH A_UDUD)
    surface_udud = [
        # H1-H4 core, bottom & groove
        (9, 110, 0.52), (11, 108, 0.26), (13, 107, 0.28), (16, 106, 0.34),
        (16, 103, 0.38), (20, 103, 0.44), (20, 100, 0.32), (18, 99, 0.32),
        (21, 99, 0.34), (10, 110, 0.32), (11, 112, 0.34), (14, 112, 0.32),
        (19, 105, 0.42), (12, 105, 0.36), (15, 102, 0.36),
        # H2-H3 core & groove salt bridges / polar pairs
        (40, 84, 0.52), (43, 84, 0.44), (38, 90, 0.46), (40, 83, 0.38),
        (46, 83, 0.34), (47, 78, 0.34), (39, 91, 0.42), (40, 88, 0.30),
        (43, 83, 0.34), (47, 75, 0.20),
        (41, 85, 0.50), (44, 81, 0.48), (41, 89, 0.46), (48, 81, 0.46),
        (49, 79, 0.42), (49, 82, 0.42), (42, 86, 0.42), (42, 89, 0.40),
        (45, 82, 0.44), (45, 85, 0.44), (48, 82, 0.44),
        # Central core diagonals (H1-H3 and H2-H4 across bundle center)
        (12, 78, 0.42), (15, 82, 0.38), (19, 85, 0.40), (16, 81, 0.30),
        (19, 86, 0.32), (12, 79, 0.30), (11, 75, 0.32), (14, 77, 0.30),
        (45, 105, 0.38), (48, 106, 0.32), (41, 102, 0.38), (48, 109, 0.36),
        (45, 102, 0.32), (42, 102, 0.32), (38, 98, 0.46), (38, 96, 0.42),
        (49, 109, 0.36), (43, 98, 0.32), (43, 101, 0.32),
    ]
    for i, j, v in surface_udud:
        boost(i, j, v)

    # 4. Top cap: H1b (27-34: PTVASRYK) + linker 22-26 (THATN) + turn 35-37 (DSD)
    top_cap = [
        # H1b to H2 (across tight 3-aa turn 35D-36S-37D)
        (33, 41, 0.36), (33, 42, 0.34), (29, 41, 0.34), (29, 42, 0.30),
        (33, 45, 0.28), (29, 45, 0.26), (30, 41, 0.24), (30, 42, 0.22),
        (32, 39, 0.34), (35, 43, 0.24), (28, 41, 0.18),
        # H1 to H1b (across 5-aa turn 22-26 THATN)
        (20, 29, 0.34), (19, 29, 0.30), (20, 33, 0.32), (19, 33, 0.28),
        (20, 30, 0.24), (16, 29, 0.22), (16, 33, 0.20), (18, 32, 0.28),
        (18, 34, 0.26), (21, 32, 0.26), (23, 29, 0.20), (23, 39, 0.24),
        (23, 33, 0.18), (20, 27, 0.18),
        # H1b to H3 / H4 / turn34 across the top cap (long-range!)
        (29, 89, 0.32), (33, 89, 0.34), (33, 86, 0.28), (29, 102, 0.30),
        (33, 102, 0.28), (29, 94, 0.24), (33, 94, 0.24),
        (32, 90, 0.34), (34, 90, 0.32), (34, 96, 0.30), (34, 98, 0.30),
        (32, 98, 0.28), (23, 90, 0.22),
    ]
    for i, j, v in top_cap:
        boost(i, j, v)

    # 5. Bottom cap: H0 (1-6: SLYERL) + 7G-8G hinge -> packs onto bottom of H1, H4, H2
    h0_cap = [
        # H0 to H1 (across 2-Gly tight turn 7G-8G)
        (6, 12, 0.34), (3, 12, 0.36), (3, 15, 0.32), (2, 15, 0.28),
        (6, 15, 0.28), (2, 12, 0.26), (3, 16, 0.24), (2, 16, 0.22),
        (6, 16, 0.20), (2, 19, 0.20), (3, 19, 0.18),
        (4, 11, 0.32), (4, 14, 0.28), (5, 18, 0.20),
        # H0 to H4 / C-term / H2 at bottom of bundle (long-range!)
        (3, 109, 0.32), (6, 109, 0.30), (2, 105, 0.26), (3, 105, 0.26),
        (2, 104, 0.24), (6, 104, 0.22), (3, 113, 0.28), (6, 113, 0.26),
        (4, 110, 0.34), (5, 112, 0.34), (3, 48, 0.26), (3, 49, 0.24),
        (5, 75, 0.26), (5, 47, 0.24),
    ]
    for i, j, v in h0_cap:
        boost(i, j, v)

    # 6. Bottom cap: H2b (65-72: PEAHRSMN) + 73I + loop 51-64 (AGTGGPQDYTGKSM)
    h2b_cap = [
        # H2b / 73I to H3 N-end (across kink 72N-73I-74N)
        (71, 78, 0.36), (71, 79, 0.32), (67, 78, 0.26), (73, 79, 0.30),
        (73, 82, 0.26), (71, 82, 0.24), (64, 78, 0.26), (64, 79, 0.22),
        (69, 75, 0.34), (69, 77, 0.30), (68, 75, 0.26), (68, 78, 0.24),
        # H2b / loop 51-64 to H2 C-end (48F, 49L, 47E)
        (48, 71, 0.36), (49, 71, 0.34), (48, 73, 0.34), (49, 73, 0.32),
        (48, 64, 0.30), (49, 64, 0.28), (48, 59, 0.30), (49, 59, 0.26),
        (47, 69, 0.38), (47, 62, 0.32), (47, 68, 0.28), (45, 71, 0.24),
        (59, 71, 0.26), (59, 78, 0.28), (59, 67, 0.20), (58, 69, 0.30),
        (58, 68, 0.24),
        # H2b / 73I to H4 C-end / C-term (long-range!)
        (71, 109, 0.32), (73, 109, 0.34), (73, 113, 0.34), (73, 114, 0.30),
        (66, 110, 0.34), (71, 113, 0.28), (64, 109, 0.24), (69, 112, 0.32),
    ]
    for i, j, v in h2b_cap:
        boost(i, j, v)

    # 7. C-terminal Schellman/cap tail (111G-112E-113I-114I-115G-116A)
    cterm_cap = [
        (105, 113, 0.36), (106, 113, 0.28), (105, 114, 0.32), (106, 114, 0.26),
        (102, 113, 0.22), (103, 113, 0.24), (104, 113, 0.24),
        (78, 113, 0.42), (79, 113, 0.38), (78, 114, 0.36), (79, 114, 0.32),
        (82, 113, 0.32), (82, 114, 0.26), (75, 113, 0.22),
        (12, 113, 0.38), (12, 114, 0.32), (15, 113, 0.32),
        (48, 113, 0.34), (49, 113, 0.30), (48, 114, 0.28), (49, 114, 0.26),
    ]
    for i, j, v in cterm_cap:
        boost(i, j, v)


def main():
    sq_ens = sample_square_ensemble()
    rh_ens = sample_rhombus_ensemble()

    # Normalize each ensemble to peak 1.0 before blending so core contacts lead the ranking
    sq_max = max(sq_ens.values())
    rh_max = max(rh_ens.values())
    sq_ens = {k: v / sq_max for k, v in sq_ens.items()}
    rh_ens = {k: v / rh_max for k, v in rh_ens.items()}

    scores = defaultdict(float)
    all_keys = set(sq_ens.keys()) | set(rh_ens.keys())
    for (i, j) in all_keys:
        if i > j:
            i, j = j, i
        if j - i < 6 or same_helix(i, j):
            continue
        if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
            continue
        # 80% canonical left-handed square UDUD + 20% compressed rhombus UDUD
        scores[(i, j)] = 0.80 * sq_ens.get((i, j), 0.0) + 0.20 * rh_ens.get((i, j), 0.0)

    add_cap_and_surface_contacts(scores)

    # Sort descending by heuristic rank score (deterministic tie-break by separation, i, j)
    ranked = sorted(scores.items(), key=lambda kv: (-round(kv[1], 6), -(kv[0][1] - kv[0][0]), kv[0][0], kv[0][1]))

    # Ensure we have at least N_OUT pairs
    assert len(ranked) >= N_OUT, f"Only generated {len(ranked)} pairs, need {N_OUT}"
    top = ranked[:N_OUT]

    # Normalize heuristic scores smoothly to [0.10, 0.99] preserving exact rank order
    max_s = top[0][1]
    min_s = top[-1][1]
    out_lines = []
    for (i, j), s in top:
        norm = 0.10 + 0.89 * ((s - min_s) / (max_s - min_s + 1e-12))
        out_lines.append((i, j, norm))

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_fba9bc_contacts.txt")
    with open(out_path, "w") as f:
        for i, j, sc in out_lines:
            f.write(f"{i} {j} {sc:.4f}\n")

    # Diagnostic summary
    pol_set = set("KRDEQNHTSY")
    hyd_set = set("ILVMFYAW")
    print(f"Wrote {len(out_lines)} contacts to {out_path}")
    for cut_name, k in [("L/5 (23)", 23), ("L/2 (58)", 58), ("L (116)", 116), ("All (220)", 220)]:
        sub = out_lines[:k]
        lr = sum(1 for i, j, _ in sub if j - i >= 24)
        polar_any = sum(
            1 for i, j, _ in sub
            if (SEQ[i - 1] in pol_set and SEQ[j - 1] in pol_set)
            or (SEQ[i - 1] in CHG and SEQ[j - 1] in CHG)
        )
        sb = sum(1 for i, j, _ in sub if SEQ[i - 1] in CHG and SEQ[j - 1] in CHG and CHG[SEQ[i - 1]] * CHG[SEQ[j - 1]] < 0)
        gly = sum(1 for i, j, _ in sub if SEQ[i - 1] == "G" or SEQ[j - 1] == "G")
        ala = sum(1 for i, j, _ in sub if SEQ[i - 1] == "A" or SEQ[j - 1] == "A")
        print(f"  {cut_name:<10}: LR(>=24)={lr:3d} ({100*lr/k:4.1f}%) | Pol-Pol={polar_any:2d} ({100*polar_any/k:4.1f}%) SB={sb:2d} | Ala={ala:2d} Gly={gly}")

    print("\nTop 40 predicted contacts:")
    for rank, (i, j, sc) in enumerate(out_lines[:40], 1):
        print(f"  {rank:3d}. {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]}  sep={j-i:3d}  score={sc:.4f}")


if __name__ == "__main__":
    main()
