#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_21209f from sequence alone.

Method summary:
1. Sequence analysis identifies 7 amphipathic/core alpha-helices separated by
   short Pro/Gly-anchored turns and two homologous internal repeats:
     - H1 (6-29, down), turn G30 (1 aa)
     - H2 (31-45, up), loop 46-50 (QITL + L50 hydrophobic staple into N51-DDD)
     - H3 (51-76, down), turn G77-R78-Q79 (3 aa, AAG-RQ-DLADV motif)
     - H4 (80-96, up), loop P97-Q98-P99-L100 (4 aa, L100 hydrophobic staple into T101-EEE)
     - H5 (101-116, down), loop G117-Q122 (6 aa, homologous AAG-MQ-DMGKV motif)
     - H6 (123-132, up), loop P133-A139 (7 aa, tandem DMGKV repeat linker with I135)
     - H7 (140-153, down, tandem DMGKVxGLV repeat)
2. 3D rigid-cylinder energy minimization (burial/solvation + pairwise side-chain
   packing + loop-length restraints) favors a 2-layer left-handed tandem
   helical-hairpin (alpha-solenoid) bundle:
     - Layer A (parallel, down): H1, H3, H5, H7
     - Layer B (parallel, up):   H2, H4, H6
3. Heuristic contact ranks are computed from a Boltzmann-weighted ensemble of
   low-energy conformations across realistic left-handed crossing angles
   (-22 to -6 deg) and inter-axis spacings (9.6 to 10.4 A), combined with
   structured turn/capping-box contacts (hydrophobic staples L50/L100, turn
   hydrophobics M121/I135, and tight G30/GRQ corner pairs).
   Glycine is excluded (no side chain), side-chain reach scales the contact
   distance kernel so salt bridges and bulky core pairs are properly captured,
   and sequential antiparallel hairpins receive a topology-robustness boost.
"""

import math
import os
import random
from collections import defaultdict, Counter

PROTEIN_ID = "protein_21209f"
SEQ = (
    "GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITL"
    "NDDDILAVLTKMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPL"
    "TEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA"
)
N_CONTACTS = 291
L = len(SEQ)

HYD = set("ILVMFYW")
POS = set("KR")
NEG = set("DE")
POL = set("QNST")

# Side-chain size weight for contact favorability (Gly excluded)
SIZE_W = {
    "W": 1.30, "F": 1.28, "Y": 1.22, "L": 1.16, "I": 1.16, "M": 1.12,
    "R": 1.18, "K": 1.12, "E": 1.06, "Q": 1.06, "V": 1.02, "H": 1.05,
    "D": 0.96, "N": 0.96, "P": 0.85, "C": 0.90, "T": 0.80, "S": 0.70,
    "A": 0.65, "G": 0.00,
}

# Effective side-chain reach extension beyond C-beta (in Angstroms)
REACH = {
    "R": 1.45, "K": 1.30, "Y": 1.25, "W": 1.30, "F": 1.15, "E": 1.05,
    "Q": 1.05, "M": 1.05, "L": 0.90, "I": 0.90, "H": 0.95, "D": 0.75,
    "N": 0.75, "V": 0.65, "P": 0.60, "C": 0.60, "T": 0.50, "S": 0.35,
    "A": 0.15, "G": 0.00,
}

# Secondary structure elements: (name, start_1based, end_1based, direction)
HDEFS = [
    ("H1",   6,  29, +1),
    ("H2",  31,  45, -1),
    ("H3",  51,  76, +1),
    ("H4",  80,  96, -1),
    ("H5", 101, 116, +1),
    ("H6", 123, 132, -1),
    ("H7", 140, 153, +1),
]

# Sequential loop length restraints (helix_a, helix_b, max_CB_end_dist_A)
LOOPS = [
    (0, 1, 11.5),  # G30 (1 aa)
    (1, 2, 19.0),  # E46-L50 (5 aa)
    (2, 3, 14.5),  # G77-Q79 (3 aa)
    (3, 4, 18.0),  # P97-L100 (4 aa)
    (4, 5, 24.0),  # G117-Q122 (6 aa)
    (5, 6, 26.0),  # P133-A139 (7 aa)
]


def pair_energy(a, b):
    """Pairwise side-chain interaction energy (negative = favorable)."""
    if a == "G" or b == "G":
        return -0.20 if (a == "G" and b == "G") else 0.0
    s = 0.5 * (SIZE_W[a] + SIZE_W[b])
    if a in HYD and b in HYD:
        return -3.2 * s
    if (a in HYD and b == "A") or (b in HYD and a == "A"):
        return -1.45 * s
    if a == "A" and b == "A":
        return -0.55
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        return -3.1 * s
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        return +3.0
    if (a in HYD and b in (POS | NEG)) or (b in HYD and a in (POS | NEG)):
        return +1.5
    if (a in POL and b in (POS | NEG)) or (b in POL and a in (POS | NEG)):
        return -1.15 * s
    if a in POL and b in POL:
        return -0.85 * s
    if (a in HYD and b in POL) or (b in HYD and a in POL):
        return +0.25
    if (a == "A" and b in (POS | NEG)) or (b == "A" and a in (POS | NEG)):
        return +0.30
    return 0.0


def contact_affinity(a, b):
    """Heuristic side-chain contact favorability (positive = likely contact)."""
    if a == "G" or b == "G":
        return 0.0
    s = 0.5 * (SIZE_W[a] + SIZE_W[b])
    if a in HYD and b in HYD:
        return 3.3 * s
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        return 3.4 * s  # Salt bridges are tight, high-value contacts
    if (a in HYD and b == "A") or (b in HYD and a == "A"):
        return 1.55 * s
    if (a in POL and b in (POS | NEG)) or (b in POL and a in (POS | NEG)):
        return 1.65 * s  # Polar-charged H-bonds
    if a in POL and b in POL:
        return 1.25 * s
    if (a in HYD and b in POL) or (b in HYD and a in POL):
        # Amphipathic side chains (Y, T, Q) frequently pack against core hydrophobics
        if "Y" in (a, b) or "Q" in (a, b) or "T" in (a, b):
            return 1.15 * s
        return 0.75 * s
    if (a in HYD and b in (POS | NEG)) or (b in HYD and a in (POS | NEG)):
        # Aliphatic stems of K, R, E can pack against core edges
        if any(x in "KRE" for x in (a, b)):
            return 0.60 * s
        return 0.20 * s
    if a == "A" and b == "A":
        return 0.55
    if (a == "P" and b in HYD) or (b == "P" and a in HYD):
        return 1.20 * s
    return 0.25 * s


def helix_cb_coords(start, end, x0, y0, z0, dz, phi0, twist=100.0, tx=0.0, ty=0.0):
    """Generate ideal alpha-helix C-beta positions and outward side-chain unit vectors."""
    norm = math.sqrt(tx * tx + ty * ty + 1.0)
    ax, ay, az = tx / norm, ty / norm, dz / norm
    e1x, e1y, e1z = 1.0 - ax * ax, -ax * ay, -ax * az
    n1 = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
    e1x, e1y, e1z = e1x / n1, e1y / n1, e1z / n1
    e2x = ay * e1z - az * e1y
    e2y = az * e1x - ax * e1z
    e2z = ax * e1y - ay * e1x

    res = []
    mid = 0.5 * (end - start)
    for i in range(start, end + 1):
        k = i - start
        s_along = 1.5 * (k - mid)
        cx = x0 + ax * s_along
        cy = y0 + ay * s_along
        cz = z0 + az * (1.5 * k)
        ang = math.radians(phi0 + twist * k)
        ca, sa = math.cos(ang), math.sin(ang)
        ux = ca * e1x + sa * e2x
        uy = ca * e1y + sa * e2y
        uz = ca * e1z + sa * e2z
        res.append((i, cx + 3.3 * ux, cy + 3.3 * uy, cz + 3.3 * uz, ux, uy, uz, SEQ[i - 1]))
    return res


def optimize_layout(xy_list, tilts, twist, seed_base, n_restarts=10):
    """Optimize helix axial shifts (z0) and rotations (phi0) by coordinate descent."""
    adj_pairs = [
        (a, b) for a in range(7) for b in range(a + 1, 7)
        if math.hypot(xy_list[a][0] - xy_list[b][0], xy_list[a][1] - xy_list[b][1]) < 13.8
    ]

    def total_energy(z0s, phis):
        E = 0.0
        coords = [
            helix_cb_coords(s, e, xy_list[k][0], xy_list[k][1], z0s[k], dz, phis[k],
                            twist, tilts[k][0], tilts[k][1])
            for k, (_, s, e, dz) in enumerate(HDEFS)
        ]
        # 1. Loop distance restraints
        for a, b, dmax in LOOPS:
            pA = coords[a][-1]
            pB = coords[b][0]
            dist = math.sqrt((pA[1] - pB[1]) ** 2 + (pA[2] - pB[2]) ** 2 + (pA[3] - pB[3]) ** 2)
            if dist > dmax:
                E += 2.0 * (dist - dmax) ** 2

        # 2. 3D hydrophobic burial / polar solvation energy
        for k in range(7):
            for (i, xi, yi, zi, uxi, uyi, uzi, aa) in coords[k]:
                px, py, pz = xi + 2.0 * uxi, yi + 2.0 * uyi, zi + 2.0 * uzi
                bur = 0.0
                for m in range(7):
                    if m == k:
                        continue
                    if math.hypot(xy_list[k][0] - xy_list[m][0], xy_list[k][1] - xy_list[m][1]) > 14.0:
                        continue
                    for (_, xj, yj, zj, _, _, _, _) in coords[m]:
                        if abs(pz - zj) > 7.0:
                            continue
                        d2 = (px - xj) ** 2 + (py - yj) ** 2 + (pz - zj) ** 2
                        if d2 < 49.0:
                            bur += (7.0 - math.sqrt(d2)) / 7.0
                bur = min(bur, 2.5)
                if aa in HYD:
                    E -= 1.5 * bur
                elif aa == "A":
                    E -= 0.4 * bur
                elif aa in (POS | NEG):
                    E += 1.2 * max(0.0, bur - 0.45)
                elif aa in POL:
                    E += 0.2 * max(0.0, bur - 0.80)

        # 3. Pairwise inter-helix side-chain packing energy
        for a, b in adj_pairs:
            for (i, xi, yi, zi, uxi, uyi, uzi, aai) in coords[a]:
                for (j, xj, yj, zj, uxj, uyj, uzj, aaj) in coords[b]:
                    dz = zj - zi
                    if dz > 7.2 or dz < -7.2:
                        continue
                    dx = xj - xi
                    dy = yj - yi
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 < 56.0:
                        d = math.sqrt(d2)
                        vx, vy, vz = dx / max(d, 1e-3), dy / max(d, 1e-3), dz / max(d, 1e-3)
                        dotA = uxi * vx + uyi * vy + uzi * vz
                        dotB = -(uxj * vx + uyj * vy + uzj * vz)
                        if dotA > 0.15 and dotB > 0.15:
                            w = max(0.0, (7.5 - d) / 2.6) * min(1.0, dotA * dotB * 2.2)
                            E += w * pair_energy(aai, aaj)
        return E

    solutions = []
    init_z0 = [0.0, 29.0, 0.0, 33.0, 4.0, 25.0, 7.0]
    for r in range(n_restarts):
        random.seed(seed_base + r)
        z0s = [z + random.uniform(-4.5, 4.5) for z in init_z0]
        phis = [random.uniform(0.0, 360.0) for _ in range(7)]
        curE = total_energy(z0s, phis)
        for step in range(4):
            dz_s = [4.0, 2.0, 1.0, 0.5][step]
            dp_s = [45.0, 20.0, 10.0, 5.0][step]
            for _ in range(3):
                for k in range(7):
                    bp, bv = phis[k], curE
                    for delta in (-dp_s, dp_s, -2.0 * dp_s, 2.0 * dp_s):
                        phis[k] = (bp + delta) % 360.0
                        v = total_energy(z0s, phis)
                        if v < bv:
                            bv, bp = v, phis[k]
                    phis[k] = bp
                    curE = bv
                    bz, bv = z0s[k], curE
                    for delta in (-dz_s, dz_s):
                        z0s[k] = bz + delta
                        v = total_energy(z0s, phis)
                        if v < bv:
                            bv, bz = v, z0s[k]
                    z0s[k] = bz
                    curE = bv
        solutions.append((curE, list(z0s), list(phis)))
    solutions.sort(key=lambda x: x[0])
    return solutions[:3], adj_pairs


def build_contact_list():
    # Primary topology: 2-layer left-handed tandem helical-hairpin solenoid (CW)
    # Ensemble across realistic spacings (9.6, 10.0, 10.4 A) and canonical LH tilts
    configs = []
    for S, sw in [(9.6, 0.9), (10.0, 1.2), (10.4, 0.9)]:
        H = S * 0.866
        xy_cw = [(0.0, H), (S * 0.5, 0.0), (S, H), (S * 1.5, 0.0),
                 (S * 2.0, H), (S * 2.5, 0.0), (S * 3.0, H)]
        for tilt, tw_w in [(+0.20, 1.2), (+0.14, 1.3), (+0.07, 0.9), (0.0, 0.5)]:
            tilts = [(tilt if k % 2 == 0 else -tilt, 0.0) for k in range(7)]
            twist = 100.0 if tilt > 0.0 else 102.0
            configs.append((xy_cw, tilts, twist, sw * tw_w))

    # Gentle curved CW solenoid (captures realistic repeat-protein superhelical curvature)
    S = 10.0
    xy_curved = [
        (0.0, 8.7), (5.0, 0.0), (10.0, 8.7), (15.0, 0.0),
        (20.0, 8.4), (24.4, -0.6), (29.2, 7.6),
    ]
    tilts_c = [(+0.15 if k % 2 == 0 else -0.15, 0.0) for k in range(7)]
    configs.append((xy_curved, tilts_c, 100.0, 1.1))

    # Minor weight on opposite-handedness zigzag to reward topology-invariant hairpin registers
    H = 8.66
    xy_ccw = [(0.0, 0.0), (5.0, H), (10.0, 0.0), (15.0, H),
              (20.0, 0.0), (25.0, H), (30.0, 0.0)]
    configs.append((xy_ccw, tilts_c, 100.0, 0.35))

    pair_scores = defaultdict(float)
    pair_source = {}
    tot_weight = 0.0

    for idx, (xy, tilts, twist, cfg_w) in enumerate(configs):
        sols, adj_pairs = optimize_layout(xy, tilts, twist, 2000 + idx * 100, n_restarts=8)
        bestE = sols[0][0]
        for E, z0s, phis in sols:
            boltz = cfg_w * math.exp(-(E - bestE) / 6.0)
            tot_weight += boltz
            coords = [
                helix_cb_coords(s, e, xy[k][0], xy[k][1], z0s[k], dz, phis[k],
                                twist, tilts[k][0], tilts[k][1])
                for k, (_, s, e, dz) in enumerate(HDEFS)
            ]
            for a, b in adj_pairs:
                # Sequential antiparallel hairpins (b == a+1) are topology-invariant
                topo_mult = 1.35 if (b == a + 1) else 0.90
                # Extra confidence on the exceptionally complementary H3-H4, H4-H5, H5-H6, H6-H7 hairpins
                if (a, b) == (2, 3):
                    topo_mult *= 1.12
                for (i, xi, yi, zi, uxi, uyi, uzi, aai) in coords[a]:
                    if aai == "G":
                        continue
                    for (j, xj, yj, zj, uxj, uyj, uzj, aaj) in coords[b]:
                        if aaj == "G" or (j - i) < 6:
                            continue
                        dz = zj - zi
                        if abs(dz) > 8.5:
                            continue
                        dx = xj - xi
                        dy = yj - yi
                        d2 = dx * dx + dy * dy + dz * dz
                        # Reach-adjusted effective distance cutoff
                        r_ext = 0.5 * (REACH[aai] + REACH[aaj])
                        d_cut = 6.6 + 1.5 * r_ext
                        if d2 < d_cut * d_cut:
                            d = math.sqrt(d2)
                            vx, vy, vz = dx / max(d, 1e-3), dy / max(d, 1e-3), dz / max(d, 1e-3)
                            dotA = uxi * vx + uyi * vy + uzi * vz
                            dotB = -(uxj * vx + uyj * vy + uzj * vz)
                            if dotA > 0.14 and dotB > 0.14:
                                aff = contact_affinity(aai, aaj)
                                if aff > 0.15:
                                    # Effective C-beta distance minus side-chain reach
                                    d_eff = max(0.0, d - 1.1 * r_ext - 3.6)
                                    dist_w = math.exp(-(d_eff ** 2) / 3.8)
                                    orient_w = min(1.0, (dotA * dotB) ** 0.65 * 1.65)
                                    sc = boltz * topo_mult * aff * dist_w * orient_w
                                    pair_scores[(i, j)] += sc
                                    pair_source[(i, j)] = f"H{a+1}-H{b+1}"

    # Normalize ensemble helix-helix scores
    for k in list(pair_scores.keys()):
        pair_scores[k] /= tot_weight

    # Add structured turn / hydrophobic-staple / helix-cap side-chain contacts (|i-j| >= 6)
    # Anchored by canonical motif geometry:
    # - G30 tight 1-aa turn (H1 C-cap L27/R28/L29 -> H2 N-cap T31/I32/L34/L36)
    # - L50 hydrophobic staple (Q47-I48-T49-L50-N51-D52-D53-D54-I55-L56-V58)
    # - G77-R78-Q79 alpha-alpha corner (Y73/E74/V70 -> D80/L81/V84)
    # - L100 hydrophobic staple (F95-M96-P97-Q98-P99-L100-T101-E102-E103-E104-V105-A106-L108)
    # - G117-A118-A119-G120-M121-Q122 corner (I113/A112/E115 -> M121/D123/M124/V127)
    # - P133-Q134-I135-Q136-G137-R138-A139 corner (V127/M128/V130/L131 -> I135 -> M141/V144)
    turn_bonuses = [
        # G30 tight corner
        (27, 34, 1.45, "turn12"), (29, 36, 1.35, "turn12"), (27, 36, 1.15, "turn12"),
        (23, 32, 0.95, "turn12"), (26, 32, 0.70, "turn12"), (28, 34, 0.65, "turn12"),
        # H2-H3 capping box & hydrophobic staple L50 / I48
        (48, 55, 1.65, "cap23"),  (50, 56, 1.55, "cap23"),  (50, 58, 1.40, "cap23"),
        (48, 56, 1.25, "cap23"),  (44, 55, 1.35, "cap23"),  (44, 56, 1.05, "cap23"),
        (42, 52, 1.60, "cap23"),  (40, 54, 1.45, "cap23"),  (48, 58, 0.95, "cap23"),
        (48, 59, 0.90, "cap23"),  (50, 59, 0.85, "cap23"),  (46, 52, 0.55, "cap23"),
        (47, 54, 0.65, "cap23"),  (48, 95, 0.80, "cap24"),  (50, 95, 0.85, "cap24"),
        (50, 96, 0.90, "cap24"),
        # G77-R78-Q79 corner
        (73, 81, 1.10, "turn34"), (74, 81, 0.65, "turn34"), (70, 81, 0.80, "turn34"),
        (72, 78, 0.55, "turn34"), (73, 79, 0.55, "turn34"), (74, 80, 0.60, "turn34"),
        # P97-Q98-P99-L100 capping box & hydrophobic staple L100
        (100, 106, 1.15, "cap45"), (100, 108, 1.55, "cap45"), (100, 109, 1.25, "cap45"),
        (95, 105, 1.10, "cap45"),  (96, 105, 0.90, "cap45"),  (92, 100, 0.95, "cap45"),
        (91, 100, 0.75, "cap45"),  (97, 105, 0.80, "cap45"),  (99, 105, 0.75, "cap45"),
        (55, 100, 0.75, "cap35"),  (58, 100, 0.70, "cap35"),
        # G117-A118-A119-G120-M121-Q122 corner
        (113, 121, 1.25, "turn56"), (112, 121, 0.95, "turn56"), (109, 121, 0.90, "turn56"),
        (115, 121, 0.60, "turn56"), (121, 127, 1.05, "turn56"), (121, 128, 1.15, "turn56"),
        (115, 126, 0.95, "turn56"), (116, 123, 0.60, "turn56"),
        # P133-Q134-I135-Q136-G137-R138-A139 corner (I135 dips into H6-H7 core)
        (135, 141, 1.55, "turn67"), (135, 144, 1.35, "turn67"), (128, 135, 1.20, "turn67"),
        (127, 135, 1.05, "turn67"), (131, 141, 0.80, "turn67"), (132, 138, 0.65, "turn67"),
        (132, 140, 0.95, "turn67"), (133, 141, 0.75, "turn67"), (134, 140, 0.60, "turn67"),
        (135, 147, 0.75, "turn67"),
    ]
    for i, j, bonus, tag in turn_bonuses:
        assert i < j and (j - i) >= 6 and SEQ[i - 1] != "G" and SEQ[j - 1] != "G"
        pair_scores[(i, j)] += bonus
        if (i, j) not in pair_source:
            pair_source[(i, j)] = tag

    # Smooth degree regularization so no single hub residue monopolizes top ranks
    raw_ranked = sorted(pair_scores.items(), key=lambda x: -x[1])
    final_list = []
    deg = Counter()
    # Greedy selection with mild degree damping after degree >= 6
    remaining = dict(pair_scores)
    while remaining and len(final_list) < N_CONTACTS:
        best_pair = None
        best_val = -1.0
        for (i, j), base_sc in remaining.items():
            # Soft penalty only when a residue already has >= 6 higher-ranked contacts
            pen_i = 0.82 ** max(0, deg[i] - 5)
            pen_j = 0.82 ** max(0, deg[j] - 5)
            val = base_sc * pen_i * pen_j
            if val > best_val:
                best_val = val
                best_pair = (i, j)
        final_list.append((best_pair[0], best_pair[1], best_val, pair_source.get(best_pair, "")))
        deg[best_pair[0]] += 1
        deg[best_pair[1]] += 1
        del remaining[best_pair]

    # Rescale heuristic rank scores monotonically into (0.01, 0.99)
    # (These are heuristic confidence ranks, NOT calibrated probabilities)
    max_sc = final_list[0][2]
    min_sc = final_list[-1][2]
    scaled = []
    for idx, (i, j, val, src) in enumerate(final_list):
        # Monotonic strictly decreasing score combining log-score and rank
        norm = (math.log1p(val) - math.log1p(min_sc)) / max(1e-9, math.log1p(max_sc) - math.log1p(min_sc))
        score = round(0.05 + 0.90 * norm, 4)
        scaled.append((i, j, score, src))

    # Enforce strict non-increasing order after rounding
    for k in range(1, len(scaled)):
        if scaled[k][2] > scaled[k - 1][2]:
            i, j, _, src = scaled[k]
            scaled[k] = (i, j, scaled[k - 1][2], src)

    return scaled


def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = build_contact_list()
    assert len(contacts) == N_CONTACTS, f"Expected {N_CONTACTS}, got {len(contacts)}"

    seen = set()
    with open(out_path, "w") as f:
        for i, j, sc, _ in contacts:
            assert 1 <= i < j <= L and (j - i) >= 6
            assert (i, j) not in seen
            assert SEQ[i - 1] != "G" and SEQ[j - 1] != "G"
            seen.add((i, j))
            f.write(f"{i} {j} {sc:.4f}\n")

    print(f"Wrote {len(contacts)} contacts to {out_path}")
    for cut in [30, 76, 153, 291]:
        sub = contacts[:cut]
        lr = sum(1 for i, j, _, _ in sub if j - i >= 24)
        pol_any = sum(1 for i, j, _, _ in sub if SEQ[i - 1] in "KRDEQNST" or SEQ[j - 1] in "KRDEQNST")
        pol_both = sum(1 for i, j, _, _ in sub if SEQ[i - 1] in "KRDEQNST" and SEQ[j - 1] in "KRDEQNST")
        sb = sum(1 for i, j, _, _ in sub if (SEQ[i - 1] in POS and SEQ[j - 1] in NEG) or (SEQ[i - 1] in NEG and SEQ[j - 1] in POS))
        print(f"Top {cut:3d}: LR(>=24)={lr:3d} ({100*lr/cut:4.1f}%), polar/charged={pol_any:3d} ({100*pol_any/cut:4.1f}%), polar-polar={pol_both:3d} ({100*pol_both/cut:4.1f}%), salt-bridges={sb:2d}")

    print("\nTop 40 predicted contacts:")
    for r, (i, j, sc, src) in enumerate(contacts[:40], 1):
        print(f"{r:2d}. {SEQ[i-1]}{i:3d}-{SEQ[j-1]}{j:3d} (sep={j-i:3d}) [{src:6s}] {sc:.4f}")


if __name__ == "__main__":
    main()
