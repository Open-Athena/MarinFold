#!/usr/bin/env python3
"""
Predict side-chain residue contacts for protein_8dd5eb from sequence alone.

Predicted architecture (de novo biophysical analysis, PH-like beta-sandwich + C-terminal alpha-helix):
- Disordered cloning tag + N-tail: 1-11 (GSHMADNNSNS)
- Sheet 1 (4-strand antiparallel meander, buried IN face = odd cols):
    B1: 12-16 (DIVFY)       IN: I13, F15
    B2: 23-29 (SVEIYLS)     IN: V24, I26, L28
    B3: 32-39 (NIIYKIIN)    IN: I33, Y35, I37
    B4: 49-56 (HFISIMVN)    IN: I51, I53, V55
- Sheet 2 (4-strand antiparallel meander + edge strand/loop B9, buried IN face = odd cols):
    B5: 64-72 (VVDINLNFF)   IN: V65, I67, L69, F71
    B6: 75-82 (ILYSVRLK)    IN: I75, Y77, V79, L81
    a1/L6: 83-97 (NISKLENMEFCATKQ) short bottom-cap amphipathic helix + turn (C62-C93 proximity)
    B7: 98-102 (RVYFS)      IN: V99, F101
    B8: 108-115 (ASYKIINY)  IN: Y110, I112
    B9/L8: 118-125 (YYDVDYYD) acidic Tyr-rich edge strand / surface loop
- C-terminal amphipathic alpha-helix packing into the open cleft between Sheet 1 and Sheet 2:
    aC: 128-140 (LKNEVFDWIGKWS) buried face: L128, V132, F133, W135, I136, W139

Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import math
from pathlib import Path
from collections import defaultdict

SEQ = (
    "GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFF"
    "NDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS"
)
L = len(SEQ)
N_PAIRS = 266
assert L == 140

GLYCINES = {i + 1 for i, a in enumerate(SEQ) if a == "G"}
DISORDERED_N = set(range(1, 12))

# Side-chain size/contact propensity factor (pyconfind favors bulky side chains, dislikes A/S/T, forbids G)
SC_WEIGHT = {
    "W": 1.07, "F": 1.05, "Y": 1.04, "I": 1.03, "L": 1.03, "V": 0.99,
    "M": 1.01, "C": 1.02, "R": 1.01, "K": 0.98, "E": 0.98, "Q": 0.98,
    "H": 0.99, "D": 0.95, "N": 0.95, "P": 0.85,
    "T": 0.72, "S": 0.65, "A": 0.68, "G": 0.00,
}

HYD = set("IVLFMWC")
AROM = set("FWY")
POS = set("KR")
NEG = set("DE")
POL = set("NQHDEKRST")


def rot_z(x, y, z, deg):
    r = math.radians(deg)
    return (x * math.cos(r) - y * math.sin(r), x * math.sin(r) + y * math.cos(r), z)


def dist(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))


def pair_chem_factor(i, j):
    """Heuristic side-chain interaction compatibility factor (centered near ~1.0)."""
    a, b = SEQ[i - 1], SEQ[j - 1]
    base = math.sqrt(SC_WEIGHT[a] * SC_WEIGHT[b])
    if a == "C" and b == "C":
        return base * 1.08
    if (a in HYD or a == "Y") and (b in HYD or b == "Y"):
        bonus = 1.03 if (a in AROM or b in AROM) else 1.01
        return base * bonus
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        return base * 1.06  # salt bridge
    if (a in AROM and b in POS) or (b in AROM and a in POS):
        return base * 1.03  # cation-pi
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        return base * 0.65  # electrostatic repulsion
    if a in POL and b in POL:
        return base * 0.99
    return base * 0.86


def build_3d_model():
    """Idealized 3D coordinates of the PH-like 8-strand beta-sandwich + B9 + aC."""
    s1_spec = [
        ("B1", +1, 12, 12, 16, -1.5),
        ("B2", -1, 29, 23, 29, -0.5),
        ("B3", +1, 32, 32, 39, +0.5),
        ("B4", -1, 56, 49, 56, +1.5),
    ]
    s2_spec = [
        ("B5", +1, 64, 64, 72, +1.5),
        ("B6", -1, 82, 75, 82, +0.5),
        ("B7", +1, 98, 98, 102, -0.5),
        ("B8", -1, 113, 108, 115, -1.5),
        ("B9", +1, 118, 118, 125, -2.5),
    ]

    ca, cb, elem, face = {}, {}, {}, {}

    for name, d, p0, lo, hi, xidx in s1_spec:
        for pos in range(lo, hi + 1):
            col = (pos - p0) * d
            x = xidx * 4.7
            y = (col - 3.0) * 3.3
            z = 0.0 + 0.65 * (xidx ** 2)
            in_dir = +1 if (col % 2 == 1) else -1
            ca[pos] = (x, y, z)
            cb[pos] = (x, y, z + 1.53 * in_dir)
            elem[pos] = name
            face[pos] = in_dir

    for name, d, p0, lo, hi, xidx in s2_spec:
        for pos in range(lo, hi + 1):
            col = (pos - p0) * d
            x0 = xidx * 4.7
            y0 = (col - 3.5) * 3.3
            x, y, _ = rot_z(x0, y0, 0, -35)
            z = 10.5 - 0.65 * (min(abs(xidx), 2.0) ** 2)
            in_dir = +1 if (col % 2 == 1) else -1
            ca[pos] = (x, y, z)
            cb[pos] = (x, y, z - 1.53 * in_dir)
            elem[pos] = name
            face[pos] = in_dir

    # Place C-terminal amphipathic helix aC (128-140) across the top open cleft
    p_start = (-7.0, 6.2, 5.5)
    p_end = (7.2, 11.2, 5.5)
    ux, uy, uz = p_end[0] - p_start[0], p_end[1] - p_start[1], p_end[2] - p_start[2]
    ulen = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / ulen, uy / ulen, uz / ulen

    vx, vy, vz = 0.0, -1.0, 0.0
    dot = vx * ux + vy * uy + vz * uz
    vx, vy, vz = vx - dot * ux, vy - dot * uy, vz - dot * uz
    vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
    vx, vy, vz = vx / vlen, vy / vlen, vz / vlen

    wx = uy * vz - uz * vy
    wy = uz * vx - ux * vz
    wz = ux * vy - uy * vx

    phi0 = -math.radians(46.3)
    for k, pos in enumerate(range(128, 141)):
        t = k * 1.5
        ang = k * math.radians(100) + phi0
        cx = p_start[0] + t * ux
        cy = p_start[1] + t * uy
        cz = p_start[2] + t * uz
        ca[pos] = (
            cx + 2.3 * (math.cos(ang) * vx + math.sin(ang) * wx),
            cy + 2.3 * (math.cos(ang) * vy + math.sin(ang) * wy),
            cz + 2.3 * (math.cos(ang) * vz + math.sin(ang) * wz),
        )
        cb[pos] = (
            cx + 3.6 * (math.cos(ang) * vx + math.sin(ang) * wx),
            cy + 3.6 * (math.cos(ang) * vy + math.sin(ang) * wy),
            cz + 3.6 * (math.cos(ang) * vz + math.sin(ang) * wz),
        )
        elem[pos] = "aC"
        face[pos] = +1 if (math.cos(ang) > 0.0 or SEQ[pos - 1] in "FLIVW") else -1

    return ca, cb, elem, face


def main():
    ca, cb, elem, face = build_3d_model()
    raw_scores = defaultdict(float)

    def add_pair(i, j, score):
        if i > j:
            i, j = j, i
        if j - i < 6:
            return
        if i in GLYCINES or j in GLYCINES:
            return
        if i in DISORDERED_N or j in DISORDERED_N:
            return
        if score > raw_scores[(i, j)]:
            raw_scores[(i, j)] = score

    # ------------------------------------------------------------------
    # 1. Direct intra-sheet antiparallel beta-strand pairs
    #    No spurious double-diagonals: only direct cross-strand ladders,
    #    plus tight NHB-face primary pairs.
    # ------------------------------------------------------------------
    # (s1_lo, s1_hi, s2_lo, s2_hi, sum_c, in_mod, base_in, base_out)
    hairpins = [
        # B5-B6 (N73-D74 hairpin turn): both sum=146 (3:5 turn) and sum=148 (2:2+bulge)
        (64, 72, 75, 82, 146, 1, 0.89, 0.77),
        (64, 72, 75, 82, 148, 1, 0.88, 0.76),
        # B2-B3 (E30-K31 2:2 hairpin turn): sum=61, IN=(V24,I26,L28)-(I37,Y35,I33) are NHB
        (23, 29, 32, 39, 61, 0, 0.87, 0.76),
        # B1-B2 (GHKTPK loop): sum=41, IN=(I13,F15)-(L28,I26)
        (12, 16, 23, 29, 41, 1, 0.85, 0.72),
        # B3-B4 (DQKISRGNGH loop): sum=88, IN=(I33,Y35,I37)-(V55,I53,I51)
        (32, 39, 49, 56, 88, 1, 0.84, 0.70),
        # B7-B8 (DKNKKA loop): sum=211, IN=(V99,F101)-(I112,Y110)
        (98, 102, 108, 115, 211, 1, 0.83, 0.72),
        # B6-B7 (across a1/L6 bottom cap): sum=180 (primary), sum=178 (shifted by 2)
        (75, 82, 98, 102, 180, 1, 0.79, 0.70),
        (75, 82, 98, 102, 178, 1, 0.72, 0.56),
        # B8-B9 (acidic Tyr edge strand 118-125): sum=231 (primary), sum=233 (alt)
        (108, 115, 118, 125, 231, 0, 0.72, 0.69),
        (108, 115, 118, 125, 233, 0, 0.60, 0.61),
    ]

    for s1_lo, s1_hi, s2_lo, s2_hi, c, in_mod, base_in, base_out in hairpins:
        for i in range(s1_lo, s1_hi + 1):
            j = c - i
            if s2_lo <= j <= s2_hi:
                is_in = (i % 2 == in_mod)
                a, b = SEQ[i - 1], SEQ[j - 1]
                cf = pair_chem_factor(i, j)
                if is_in:
                    if (a in HYD or a == "Y") and (b in HYD or b == "Y"):
                        add_pair(i, j, base_in * cf)
                    else:
                        add_pair(i, j, (base_in - 0.22) * cf)
                else:
                    if (a in POS and b in NEG) or (a in NEG and b in POS):
                        add_pair(i, j, (base_out + 0.08) * cf)
                    elif (a in AROM and b in POS) or (b in AROM and a in POS):
                        add_pair(i, j, (base_out + 0.04) * cf)
                    elif (a in HYD or a == "Y") and (b in HYD or b == "Y"):
                        add_pair(i, j, (base_out - 0.01) * cf)
                    elif a in POL and b in POL:
                        add_pair(i, j, (base_out - 0.03) * cf)
                    else:
                        add_pair(i, j, (base_out - 0.22) * cf)

    # Secondary intra-sheet diagonal IN-face contacts (placed below direct cross-strand pairs)
    sheet_diags = [
        (15, 28, 0.66), (13, 26, 0.64), (28, 35, 0.66), (26, 33, 0.64),
        (24, 35, 0.63), (26, 37, 0.63), (33, 53, 0.64), (35, 51, 0.64),
        (35, 55, 0.62), (37, 53, 0.62), (99, 110, 0.65), (101, 112, 0.65),
        (77, 101, 0.77), (75, 101, 0.73), (77, 99, 0.72), (79, 101, 0.80),
    ]
    for i, j, w in sheet_diags:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # ------------------------------------------------------------------
    # 2. Corner seams (B4-B5 and B1-B7/B8) + C62-C93
    # ------------------------------------------------------------------
    b4_b5_pairs = [
        (53, 69, 0.85), (55, 67, 0.84), (51, 71, 0.81),
        (53, 67, 0.75), (51, 69, 0.74), (55, 65, 0.74),
        (50, 72, 0.67), (56, 66, 0.70), (54, 68, 0.66), (52, 70, 0.62),
    ]
    for i, j, w in b4_b5_pairs:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # B1 - B7 (parallel closed corner) & B1 - B8 (antiparallel closed corner)
    b1_corner_pairs = [
        (15, 110, 0.83), (13, 99, 0.82), (15, 101, 0.82),
        (15, 112, 0.78), (13, 112, 0.77), (12, 98, 0.79),
        (14, 100, 0.72), (15, 99, 0.73), (13, 101, 0.70),
        (13, 110, 0.69), (16, 102, 0.58),
    ]
    for i, j, w in b1_corner_pairs:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # Only 2 cysteines in sequence: C62 (bottom of B5) and C93 (bottom loop/a1 before B7)
    add_pair(62, 93, 0.86 * pair_chem_factor(62, 93))

    # ------------------------------------------------------------------
    # 3. Inter-sheet hydrophobic core contacts (Sheet 1 IN <-> Sheet 2 IN)
    #    Strong long-range core contacts (|i-j| >= 24)
    # ------------------------------------------------------------------
    s1_elems = {"B1", "B2", "B3", "B4"}
    s2_elems = {"B5", "B6", "B7", "B8"}
    for i in sorted(ca):
        if elem[i] not in s1_elems or face[i] != 1:
            continue
        if SEQ[i - 1] not in (HYD | {"Y"}):
            continue
        for j in sorted(ca):
            if elem[j] not in s2_elems or face[j] != 1:
                continue
            if SEQ[j - 1] not in (HYD | {"Y"}):
                continue
            d = dist(cb[i], cb[j])
            if d <= 11.0:
                s = 0.87 * math.exp(-((max(0.0, d - 5.5)) / 6.2) ** 1.45)
                if elem[i] in {"B2", "B3"} and elem[j] in {"B5", "B6", "B7"}:
                    s += 0.05
                if j - i >= 24:
                    s += 0.02
                add_pair(i, j, s * pair_chem_factor(i, j))

    # ------------------------------------------------------------------
    # 4. C-terminal amphipathic helix aC (128-140) <-> Beta-sandwich core
    # ------------------------------------------------------------------
    aC_buried = {128, 132, 133, 135, 136, 139}
    for j in sorted(aC_buried):
        for i in sorted(ca):
            if elem[i] not in (s1_elems | s2_elems) or face[i] != 1:
                continue
            if SEQ[i - 1] not in (HYD | {"Y", "H"}):
                continue
            d = dist(cb[i], cb[j])
            if d <= 11.2:
                base = 0.82 if j in {135, 136, 132} else 0.77
                s = base * math.exp(-((max(0.0, d - 5.0)) / 5.8) ** 1.45)
                add_pair(i, j, s * pair_chem_factor(i, j))

    # Canonical PH-cleft core contacts for W135, I136, V132, F133, W139, L128
    aC_core = [
        (77, 135, 0.82), (75, 135, 0.81), (37, 135, 0.80), (51, 135, 0.79),
        (71, 135, 0.79), (35, 135, 0.77), (26, 135, 0.77), (24, 135, 0.76),
        (69, 135, 0.75), (79, 135, 0.74), (53, 135, 0.74), (101, 135, 0.73),
        (15, 135, 0.71), (110, 135, 0.70),
        (51, 136, 0.80), (37, 136, 0.79), (75, 136, 0.77), (71, 136, 0.76),
        (53, 136, 0.73), (69, 136, 0.72), (77, 136, 0.72), (35, 136, 0.70),
        (24, 132, 0.79), (26, 132, 0.77), (37, 132, 0.76), (101, 132, 0.75),
        (110, 132, 0.74), (77, 132, 0.73), (35, 132, 0.73), (15, 132, 0.71),
        (24, 133, 0.76), (37, 133, 0.75), (26, 133, 0.72), (15, 133, 0.70),
        (75, 139, 0.77), (71, 139, 0.76), (51, 139, 0.75), (69, 139, 0.71),
        (110, 128, 0.74), (101, 128, 0.74), (15, 128, 0.72), (24, 128, 0.70),
        (112, 128, 0.67), (99, 128, 0.67),
    ]
    for i, j, w in aC_core:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # B9/L8 (118-124) packing onto aC N-terminus and B1/B8 edge
    b9_aC = [
        (119, 128, 0.66), (121, 128, 0.67), (121, 132, 0.69),
        (123, 132, 0.67), (123, 135, 0.64), (118, 128, 0.60),
        (119, 132, 0.63), (121, 135, 0.63),
    ]
    for i, j, w in b9_aC:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # ------------------------------------------------------------------
    # 5. Bottom cap a1/L6 (82-97: I84, L87, M90, F92, C93) & L4/L3 loops
    # ------------------------------------------------------------------
    bottom_cap = [
        (65, 92, 0.77), (65, 93, 0.76), (64, 92, 0.73), (64, 93, 0.73),
        (62, 92, 0.77), (62, 90, 0.71), (62, 87, 0.69), (62, 84, 0.65),
        (81, 90, 0.71), (81, 92, 0.72), (81, 87, 0.69), (81, 93, 0.69),
        (92, 99, 0.73), (93, 99, 0.72), (90, 99, 0.69), (87, 99, 0.67),
        (67, 92, 0.72), (67, 90, 0.69), (67, 93, 0.70), (79, 92, 0.69),
        (92, 112, 0.70), (93, 112, 0.68), (90, 112, 0.66), (87, 112, 0.65),
        # Sheet 1 bottom (I13, L28, I33, V55) <-> bottom cap (C62, F92, C93, M90, L87)
        (55, 62, 0.73), (55, 92, 0.70), (55, 93, 0.70), (55, 90, 0.68),
        (33, 62, 0.70), (33, 92, 0.70), (33, 93, 0.68), (33, 87, 0.67),
        (28, 92, 0.70), (28, 90, 0.68), (28, 93, 0.68), (28, 87, 0.66),
        (13, 92, 0.69), (13, 93, 0.69), (13, 90, 0.66), (13, 87, 0.65),
        # Loop hydrophobics
        (55, 64, 0.70), (43, 51, 0.63), (43, 50, 0.61), (37, 43, 0.60),
        (33, 58, 0.65), (28, 58, 0.63), (49, 75, 0.74), (49, 72, 0.70),
    ]
    for i, j, w in bottom_cap:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # ------------------------------------------------------------------
    # 6. Surface polar, salt-bridge, and cation-pi contacts (~25-30% of map)
    # ------------------------------------------------------------------
    surface_polar = [
        # High-confidence cross-strand salt bridges & polar ladder pairs
        (66, 80, 0.85), (25, 36, 0.84), (66, 82, 0.82),
        (12, 98, 0.79), (111, 120, 0.79), (100, 111, 0.78),
        (80, 100, 0.78), (68, 80, 0.78), (16, 25, 0.77),
        (32, 56, 0.75), (56, 66, 0.73), (111, 122, 0.73),
        (68, 78, 0.68), (70, 78, 0.67), (36, 52, 0.66),
        (12, 29, 0.64), (19, 25, 0.65), (16, 36, 0.66),
        # Bottom-cap salt bridges (E88/E91 <-> R59/H61/R80/K82/R98/K111)
        (59, 88, 0.65), (59, 91, 0.65), (61, 91, 0.63), (61, 88, 0.62),
        (80, 88, 0.64), (82, 91, 0.63), (88, 98, 0.63), (91, 98, 0.64),
        (66, 86, 0.61), (86, 120, 0.58), (88, 111, 0.61), (91, 111, 0.61),
        # Basic L7 (K104, K106, K107) <-> acidic B9/L8 (D117, D120, D122, D125)
        (107, 120, 0.66), (107, 122, 0.65), (106, 120, 0.64), (106, 122, 0.63),
        (104, 122, 0.62), (104, 125, 0.60), (106, 125, 0.59), (107, 117, 0.58),
        # aC charged (K129, E131, D134, K138) <-> loop/sheet charged partners (lower certainty)
        (22, 131, 0.62), (22, 134, 0.61), (19, 131, 0.60), (19, 134, 0.59),
        (25, 129, 0.61), (74, 138, 0.61), (45, 134, 0.60), (40, 138, 0.59),
        (107, 131, 0.60), (120, 129, 0.61), (122, 129, 0.62), (125, 138, 0.57),
        (18, 131, 0.57), (73, 138, 0.56), (41, 138, 0.56), (42, 134, 0.58),
        (36, 131, 0.59), (36, 134, 0.58), (49, 134, 0.60),
    ]
    for i, j, w in surface_polar:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # ------------------------------------------------------------------
    # 7. Secondary/alternative packing (aC onto Sheet 1 OUT ridge V14-Y27-I34-M54
    #    & extended inter-sheet pairs) for lower confidence ranks
    # ------------------------------------------------------------------
    alt_ridge = [
        (14, 128, 0.60), (14, 132, 0.62), (27, 132, 0.63), (27, 135, 0.64),
        (34, 135, 0.64), (34, 136, 0.63), (54, 136, 0.62), (54, 139, 0.61),
        (50, 139, 0.62), (38, 136, 0.61), (38, 135, 0.61), (27, 133, 0.60),
        (34, 133, 0.60), (14, 133, 0.59), (54, 135, 0.60), (50, 136, 0.60),
    ]
    for i, j, w in alt_ridge:
        add_pair(i, j, w * pair_chem_factor(i, j))

    # Extended inter-sheet & helix core pool (up to 13 A)
    for i in sorted(ca):
        if i in GLYCINES or i in DISORDERED_N:
            continue
        for j in sorted(ca):
            if j <= i + 5 or j in GLYCINES or j in DISORDERED_N:
                continue
            if elem[i] == elem[j]:
                continue
            if face[i] == 1 and face[j] == 1:
                d = dist(cb[i], cb[j])
                if d <= 13.0:
                    s = 0.64 * math.exp(-((max(0.0, d - 5.5)) / 6.0) ** 1.5)
                    add_pair(i, j, s * pair_chem_factor(i, j))

    # ------------------------------------------------------------------
    # 8. Greedy reranking with soft degree cap (avoids hub overcrowding
    #    and preserves realistic per-residue contact degrees)
    # ------------------------------------------------------------------
    candidates = dict(raw_scores)
    selected = []
    deg = defaultdict(int)

    for _ in range(N_PAIRS):
        best_pair = None
        best_val = -1.0
        for (i, j), sc in candidates.items():
            pen = 0.0
            for r in (i, j):
                limit = 5 if SEQ[r - 1] in "WFYILV" else 3
                if deg[r] >= limit:
                    pen += 0.022 * (deg[r] - limit + 1)
            val = sc - pen
            if val > best_val:
                best_val = val
                best_pair = (i, j)
        selected.append((best_pair[0], best_pair[1], max(0.05, best_val)))
        deg[best_pair[0]] += 1
        deg[best_pair[1]] += 1
        del candidates[best_pair]

    # Sort strictly descending by final heuristic score
    selected.sort(key=lambda x: (-round(x[2], 6), x[0], x[1]))

    out_lines = []
    prev = 0.9900
    for i, j, sc in selected:
        sc = min(prev, max(0.0500, min(0.9800, sc)))
        out_lines.append(f"{i} {j} {sc:.4f}")
        prev = sc

    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "protein_8dd5eb_contacts.txt"
    out_path.write_text("\n".join(out_lines) + "\n")
    print(f"Wrote {len(out_lines)} pairs to {out_path}")


if __name__ == "__main__":
    main()
