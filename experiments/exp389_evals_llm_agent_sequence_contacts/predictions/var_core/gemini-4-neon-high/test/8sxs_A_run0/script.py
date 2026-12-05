#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_417273 (126 aa Nudix hydrolase).

Fold assignment (from sequence alone):
- Classic single-domain Nudix hydrolase (alpha-beta-alpha sandwich, 126 aa),
  identified by the Nudix box motif G-x5-E-x7-R-E-u-x-E-E-x-G-u across residues
  31-55 (P29-K30-G31-G32 ... W41-E42-T43-C44-V45-R46-R47-E48-A49-R50-E51-E52-G53-G54-F55-T56)
  and matching secondary structure elements (7 beta-strands + alpha1 + alpha2).

Assumed topology:
- 7-stranded curved mixed beta-sheet:
    b3(up) - b2(down) - b1(up) - b4(up) - b5(down) - b6(up) - b7(down)
  with central parallel pair b1(up)-b4(up) and right-handed b3-alpha1-b4 crossover.
- alpha1 (41-53) + Nudix loop L3 (30-40) + C-cap L4 (54-59) pack on the +Z face.
- alpha2 (113-124) packs diagonally across the -Z face of the beta-sheet.

Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import math
import os

SEQ = (
    "GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPV"
    "EYLGTFGDIVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALN"
    "AATRGS"
)
L = len(SEQ)
N_OUT = 239

# Residue side-chain contact propensity (pyconfind-like: Gly=0; bulky aromatics/aliphatics
# and long charged/polar side chains high; Ala/Ser/Thr moderate-low).
SC_PROP = {
    "W": 1.24, "F": 1.20, "Y": 1.18, "L": 1.15, "I": 1.15, "M": 1.12,
    "V": 1.08, "C": 1.04, "R": 1.12, "K": 1.06, "H": 1.06, "E": 1.04,
    "Q": 1.02, "D": 0.98, "N": 0.95, "P": 0.88, "T": 0.88, "S": 0.80,
    "A": 0.82, "G": 0.00,
}

# Approximate side-chain reach from C-beta (Angstroms)
SC_LEN = {
    "W": 3.4, "F": 3.0, "Y": 3.3, "R": 3.5, "K": 3.3, "M": 2.7,
    "L": 2.4, "I": 2.3, "Q": 2.6, "E": 2.5, "H": 2.7, "V": 1.7,
    "D": 1.9, "N": 1.9, "C": 1.7, "P": 1.6, "T": 1.5, "S": 1.3,
    "A": 0.6, "G": 0.0,
}

HYDRO = set("WFILMVYC")
AROM = set("WFY")
POS = set("KRH")
NEG = set("DE")
POLAR = set("KRHDEQNST")


def pair_chem_weight(a, b, buried=True):
    """Chemical compatibility weight for a side-chain contact (used as gentle modifier)."""
    if a == "G" or b == "G":
        return 0.0
    base = math.sqrt(SC_PROP[a] * SC_PROP[b])
    if buried:
        if a in HYDRO and b in HYDRO:
            bonus = 1.10
            if a in AROM and b in AROM:
                bonus = 1.15
            elif (a in AROM or b in AROM):
                bonus = 1.12
        elif (a in HYDRO and b in ("A", "P", "T")) or (b in HYDRO and a in ("A", "P", "T")):
            bonus = 0.96
        elif (a in POS and b in NEG) or (a in NEG and b in POS):
            bonus = 1.14
        elif (a in POS and b in AROM) or (b in POS and a in AROM):
            bonus = 1.06
        elif (a in HYDRO and b in (POS | NEG)) or (b in HYDRO and a in (POS | NEG)):
            bonus = 0.85
        else:
            bonus = 0.92
    else:
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            bonus = 1.22  # salt bridge
        elif (a in POS and b in AROM) or (b in POS and a in AROM):
            bonus = 1.10  # cation-pi
        elif a in HYDRO and b in HYDRO:
            bonus = 1.08
        elif a in POLAR and b in POLAR:
            if (a in NEG and b in NEG) or (a in POS and b in POS):
                bonus = 0.80  # same-charge unless Mg2+-bridged
            else:
                bonus = 1.06
        else:
            bonus = 0.95
    return base * bonus


def build_idealized_coords():
    """
    Idealized 3D geometric model (C-alpha, C-beta, side-chain centroid) of the
    Nudix hydrolase fold for protein_417273.

    Strand grid (b3 up, b2 down, b1 up, b4 up, b5 down, b6 up, b7 down):
      Row 1 (+Z):                  F10(b1)  F66(b4)  I69(b5)  S99(b6)  Y104(b7)
      Row 2 (-Z):         E15(b2)  [P9]     T65(b4)  V70(b5)  I98(b6)  L105(b7)
      Row 3 (+Z): P29(b3) V16(b2)  V8(b1)   L63(b4)  W71(b5)  T97(b6)  T106(b7)
      Row 4 (-Z): L28(b3) W17(b2)  V7(b1)   Y62(b4)  Y72(b5)  F96(b6)  Y108(b7)
      Row 5 (+Z): I27(b3) M18(b2)  G6(b1)   E61(b4)  K73(b5)  H95(b6)  G109(b7)
      Row 6 (-Z): W26(b3) V19(b2)  C5(b1)   V60(b4)  G74(b5)
      Row 7 (+Z):         P20(L2)  R4(b1)   P59(L4)  T75(b5)
      Row 8 (-Z):                                    V76(b5)
      Row 9 (+Z):                                    T77(b5)
      Row 10(-Z):                                    H78(b5)
    """
    ca, cb, sc, face_map = {}, {}, {}, {}

    sheet_entries = [
        # b3 (up, strand -3)
        (26, -3, 6.0, -1), (27, -3, 5.0, +1), (28, -3, 4.0, -1), (29, -3, 3.0, +1),
        # b2 (down, strand -2)
        (15, -2, 2.0, -1), (16, -2, 3.0, +1), (17, -2, 4.0, -1), (18, -2, 5.0, +1),
        (19, -2, 6.0, -1), (20, -2, 7.0, +1),
        # b1 (up, strand -1; P9 bulge)
        (4, -1, 7.0, +1), (5, -1, 6.0, -1), (6, -1, 5.0, +1), (7, -1, 4.0, -1),
        (8, -1, 3.0, +1), (9, -1, 2.2, -1), (10, -1, 1.0, +1),
        # b4 (up, strand 0; G64+T65 classic beta-bulge)
        (59, 0, 7.0, +1), (60, 0, 6.0, -1), (61, 0, 5.0, +1), (62, 0, 4.0, -1),
        (63, 0, 3.0, +1), (64, 0, 2.3, -1), (65, 0, 1.8, -1), (66, 0, 1.0, +1),
        # b5 (down, strand +1)
        (69, +1, 1.0, +1), (70, +1, 2.0, -1), (71, +1, 3.0, +1), (72, +1, 4.0, -1),
        (73, +1, 5.0, +1), (74, +1, 6.0, -1), (75, +1, 7.0, +1), (76, +1, 8.0, -1),
        (77, +1, 9.0, +1), (78, +1, 10.0, -1),
        # b6 (up, strand +2)
        (95, +2, 5.0, +1), (96, +2, 4.0, -1), (97, +2, 3.0, +1), (98, +2, 2.0, -1),
        (99, +2, 1.0, +1),
        # b7 (down, strand +3; G107 beta-bulge)
        (104, +3, 1.0, +1), (105, +3, 2.0, -1), (106, +3, 3.0, +1),
        (107, +3, 3.4, +1), (108, +3, 4.0, -1), (109, +3, 5.0, +1),
    ]

    for r, s_idx, row, f in sheet_entries:
        arc_ang = s_idx * (4.75 / 18.0)
        x = 18.0 * math.sin(arc_ang)
        z_curve = 18.0 * (1.0 - math.cos(arc_ang))
        y = (4.0 - row) * 3.35
        twist = 0.08 * s_idx * (y / 10.0)
        z = z_curve + twist * 2.0
        nx = -math.sin(arc_ang) * f
        nz = math.cos(arc_ang) * f
        ca[r] = (x, y, z)
        cb[r] = (x + 1.53 * nx, y, z + 1.53 * nz)
        sl = SC_LEN[SEQ[r - 1]]
        sc[r] = (x + (1.53 + 0.65 * sl) * nx, y, z + (1.53 + 0.65 * sl) * nz)
        face_map[r] = f

    # alpha1 (residues 41-53) on +Z face
    u1 = (0.26, -0.965, 0.0)
    e1_1 = (0.0, 0.0, -1.0)
    e2_1 = (0.965, 0.26, 0.0)
    c1 = (-3.0, -0.5, 9.5)
    for r in range(41, 54):
        t = (r - 47) * 1.50
        th = math.radians((r - 49) * 100.0)
        rx = math.cos(th) * e1_1[0] + math.sin(th) * e2_1[0]
        ry = math.cos(th) * e1_1[1] + math.sin(th) * e2_1[1]
        rz = math.cos(th) * e1_1[2] + math.sin(th) * e2_1[2]
        x = c1[0] + u1[0] * t + 2.3 * rx
        y = c1[1] + u1[1] * t + 2.3 * ry
        z = c1[2] + u1[2] * t + 2.3 * rz
        ca[r] = (x, y, z)
        cb[r] = (x + 1.53 * rx, y + 1.53 * ry, z + 1.53 * rz)
        sl = SC_LEN[SEQ[r - 1]]
        sc[r] = (x + (1.53 + 0.65 * sl) * rx, y + (1.53 + 0.65 * sl) * ry, z + (1.53 + 0.65 * sl) * rz)

    # Conserved Nudix C-cap anchor F55 and L57 (+Z core)
    ca[55], cb[55], sc[55] = (-4.2, -6.5, 6.2), (-4.5, -5.3, 5.2), (-4.9, -4.0, 4.2)
    ca[57], cb[57], sc[57] = (-3.5, -9.0, 4.8), (-3.8, -8.2, 3.6), (-4.2, -7.2, 2.5)

    # Nudix loop buried anchors L33, V35 + active-site D37, D40
    ca[33], cb[33], sc[33] = (-9.0, 5.5, 6.8), (-8.2, 4.8, 5.5), (-7.5, 4.2, 4.3)
    ca[35], cb[35], sc[35] = (-7.5, 7.8, 7.5), (-6.5, 6.8, 6.3), (-5.7, 5.9, 5.2)
    ca[37], cb[37], sc[37] = (-7.2, 5.8, 10.5), (-6.0, 5.2, 11.2), (-5.0, 4.8, 11.6)
    ca[40], cb[40], sc[40] = (-6.2, 7.5, 10.5), (-5.0, 6.8, 11.3), (-4.2, 6.2, 11.8)

    # alpha2 (residues 113-124) on -Z (back) face
    u2 = (-0.50, 0.866, 0.0)
    e1_2 = (0.0, 0.0, +1.0)
    e2_2 = (0.866, 0.50, 0.0)
    c2 = (3.8, -0.5, -8.6)
    for r in range(113, 125):
        t = (r - 119) * 1.50
        th = math.radians((r - 119) * 100.0)
        rx = math.cos(th) * e1_2[0] + math.sin(th) * e2_2[0]
        ry = math.cos(th) * e1_2[1] + math.sin(th) * e2_2[1]
        rz = math.cos(th) * e1_2[2] + math.sin(th) * e2_2[2]
        x = c2[0] + u2[0] * t + 2.3 * rx
        y = c2[1] + u2[1] * t + 2.3 * ry
        z = c2[2] + u2[2] * t + 2.3 * rz
        ca[r] = (x, y, z)
        cb[r] = (x + 1.53 * rx, y + 1.53 * ry, z + 1.53 * rz)
        sl = SC_LEN[SEQ[r - 1]]
        sc[r] = (x + (1.53 + 0.65 * sl) * rx, y + (1.53 + 0.65 * sl) * ry, z + (1.53 + 0.65 * sl) * rz)

    return ca, cb, sc, face_map


def dist(p, q):
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2)


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def unit(u):
    n = math.sqrt(dot(u, u))
    return (u[0] / n, u[1] / n, u[2] / n) if n > 1e-8 else (0.0, 0.0, 0.0)


def score_pairs():
    ca, cb, sc, face_map = build_idealized_coords()
    scores = {}

    def add(i, j, val):
        if i > j:
            i, j = j, i
        if j - i < 6:
            return
        if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
            return
        if (i, j) not in scores or val > scores[(i, j)]:
            scores[(i, j)] = val

    def add_list(items):
        for i, j, c, buried in items:
            w = pair_chem_weight(SEQ[i - 1], SEQ[j - 1], buried)
            add(i, j, c * (0.84 + 0.16 * w))

    # 1A. Direct same-face pairs in the 4 tight beta-hairpins (topological invariants)
    add_list([
        # b2-b3 hairpin (6-aa turn L2)
        (17, 28, 0.96, True),   # W17 - L28 (-Z, core)
        (18, 27, 0.95, True),   # M18 - I27 (+Z, core)
        (19, 26, 0.95, True),   # V19 - W26 (-Z, core)
        (16, 29, 0.80, True),   # V16 - P29 (+Z)
        # b1-b2 hairpin (4-aa turn L1, P9 bulge)
        (7, 17, 0.96, True),    # V7  - W17 (-Z, core)
        (8, 16, 0.94, True),    # V8  - V16 (+Z, core)
        (5, 19, 0.92, True),    # C5  - V19 (-Z, core)
        (10, 16, 0.84, True),   # F10 - V16 (+Z, hairpin base)
        # b4-b5 hairpin (2-aa tight turn G67-D68, G64 bulge)
        (63, 71, 0.96, True),   # L63 - W71 (+Z, core)
        (62, 72, 0.96, True),   # Y62 - Y72 (-Z, core)
        (61, 73, 0.91, False),  # E61 - K73 (+Z, direct cross-strand salt bridge)
        # b6-b7 hairpin (4-aa turn DARG, G107 bulge)
        (98, 105, 0.96, True),  # I98 - L105 (-Z, invariant across bulge/no-bulge)
        (96, 108, 0.92, True),  # F96 - Y108 (-Z, aromatic pair)
        (97, 106, 0.85, False), # T97 - T106 (+Z, invariant polar pair)
    ])

    # 1B. Direct same-face pairs in the 2 long-range interior beta-strand interfaces
    add_list([
        # b1(up) - b4(up) central parallel pair
        (7, 62, 0.95, True),    # V7  - Y62 (-Z, core)
        (8, 63, 0.94, True),    # V8  - L63 (+Z, core)
        (5, 60, 0.92, True),    # C5  - V60 (-Z, core)
        (10, 66, 0.89, True),   # F10 - F66 (+Z, aromatic pocket floor)
        # b5(down) - b6(up) antiparallel interior pair
        (70, 98, 0.94, True),   # V70 - I98 (-Z, core)
        (72, 96, 0.95, True),   # Y72 - F96 (-Z, aromatic core)
        (71, 97, 0.86, False),  # W71 - T97 (+Z, direct cross-strand)
        (73, 95, 0.85, False),  # K73 - H95 (+Z, direct polar cross-strand)
        (69, 99, 0.77, False),  # I69 - S99 (+Z)
    ])

    # 1C. Same-face diagonal beta-sheet contacts (right-handed twist neighbors)
    add_list([
        # Shift-invariant & bulky diagonals
        (96, 105, 0.92, True),  # F96 - L105 (-Z, invariant across bulge/no-bulge)
        (72, 98, 0.92, True),   # Y72 - I98 (-Z, robust to shift-by-2)
        (17, 26, 0.89, True),   # W17 - W26 (-Z, Trp-Trp)
        (62, 70, 0.87, True),   # Y62 - V70 (-Z)
        (63, 69, 0.86, True),   # L63 - I69 (+Z)
        (60, 72, 0.85, True),   # V60 - Y72 (-Z)
        (19, 28, 0.84, True),   # V19 - L28 (-Z)
        (16, 27, 0.84, True),   # V16 - I27 (+Z)
        (7, 19, 0.83, True),    # V7  - V19 (-Z)
        (5, 17, 0.84, True),    # C5  - W17 (-Z)
        (8, 18, 0.84, True),    # V8  - M18 (+Z)
        (7, 60, 0.84, True),    # V7  - V60 (-Z)
        (5, 62, 0.83, True),    # C5  - Y62 (-Z)
        (8, 66, 0.83, True),    # V8  - F66 (+Z)
        (10, 63, 0.83, True),   # F10 - L63 (+Z)
        (70, 96, 0.85, True),   # V70 - F96 (-Z)
        (98, 108, 0.82, True),  # I98 - Y108 (-Z)
        (76, 96, 0.80, True),   # V76 - F96 (-Z)
        (97, 104, 0.78, False), # T97 - Y104 (+Z)
        (61, 71, 0.78, False),  # E61 - W71 (+Z)
        (63, 73, 0.75, False),  # L63 - K73 (+Z)
        (65, 72, 0.76, True),   # T65 - Y72 (-Z)
        (71, 95, 0.77, False),  # W71 - H95 (+Z)
        (73, 97, 0.75, False),  # K73 - T97 (+Z)
        (69, 97, 0.75, False),  # I69 - T97 (+Z)
        (71, 99, 0.74, False),  # W71 - S99 (+Z)
        (18, 29, 0.74, True),   # M18 - P29 (+Z)
        (95, 106, 0.74, False), # H95 - T106 (+Z)
        (8, 61, 0.73, False),   # V8  - E61 (+Z)
        (7, 65, 0.73, True),    # V7  - T65 (-Z)
        (10, 18, 0.73, True),   # F10 - M18 (+Z)
        (7, 15, 0.71, False),   # V7  - E15 (-Z)
    ])

    # 1D. Conserved Nudix motif internal, C-cap, and active-site contacts
    add_list([
        (45, 55, 0.94, True),   # V45 - F55 (X13 - U23 Schellman C-cap staple)
        (49, 55, 0.88, True),   # A49 - F55 (U17 - U23 C-cap)
        (33, 41, 0.90, True),   # L33 - W41 (Nudix loop - alpha1 N-cap)
        (35, 41, 0.86, True),   # V35 - W41 (Nudix loop - alpha1 N-cap)
        (33, 45, 0.83, True),   # L33 - V45
        (35, 45, 0.83, True),   # V35 - V45
        (37, 47, 0.83, False),  # D37 - R47 (active-site salt bridge)
        (40, 47, 0.82, False),  # D40 - R47 (active-site salt bridge)
        (37, 48, 0.77, False),  # D37 - E48 (Mg2+ catalytic coordination)
        (40, 48, 0.75, False),  # D40 - E48
        (33, 44, 0.79, True),   # L33 - C44
        (35, 44, 0.79, True),   # V35 - C44
        (45, 57, 0.74, True),   # V45 - L57
        (49, 57, 0.73, True),   # A49 - L57
        (46, 55, 0.74, False),  # R46 - F55
    ])

    # 1E. alpha1 (+Z) and F55/L33/V35 packing against +Z beta-sheet
    add_list([
        # Primary buried core contacts under alpha1 & F55
        (8, 45, 0.90, True),    # V8  - V45
        (16, 45, 0.88, True),   # V16 - V45
        (18, 45, 0.88, True),   # M18 - V45
        (63, 45, 0.88, True),   # L63 - V45
        (18, 55, 0.90, True),   # M18 - F55
        (8, 55, 0.88, True),    # V8  - F55
        (63, 55, 0.88, True),   # L63 - F55
        (27, 55, 0.85, True),   # I27 - F55
        (16, 41, 0.87, True),   # V16 - W41
        (8, 41, 0.86, True),    # V8  - W41
        (10, 41, 0.85, True),   # F10 - W41
        (66, 41, 0.84, True),   # F66 - W41
        (63, 41, 0.83, True),   # L63 - W41
        (8, 49, 0.86, True),    # V8  - A49 (U17 buried into central sheet)
        (63, 49, 0.86, True),   # L63 - A49 (U17 buried into central sheet)
        (18, 49, 0.85, True),   # M18 - A49
        (27, 45, 0.83, True),   # I27 - V45
        (16, 55, 0.81, True),   # V16 - F55
        (27, 49, 0.78, True),   # I27 - A49
        (29, 41, 0.80, True),   # P29 - W41
        (10, 45, 0.78, True),   # F10 - V45
        (27, 41, 0.77, True),   # I27 - W41
        # Polar / salt-bridge / cation-pi contacts between alpha1 and b4/b5/b1
        (46, 61, 0.87, False),  # R46 - E61 (direct salt bridge)
        (50, 61, 0.84, False),  # R50 - E61 (direct salt bridge)
        (46, 71, 0.85, False),  # R46 - W71 (cation-pi)
        (46, 63, 0.81, True),   # R46 - L63
        (46, 66, 0.76, False),  # R46 - F66
        (4, 61, 0.79, False),   # R4  - E61 (salt bridge)
        (4, 52, 0.75, False),   # R4  - E52 (salt bridge)
        (4, 51, 0.73, False),   # R4  - E51
        (42, 10, 0.75, False),  # E42 - F10
        (42, 66, 0.74, False),  # E42 - F66
        # L33 / V35 / L57 / C44 -> +Z sheet
        (16, 33, 0.84, True),   # V16 - L33
        (27, 33, 0.83, True),   # I27 - L33
        (18, 33, 0.80, True),   # M18 - L33
        (8, 33, 0.80, True),    # V8  - L33
        (10, 33, 0.78, True),   # F10 - L33
        (16, 35, 0.82, True),   # V16 - V35
        (8, 35, 0.81, True),    # V8  - V35
        (10, 35, 0.80, True),   # F10 - V35
        (27, 35, 0.78, True),   # I27 - V35
        (29, 35, 0.74, True),   # P29 - V35
        (18, 57, 0.79, True),   # M18 - L57
        (63, 57, 0.77, True),   # L63 - L57
        (27, 57, 0.75, True),   # I27 - L57
        (5, 57, 0.72, True),    # C5  - L57
        (44, 16, 0.75, True),   # C44 - V16
        (44, 27, 0.73, True),   # C44 - I27
        (44, 8, 0.73, True),    # C44 - V8
    ])

    # 1F. alpha2 (-Z) packing against the massive Row-4/2/6 -Z core
    add_list([
        # Top dead-center anchors
        (72, 119, 0.92, True),  # Y72 - L119
        (62, 119, 0.91, True),  # Y62 - L119
        (96, 116, 0.90, True),  # F96 - L116
        (96, 119, 0.89, True),  # F96 - L119
        (72, 115, 0.89, True),  # Y72 - M115
        (62, 115, 0.88, True),  # Y62 - M115
        (96, 115, 0.87, True),  # F96 - M115
        (108, 116, 0.87, True), # Y108- L116
        (70, 119, 0.86, True),  # V70 - L119
        (72, 116, 0.86, True),  # Y72 - L116
        (98, 119, 0.85, True),  # I98 - L119
        (98, 116, 0.85, True),  # I98 - L116
        (105, 116, 0.85, True), # L105- L116
        (60, 115, 0.85, True),  # V60 - M115
        (7, 119, 0.84, True),   # V7  - L119
        (76, 115, 0.82, True),  # V76 - M115
        (17, 122, 0.83, True),  # W17 - A122
        (7, 122, 0.83, True),   # V7  - A122
        (62, 122, 0.83, True),  # Y62 - A122
        (7, 115, 0.81, True),   # V7  - M115
        (70, 122, 0.81, True),  # V70 - A122
        (70, 123, 0.81, True),  # V70 - T123
        (98, 123, 0.80, True),  # I98 - T123
        (17, 119, 0.80, True),  # W17 - L119
        (76, 116, 0.80, True),  # V76 - L116
        (108, 115, 0.79, True), # Y108- M115
        (108, 119, 0.79, True), # Y108- L119
        (7, 118, 0.79, True),   # V7  - A118
        (17, 118, 0.79, True),  # W17 - A118
        (62, 118, 0.78, True),  # Y62 - A118
        (72, 122, 0.78, True),  # Y72 - A122
        (72, 123, 0.78, True),  # Y72 - T123
        (62, 116, 0.78, True),  # Y62 - L116
        (5, 115, 0.78, True),   # C5  - M115
        (60, 118, 0.76, True),  # V60 - A118
        (62, 123, 0.76, True),  # Y62 - T123
        (28, 122, 0.75, True),  # L28 - A122
        (105, 123, 0.75, True), # L105- T123
        (19, 118, 0.74, True),  # V19 - A118
        (5, 118, 0.73, True),   # C5  - A118
    ])

    # 1G. Secondary-register backups (no-bulge at G64/G107/P9 or 1-res shift)
    add_list([
        (63, 72, 0.75, True),   # L63 - Y72 (if no G64 bulge)
        (95, 108, 0.75, False), # H95 - Y108 (if no G107 bulge)
        (18, 26, 0.74, True),   # M18 - W26 (if b2-b3 shifted by 1)
        (17, 27, 0.74, True),   # W17 - I27 (if b2-b3 shifted by 1)
        (16, 28, 0.73, True),   # V16 - L28 (if b2-b3 shifted by 1)
        (8, 17, 0.72, True),    # V8  - W17 (if no P9 bulge)
        (7, 18, 0.71, True),    # V7  - M18 (if no P9 bulge)
        (76, 98, 0.71, True),   # V76 - I98 (if b5-b6 shifted down)
        (62, 73, 0.70, False),  # Y62 - K73 (if no G64 bulge)
        (78, 96, 0.69, False),  # H78 - F96
        (7, 63, 0.69, True),    # V7  - L63 (if b4 no-bulge)
        (8, 62, 0.69, True),    # V8  - Y62 (if b4 no-bulge)
        (60, 75, 0.67, False),  # V60 - T75
    ])

    # 2. 3D GEOMETRIC MODEL SCORING
    modeled = sorted(ca.keys())
    for idx_a, i in enumerate(modeled):
        if SEQ[i - 1] == "G":
            continue
        for j in modeled[idx_a + 1:]:
            if j - i < 6 or SEQ[j - 1] == "G":
                continue
            d_cb = dist(cb[i], cb[j])
            d_sc = dist(sc[i], sc[j])
            if d_cb > 10.5 and d_sc > 8.5:
                continue
            v_i = unit((cb[i][0] - ca[i][0], cb[i][1] - ca[i][1], cb[i][2] - ca[i][2]))
            v_j = unit((cb[j][0] - ca[j][0], cb[j][1] - ca[j][1], cb[j][2] - ca[j][2]))
            ij = unit((ca[j][0] - ca[i][0], ca[j][1] - ca[i][1], ca[j][2] - ca[i][2]))
            if i in face_map and j in face_map and face_map[i] != face_map[j]:
                continue
            d_eff = 0.45 * d_cb + 0.55 * d_sc
            if d_eff > 8.2:
                continue
            if i in face_map and j in face_map:
                ori = 1.0
            else:
                pointing = dot(v_i, ij) - dot(v_j, ij)
                if pointing < -0.2:
                    continue
                ori = 0.82 + 0.12 * min(1.5, max(0.0, pointing))
            geo = math.exp(-((max(0.0, d_eff - 3.6)) / 3.4) ** 2) * ori
            w = pair_chem_weight(SEQ[i - 1], SEQ[j - 1], buried=True)
            val = 0.72 * geo * (0.84 + 0.16 * w)
            add(i, j, val)

    # 3. SUPPLEMENTAL ACTIVE-SITE / LOOP / CURVED-CRADLE CONTACTS
    add_list([
        (47, 86, 0.67, False),  # R47 - E86 (active-site loop L6 salt bridge)
        (47, 84, 0.65, False),  # R47 - D84
        (47, 81, 0.63, False),  # R47 - D81
        (48, 88, 0.65, False),  # E48 - K88
        (51, 88, 0.66, False),  # E51 - K88
        (52, 88, 0.65, False),  # E52 - K88
        (51, 90, 0.65, False),  # E51 - R90
        (52, 90, 0.64, False),  # E52 - R90
        (48, 73, 0.66, False),  # E48 - K73
        (52, 73, 0.67, False),  # E52 - K73
        (51, 73, 0.64, False),  # E51 - K73
        (71, 87, 0.64, True),   # W71 - V87
        (76, 87, 0.62, True),   # V76 - V87
        (87, 96, 0.65, True),   # V87 - F96
        (87, 98, 0.63, True),   # V87 - I98
        (10, 69, 0.68, True),   # F10 - I69
        (11, 41, 0.65, False),  # H11 - W41
        (11, 42, 0.64, False),  # H11 - E42
        (11, 66, 0.64, False),  # H11 - F66
        (15, 66, 0.61, False),  # E15 - F66
        (41, 69, 0.69, True),   # W41 - I69
        (41, 71, 0.70, True),   # W41 - W71
        (45, 71, 0.68, True),   # V45 - W71
        (49, 71, 0.66, True),   # A49 - W71
        (55, 71, 0.67, True),   # F55 - W71
        (3, 19, 0.62, True),    # M3  - V19
        (3, 60, 0.63, True),    # M3  - V60
        (3, 57, 0.61, True),    # M3  - L57
        (105, 119, 0.69, True), # L105 - L119
        (105, 115, 0.67, True), # L105 - M115
        (98, 115, 0.68, True),  # I98  - M115
        (70, 115, 0.67, True),  # V70  - M115
        (19, 115, 0.65, True),  # V19  - M115
        (17, 115, 0.66, True),  # W17  - M115
        (19, 119, 0.68, True),  # V19  - L119
        (5, 119, 0.67, True),   # C5   - L119
        (60, 119, 0.70, True),  # V60  - L119
        (28, 119, 0.64, True),  # L28  - L119
        (17, 123, 0.64, True),  # W17  - T123
        (7, 123, 0.63, True),   # V7   - T123
        (60, 122, 0.64, True),  # V60  - A122
        (96, 122, 0.65, True),  # F96  - A122
        (96, 123, 0.64, True),  # F96  - T123
        (104, 116, 0.62, True), # Y104 - L116
        (108, 114, 0.63, True), # Y108 - A114
        (76, 119, 0.67, True),  # V76  - L119
        (76, 114, 0.61, True),  # V76  - A114
        (78, 115, 0.62, False), # H78  - M115
        (78, 116, 0.63, False), # H78  - L116
        (17, 62, 0.67, True),   # W17 - Y62
        (7, 72, 0.67, True),    # V7  - Y72
        (62, 96, 0.68, True),   # Y62 - F96
        (72, 108, 0.67, True),  # Y72 - Y108
        (70, 105, 0.67, True),  # V70 - L105
        (8, 71, 0.66, True),    # V8  - W71
        (16, 63, 0.66, True),   # V16 - L63
        (18, 63, 0.64, True),   # M18 - L63
        (26, 5, 0.64, True),    # W26 - C5
        (28, 7, 0.66, True),    # L28 - V7
        (19, 60, 0.65, True),   # V19 - V60
    ])

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    assert len(ranked) >= N_OUT, f"Only generated {len(ranked)} pairs, need {N_OUT}"
    return ranked[:N_OUT]


def main():
    out_dir = "protein_417273"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "protein_417273_contacts.txt")

    ranked = score_pairs()

    max_s = ranked[0][1]
    min_s = ranked[-1][1]
    with open(out_path, "w") as fh:
        for (i, j), s in ranked:
            norm = 0.15 + 0.84 * (s - min_s) / (max_s - min_s) if max_s > min_s else 0.5
            fh.write(f"{i} {j} {norm:.4f}\n")

    print(f"Wrote {len(ranked)} contacts to {out_path}")
    print("\n--- TOP 65 CONTACTS (L/5=25, L/2=63) ---")
    for idx, ((i, j), s) in enumerate(ranked[:65], 1):
        norm = 0.15 + 0.84 * (s - min_s) / (max_s - min_s)
        print(f"{idx:3d}: {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]}  |d|={j-i:2d}  score={norm:.4f}")

    polar_set = set("KRHDEQNST")
    p25 = sum(1 for (i, j), _ in ranked[:25] if SEQ[i-1] in polar_set or SEQ[j-1] in polar_set)
    p63 = sum(1 for (i, j), _ in ranked[:63] if SEQ[i-1] in polar_set or SEQ[j-1] in polar_set)
    p126 = sum(1 for (i, j), _ in ranked[:126] if SEQ[i-1] in polar_set or SEQ[j-1] in polar_set)
    lr25 = sum(1 for (i, j), _ in ranked[:25] if j - i >= 24)
    lr63 = sum(1 for (i, j), _ in ranked[:63] if j - i >= 24)
    lr126 = sum(1 for (i, j), _ in ranked[:126] if j - i >= 24)
    print(f"\nPolar/charged involved: top25={p25}/25, top63={p63}/63, top126={p126}/126")
    print(f"Long-range (|i-j|>=24): top25={lr25}/25, top63={lr63}/63, top126={lr126}/126")


if __name__ == "__main__":
    main()
