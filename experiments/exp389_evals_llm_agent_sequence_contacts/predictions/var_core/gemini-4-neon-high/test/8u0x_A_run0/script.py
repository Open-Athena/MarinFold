#!/usr/bin/env python3
"""
Ab initio side-chain contact prediction for protein_731470 (L = 186).

Method:
  1. Sequence-based secondary structure and burial analysis (hydropathy,
     alpha/beta hydrophobic moments at 100 deg and 180 deg, Pro/Gly turn
     landmarks, regional hydrophobicity balance).
  2. Three-layer beta-beta-alpha sandwich topology inferred from burial
     balance (3-52: 38% strict hyd, amphipathic sheet; 53-107: 54.5% strict
     hyd, central buried sheet; 108-186: 40.5% strict hyd, outer helices +
     edge/buried strands):
       - Sheet 1 (outer amphipathic beta-sheet, z = +9.0 A):
           b1 (5-15) UP -- b2 (23-28) DOWN -- b3 (36-42) UP
       - Sheet 2 (central deeply buried beta-sheet, z = 0.0 A):
           b11 (171-176) UP -- b4 (53-59) DOWN -- b5 (65-70) UP --
           b6 (74-78) DOWN -- b7 (85-90) UP -- b8 (102-107) UP --
           b9 (128-135) DOWN
       - Layer C (outer amphipathic alpha-helices on Face 2 of Sheet 2,
         z ~ -9.5 A):
           a1 (108-118), a2 (119-127), a3' (136-143), a3 (145-157),
           a4 (177-186), plus crossover 91-101 and loop anchors 14-20, 164-167.
  3. Coarse 3D coordinate model for C_beta distance and side-chain facing
     verification, combined with physicochemical scoring (side-chain size,
     hydrophobic packing, salt bridges, cross-strand polar pairs, Cys-Cys
     proximity) and greedy steric degree regularization so no single residue
     accumulates an unphysical number of tight side-chain contacts.
  4. Output scores are heuristic ranks, not calibrated probabilities.
"""

import math
import os

SEQ = (
    "GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLD"
    "DSLPFCSIVVPSKLFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQ"
    "EMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQ"
    "KLSALK"
)
L = len(SEQ)
N_OUT = 353

HYD_CORE = set("ILVFMCWY")
AROM = set("FYW")
POS = set("KRH")
NEG = set("DE")
POLAR = set("STNQHKRDE")

# Mild side-chain size factor (Gly excluded; Ala/Ser/Thr slightly lower)
SC_SIZE = {
    "W": 1.06, "F": 1.05, "Y": 1.04, "R": 1.03, "L": 1.03, "I": 1.03,
    "M": 1.01, "K": 1.01, "V": 1.00, "Q": 0.99, "E": 0.99, "H": 0.99,
    "C": 0.99, "D": 0.96, "N": 0.96, "P": 0.88, "T": 0.90, "S": 0.87,
    "A": 0.85, "G": 0.00,
}

# Soft steric capacity (number of tight contacts before diminishing returns)
STERIC_CAP = {
    "W": 4, "F": 4, "Y": 4, "L": 4, "I": 4, "V": 3, "M": 3, "C": 3,
    "R": 3, "K": 3, "E": 3, "Q": 3, "H": 3, "D": 2, "N": 2, "P": 2,
    "T": 2, "S": 2, "A": 2, "G": 0,
}

HV = {
    "I": 1.0, "L": 1.0, "V": 1.0, "F": 1.0, "M": 0.9, "C": 0.8, "W": 0.9,
    "Y": 0.6, "A": 0.4, "T": 0.0, "S": -0.1, "G": -0.2, "P": -0.2,
    "H": -0.3, "N": -0.8, "Q": -0.8, "D": -1.0, "E": -1.0, "K": -1.0,
    "R": -1.0,
}


def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vscale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vnorm(a):
    return math.sqrt(vdot(a, a))


def vunit(a):
    n = vnorm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 0.0)


def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def build_3d_model():
    coords = {}

    def add_strand(name, layer, s, e, x0, y0, z0, direction, first_cb_z, twist_deg=0.0):
        rad = math.radians(twist_deg)
        ct, st = math.cos(rad), math.sin(rad)
        for k, r in enumerate(range(s, e + 1)):
            lx = x0
            ly = y0 + direction * k * 3.3
            x = lx * ct - ly * st
            y = lx * st + ly * ct
            cb_dir = first_cb_z if (k % 2 == 0) else -first_cb_z
            ca = (x, y, z0 + 0.4 * cb_dir)
            cb = (x, y, z0 + 1.9 * cb_dir)
            coords[r] = (ca, cb, name, layer)

    def add_helix(name, layer, s, e, p_start, p_end, hyd_target_vec):
        axis = vunit(vsub(p_end, p_start))
        proj = vsub(hyd_target_vec, vscale(axis, vdot(hyd_target_vec, axis)))
        u = vunit(proj)
        v = vcross(axis, u)
        n = e - s + 1
        sx = sum(HV[SEQ[s - 1 + k]] * math.cos(math.radians(100 * k)) for k in range(n))
        sy = sum(HV[SEQ[s - 1 + k]] * math.sin(math.radians(100 * k)) for k in range(n))
        ang_hyd = math.atan2(sy, sx)
        for k, r in enumerate(range(s, e + 1)):
            t = k / max(1, n - 1)
            center = vadd(vscale(p_start, 1.0 - t), vscale(p_end, t))
            ang = math.radians(100 * k) - ang_hyd
            radial = vadd(vscale(u, math.cos(ang)), vscale(v, math.sin(ang)))
            ca = vadd(center, vscale(radial, 2.3))
            cb = vadd(center, vscale(radial, 3.8))
            coords[r] = (ca, cb, name, layer)

    # Sheet 2 (central buried sheet, z = 0)
    add_strand("b11", "S2", 171, 176, -12.0, -9.9, 0.0, +1, +1)
    add_strand("b4",  "S2",  53,  59,  -7.2, +9.9, 0.0, -1, +1)
    add_strand("b5",  "S2",  65,  70,  -2.4, -6.6, 0.0, +1, -1)
    add_strand("b6",  "S2",  74,  78,  +2.4, +6.6, 0.0, -1, -1)
    add_strand("b7",  "S2",  85,  90,  +7.2, -6.6, 0.0, +1, -1)
    add_strand("b8",  "S2", 102, 107, +12.0, -6.6, 0.0, +1, -1)
    add_strand("b9",  "S2", 128, 135, +16.8, +9.9, 1.2, -1, +1)

    # Sheet 1 (outer amphipathic sheet, z = +9.0, -24 deg twist)
    add_strand("b3",  "S1",  36,  42,  -5.0, -9.9, 9.0, +1, -1, twist_deg=-24.0)
    add_strand("b2",  "S1",  23,  28,  -0.2, +6.6, 9.0, -1, +1, twist_deg=-24.0)
    add_strand("b1",  "S1",   5,  12,  +4.6, -16.5, 9.0, +1, -1, twist_deg=-24.0)

    # Layer C helices (Face 2 of Sheet 2, z ~ -9.5)
    add_helix("a1",  "C", 108, 118, (+10.5, +7.0, -6.5), (+7.5, -7.5, -9.5), (0.0, 0.0, +1.0))
    add_helix("a2",  "C", 119, 127, (+9.5, -6.5, -9.5), (+14.5, +6.5, -2.5), (-0.3, 0.0, +1.0))
    add_helix("a3p", "C", 136, 143, (+14.0, -9.5, -3.5), (+7.5, +3.5, -9.5), (-0.4, 0.0, +1.0))
    add_helix("a3",  "C", 145, 157, (+3.0, +7.5, -9.5), (-5.5, -8.5, -9.5), (0.0, 0.0, +1.0))
    add_helix("a4",  "C", 177, 186, (-11.0, +6.0, -6.0), (-10.5, -7.5, -9.5), (+0.2, 0.0, +1.0))

    return coords


def chem_compat(a, b, context):
    """Balanced side-chain compatibility across core, solvent, and mixed contexts."""
    size_f = 0.5 * (SC_SIZE[a] + SC_SIZE[b])
    if context == "core":
        if a in HYD_CORE and b in HYD_CORE:
            base = 1.00
            if a == "C" and b == "C":
                base = 1.08
            elif a in AROM or b in AROM:
                base = 1.02
            return base * size_f
        if (a in HYD_CORE and b in "ASTH") or (b in HYD_CORE and a in "ASTH"):
            return 0.80 * size_f
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return 0.85 * size_f
        if (a in HYD_CORE and b == "P") or (b in HYD_CORE and a == "P"):
            return 0.70 * size_f
        return 0.45 * size_f
    elif context == "solvent":
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return 1.08 * size_f  # salt bridge
        if (a in POS and b in POS) or (a in NEG and b in NEG):
            return 0.20 * size_f  # same-charge repulsion
        if a in POLAR and b in POLAR:
            return 1.00 * size_f  # direct polar H-bond
        if (a in POLAR and b == "Y") or (b in POLAR and a == "Y"):
            return 1.02 * size_f  # Tyr OH H-bond on solvent face
        if a == "Y" and b == "Y":
            return 0.96 * size_f
        return 0.50 * size_f
    else:  # mixed (groove / turn / amphipathic edge)
        if a in HYD_CORE and b in HYD_CORE:
            return 0.98 * size_f
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return 1.06 * size_f
        if (a in POS and b in POS) or (a in NEG and b in NEG):
            return 0.22 * size_f
        if a in POLAR and b in POLAR:
            return 0.95 * size_f
        if (a in POLAR and b == "Y") or (b in POLAR and a == "Y"):
            return 0.95 * size_f
        if (a in HYD_CORE and b in "STHQNKRC") or (b in HYD_CORE and a in "STHQNKRC"):
            return 0.82 * size_f
        return 0.55 * size_f


def main():
    coords = build_3d_model()
    raw_scores = {}

    def add_pair(i, j, sc):
        if i > j:
            i, j = j, i
        if i < 3 or j > L or (j - i) < 6:
            return
        a, b = SEQ[i - 1], SEQ[j - 1]
        if a == "G" or b == "G":
            return
        sc_adj = sc + 0.001 * (SC_SIZE[a] + SC_SIZE[b])
        if (i, j) not in raw_scores or sc_adj > raw_scores[(i, j)]:
            raw_scores[(i, j)] = sc_adj

    # =========================================================================
    # 1. DIRECT BETA-HAIRPIN CROSS-STRAND PAIRS (highest structural certainty)
    # =========================================================================
    # b5 (65-70) <-> b6 (74-78): 3-res turn P71-S72-K73 (S=143 primary)
    for i, j, ctx, base in [
        (68, 75, "core",  0.97),  # I68-F75
        (66, 77, "core",  0.96),  # C66-F77
        (65, 78, "core",  0.94),  # F65-M78
        (69, 75, "core",  0.80),  # V69-F75 (S=144)
        (68, 77, "core",  0.76),  # I68-F77 (diag)
        (66, 75, "core",  0.76),  # C66-F75 (diag)
        (66, 78, "core",  0.75),  # C66-M78 (S=144)
        (67, 77, "mixed", 0.70),  # S67-F77
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # b2 (23-28) <-> b3 (36-42): turn GDKKAEC (S=64)
    for i, j, ctx, base in [
        (23, 41, "solvent", 0.97),  # D23-R41 SALT BRIDGE
        (24, 40, "core",    0.96),  # I24-I40
        (28, 36, "core",    0.95),  # Y28-L36
        (27, 37, "solvent", 0.94),  # E27-Y37 polar H-bond
        (25, 39, "solvent", 0.94),  # Y25-T39 polar H-bond
        (26, 40, "core",    0.84),  # L26-I40 (diag over G38)
        (26, 36, "core",    0.83),  # L26-L36 (diag over G38)
        (24, 42, "core",    0.78),  # I24-L42 (diag)
        (28, 35, "core",    0.77),  # Y28-C35 (turn base)
        (25, 41, "solvent", 0.75),  # Y25-R41
        (25, 37, "solvent", 0.74),  # Y25-Y37
        (27, 39, "solvent", 0.72),  # E27-T39
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # b4 (53-59) <-> b5 (65-70): 5-res turn DDSLP (S=123 primary, S=124 alt)
    for i, j, ctx, base in [
        (57, 66, "core",    0.96),  # C57-C66 (core / potential disulfide)
        (55, 68, "core",    0.95),  # V55-I68
        (54, 69, "core",    0.93),  # I54-V69
        (58, 65, "core",    0.93),  # V58-F65
        (56, 67, "solvent", 0.94),  # H56-S67 polar cross-strand
        (59, 65, "core",    0.81),  # L59-F65 (S=124 / turn base)
        (57, 68, "core",    0.77),  # C57-I68 (diag)
        (55, 66, "core",    0.77),  # V55-C66 (diag)
        (58, 66, "core",    0.76),  # V58-C66 (S=124)
        (54, 70, "core",    0.73),  # I54-V70
        (55, 69, "core",    0.73),  # V55-V69
        (53, 70, "mixed",   0.71),  # K53-V70
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # b1 (5-15) <-> b2 (23-28): S=35 primary, S=33 close diagonal
    for i, j, ctx, base in [
        ( 9, 26, "core",    0.95),  # F9-L26
        ( 7, 28, "core",    0.94),  # L7-Y28
        (11, 24, "core",    0.93),  # L11-I24
        ( 8, 27, "solvent", 0.94),  # T8-E27 polar
        (10, 25, "solvent", 0.93),  # S10-Y25 polar
        (12, 23, "solvent", 0.91),  # S12-D23 polar
        ( 9, 24, "core",    0.78),  # F9-I24 (S=33 / diag)
        ( 7, 26, "core",    0.78),  # L7-L26 (S=33 / diag)
        ( 8, 25, "solvent", 0.76),  # T8-Y25 (S=33 / diag)
        (10, 23, "solvent", 0.75),  # S10-D23 (S=33 / diag)
        ( 6, 27, "solvent", 0.74),  # S6-E27 (S=33)
        ( 5, 28, "core",    0.73),  # A5-Y28 (S=33)
        (11, 26, "core",    0.74),  # L11-L26
        ( 9, 28, "core",    0.73),  # F9-Y28
        (14, 20, "core",    0.72),  # I14-I20 (loop tip)
        (14, 24, "core",    0.71),  # I14-I24
        (15, 24, "core",    0.70),  # Y15-I24
        (18, 24, "core",    0.69),  # C18-I24
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # b6 (74-78) <-> b7 (85-90): 6-res turn PTQPTM (S=163 primary, S=164 alt)
    for i, j, ctx, base in [
        (77, 86, "core",    0.93),  # F77-F86
        (75, 88, "core",    0.93),  # F75-Y88
        (74, 89, "core",    0.92),  # L74-F89
        (73, 90, "solvent", 0.82),  # K73-E90 turn-to-end salt bridge
        (75, 86, "core",    0.77),  # F75-F86 (diag)
        (77, 88, "core",    0.77),  # F77-Y88 (diag)
        (75, 89, "core",    0.75),  # F75-F89 (S=164)
        (77, 87, "core",    0.75),  # F77-C87 (S=164)
        (78, 86, "core",    0.75),  # M78-F86 (S=164)
        (74, 87, "core",    0.72),  # L74-C87
        (78, 85, "mixed",   0.70),  # M78-D85
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # b7 (85-90) <-> b8 (102-107): parallel primary via 91-101 crossover
    for i, j, ctx, base in [
        (88, 105, "core",    0.88),  # Y88-F105 (para)
        (89, 106, "core",    0.87),  # F89-L106 (para)
        (86, 103, "core",    0.87),  # F86-V103 (para)
        (87, 104, "mixed",   0.85),  # C87-T104 (para & anti!)
        (85, 102, "solvent", 0.83),  # D85-S102 (para)
        (86, 105, "core",    0.76),  # F86-F105 (diag / anti)
        (88, 103, "core",    0.76),  # Y88-V103 (diag / anti)
        (87, 106, "core",    0.72),  # C87-L106
        (86, 107, "core",    0.69),  # F86-I107 (anti alt)
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # =========================================================================
    # 2. ZERO-LINKER BETA->ALPHA & LOCAL C-TERMINAL MOTIFS
    # =========================================================================
    # b8 (102-107) -> a1 (108-118)
    for i, j, ctx, base in [
        (105, 111, "core",  0.91),  # F105-L111
        (106, 112, "core",  0.90),  # L106-Y112
        (105, 115, "core",  0.88),  # F105-L115
        (103, 115, "core",  0.88),  # V103-L115
        (103, 116, "core",  0.85),  # V103-M116
        (104, 111, "mixed", 0.84),  # T104-L111
        (105, 112, "core",  0.82),  # F105-Y112
        (106, 115, "core",  0.80),  # L106-L115
        (103, 118, "core",  0.79),  # V103-L118
        (107, 115, "core",  0.76),  # I107-L115
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # b11 (171-176) -> a4 (177-186)
    for i, j, ctx, base in [
        (174, 182, "core",  0.92),  # L174-L182
        (173, 182, "core",  0.90),  # I173-L182
        (172, 185, "core",  0.89),  # L172-L185
        (175, 182, "core",  0.86),  # V175-L182
        (174, 185, "core",  0.86),  # L174-L185
        (172, 182, "core",  0.83),  # L172-L182
        (173, 185, "core",  0.80),  # I173-L185
        (174, 184, "core",  0.76),  # L174-A184
        (175, 181, "mixed", 0.73),  # V175-K181
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # a1 <-> a2 across L118-P119 bend
    for i, j, ctx, base in [
        (114, 121, "solvent", 0.89),  # K114-E121 salt bridge
        (115, 122, "core",    0.86),  # L115-M122
        (116, 122, "core",    0.84),  # M116-M122
        (118, 125, "core",    0.82),  # L118-I125
        (111, 127, "core",    0.81),  # L111-F127
        (115, 125, "core",    0.79),  # L115-I125
        (112, 127, "core",    0.77),  # Y112-F127
        (110, 126, "solvent", 0.77),  # Q110-Q126
        (114, 120, "solvent", 0.75),  # K114-Q120
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # b9 (128-135) <-> a3'/b10 (137-143)
    for i, j, ctx, base in [
        (131, 138, "solvent", 0.91),  # K131-E138 SALT BRIDGE
        (128, 141, "core",    0.86),  # L128-V141
        (130, 140, "core",    0.86),  # Y130-V140
        (132, 140, "core",    0.83),  # Y132-V140
        (130, 139, "solvent", 0.83),  # Y130-T139
        (129, 138, "solvent", 0.79),  # H129-E138
        (130, 137, "core",    0.76),  # Y130-M137
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # a3' <-> a3 across S143-R144-D145
    for i, j, ctx, base in [
        (140, 146, "core",    0.84),  # V140-I146
        (140, 147, "core",    0.83),  # V140-L147
        (141, 147, "core",    0.82),  # V141-L147
        (138, 144, "solvent", 0.83),  # E138-R144 salt bridge
        (140, 151, "core",    0.78),  # V140-L151
        (137, 151, "core",    0.77),  # M137-L151
        (137, 154, "core",    0.76),  # M137-I154
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # Crossover 91-101 & loop anchor 164-170 (moderate local weights)
    for i, j, ctx, base in [
        ( 97, 105, "core",    0.79), ( 99, 105, "core",    0.78),
        ( 96, 106, "core",    0.78), (100, 106, "core",    0.77),
        ( 86,  92, "core",    0.75), ( 88,  96, "core",    0.75),
        ( 99, 115, "core",    0.76), ( 96, 112, "core",    0.75),
        ( 93, 111, "core",    0.74), (100, 118, "core",    0.74),
        ( 94, 114, "solvent", 0.77), (101, 114, "solvent", 0.76),
        (165, 174, "core",    0.79), (167, 173, "core",    0.80),
        (164, 175, "core",    0.78), (155, 164, "core",    0.77),
        (154, 167, "core",    0.77), (169, 181, "solvent", 0.82),
        (166, 181, "solvent", 0.80), (167, 182, "core",    0.76),
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # =========================================================================
    # 3. LONG-RANGE SHEET 2 EXTENSIONS (b8<->b9 and b4<->b11) -- HIGH CONFIDENCE
    # =========================================================================
    for i, j, ctx, base in [
        # b8 (102-107) <-> b9 (128-135) antiparallel
        (105, 130, "core",    0.92),  # F105-Y130 (LR=25)
        (103, 132, "core",    0.91),  # V103-Y132 (LR=29)
        (104, 131, "solvent", 0.90),  # T104-K131 polar (LR=27)
        (102, 133, "solvent", 0.88),  # S102-N133 polar (LR=31)
        (106, 129, "mixed",   0.85),  # L106-H129 (MR=23)
        (103, 134, "core",    0.84),  # V103-I134 (LR=31)
        (105, 132, "core",    0.82),  # F105-Y132 (LR=27)
        (107, 128, "core",    0.84),  # I107-L128 (MR=21)
        (103, 130, "core",    0.79),  # V103-Y130 (LR=27)
        # b4 (53-59) <-> b11 (171-176) antiparallel (ALL LR > 110!)
        ( 55, 175, "core",    0.92),  # V55-V175
        ( 57, 173, "core",    0.92),  # C57-I173
        ( 58, 172, "core",    0.91),  # V58-L172
        ( 56, 174, "mixed",   0.88),  # H56-L174
        ( 54, 176, "mixed",   0.85),  # I54-N176
        ( 59, 171, "mixed",   0.84),  # L59-Q171
        ( 53, 177, "solvent", 0.82),  # K53-D177 SALT BRIDGE
        ( 53, 179, "solvent", 0.80),  # K53-E179 SALT BRIDGE
        ( 55, 173, "core",    0.83),  # V55-I173 (diag)
        ( 57, 175, "core",    0.83),  # C57-V175 (diag)
        ( 58, 174, "core",    0.82),  # V58-L174 (diag)
        ( 59, 173, "core",    0.80),  # L59-I173
    ]:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # =========================================================================
    # 4. LONG-RANGE SHEET 1 <-> SHEET 2 BETA-SANDWICH CORE (HIGH CONFIDENCE)
    # =========================================================================
    s1_s2_core = [
        # b3 <-> b4/b5 (hinge-anchored)
        (40, 55, 0.90), (42, 55, 0.89), (40, 57, 0.88), (36, 57, 0.89),
        (40, 68, 0.92), (36, 66, 0.91), (42, 68, 0.87), (36, 68, 0.84),
        (40, 66, 0.84), (35, 57, 0.82), (35, 66, 0.84), (42, 54, 0.82),
        # b2 <-> b5/b6/b7 (central sandwich core!)
        (26, 75, 0.94), (26, 68, 0.94), (26, 77, 0.92), (24, 68, 0.93),
        (24, 75, 0.93), (28, 66, 0.92), (28, 77, 0.92), (26, 66, 0.89),
        (24, 55, 0.87), (28, 57, 0.86), (26, 88, 0.85), (24, 88, 0.84),
        (28, 86, 0.83), (26, 86, 0.83),
        # b1 <-> b6/b7/b8 (right side of sandwich core!)
        ( 9, 75, 0.93), ( 9, 77, 0.92), ( 9, 86, 0.93), ( 9, 88, 0.92),
        ( 7, 77, 0.91), ( 7, 86, 0.92), (11, 75, 0.91), (11, 88, 0.92),
        (11, 105, 0.90), ( 9, 105, 0.90), ( 7, 103, 0.89), ( 9, 103, 0.87),
        (11, 103, 0.84), ( 7, 88, 0.84), ( 5, 86, 0.82), ( 5, 77, 0.81),
        (14, 88, 0.85), (14, 105, 0.85), (15, 88, 0.84), (15, 75, 0.84),
        (15, 105, 0.82), (20, 68, 0.84), (20, 75, 0.84), (18, 66, 0.82),
        (18, 57, 0.81), (18, 77, 0.80),
        # b3 <-> b11 (left edge of sandwich)
        (36, 173, 0.83), (40, 175, 0.84), (42, 175, 0.82), (36, 175, 0.80),
        (40, 173, 0.81), (28, 173, 0.78),
    ]
    for i, j, base in s1_s2_core:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], "core"))

    # =========================================================================
    # 5. LONG-RANGE SHEET 2 (FACE 2) <-> LAYER C HELICES & HELIX-HELIX PACKING
    # =========================================================================
    s2_c_and_cc = [
        # b6/b7 <-> a1
        (89, 111, "core",  0.86), (89, 112, "core",  0.85),
        (87, 112, "core",  0.87), (87, 115, "core",  0.87),
        (85, 115, "mixed", 0.82), (86, 115, "core",  0.85),
        (88, 112, "core",  0.84), (78, 118, "core",  0.86),
        (74, 111, "core",  0.84), (78, 115, "core",  0.83),
        (77, 118, "core",  0.82), (87, 111, "core",  0.82),
        # b6/b7/b8 <-> a2 & a3'
        (78, 122, "core",  0.84), (85, 122, "mixed", 0.80),
        (87, 125, "core",  0.83), (89, 127, "core",  0.83),
        (102, 122, "mixed", 0.82), (104, 125, "mixed", 0.82),
        (106, 127, "core", 0.82), (104, 141, "mixed", 0.84),
        (87, 140, "core",  0.84), (89, 141, "core",  0.83),
        (102, 137, "mixed", 0.80), (104, 140, "mixed", 0.82),
        (85, 140, "mixed", 0.80),
        # b4/b5/b6 <-> a3 (central helix on Face 2!)
        (74, 147, "core",  0.90), (74, 151, "core",  0.88),
        (69, 147, "core",  0.89), (69, 151, "core",  0.89),
        (67, 151, "mixed", 0.86), (65, 154, "core",  0.90),
        (65, 155, "core",  0.89), (66, 154, "core",  0.86),
        (68, 151, "core",  0.86), (78, 155, "core",  0.87),
        (78, 154, "core",  0.86), (58, 155, "core",  0.88),
        (58, 154, "core",  0.86), (54, 146, "core",  0.88),
        (54, 147, "core",  0.88), (57, 152, "core",  0.86),
        (56, 151, "mixed", 0.84), (56, 152, "mixed", 0.82),
        (65, 157, "core",  0.84), (59, 155, "core",  0.84),
        (74, 146, "core",  0.85), (69, 146, "core",  0.84),
        (75, 151, "core",  0.82), (55, 147, "core",  0.82),
        # b4/b5 <-> a4
        (54, 182, "core",  0.88), (58, 185, "core",  0.89),
        (59, 185, "core",  0.87), (55, 182, "core",  0.85),
        (58, 182, "core",  0.86), (56, 181, "mixed", 0.84),
        (54, 178, "mixed", 0.82), (65, 185, "core",  0.83),
        (56, 182, "mixed", 0.82), (59, 182, "core",  0.82),
        # Layer C helix-helix packing (a1-a3, a2-a3, a3-a4, a1-a3')
        (111, 146, "core", 0.88), (111, 147, "core", 0.88),
        (112, 147, "core", 0.87), (115, 151, "core", 0.89),
        (116, 151, "core", 0.87), (115, 154, "core", 0.87),
        (118, 155, "core", 0.87), (118, 154, "core", 0.85),
        (112, 151, "core", 0.84), (116, 154, "core", 0.84),
        (122, 154, "core", 0.85), (122, 151, "core", 0.84),
        (125, 147, "core", 0.84), (125, 151, "core", 0.84),
        (127, 146, "core", 0.83), (127, 147, "core", 0.83),
        (111, 141, "core", 0.84), (112, 140, "core", 0.83),
        (115, 140, "core", 0.83), (115, 137, "core", 0.82),
        (146, 182, "core", 0.86), (147, 182, "core", 0.87),
        (151, 182, "core", 0.88), (151, 185, "core", 0.88),
        (154, 185, "core", 0.88), (155, 185, "core", 0.88),
        (152, 182, "core", 0.85), (154, 182, "core", 0.84),
        (157, 185, "core", 0.84), (147, 185, "core", 0.82),
    ]
    for i, j, ctx, base in s2_c_and_cc:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # =========================================================================
    # 6. LONG-RANGE & SURFACE POLAR / SALT-BRIDGE CONTACTS (~1/3 polar target)
    #    (Lower tier than direct cross-strand hairpin pairs so they populate
    #     Top L/2 and Top L without displacing rock-solid hairpin ladders)
    # =========================================================================
    polar_pairs = [
        (109, 144, "solvent", 0.82),  # E109-R144 salt bridge (top a1-a3)
        (144, 179, "solvent", 0.81),  # R144-E179 salt bridge (top a3-a4)
        (144, 177, "solvent", 0.80),  # R144-D177 salt bridge
        ( 31,  60, "solvent", 0.81),  # K31-D60 salt bridge (bottom turns)
        ( 32,  61, "solvent", 0.80),  # K32-D61 salt bridge
        (114, 145, "solvent", 0.81),  # K114-D145 salt bridge (a1-a3)
        (117, 144, "solvent", 0.79),  # D117-R144 salt bridge
        (121, 142, "solvent", 0.80),  # E121-H142 polar/salt bridge
        (120, 142, "solvent", 0.80),  # Q120-H142 H-bond
        (123, 153, "solvent", 0.80),  # Q123-Q153 H-bond (a2-a3)
        (126, 156, "solvent", 0.79),  # Q126-N156 H-bond (a2-a3)
        (145, 181, "solvent", 0.81),  # D145-K181 salt bridge (a3-a4)
        (153, 180, "solvent", 0.79),  # Q153-Q180 H-bond (a3-a4)
        (153, 181, "solvent", 0.79),  # Q153-K181 H-bond
        (156, 186, "solvent", 0.78),  # N156-K186 H-bond
        (117, 156, "solvent", 0.79),  # D117-N156 H-bond (a1-a3)
        (113, 148, "solvent", 0.78),  # S113-T148 H-bond (a1-a3)
        (110, 145, "solvent", 0.78),  # Q110-D145 H-bond
        (108, 144, "solvent", 0.78),  # N108-R144 H-bond
        (109, 142, "solvent", 0.79),  # E109-H142 salt bridge
        ( 41,  60, "solvent", 0.78),  # R41-D60 salt bridge
        ( 44,  53, "solvent", 0.77),  # Q44-K53 (loop L3)
        ( 45,  56, "solvent", 0.78),  # Y45-H56 (loop L3 -> b4)
        ( 53, 145, "solvent", 0.80),  # K53-D145 salt bridge (top b4-a3)
        ( 60, 186, "solvent", 0.79),  # D60-K186 salt bridge (bottom b4-a4)
        ( 61, 186, "solvent", 0.78),  # D61-K186 salt bridge
        ( 73, 109, "solvent", 0.80),  # K73-E109 salt bridge (top b5/b6-a1)
        ( 85, 114, "solvent", 0.79),  # D85-K114 salt bridge (bottom b7-a1)
        ( 90, 108, "solvent", 0.77),  # E90-N108
        ( 90, 131, "solvent", 0.79),  # E90-K131 salt bridge (top b7-b9)
        ( 34,  53, "solvent", 0.78),  # E34-K53
        ( 22,  60, "solvent", 0.77),  # R22-D60
        ( 23,  53, "solvent", 0.77),  # D23-K53
        (121, 181, "solvent", 0.75),  # E121-K181
        (133, 138, "solvent", 0.78),  # N133-E138
        (135, 142, "solvent", 0.76),  # N135-H142
        (129, 144, "solvent", 0.75),  # H129-R144
        ( 56, 148, "solvent", 0.77),  # H56-T148
        ( 56, 153, "solvent", 0.77),  # H56-Q153
        ( 67, 149, "solvent", 0.75),  # S67-S149
        ( 67, 153, "solvent", 0.76),  # S67-Q153
        (104, 142, "solvent", 0.76),  # T104-H142
        (102, 120, "solvent", 0.76),  # S102-Q120
        ( 49,  57, "core",    0.77),  # C49-C57
        ( 49,  66, "core",    0.74),  # C49-C66
    ]
    for i, j, ctx, base in polar_pairs:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # =========================================================================
    # 7. COARSE 3D GEOMETRIC FILL (strictly facing inter-layer contacts <= 8.2 A)
    # =========================================================================
    rlist = sorted(coords.keys())
    for idx1, i in enumerate(rlist):
        a = SEQ[i - 1]
        if a == "G":
            continue
        ca1, cb1, s1, lay1 = coords[i]
        u1 = vunit(vsub(cb1, ca1))
        for j in rlist[idx1 + 1:]:
            if j - i < 6:
                continue
            b = SEQ[j - 1]
            if b == "G":
                continue
            ca2, cb2, s2, lay2 = coords[j]
            if s1 == s2:
                continue
            if lay1 == lay2 and lay1 in ("S1", "S2"):
                continue
            dcb = vnorm(vsub(cb1, cb2))
            if dcb > 8.2:
                continue
            u2 = vunit(vsub(cb2, ca2))
            vec12 = vunit(vsub(cb2, cb1))
            f1 = vdot(u1, vec12)
            f2 = vdot(u2, vscale(vec12, -1.0))
            if f1 < -0.05 or f2 < -0.05 or (f1 + f2) < 0.30:
                continue
            dist_f = math.exp(-max(0.0, dcb - 5.0) / 3.8)
            face_f = 0.75 + 0.25 * min(1.0, 0.5 * (f1 + f2))
            if {lay1, lay2} == {"S1", "S2"}:
                tier = 0.85
                ctx = "core"
            elif {lay1, lay2} == {"S2", "C"}:
                tier = 0.81
                ctx = "mixed" if (a in POLAR or b in POLAR) else "core"
            else:
                tier = 0.79
                ctx = "solvent" if (a in POLAR and b in POLAR) else ("core" if (a in HYD_CORE and b in HYD_CORE) else "mixed")
            add_pair(i, j, tier * dist_f * face_f * chem_compat(a, b, ctx))

    # =========================================================================
    # 8. ALTERNATIVE TOPOLOGY CONTACTS (lower weight -> fills ranks ~180-353)
    # =========================================================================
    alt_pairs = [
        # Alt 1: b8 (102-107) <-> b11 (171-176) parallel / antiparallel
        (105, 173, "core",    0.76), (106, 174, "core",    0.76),
        (107, 175, "core",    0.75), (104, 172, "mixed",   0.74),
        (105, 172, "core",    0.74), (106, 173, "core",    0.74),
        (107, 174, "core",    0.73), (105, 175, "core",    0.73),
        (103, 171, "mixed",   0.72), (104, 176, "solvent", 0.73),
        # Alt 1b: a1 <-> a4
        (111, 182, "core",    0.74), (112, 182, "core",    0.73),
        (115, 182, "core",    0.74), (115, 185, "core",    0.74),
        (116, 185, "core",    0.73), (118, 185, "core",    0.73),
        (109, 181, "solvent", 0.75), (114, 179, "solvent", 0.75),
        # Alt 2: b1 (5-12) <-> b9 (128-135) on Sheet 1
        (  9, 130, "core",    0.76), (  7, 132, "core",    0.75),
        ( 11, 128, "core",    0.75), (  8, 131, "solvent", 0.75),
        ( 10, 129, "solvent", 0.74), (  6, 133, "solvent", 0.73),
        (  9, 132, "core",    0.73), (  7, 130, "core",    0.73),
        ( 11, 134, "core",    0.73), (  5, 134, "core",    0.71),
        # Alt 2b: b3 (36-42) <-> b9 (128-135)
        ( 40, 132, "core",    0.73), ( 42, 134, "core",    0.73),
        ( 36, 128, "core",    0.72), ( 40, 134, "core",    0.72),
        ( 41, 133, "solvent", 0.73), ( 39, 135, "solvent", 0.72),
        # Alt 3: b9 <-> b11 (separate C-terminal sheet)
        (128, 172, "core",    0.72), (130, 173, "core",    0.72),
        (132, 174, "core",    0.72), (134, 175, "core",    0.72),
        (130, 174, "core",    0.71), (132, 173, "core",    0.71),
        (131, 177, "solvent", 0.73), (131, 179, "solvent", 0.73),
        # Alt 4: b1 <-> b8 barrel closure + loop/core extras
        ( 11, 107, "core",    0.75), ( 11, 106, "core",    0.74),
        (  3,  28, "core",    0.73), (  3,  36, "core",    0.72),
        ( 14,  68, "core",    0.75), ( 15,  68, "core",    0.75),
        ( 14,  55, "core",    0.73), ( 20,  55, "core",    0.74),
        ( 63,  78, "core",    0.73), ( 63,  86, "core",    0.72),
        ( 84, 103, "core",    0.73), ( 84, 118, "core",    0.72),
        ( 92, 111, "core",    0.74), ( 93, 115, "core",    0.74),
        (160, 151, "core",    0.73), (160, 154, "core",    0.73),
        (160, 172, "core",    0.72), (160, 185, "core",    0.72),
        ( 45,  54, "core",    0.74), ( 49,  18, "core",    0.72),
    ]
    for i, j, ctx, base in alt_pairs:
        add_pair(i, j, base * chem_compat(SEQ[i - 1], SEQ[j - 1], ctx))

    # =========================================================================
    # 9. GREEDY STERIC DEGREE-REGULARIZED RANKING
    #    Prevents any single hub residue from saturating the top ranks beyond
    #    physically realistic tight side-chain coordination numbers.
    # =========================================================================
    remaining = dict(raw_scores)
    deg = [0] * (L + 1)
    selected = []  # list of (i, j, eff_score)

    while len(selected) < N_OUT and remaining:
        best_pair = None
        best_eff = -1e9
        for (i, j), base_sc in remaining.items():
            # Diminishing-returns steric penalty once a residue exceeds its cap
            ex_i = max(0, deg[i] - STERIC_CAP[SEQ[i - 1]] + 1)
            ex_j = max(0, deg[j] - STERIC_CAP[SEQ[j - 1]] + 1)
            # Mild crowding decay even before cap (0.018 per existing contact)
            # plus stronger overflow decay (0.045 per excess contact)
            pen = 0.018 * (deg[i] + deg[j]) + 0.045 * (ex_i + ex_j)
            eff = base_sc - pen
            if eff > best_eff or (eff == best_eff and (i, j) < best_pair):
                best_eff = eff
                best_pair = (i, j)
        i, j = best_pair
        selected.append((i, j, best_eff))
        deg[i] += 1
        deg[j] += 1
        del remaining[best_pair]

    assert len(selected) == N_OUT, f"Expected {N_OUT} pairs, got {len(selected)}"

    # Monotonic heuristic rank scores mapped cleanly into [0.2000, 0.9900]
    # Note: because greedy selection penalizes crowded nodes, raw best_eff can
    # fluctuate slightly; enforce strict non-increasing rank scores that reflect
    # exact selection order.
    eff_vals = [sc for _, _, sc in selected]
    # Monotone envelope preserving selection order cleanly
    mono = []
    cur = eff_vals[0]
    for sc in eff_vals:
        if sc < cur:
            cur = sc
        mono.append(cur)
    s_max, s_min = mono[0], mono[-1]
    out_lines = []
    for idx, ((i, j, _), msc) in enumerate(zip(selected, mono)):
        norm_sc = 0.20 + 0.79 * (msc - s_min) / max(1e-9, s_max - s_min)
        # Tiny rank tie-breaker (1e-5) so output is strictly descending
        norm_sc = max(0.01, norm_sc - idx * 1e-5)
        out_lines.append((i, j, norm_sc))

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_731470_contacts.txt")
    with open(out_path, "w") as fh:
        for i, j, sc in out_lines:
            fh.write(f"{i} {j} {sc:.4f}\n")

    # Diagnostics
    def stats(k, label):
        sub = out_lines[:k]
        lr = sum(1 for i, j, _ in sub if j - i >= 24)
        pol_any = sum(1 for i, j, _ in sub if (SEQ[i - 1] in POLAR or SEQ[j - 1] in POLAR))
        pol_both = sum(1 for i, j, _ in sub if (SEQ[i - 1] in POLAR and SEQ[j - 1] in POLAR))
        sb = sum(
            1 for i, j, _ in sub
            if (SEQ[i - 1] in POS and SEQ[j - 1] in NEG)
            or (SEQ[i - 1] in NEG and SEQ[j - 1] in POS)
        )
        gly = sum(1 for i, j, _ in sub if SEQ[i - 1] == "G" or SEQ[j - 1] == "G")
        d = {}
        for i, j, _ in sub:
            d[i] = d.get(i, 0) + 1
            d[j] = d.get(j, 0) + 1
        max_d = max(d.values())
        print(
            f"{label:12s} (n={k:3d}): LR(|i-j|>=24)={lr:3d} ({100*lr/k:4.1f}%) | "
            f"polar_any={pol_any:3d} ({100*pol_any/k:4.1f}%) | polar_both={pol_both:2d} | "
            f"salt_br={sb:2d} | max_deg={max_d} | Gly={gly}"
        )

    print(f"Wrote {len(out_lines)} contacts to {out_path} (pool size: {len(raw_scores)})")
    stats(37,  "Top L/5")
    stats(93,  "Top L/2")
    stats(186, "Top L")
    stats(353, "All 1.9L")
    print("\nTop 45 ranked pairs:")
    for idx, (i, j, sc) in enumerate(out_lines[:45], 1):
        print(f"  {idx:3d}: {i:3d} ({SEQ[i-1]}) - {j:3d} ({SEQ[j-1]})  |i-j|={j-i:3d}  score={sc:.4f}")


if __name__ == "__main__":
    main()
