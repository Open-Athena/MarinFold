#!/usr/bin/env python3
"""
Predict side-chain contacts (pyconfind definition) for protein_116a9d (248 aa)
from sequence alone.

Method summary:
1. Sequence self-comparison reveals a strong internal duplication (~22.7% identity
   over 97 aligned residues) between Repeat 1 (1-105) and Repeat 2 (150-248),
   separated by a 44-residue middle region (106-149) and a purely hydrophilic
   inter-domain linker (149-159, NPDSQSQDKDR).
2. Hydrophobicity, amphipathicity (100 deg alpha, 160-180 deg beta), turn
   propensity, and cross-repeat conservation establish the conserved fold of
   each repeat: alpha1 - beta1 - beta2 - beta3 - [V.E.L.. loop] - alpha2 -
   [PPSPE] - alpha3, where beta1-beta2-beta3 form a 3-stranded antiparallel
   beta-meander whose buried face packs against alpha1, alpha2, and alpha3.
3. A 3D coarse-grained C-alpha/C-beta side-chain-vector model is constructed for
   Repeat 1, Repeat 2, and the Middle region (alphaM1 111-125 + 135-148).
   Contact scores combine ensemble-averaged 3D side-chain proximity/facing
   geometry, residue-size pyconfind contact propensities (excluding Gly),
   complementarity (hydrophobic core + polar cross-strand ladders & salt bridges),
   structural-module confidence weights, and mild degree regularization.

The output scores are heuristic ranks, not calibrated probabilities.
"""

import math
import os
import numpy as np

PROTEIN_ID = "protein_116a9d"
SEQ = (
    "DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIY"
    "VAAEDKHLVSEVLDSKFLSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSG"
    "IRLMSKNTPIKAGSFKLLMDGTKKSVLKNPDSQSQDKDRLEAGFQELHDCFRSVKGLVAR"
    "DDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHYLAAVDPPSPEARKEV"
    "IDALVSLS"
)
L = len(SEQ)
N_PAIRS = 471

# Residue-level properties for pyconfind side-chain contact propensity:
# Gly has no side chain -> 0.0; Ala/Ser/Thr form few; large residues form most.
SIZE_WEIGHT = {
    "W": 1.18, "F": 1.15, "Y": 1.14, "L": 1.12, "I": 1.12,
    "M": 1.08, "V": 1.04, "R": 1.05, "K": 1.00, "E": 0.98,
    "Q": 0.98, "H": 1.02, "C": 0.96, "D": 0.92, "N": 0.92,
    "P": 0.82, "T": 0.78, "S": 0.70, "A": 0.72, "G": 0.00,
}

HYDRO = set("VILMFWYC")
AROM = set("FWY")
POS = set("KRH")
NEG = set("DE")
POLAR = set("STNQHKRDEY")


def pair_chem_weight(a, b, mode="core"):
    """Heuristic chemical/steric compatibility multiplier for side-chain contact."""
    sw = math.sqrt(SIZE_WEIGHT[a] * SIZE_WEIGHT[b])
    if sw == 0.0:
        return 0.0

    if mode == "beta_buried":
        if a in HYDRO and b in HYDRO:
            bonus = 1.18 if (a in AROM or b in AROM) else 1.12
        elif (a in HYDRO and b in "AT") or (b in HYDRO and a in "AT"):
            bonus = 0.96
        elif (a in HYDRO and b in "S") or (b in HYDRO and a in "S"):
            bonus = 0.88
        else:
            bonus = 0.78
        return sw * bonus

    if mode == "beta_solvent":
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            bonus = 1.25
        elif (a in POS and b in AROM) or (b in POS and a in AROM):
            bonus = 1.22
        elif a in HYDRO and b in HYDRO:
            bonus = 1.10
        elif a in POLAR and b in POLAR:
            bonus = 1.08
        elif (a in POLAR and b in "VILYFMW") or (b in POLAR and a in "VILYFMW"):
            bonus = 1.00
        else:
            bonus = 0.88
        return sw * bonus

    if mode == "salt_bridge":
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return sw * 1.25
        if a in POLAR and b in POLAR:
            return sw * 0.85
        return sw * 0.40

    # Hydrophobic / mixed core packing
    if a in HYDRO and b in HYDRO:
        bonus = 1.22 if (a in AROM or b in AROM) else 1.15
    elif (a in HYDRO and b == "A") or (b in HYDRO and a == "A"):
        bonus = 0.90
    elif (a in HYDRO and b in "ST") or (b in HYDRO and a in "ST"):
        bonus = 0.70
    elif (a in HYDRO and b in "H") or (b in HYDRO and a in "H"):
        bonus = 0.88
    elif (a in POS and b in NEG) or (a in NEG and b in POS):
        bonus = 1.12
    elif (a in POS and b in AROM) or (b in POS and a in AROM):
        bonus = 0.94
    elif (a in HYDRO and b in "KRQEN") or (b in HYDRO and a in "KRQEN"):
        bonus = 0.56
    elif a in POLAR and b in POLAR:
        bonus = 0.62
    else:
        bonus = 0.45
    return sw * bonus


def make_strand(res_list, start_pt, direction, normal_first, twist_deg_per_res=10.0):
    """Build idealized beta-strand C-alpha, C-beta, and side-chain direction vectors."""
    d = np.array(direction, dtype=float)
    d /= np.linalg.norm(d)
    n0 = np.array(normal_first, dtype=float)
    n0 = n0 - np.dot(n0, d) * d
    n0 /= np.linalg.norm(n0)
    u2 = np.cross(d, n0)
    pts = {}
    mid = 0.5 * (len(res_list) - 1)
    for k, r in enumerate(res_list):
        sign = 1.0 if k % 2 == 0 else -1.0
        ang = math.radians((k - mid) * twist_deg_per_res * 0.4)
        n = math.cos(ang) * n0 + math.sin(ang) * u2
        ca = np.array(start_pt, dtype=float) + k * 3.3 * d
        sc = sign * n
        cb = ca + 1.53 * sc
        pts[r] = (ca, cb, sc)
    return pts


def make_helix(res_list, start_pt, axis, buried_dir, phase_deg):
    """Build idealized alpha-helix C-alpha, C-beta, and radial side-chain vectors."""
    ax = np.array(axis, dtype=float)
    ax /= np.linalg.norm(ax)
    bdir = np.array(buried_dir, dtype=float)
    bdir = bdir - np.dot(bdir, ax) * ax
    bdir /= np.linalg.norm(bdir)
    u2 = np.cross(ax, bdir)
    pts = {}
    for k, r in enumerate(res_list):
        ang = math.radians(k * 100.0 - phase_deg)
        rad = math.cos(ang) * bdir + math.sin(ang) * u2
        ca = np.array(start_pt, dtype=float) + k * 1.5 * ax + 2.3 * rad
        cb = ca + 1.53 * rad
        pts[r] = (ca, cb, rad)
    return pts


def score_3d_ensemble(build_fn, elem_fn, pair_weights):
    """
    Evaluate inter-element C-beta proximity and side-chain facing over a small
    deterministic perturbation grid (helix axial shifts & rotations) so that
    scores reward geometry-robust core contacts rather than single-pose accidents.
    """
    accum = {}
    perts = [
        (0.0, 0.0), (1.5, 0.0), (-1.5, 0.0),
        (0.0, 18.0), (0.0, -18.0),
        (1.2, 14.0), (-1.2, -14.0),
        (1.2, -14.0), (-1.2, 14.0),
    ]

    for dz, dph in perts:
        pts = build_fn(dz, dph)
        keys = sorted(pts.keys())
        for idx, i in enumerate(keys):
            ai = SEQ[i - 1]
            if ai == "G":
                continue
            ei = elem_fn(i)
            cai, cbi, di = pts[i]
            for j in keys[idx + 1:]:
                if j - i < 6:
                    continue
                aj = SEQ[j - 1]
                if aj == "G":
                    continue
                ej = elem_fn(j)
                if ei == ej:
                    continue
                if ei.startswith("b") and ej.startswith("b"):
                    continue
                mod_key = tuple(sorted((ei, ej)))
                mod_w = pair_weights.get(mod_key, 0.0)
                if mod_w <= 0.0:
                    continue

                caj, cbj, dj = pts[j]
                dcb = float(np.linalg.norm(cbi - cbj))
                if dcb > 9.2:
                    continue

                v = caj - cai
                vnorm = float(np.linalg.norm(v)) + 1e-9
                vn = v / vnorm
                f1 = float(np.dot(di, vn))
                f2 = float(np.dot(dj, -vn))

                if f1 < -0.05 or f2 < -0.05:
                    continue
                facing = max(0.0, 0.5 * (f1 + f2))
                if facing < 0.22:
                    continue

                if dcb < 3.6:
                    d_sc = math.exp(-0.5 * ((dcb - 4.8) / 2.2) ** 2) * 0.92
                else:
                    d_sc = math.exp(-0.5 * ((max(0.0, dcb - 5.4)) / 2.15) ** 2)

                fac_sc = min(1.0, (facing - 0.15) / 0.62)
                chem = pair_chem_weight(ai, aj, mode="core")
                sc = mod_w * d_sc * (0.40 + 0.60 * fac_sc) * chem
                accum[(i, j)] = accum.get((i, j), 0.0) + sc / len(perts)

    return accum


def build_repeat2(dz=0.0, dph=0.0):
    """3D coarse model for Repeat 2 (160-248): a1' - b1' - b2' - b3' - a2' - a3'."""
    pts = {}
    pts.update(make_strand(
        [206, 207, 208, 209, 210, 211], [4.8, 0.0, 0.0], [0, 0, 1], [0, 1, 0]
    ))
    pts.update(make_strand(
        [192, 193, 194, 195, 196, 197, 198, 199, 200], [0.0, 0.0, 26.4], [0, 0, -1], [0, 1, 0]
    ))
    pts.update(make_strand(
        [184, 185, 186, 187, 188], [-4.8, 0.0, 13.2], [0, 0, 1], [0, 1, 0]
    ))
    # a2' (219-230): central buried helix over b2'-b3', running -z (antiparallel to b3')
    pts.update(make_helix(
        list(range(219, 231)),
        [2.8, 10.0, 16.5 + dz],
        [-0.18, 0.0, -0.98],
        [0.0, -1.0, 0.0],
        phase_deg=232.0 + dph,
    ))
    # a3' (236-248): runs +z antiparallel to a2' on +x side, wrapping near b3' edge
    # Hydrophobic face: V240(40), L244(80), I241(140), V245(180); phase=155 points I241/V245 toward b3' and V240/L244 toward a2'
    pts.update(make_helix(
        list(range(236, 249)),
        [11.6, 7.2, 0.5 - 0.8 * dz],
        [0.10, 0.05, 0.99],
        [-0.85, -0.52, 0.0],
        phase_deg=155.0 - dph,
    ))
    # a1' (160-179): 20-aa amphipathic helix over b1'-b2', running -z (antiparallel to b1')
    pts.update(make_helix(
        list(range(160, 180)),
        [-6.2, 10.2, 34.5 + 0.8 * dz],
        [0.12, 0.0, -0.99],
        [0.28, -0.96, 0.0],
        phase_deg=325.0 + dph,
    ))
    # Loop b3'-a2' (212-218: V212, L216, I217) capping top of b3'/a2'
    pts[212] = (np.array([4.8, 3.0, 16.5]), np.array([3.8, 4.2, 16.5]), np.array([-0.6, 0.8, 0.0]))
    pts[216] = (np.array([4.5, 7.0, 18.0 + 0.5 * dz]), np.array([3.2, 6.2, 17.5 + 0.5 * dz]), np.array([-0.8, -0.5, -0.3]))
    pts[217] = (np.array([3.5, 8.2, 18.0 + 0.5 * dz]), np.array([2.2, 7.4, 17.4 + 0.5 * dz]), np.array([-0.8, -0.5, -0.3]))
    return pts


def elem_r2(r):
    if 160 <= r <= 179: return "a1"
    if 184 <= r <= 188: return "b1"
    if 192 <= r <= 200: return "b2"
    if 206 <= r <= 211: return "b3"
    if 212 <= r <= 218: return "lp"
    if 219 <= r <= 230: return "a2"
    if 236 <= r <= 248: return "a3"
    return "other"


def build_repeat1(dz=0.0, dph=0.0):
    """3D coarse model for Repeat 1 (11-105): homologous to Repeat 2."""
    pts = {}
    pts.update(make_strand(
        [59, 60, 61, 62, 63, 64], [4.8, 0.0, 0.0], [0, 0, 1], [0, 1, 0]
    ))
    pts.update(make_strand(
        [44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55],
        [0.0, 0.0, 33.0], [0, 0, -1], [0, 1, 0]
    ))
    pts.update(make_strand(
        [33, 34, 35, 36, 37, 38, 39], [-4.8, 0.0, 6.6], [0, 0, 1], [0, 1, 0]
    ))
    pts[40] = (np.array([-3.5, 0.5, 29.5]), np.array([-3.0, 2.0, 29.5]), np.array([0.3, 0.95, 0.0]))

    pts.update(make_helix(
        list(range(76, 88)),
        [2.8, 10.0, 16.5 + dz],
        [-0.18, 0.0, -0.98],
        [0.0, -1.0, 0.0],
        phase_deg=225.0 + dph,
    ))
    pts.update(make_helix(
        list(range(94, 106)),
        [11.6, 7.2, 0.5 - 0.8 * dz],
        [0.10, 0.05, 0.99],
        [-0.85, -0.52, 0.0],
        phase_deg=130.0 - dph,
    ))
    pts.update(make_helix(
        list(range(11, 23)),
        [-6.2, 10.2, 34.5 + 0.8 * dz],
        [0.12, 0.0, -0.99],
        [0.28, -0.96, 0.0],
        phase_deg=345.0 + dph,
    ))
    pts[26] = (np.array([-5.0, 8.5, 14.5 + 0.5 * dz]), np.array([-3.8, 7.5, 14.5 + 0.5 * dz]), np.array([0.7, -0.7, 0.0]))
    pts[31] = (np.array([-4.5, 6.5, 9.0 + 0.5 * dz]), np.array([-3.2, 5.5, 9.0 + 0.5 * dz]), np.array([0.7, -0.7, 0.0]))
    pts[68] = (np.array([5.5, 2.5, 15.0]), np.array([4.3, 3.5, 15.0]), np.array([-0.7, 0.7, 0.0]))
    pts[69] = (np.array([4.8, 4.0, 17.0]), np.array([3.8, 5.2, 17.0]), np.array([-0.6, 0.8, 0.0]))
    pts[72] = (np.array([4.5, 7.0, 18.2 + 0.5 * dz]), np.array([3.2, 6.2, 17.6 + 0.5 * dz]), np.array([-0.8, -0.5, -0.3]))
    pts[73] = (np.array([3.5, 8.2, 18.2 + 0.5 * dz]), np.array([2.2, 7.4, 17.5 + 0.5 * dz]), np.array([-0.8, -0.5, -0.3]))
    return pts


def elem_r1(r):
    if 11 <= r <= 22: return "a1"
    if 23 <= r <= 32: return "l1"
    if 33 <= r <= 40: return "b1"
    if 44 <= r <= 55: return "b2"
    if 59 <= r <= 64: return "b3"
    if 68 <= r <= 75: return "lp"
    if 76 <= r <= 87: return "a2"
    if 94 <= r <= 105: return "a3"
    return "other"


def build_middle(dz=0.0, dph=0.0):
    """3D coarse model for Middle region (111-148) + Repeat 1 a3 C-term (94-105)."""
    pts = {}
    pts.update(make_helix(
        list(range(111, 126)),
        [0.0, 5.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        phase_deg=182.0 + dph,
    ))
    pts.update(make_helix(
        list(range(135, 141)),
        [-1.0, -4.8, 17.5 + dz],
        [0.10, 0.0, -0.99],
        [0.0, 1.0, 0.0],
        phase_deg=90.0 - dph,
    ))
    pts.update(make_strand(
        [145, 146, 147, 148],
        [3.8, -3.5, 5.0 - 0.8 * dz],
        [0.0, 0.0, 1.0],
        [-0.7, 0.7, 0.0],
    ))
    pts[146] = (np.array([3.6, -2.5, 7.5 - 0.5 * dz]), np.array([2.5, -1.4, 7.5 - 0.5 * dz]), np.array([-0.7, 0.7, 0.0]))
    pts[147] = (np.array([2.8, -3.2, 10.8 - 0.5 * dz]), np.array([1.7, -2.2, 10.8 - 0.5 * dz]), np.array([-0.7, 0.7, 0.0]))
    pts.update(make_helix(
        list(range(94, 106)),
        [8.5, 3.0, 16.5 + 0.8 * dz],
        [-0.10, 0.0, -0.99],
        [-0.90, 0.44, 0.0],
        phase_deg=130.0 + dph,
    ))
    return pts


def elem_mid(r):
    if 94 <= r <= 105: return "r1a3"
    if 111 <= r <= 125: return "aM1"
    if 135 <= r <= 140: return "mH2"
    if 145 <= r <= 148: return "mB2"
    return "other"


def generate_contacts():
    scores = {}

    def add_score(i, j, val):
        if i > j:
            i, j = j, i
        if j - i < 6:
            return
        if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
            return
        if val <= 0:
            return
        scores[(i, j)] = max(scores.get((i, j), 0.0), val)

    # ------------------------------------------------------------------
    # TIER 1: Direct Antiparallel Beta-Sheet Ladders (Highest Confidence)
    # Cross-validated across BOTH homologous repeats!
    # ------------------------------------------------------------------
    beta_direct = [
        # Repeat 1 beta2-beta3 (i+j = 113, turn Y55-G56-L57-G58)
        (53, 60, "beta_solvent", 1.00),  # K53-Y60 cation-pi straight across ladder
        (52, 61, "beta_buried",  1.04),  # F52-V61 buried core ladder
        (51, 62, "beta_solvent", 0.86),  # T51-A62 solvent ladder
        (50, 63, "beta_buried",  0.96),  # I50-A63 buried core ladder
        (49, 64, "beta_solvent", 0.84),  # S49-E64 polar ladder (end of b3)

        # Repeat 2 beta2'-beta3' (i+j = 406, turn R201-K202-K203-D204-E205)
        (200, 206, "beta_buried",  0.96),  # A200-F206 buried ladder (homolog of A54-I59)
        (199, 207, "beta_solvent", 1.00),  # Y199-V207 bulky ladder (homolog of K53-Y60)
        (198, 208, "beta_buried",  1.05),  # Y198-I208 buried core ladder (homolog of F52-V61)
        (197, 209, "beta_solvent", 0.94),  # S197-L209 ladder (homolog of T51-A62)
        (195, 211, "beta_solvent", 0.84),  # N195-T211 polar ladder (homolog of S49-E64)

        # Repeat 2 beta1'-beta2' (i+j = 380, tight 3-res turn N189-K190-D191)
        (187, 193, "beta_solvent", 0.94),  # E187-S193 polar ladder across tight turn
        (186, 194, "beta_buried",  1.04),  # I186-M194 buried core ladder
        (185, 195, "beta_solvent", 0.95),  # F185-N195 ladder
        (184, 196, "beta_buried",  1.04),  # F184-L196 buried core ladder
        (183, 197, "beta_solvent", 0.74),  # D183-S197 polar ladder edge

        # Repeat 1 beta1-beta2 (i+j = 85, loop I40-G41-K42-G43-V44-R45)
        (39, 46, "beta_buried",  1.00),  # L39-C46 buried core (homolog of L188-C192)
        (38, 47, "beta_solvent", 0.88),  # E38-V47 ladder (homolog of E187-S193)
        (37, 48, "beta_buried",  0.90),  # Y37-S48 buried (homolog of I186-M194)
        (36, 49, "beta_solvent", 0.84),  # Q36-S49 polar ladder (homolog of F185-N195)
        (35, 50, "beta_buried",  0.92),  # T35-I50 buried (homolog of F184-L196)
        (34, 51, "beta_solvent", 0.72),  # S34-T51 polar extension
        (33, 52, "beta_buried",  0.76),  # F33-F52 aromatic extension before T35
        (40, 46, "beta_buried",  0.84),  # I40-C46 turn-adjacent buried pair
        (38, 45, "salt_bridge",  0.88),  # E38-R45 hairpin-turn salt bridge
    ]
    for i, j, mode, w in beta_direct:
        add_score(i, j, 1.44 * w * pair_chem_weight(SEQ[i - 1], SEQ[j - 1], mode))

    # Same-face beta-sheet diagonals (twist contacts; also hedge +2 shift in b1-b2)
    beta_diags = [
        (52, 59, "beta_buried",  0.76),  # F52-I59
        (50, 61, "beta_buried",  0.76),  # I50-V61
        (51, 60, "beta_solvent", 0.64),  # T51-Y60
        (53, 62, "beta_solvent", 0.60),  # K53-A62
        (48, 63, "beta_buried",  0.58),  # S48-A63
        (49, 62, "beta_solvent", 0.56),  # S49-A62
        (54, 61, "beta_buried",  0.64),  # A54-V61

        (198, 206, "beta_buried",  0.78),  # Y198-F206
        (196, 208, "beta_buried",  0.76),  # L196-I208
        (199, 209, "beta_solvent", 0.66),  # Y199-L209
        (197, 207, "beta_solvent", 0.64),  # S197-V207
        (200, 208, "beta_buried",  0.62),  # A200-I208
        (195, 209, "beta_solvent", 0.60),  # N195-L209
        (197, 211, "beta_solvent", 0.56),  # S197-T211

        # Win-win diagonals in b1'-b2' (also direct in +2 register i+j=382)
        (186, 196, "beta_buried",  0.80),  # I186-L196
        (188, 194, "beta_buried",  0.80),  # L188-M194
        (184, 198, "beta_buried",  0.76),  # F184-Y198
        (184, 194, "beta_buried",  0.72),  # F184-M194
        (186, 192, "beta_buried",  0.72),  # I186-C192
        (188, 196, "beta_buried",  0.66),  # L188-L196
        (185, 197, "beta_solvent", 0.68),  # F185-S197
        (187, 195, "beta_solvent", 0.68),  # E187-N195

        # Win-win diagonals in b1-b2 (also direct in +2 register i+j=87)
        (37, 50, "beta_buried",  0.76),  # Y37-I50
        (39, 48, "beta_buried",  0.70),  # L39-S48
        (35, 52, "beta_buried",  0.72),  # T35-F52
        (37, 46, "beta_buried",  0.72),  # Y37-C46
        (39, 50, "beta_buried",  0.70),  # L39-I50
        (37, 52, "beta_buried",  0.68),  # Y37-F52
        (36, 51, "beta_solvent", 0.64),  # Q36-T51
        (38, 49, "beta_solvent", 0.62),  # E38-S49
        (35, 48, "beta_buried",  0.58),  # T35-S48
        (33, 50, "beta_buried",  0.62),  # F33-I50
        (40, 48, "beta_buried",  0.58),  # I40-S48
    ]
    for i, j, mode, w in beta_diags:
        add_score(i, j, 1.05 * w * pair_chem_weight(SEQ[i - 1], SEQ[j - 1], mode))

    # ------------------------------------------------------------------
    # TIER 1B / 2: 3D Ensemble-Averaged Conserved Core Packing
    # Boosted cleanly so central long-range a2<->b2/b3, a1'<->b1'/b2',
    # and a2<->a3 core contacts fill ranks ~15-124!
    # ------------------------------------------------------------------
    r2_weights = {
        ("a2", "b2"): 1.38,
        ("a2", "b3"): 1.38,
        ("a2", "b1"): 1.12,
        ("a1", "b1"): 1.26,
        ("a1", "b2"): 1.26,
        ("a1", "a2"): 1.10,
        ("a2", "a3"): 1.18,
        ("a3", "b3"): 1.04,
        ("a2", "lp"): 0.86,
        ("b3", "lp"): 0.82,
        ("b2", "lp"): 0.84,
        ("a3", "lp"): 0.82,
        ("a1", "a3"): 0.80,
        ("a1", "lp"): 0.74,
    }
    for (i, j), sc in score_3d_ensemble(build_repeat2, elem_r2, r2_weights).items():
        add_score(i, j, sc)

    r1_weights = {
        ("a2", "b2"): 1.34,
        ("a2", "b3"): 1.34,
        ("a2", "b1"): 1.02,
        ("a1", "b1"): 1.02,
        ("a1", "b2"): 1.02,
        ("a1", "a2"): 0.94,
        ("a2", "a3"): 1.14,
        ("a3", "b3"): 0.94,
        ("a2", "lp"): 0.84,
        ("b3", "lp"): 0.80,
        ("b2", "lp"): 0.82,
        ("a3", "lp"): 0.80,
        ("b1", "l1"): 0.80,
        ("b2", "l1"): 0.80,
        ("a2", "l1"): 0.78,
        ("a1", "l1"): 0.78,
        ("a1", "a3"): 0.74,
    }
    for (i, j), sc in score_3d_ensemble(build_repeat1, elem_r1, r1_weights).items():
        add_score(i, j, sc)

    # Middle region weighted distinctly below conserved Repeat 1 / Repeat 2 cores
    mid_weights = {
        ("mB2", "mH2"): 0.68,
        ("aM1", "mH2"): 0.66,
        ("aM1", "mB2"): 0.62,
        ("aM1", "r1a3"): 0.64,
        ("mB2", "r1a3"): 0.48,
    }
    for (i, j), sc in score_3d_ensemble(build_middle, elem_mid, mid_weights).items():
        add_score(i, j, sc)

    # ------------------------------------------------------------------
    # TIER 2B: Explicit Curated Salt Bridges, Polar Edges & Middle Local Pairs
    # ------------------------------------------------------------------
    curated = [
        # Repeat 2 key salt bridges & polar edges
        (230, 237, "salt_bridge", 0.68),  # D230-R237 across PPSPE turn
        (230, 238, "salt_bridge", 0.64),  # D230-K238 across PPSPE turn
        (224, 242, "salt_bridge", 0.70),  # H224-D242 on a2'-a3' edge
        (224, 239, "salt_bridge", 0.62),  # H224-E239 on a2'-a3' edge
        (219, 242, "salt_bridge", 0.64),  # K219-D242 on a2'-a3' top edge
        (175, 181, "salt_bridge", 0.64),  # K175-D181 across RDDD turn
        (175, 182, "salt_bridge", 0.66),  # K175-D182 across RDDD turn
        (175, 183, "salt_bridge", 0.62),  # K175-D183 across RDDD turn
        (172, 182, "salt_bridge", 0.56),  # R172-D182
        (166, 190, "salt_bridge", 0.58),  # E166-K190 top of a1'-b1'/b2' turn
        (213, 242, "salt_bridge", 0.54),  # K213-D242

        # Repeat 1 key salt bridges & polar edges
        (84, 100, "salt_bridge", 0.66),   # D84-R100 on a2-a3 edge
        (84, 95,  "salt_bridge", 0.58),   # D84-H95 across PPSPE turn
        (76, 105, "salt_bridge", 0.58),   # K76-D105 on a2-a3 top
        (64, 76,  "salt_bridge", 0.56),   # E64-K76
        (65, 76,  "salt_bridge", 0.54),   # D65-K76
        (67, 74,  "salt_bridge", 0.56),   # H67-D74

        # Middle region local core & salt bridges (placed in mid tier ~110-250)
        (138, 146, "core", 0.58),
        (139, 146, "core", 0.60),
        (137, 147, "core", 0.56),
        (138, 147, "core", 0.58),
        (135, 147, "core", 0.52),
        (140, 148, "salt_bridge", 0.54),
        (122, 140, "salt_bridge", 0.54),
        (118, 136, "salt_bridge", 0.52),
        (118, 126, "salt_bridge", 0.48),
        (123, 135, "core", 0.58),
        (124, 135, "core", 0.58),
        (123, 138, "core", 0.56),
        (124, 138, "core", 0.56),
        (121, 135, "core", 0.54),
        (121, 138, "core", 0.54),
        (121, 139, "core", 0.54),
        (117, 138, "core", 0.54),
        (117, 139, "core", 0.54),
        (116, 139, "core", 0.52),
        (116, 146, "core", 0.52),
        (117, 146, "core", 0.54),
        (113, 146, "core", 0.50),
        (113, 147, "core", 0.50),
        (124, 130, "core", 0.52),
        (123, 130, "core", 0.52),

        # Tight PAKAP (106-110) hinge between R1 a3 (99-103) and aM1 (111-116)
        (99, 111, "core", 0.54),
        (99, 112, "core", 0.56),
        (99, 113, "core", 0.56),
        (99, 116, "core", 0.54),
        (103, 111, "core", 0.58),
        (103, 112, "core", 0.60),
        (103, 113, "core", 0.58),
        (103, 116, "core", 0.54),
        (102, 112, "core", 0.54),
        (102, 113, "core", 0.54),
        (102, 116, "core", 0.52),
    ]
    for i, j, mode, w in curated:
        add_score(i, j, w * pair_chem_weight(SEQ[i - 1], SEQ[j - 1], mode))

    # ------------------------------------------------------------------
    # TIER 3 & 4: Broader Intra-Repeat Core Shells, Middle <-> R1 Core,
    # and Secondary/Alternative Packing Hedges (ranks ~180..471)
    # ------------------------------------------------------------------
    r2_sheet_in = [184, 186, 188, 192, 194, 196, 198, 200, 206, 208]
    r2_a1_in = [160, 164, 167, 170, 171, 174, 177, 178]
    r2_a2_in = [220, 221, 222, 224, 225, 226, 228, 229]
    r2_a3_in = [240, 241, 243, 244, 245, 247]
    r2_lp_in = [212, 216, 217]

    for a in r2_sheet_in:
        for b in r2_a2_in:
            add_score(a, b, 0.48 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r2_a1_in:
            add_score(b, a, 0.44 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r2_a3_in:
            add_score(a, b, 0.36 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r2_lp_in:
            add_score(a, b, 0.40 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
    for a in r2_a2_in:
        for b in r2_a3_in:
            add_score(a, b, 0.48 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r2_a1_in:
            add_score(b, a, 0.42 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r2_lp_in:
            add_score(b, a, 0.42 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
    for a in r2_a1_in:
        for b in r2_a3_in:
            add_score(a, b, 0.32 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
    for a in [207, 209]:
        for b in r2_a3_in:
            add_score(a, b, 0.46 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))

    r1_sheet_in = [33, 35, 37, 39, 40, 44, 46, 48, 50, 52, 54, 59, 61, 63]
    r1_a1_in = [13, 15, 17, 19, 21, 22, 26, 31]
    r1_a2_in = [77, 78, 81, 82, 83, 85, 86]
    r1_a3_in = [99, 101, 102, 103]
    r1_lp_in = [68, 69, 72, 73]

    for a in r1_sheet_in:
        for b in r1_a2_in:
            add_score(a, b, 0.46 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r1_a1_in:
            add_score(b, a, 0.38 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r1_a3_in:
            add_score(a, b, 0.34 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r1_lp_in:
            add_score(a, b, 0.40 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
    for a in r1_a2_in:
        for b in r1_a3_in:
            add_score(a, b, 0.46 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r1_a1_in:
            add_score(b, a, 0.36 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
        for b in r1_lp_in:
            add_score(b, a, 0.42 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))
    for a in [60, 62]:
        for b in r1_a3_in:
            add_score(a, b, 0.40 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))

    mid_core = [111, 112, 113, 116, 117, 121, 123, 124]
    for a in [77, 78, 82, 83, 69, 72, 73, 59, 60, 61]:
        for b in mid_core:
            add_score(a, b, 0.36 * pair_chem_weight(SEQ[a - 1], SEQ[b - 1], "core"))

    # Alternative beta0 (12-22) paired with beta1 (33-40) hedge (low tier)
    for i, j in [(13, 39), (15, 37), (17, 35), (19, 33), (16, 36), (15, 39), (19, 37)]:
        add_score(i, j, 0.36 * pair_chem_weight(SEQ[i - 1], SEQ[j - 1], "beta_buried"))

    # ------------------------------------------------------------------
    # Soft degree regularization: prevent any single residue from dominating
    # the top ranks with an unrealistic number of contacts.
    # ------------------------------------------------------------------
    candidates = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    selected = []
    deg = [0] * (L + 1)
    remaining = dict(candidates)

    while len(selected) < N_PAIRS and remaining:
        best_pair = None
        best_eff = -1.0
        for (i, j), raw in remaining.items():
            pen = 1.0 + 0.050 * (deg[i] + deg[j])
            eff = raw / pen
            if eff > best_eff or (eff == best_eff and (i, j) < best_pair):
                best_eff = eff
                best_pair = (i, j)
        remaining.pop(best_pair)
        i, j = best_pair
        deg[i] += 1
        deg[j] += 1
        selected.append((i, j, best_eff))

    max_s = selected[0][2]
    min_s = selected[-1][2]
    out = []
    for i, j, s in selected:
        norm = 0.10 + 0.89 * (s - min_s) / (max_s - min_s + 1e-12)
        out.append((i, j, round(norm, 4)))

    return out


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = generate_contacts()
    assert len(contacts) == N_PAIRS, f"Expected {N_PAIRS}, got {len(contacts)}"

    seen = set()
    prev_score = 1e9
    for i, j, sc in contacts:
        assert 1 <= i < j <= L, f"Invalid indices {i} {j}"
        assert j - i >= 6, f"Sep < 6: {i} {j}"
        assert (i, j) not in seen, f"Duplicate {i} {j}"
        assert SEQ[i - 1] != "G" and SEQ[j - 1] != "G", f"Glycine in {i} {j}"
        assert sc <= prev_score + 1e-9, f"Not sorted: {sc} > {prev_score}"
        seen.add((i, j))
        prev_score = sc

    with open(out_path, "w") as f:
        for i, j, sc in contacts:
            f.write(f"{i} {j} {sc:.4f}\n")
    print(f"Wrote {len(contacts)} contacts to {out_path}")


if __name__ == "__main__":
    main()
