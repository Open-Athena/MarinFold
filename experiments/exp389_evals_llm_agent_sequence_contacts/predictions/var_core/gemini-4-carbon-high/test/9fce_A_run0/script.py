#!/usr/bin/env python3
"""
Residue-residue side-chain contact prediction for protein_3c5cb5 from sequence alone.

Method:
1. Identify conserved sequence motifs (Motifs I-V of a Class I Rossmann-fold
   SAM-dependent methyltransferase) and compute segment-level amphipathic
   periodicity (180 deg alternating beta-strands, 100 deg alpha-helical wheels)
   to assign core burial vs solvent exposure.
2. Construct an idealized, sterically relaxed 3D C-alpha / C-beta / side-chain
   geometric model of the 7-stranded mixed beta-sheet (3-2-1-4-5-7-6, with
   beta-7 antiparallel) packed with its canonical flanking alpha-helices
   (alpha-Z1, alpha-Z2, alpha-A, alpha-B on one face; loop 3-4, alpha-D,
   alpha-E on the opposite face) and active-site lid helices (post-beta4,
   post-beta5 cap, and the beta6-beta7 antiparallel Schellman helical hairpin).
3. Score candidate pairs (i < j, j - i >= 6, non-glycine) by combining tight
   side-chain contact geometry, amphipathic burial, chemical/electrostatic
   compatibility (hydrophobic packing, cross-strand polar pairs, salt bridges,
   and active-site interactions), topological confidence, and per-residue
   degree regularization, outputting the top 435 ranked pairs.
"""

from collections import Counter
import math
import os
import numpy as np

PROTEIN_ID = "protein_3c5cb5"
SEQ = (
    "GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELP"
    "DSEVVLVDRSELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREA"
    "LRPGGVFVNVEQVQGPLPHLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFR"
    "SVDCLAKDFRFATYAGWVS"
)
L = len(SEQ)
N_PAIRS = 435

# Amino-acid side-chain reach from C-alpha along C-beta vector (Angstroms)
REACH = {
    "G": 0.00, "A": 1.55, "S": 2.15, "P": 2.00, "T": 2.25,
    "C": 2.35, "V": 2.35, "D": 2.80, "N": 2.80, "I": 2.95,
    "L": 3.05, "H": 3.35, "M": 3.35, "E": 3.40, "Q": 3.40,
    "F": 3.55, "K": 3.75, "Y": 3.90, "W": 4.05, "R": 4.15,
}

# Intrinsic side-chain contact propensity (Glycine = 0; small A/S/T/P lower; large higher)
PROPENSITY = {
    "G": 0.00, "A": 0.52, "S": 0.58, "T": 0.66, "P": 0.48,
    "C": 0.84, "D": 0.82, "N": 0.80, "E": 0.90, "Q": 0.90,
    "H": 0.90, "K": 0.88, "R": 0.98, "V": 0.98, "I": 1.05,
    "L": 1.06, "M": 1.00, "F": 1.12, "Y": 1.08, "W": 1.12,
}

EISENBERG = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81,
    "M": 0.64, "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26,
    "P": 0.12, "T": -0.05, "S": -0.18, "H": -0.40, "E": -0.74,
    "N": -0.78, "Q": -0.85, "D": -0.90, "K": -1.50, "R": -2.53,
}

PHOB_CORE = set("VILMFYWC")
POS_CHG = set("RK")
NEG_CHG = set("DE")
POLAR_SET = set("DEKRHNQSTY")
AROMATIC = set("FYW")


def aa(idx_1based: int) -> str:
    return SEQ[idx_1based - 1]


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


def compute_hydrophobic_moment(subseq: str, period_deg: float) -> float:
    rad = math.radians(period_deg)
    cx = sum(EISENBERG[c] * math.cos(k * rad) for k, c in enumerate(subseq))
    cy = sum(EISENBERG[c] * math.sin(k * rad) for k, c in enumerate(subseq))
    return math.hypot(cx, cy) / max(1, len(subseq))


def build_fold_model():
    """Build 3D C-alpha/C-beta model and residue burial profile from periodicity."""
    CA = np.zeros((L + 1, 3))
    CB_dir = np.zeros((L + 1, 3))
    defined = np.zeros(L + 1, dtype=bool)
    ss_name = ["loop"] * (L + 1)
    burial = np.zeros(L + 1)
    reg_conf = np.full(L + 1, 0.55)
    sheet_info = {}

    strand_order = {"B3": 0, "B2": 1, "B1": 2, "B4": 3, "B5": 4, "B7": 5, "B6": 6}

    def place_strand(res_range, x0, pos_start, direction, first_cb_z, name, conf, edge=False):
        seg = "".join(aa(r) for r in res_range)
        u_beta = compute_hydrophobic_moment(seg, 180.0)
        twist = math.radians(2.2 * (x0 / 4.75))
        s_idx = strand_order[name]
        for k, r in enumerate(res_range):
            pos = pos_start + direction * k
            y0 = (pos - 1.0) * 3.25
            sgn = first_cb_z * (1.0 if k % 2 == 0 else -1.0)
            z0 = y0 * math.sin(twist) * 0.18 + sgn * 0.35
            CA[r] = np.array([x0, y0, z0])
            CB_dir[r] = unit(np.array([0.0, -sgn * math.sin(twist) * 0.18, sgn]))
            defined[r] = True
            ss_name[r] = name
            reg_conf[r] = conf
            sheet_info[r] = (s_idx, pos, int(round(sgn)))
            if sgn < 0:
                burial[r] = 0.95 if not edge else min(0.90, 0.80 + 0.08 * u_beta)
            else:
                burial[r] = 0.45 if edge else (0.72 if pos >= 6 else 0.88)

    def place_helix(start_r, end_r, p_start, p_end, start_ang_deg, core_vec, name, conf):
        seg = SEQ[start_r - 1 : end_r]
        u_alpha = compute_hydrophobic_moment(seg, 100.0)
        n = end_r - start_r + 1
        axis_vec = p_end - p_start
        u = unit(axis_vec)
        t_perp = core_vec - np.dot(core_vec, u) * u
        e1 = unit(t_perp)
        e2 = np.cross(u, e1)  # right-handed triad: e1 x e2 = u
        th0 = math.radians(start_ang_deg)
        for k in range(n):
            r = start_r + k
            frac = k / max(1, n - 1)
            center = p_start + frac * axis_vec
            th = th0 + math.radians(100.0 * k)
            radial = math.cos(th) * e1 + math.sin(th) * e2
            tang = -math.sin(th) * e1 + math.cos(th) * e2
            CA[r] = center + 2.28 * radial
            CB_dir[r] = unit(0.92 * radial - 0.28 * u - 0.22 * tang)
            defined[r] = True
            ss_name[r] = name
            reg_conf[r] = conf
            ang_deg = ((start_ang_deg + 100.0 * k + 180.0) % 360.0) - 180.0
            amp_scale = min(1.0, 0.88 + 0.15 * u_alpha)
            if abs(ang_deg) <= 85.0:
                burial[r] = (0.55 + 0.42 * math.cos(math.radians(ang_deg))) * amp_scale
            else:
                burial[r] = max(0.18, 0.34 + 0.20 * math.cos(math.radians(ang_deg)))

    # 1. Central 7-stranded mixed Rossmann sheet: B3 - B2 - B1 - B4 - B5 - B7(anti) - B6
    place_strand(range(97, 103), -9.50, 1, +1, -1.0, "B3", 0.96, edge=True)
    place_strand(range(73, 79), -4.75, 1, +1, -1.0, "B2", 0.99, edge=False)
    place_strand(range(50, 56), 0.00, 1, +1, -1.0, "B1", 0.99, edge=False)
    place_strand(range(113, 119), +4.75, 1, +1, -1.0, "B4", 0.99, edge=False)
    place_strand(range(146, 154), +9.50, 1, +1, -1.0, "B5", 0.98, edge=False)
    place_strand(range(221, 230), +14.25, 8, -1, +1.0, "B7", 0.95, edge=False)
    place_strand(range(191, 197), +19.00, 1, +1, -1.0, "B6", 0.85, edge=True)

    # 2. Helices on the -z face (alpha-B, alpha-A, alpha-Z2, alpha-Z1, N-term segment)
    place_helix(
        80, 88, np.array([-8.2, 15.6, -9.3]), np.array([-8.8, 4.2, -9.3]),
        start_ang_deg=+25.0, core_vec=np.array([+0.25, 0.0, +1.0]), name="aB", conf=0.95
    )
    # Schellman C-cap hydrophobic anchor 91F after 89G
    CA[91] = np.array([-6.8, 2.2, -6.5])
    CB_dir[91] = unit(np.array([+0.15, +0.20, +0.96]))
    defined[91], ss_name[91], burial[91], reg_conf[91] = True, "aB_C", 0.92, 0.94

    place_helix(
        60, 69, np.array([+0.2, 15.5, -9.3]), np.array([-0.4, 2.0, -9.3]),
        start_ang_deg=+165.0, core_vec=np.array([+0.05, 0.0, +1.0]), name="aA", conf=0.97
    )
    # Motif I GxGxG Thr58 facing SAM/Asp78 pocket
    CA[58] = np.array([-2.2, 17.2, +3.6])
    CB_dir[58] = unit(np.array([-0.60, -0.20, -0.70]))
    defined[58], ss_name[58], burial[58], reg_conf[58] = True, "GxG", 0.75, 0.94

    place_helix(
        30, 45, np.array([+10.4, 21.2, -9.4]), np.array([+8.6, 0.8, -9.4]),
        start_ang_deg=-25.0, core_vec=np.array([-0.10, 0.0, +1.0]), name="aZ2", conf=0.90
    )
    place_helix(
        19, 27, np.array([+17.2, 2.5, -11.2]), np.array([+17.6, 15.2, -11.0]),
        start_ang_deg=+25.0, core_vec=np.array([-0.65, 0.0, +0.76]), name="aZ1", conf=0.80
    )
    place_helix(
        4, 15, np.array([+13.5, 14.8, -18.2]), np.array([+15.0, 2.8, -17.8]),
        start_ang_deg=-20.0, core_vec=np.array([-0.20, 0.0, +1.0]), name="aZ0", conf=0.40
    )

    # 3. Crossover loop 3-4 and helices on the +z face (alpha-D, alpha-E)
    loop34 = {
        103: ((-7.0, 17.2, +4.8), (+0.55, -0.20, -0.82), 0.72, 0.92),
        104: ((-5.0, 10.2, +6.6), (+0.15, -0.10, -0.98), 0.92, 0.94),
        105: ((-4.2, 8.8, +8.8), (-0.30, +0.20, +0.90), 0.25, 0.82),
        106: ((-2.4, 7.5, +9.2), (-0.20, +0.20, +0.90), 0.25, 0.82),
        107: ((-0.8, 6.0, +8.4), (0.00, -0.20, +1.00), 0.35, 0.82),
        108: ((+0.2, 3.8, +6.6), (-0.15, -0.10, -0.98), 0.94, 0.95),
        109: ((+1.8, 2.0, +8.0), (0.00, -0.30, +0.95), 0.35, 0.82),
        110: ((+3.0, 0.6, +7.5), (+0.40, -0.20, +0.90), 0.30, 0.82),
    }
    for r, (pt, cbd, bur, cf) in loop34.items():
        CA[r] = np.array(pt, dtype=float)
        CB_dir[r] = unit(np.array(cbd, dtype=float))
        defined[r], ss_name[r], burial[r], reg_conf[r] = True, "L34", bur, cf

    place_helix(
        131, 142, np.array([+6.6, 18.6, +9.3]), np.array([+7.5, 2.2, +9.3]),
        start_ang_deg=+110.0, core_vec=np.array([+0.20, 0.0, -1.0]), name="aD", conf=0.97
    )
    place_helix(
        179, 190, np.array([+15.6, 21.5, +9.5]), np.array([+16.8, 3.0, +9.4]),
        start_ang_deg=+75.0, core_vec=np.array([-0.25, 0.0, -1.0]), name="aE", conf=0.82
    )

    # 4. Active-site cap helices & beta6-beta7 antiparallel Schellman hairpin (aF-aG)
    place_helix(
        120, 127, np.array([+4.6, 20.8, +4.2]), np.array([+4.4, 29.5, +6.8]),
        start_ang_deg=-160.0, core_vec=np.array([+0.45, -0.30, +0.84]), name="a4cap", conf=0.78
    )
    place_helix(
        159, 165, np.array([+9.2, 26.2, +3.4]), np.array([+8.4, 34.4, +5.4]),
        start_ang_deg=-90.0, core_vec=np.array([+0.20, -0.20, +0.96]), name="aCap1", conf=0.76
    )
    place_helix(
        168, 177, np.array([+9.8, 34.6, +13.2]), np.array([+11.8, 24.6, +12.0]),
        start_ang_deg=-130.0, core_vec=np.array([-0.20, -0.20, -0.96]), name="aCap2", conf=0.78
    )
    place_helix(
        197, 207, np.array([+22.8, 24.5, +3.8]), np.array([+23.2, 37.8, +5.2]),
        start_ang_deg=-10.0, core_vec=np.array([-0.94, 0.0, -0.34]), name="aF", conf=0.86
    )
    place_helix(
        209, 219, np.array([+14.4, 38.0, +1.2]), np.array([+14.4, 26.2, +0.2]),
        start_ang_deg=+60.0, core_vec=np.array([+0.94, 0.0, +0.34]), name="aG", conf=0.86
    )

    # Smoothly interpolate short loop connectors
    for r in range(1, L + 1):
        if not defined[r]:
            p = r - 1
            while p >= 1 and not defined[p]:
                p -= 1
            q = r + 1
            while q <= L and not defined[q]:
                q += 1
            if p >= 1 and q <= L:
                f = (r - p) / (q - p)
                mid = (1.0 - f) * CA[p] + f * CA[q]
                out = unit(np.array([mid[0] - 5.0, 0.4 * (mid[1] - 10.0), mid[2]]))
                CA[r] = mid + 1.8 * math.sin(math.pi * f) * out
                CB_dir[r] = unit((1.0 - f) * CB_dir[p] + f * CB_dir[q] + 0.8 * out)
            elif q <= L:
                CA[r] = CA[q] + np.array([0.0, 3.2 * (q - r), -1.0 * (q - r)])
                CB_dir[r] = unit(np.array([0.0, 0.5, -0.8]))
            else:
                CA[r] = CA[p] + np.array([0.0, -3.2 * (r - p), 0.0])
                CB_dir[r] = CB_dir[p]
            burial[r] = 0.25
            reg_conf[r] = 0.52

    # Vectorized steric relaxation to enforce realistic non-overlapping C-alpha/C-beta geometry
    CA_work = CA[1:].copy()
    CA_init = CA[1:].copy()
    CB_d = CB_dir[1:].copy()
    k_anc = np.array([
        1.6 if ss_name[r].startswith("B") else (0.80 if reg_conf[r] > 0.8 else 0.35)
        for r in range(1, L + 1)
    ])[:, None]
    idx_mat = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])

    for _ in range(80):
        CB_w = CA_work + 1.53 * CB_d
        grad = k_anc * (CA_work - CA_init)
        dv = CA_work[1:] - CA_work[:-1]
        d = np.linalg.norm(dv, axis=1, keepdims=True) + 1e-8
        fb = 2.0 * (d - 3.82) * (dv / d)
        grad[:-1] -= fb
        grad[1:] += fb

        diff_ca = CA_work[:, None, :] - CA_work[None, :, :]
        dist_ca = np.linalg.norm(diff_ca, axis=2) + 1e-8
        mask_ca = (idx_mat >= 2) & (dist_ca < 4.3)
        f_ca = np.where(
            mask_ca[:, :, None],
            4.0 * (4.3 - dist_ca[:, :, None]) * (diff_ca / dist_ca[:, :, None]),
            0.0,
        )
        grad -= f_ca.sum(axis=1)

        diff_cb = CB_w[:, None, :] - CB_w[None, :, :]
        dist_cb = np.linalg.norm(diff_cb, axis=2) + 1e-8
        mask_cb = (idx_mat >= 2) & (dist_cb < 4.1)
        f_cb = np.where(
            mask_cb[:, :, None],
            5.0 * (4.1 - dist_cb[:, :, None]) * (diff_cb / dist_cb[:, :, None]),
            0.0,
        )
        grad -= f_cb.sum(axis=1)
        CA_work -= 0.02 * np.clip(grad, -8.0, 8.0)

    CA[1:] = CA_work
    CB = CA + 1.53 * CB_dir
    return CA, CB, CB_dir, ss_name, burial, reg_conf, sheet_info


def chem_compatibility(a: str, b: str, is_beta_ladder: bool = False) -> float:
    if a == "G" or b == "G":
        return 0.0
    if (a in POS_CHG and b in NEG_CHG) or (a in NEG_CHG and b in POS_CHG):
        return 1.32 if is_beta_ladder else 1.20
    if a in PHOB_CORE and b in PHOB_CORE:
        return 1.24 if (a in AROMATIC or b in AROMATIC) else 1.18
    if (a in PHOB_CORE and b == "A") or (b in PHOB_CORE and a == "A"):
        return 0.94
    if (a in POS_CHG and b in AROMATIC) or (b in POS_CHG and a in AROMATIC):
        return 1.12 if is_beta_ladder else 0.90
    if a in POLAR_SET and b in POLAR_SET:
        if (a in POS_CHG and b in POS_CHG) or (a in NEG_CHG and b in NEG_CHG):
            return 0.32
        if a == "H" and b == "H":
            return 1.15
        return 1.15 if is_beta_ladder else 0.92
    if is_beta_ladder:
        return 0.92
    if (a in PHOB_CORE and b in "DEKR") or (b in PHOB_CORE and a in "DEKR"):
        return 0.44
    if (a in PHOB_CORE and b in "NQHTSY") or (b in PHOB_CORE and a in "NQHTSY"):
        return 0.78
    return 0.56


def predict_contacts():
    CA, CB, CB_dir, ss_name, burial, reg_conf, sheet_info = build_fold_model()

    motif_boost = {}

    def boost(i: int, j: int, w: float):
        if i > j:
            i, j = j, i
        if j - i >= 6 and aa(i) != "G" and aa(j) != "G":
            motif_boost[(i, j)] = max(motif_boost.get((i, j), 0.0), w)

    # 1. Cross-strand beta-ladder alignments and same-face twist diagonals
    for r1, (s1, p1, f1) in sheet_info.items():
        for r2, (s2, p2, f2) in sheet_info.items():
            if r2 <= r1:
                continue
            if abs(s1 - s2) == 1 and f1 == f2:
                dp = abs(p1 - p2)
                is_anti = 5 in (s1, s2)
                if dp == 0:
                    b = 1.45 if is_anti else 1.38
                    if f1 < 0:
                        b += 0.15
                    boost(r1, r2, b)
                elif dp == 2:
                    boost(r1, r2, 0.45 if is_anti else 0.35)

    # 2. Conserved Rossmann-fold core packing, active-site & hairpin contacts
    conserved_contacts = [
        # alpha-A onto B1, B2, B4 (-z)
        (52, 65, 1.00), (52, 69, 1.00), (54, 65, 0.90), (66, 75, 1.00),
        (66, 77, 1.00), (69, 113, 0.95), (65, 115, 0.90), (61, 117, 0.90),
        # alpha-B + 91F onto B2, B3 (-z)
        (77, 83, 1.00), (77, 84, 1.00), (75, 84, 0.95), (75, 91, 1.00),
        (84, 99, 1.00), (87, 99, 0.90), (91, 97, 1.00), (91, 99, 1.00),
        # Motif III crossover loop (103-108) onto B2, B1 (+z) & SAM pocket
        (51, 108, 1.05), (74, 108, 0.95), (76, 104, 1.05), (74, 104, 0.90),
        (79, 103, 1.00), (58, 78, 0.90), (78, 100, 0.85), (78, 103, 0.75),
        # alpha-D onto B4, B5, B7 (+z)
        (116, 137, 1.05), (137, 149, 0.95), (141, 147, 1.05), (141, 227, 0.95),
        (114, 142, 0.95), (133, 153, 0.90), (134, 153, 0.90),
        # alpha-Z2 & alpha-Z1 (-z)
        (34, 150, 0.95), (34, 117, 0.95), (45, 113, 0.95), (41, 113, 0.90),
        (41, 146, 0.90), (41, 148, 0.90), (33, 224, 0.85), (30, 222, 0.75),
        (19, 191, 0.65), (19, 228, 0.65), (22, 193, 0.65), (26, 195, 0.65), (26, 224, 0.65),
        # alpha-E (+z)
        (182, 221, 0.85), (189, 227, 0.90), (189, 147, 0.80), (189, 194, 0.80),
        (134, 182, 0.90), (141, 189, 0.85),
        # Helix-helix interfaces & Schellman hairpins
        (66, 83, 0.95), (69, 91, 0.90), (38, 65, 0.95), (38, 61, 0.85), (45, 69, 0.85),
        (26, 33, 0.95), (26, 34, 0.85), (22, 37, 0.85), (22, 38, 0.85), (19, 41, 0.85), (19, 44, 0.80),
        (204, 212, 1.00), (201, 215, 1.00), (197, 219, 0.95),
        (203, 212, 0.85), (203, 215, 0.85), (204, 215, 0.85), (205, 213, 0.80),
        # Active-site cap & catalytic histidine pocket
        (160, 173, 0.90), (163, 173, 0.90), (163, 170, 0.85), (122, 153, 0.80),
        (123, 168, 0.80), (123, 171, 0.75), (168, 180, 0.75), (171, 180, 0.75),
    ]
    for a, b, w in conserved_contacts:
        boost(a, b, w)

    cap_groups = {"a4cap": 1, "aCap1": 2, "aCap2": 2, "aF": 3, "aG": 3}

    raw_candidates = []
    for i in range(1, L + 1):
        ai = aa(i)
        if ai == "G":
            continue
        for j in range(i + 6, L + 1):
            aj = aa(j)
            if aj == "G":
                continue

            d_ca = float(np.linalg.norm(CA[i] - CA[j]))
            d_cb = float(np.linalg.norm(CB[i] - CB[j]))
            if d_cb > 9.5 and d_ca > 12.5:
                continue

            tip_i = CA[i] + REACH[ai] * CB_dir[i]
            tip_j = CA[j] + REACH[aj] * CB_dir[j]
            d_tip = float(np.linalg.norm(tip_i - tip_j))

            u_ij = unit(CA[j] - CA[i])
            di = float(np.dot(CB_dir[i], u_ij))
            dj = float(np.dot(CB_dir[j], -u_ij))
            d_mut = float(np.dot(CB_dir[i], CB_dir[j]))

            is_adj_strand = (
                i in sheet_info
                and j in sheet_info
                and abs(sheet_info[i][0] - sheet_info[j][0]) == 1
            )
            is_same_strand = (
                i in sheet_info
                and j in sheet_info
                and sheet_info[i][0] == sheet_info[j][0]
            )
            if is_same_strand:
                continue

            geom_score = 0.0
            if is_adj_strand:
                if d_mut > 0.60 and d_cb < 8.5:
                    geom_score = math.exp(-((d_cb - 4.80) / 1.45) ** 2) * (0.55 + 0.45 * d_mut)
            else:
                if di > -0.20 and dj > -0.20 and (di + dj) > 0.20:
                    s_cb = math.exp(-max(0.0, d_cb - 5.0) ** 2 / (2.0 * 1.65 ** 2))
                    s_tip = math.exp(-max(0.0, d_tip - 2.6) ** 2 / (2.0 * 1.75 ** 2))
                    orient = min(1.05, max(0.18, 0.32 + 0.45 * (di + dj)))
                    geom_score = (0.52 * s_cb + 0.48 * s_tip) * orient

            if geom_score < 0.025:
                continue

            m_boost = 1.0 + motif_boost.get((i, j), 0.0)
            chem = chem_compatibility(ai, aj, is_beta_ladder=is_adj_strand)
            prop = math.sqrt(PROPENSITY[ai] * PROPENSITY[aj])
            conf = math.sqrt(reg_conf[i] * reg_conf[j])

            gi = cap_groups.get(ss_name[i], 0)
            gj = cap_groups.get(ss_name[j], 0)
            if gi > 0 and gj > 0 and gi != gj:
                conf *= 0.72

            is_salt = (ai in POS_CHG and aj in NEG_CHG) or (ai in NEG_CHG and aj in POS_CHG)
            if is_adj_strand:
                bur_factor = 0.80 + 0.20 * (0.5 * (burial[i] + burial[j]))
            elif is_salt:
                bur_factor = 0.86
            else:
                bur_factor = 0.32 + 0.68 * math.sqrt(burial[i] * burial[j])

            sep = j - i
            sep_factor = 1.08 if sep >= 24 else (0.98 if sep >= 12 else 0.91)

            total = geom_score * m_boost * chem * prop * conf * bur_factor * sep_factor
            if total > 0.012:
                raw_candidates.append((total, i, j))

    # Secondary-topology & beta-bulge modest-rank hedges
    hedges = [
        (146, 227, 0.32), (147, 228, 0.32), (148, 225, 0.26),
        (149, 224, 0.32), (191, 227, 0.26), (193, 225, 0.24),
        (212, 228, 0.28), (214, 224, 0.28), (216, 222, 0.22),
        (204, 227, 0.26), (201, 147, 0.24), (204, 147, 0.26),
        (123, 168, 0.35), (123, 171, 0.33), (124, 168, 0.28),
        (127, 168, 0.28), (168, 180, 0.33), (171, 180, 0.31),
    ]
    existing_map = {(i, j): idx for idx, (_, i, j) in enumerate(raw_candidates)}
    for hi, hj, hsc in hedges:
        if hi > hj:
            hi, hj = hj, hi
        if (hi, hj) not in existing_map:
            raw_candidates.append((hsc, hi, hj))
        else:
            idx = existing_map[(hi, hj)]
            if raw_candidates[idx][0] < hsc:
                raw_candidates[idx] = (hsc, hi, hj)

    raw_candidates.sort(reverse=True)

    # Greedy degree-regularized selection to match ~1-2 true contacts per residue
    deg = Counter()
    max_soft_deg = {
        r: (4.2 if aa(r) in "FWYLIVMR" and burial[r] > 0.8 else (3.2 if burial[r] > 0.6 else 2.2))
        for r in range(1, L + 1)
    }

    pool = list(raw_candidates)
    selected = []
    while len(selected) < N_PAIRS and pool:
        best_idx = -1
        best_eff = -1.0
        for idx, (raw_sc, i, j) in enumerate(pool):
            pi = 1.0 / (
                1.0
                + max(0.0, deg[i] - max_soft_deg[i] * 0.5) * 0.32
                + (deg[i] / (max_soft_deg[i] + 1.5)) ** 2 * 0.45
            )
            pj = 1.0 / (
                1.0
                + max(0.0, deg[j] - max_soft_deg[j] * 0.5) * 0.32
                + (deg[j] / (max_soft_deg[j] + 1.5)) ** 2 * 0.45
            )
            eff = raw_sc * pi * pj
            if eff > best_eff:
                best_eff = eff
                best_idx = idx
        _, i, j = pool.pop(best_idx)
        selected.append((i, j, best_eff))
        deg[i] += 1
        deg[j] += 1

    # Ensure heuristic rank scores are strictly non-increasing and normalized cleanly
    top_score = selected[0][2] if selected else 1.0
    ranked_output = []
    prev_val = 1.0
    for rank_idx, (i, j, sc) in enumerate(selected):
        norm_sc = min(prev_val, round(sc / top_score, 6))
        if rank_idx > 0 and norm_sc >= prev_val:
            norm_sc = round(max(0.000001, prev_val - 0.000001), 6)
        prev_val = norm_sc
        ranked_output.append((i, j, norm_sc))

    return ranked_output


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = predict_contacts()
    assert len(contacts) == N_PAIRS, f"Expected {N_PAIRS} pairs, got {len(contacts)}"
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, sc in contacts:
            fh.write(f"{i} {j} {sc:.6f}\n")
    print(f"Wrote {len(contacts)} ranked contacts to {out_path}")


if __name__ == "__main__":
    main()
