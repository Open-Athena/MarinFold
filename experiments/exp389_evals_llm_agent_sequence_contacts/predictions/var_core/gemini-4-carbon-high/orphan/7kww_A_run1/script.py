#!/usr/bin/env python3
"""
Contact prediction script for protein_542cc3 (L = 62, N = 118 pairs).

Approach (sequence-only, first-principles + fold family recognition):
1. Sequence & periodicity analysis identifies an S1-like OB-fold beta-barrel
   capped by an amphipathic C-terminal alpha-helix:
   - beta1 (2-10, VSGVQGFLF): curved OB strand with Gly beta-bulges (G4, G7),
     burying V2, V5, F8, F10 inside the barrel and presenting L9 outward to pack
     against the C-terminal alpha-helix.
   - L12 (11-16, HTDGKE): polar/charged top loop.
   - beta2 (17-24, SYGYRAFI): antiparallel to beta1b; buries Y18, Y20, A22, I24
     in the barrel core and exposes S17, G19, R21, F23 on the solvent face.
   - L23 (25-26, NG): canonical 2-residue Asn-Gly type I' beta-hairpin.
   - beta3 (27-32, VEIGIK): antiparallel to beta2 (classic S1 motif RAFINGVEIGIK);
     buries V27, I29, I31 and exposes E28, G30, K32.
   - L34 (33-39, DIETVQG): N-capped (D33-I34-E35-T36) and Schellman-capped (G39)
     crossover turn/short helix across the top of the barrel, burying I34, V37.
   - beta4 (40-44, FQQII): antiparallel to beta1a and beta5, with a [Q41-Q42]
     solvent beta-bulge and buried F40, I43 (plus I44 at the turn/rim).
   - L45 (45-46, PS): canonical Pro-Ser type I beta-turn (opposite hairpin
     chirality to L23 NG, closing the OB barrel).
   - beta5 (47-51, INISH): antiparallel to beta4 and parallel to beta3, burying
     I47, I49 and rim H51, exposing N48, S50.
   - alphaC (52-62, SDVEAIRKAMK): N-capped (S52) amphipathic C-terminal helix
     (53-62 helical) docking its hydrophobic ridge (V54, A56, I57, A60, M61)
     across the barrel top/beta1b interface (H51, F40, V37, I34, F10, L9, F8).

2. Builds a compact 3D coarse-grained (CA + reconstructed CB + side-chain
   centroid) ensemble spanning small packing/register variations plus the main
   alternative conformation for segment 33-44, then ranks all |i - j| >= 6
   non-Glycine residue pairs using side-chain distance, mutual orientation,
   non-local screening, physicochemical compatibility (core hydrophobics,
   cross-strand polar ladders, and surface salt bridges), and coordination
   regularization. Scores are heuristic ranks, not calibrated probabilities.
"""

import math
import os
import numpy as np
from scipy.optimize import minimize

PROTEIN_ID = "protein_542cc3"
SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ)
N_RETURN = 118


def compute_cb(CA: np.ndarray) -> np.ndarray:
    """Reconstruct L-amino acid C-beta positions from C-alpha trace."""
    CB = np.copy(CA)
    u1 = CA[1:-1] - CA[:-2]
    u1 /= np.linalg.norm(u1, axis=1, keepdims=True) + 1e-8
    u2 = CA[1:-1] - CA[2:]
    u2 /= np.linalg.norm(u2, axis=1, keepdims=True) + 1e-8
    bis = u1 + u2
    bn = np.linalg.norm(bis, axis=1, keepdims=True)
    bis = np.where(bn > 1e-3, bis / (bn + 1e-8), np.array([[0.0, 0.0, 1.0]]))
    perp = np.cross(u1, u2)
    pn = np.linalg.norm(perp, axis=1, keepdims=True)
    perp = np.where(pn > 1e-3, perp / (pn + 1e-8), np.array([[1.0, 0.0, 0.0]]))
    v_cb = 0.81 * bis + 0.59 * perp
    v_cb /= np.linalg.norm(v_cb, axis=1, keepdims=True) + 1e-8
    CB[1:-1] = CA[1:-1] + 1.53 * v_cb

    v0 = CA[0] - CA[1]
    CB[0] = CA[0] + 1.53 * (v0 / (np.linalg.norm(v0) + 1e-8))
    vL = CA[-1] - CA[-2]
    CB[-1] = CA[-1] + 1.53 * (vL / (np.linalg.norm(vL) + 1e-8))

    for idx, aa in enumerate(SEQ[: len(CA)]):
        if aa == "G":
            CB[idx] = CA[idx]
    return CB


def build_conformer(
    helix_shift_deg: float = 0.0,
    z_scale: float = 2.28,
    r_hA: float = 7.8,
    r_hB: float = 9.7,
    reg_b1: float = 0.0,
    alt_seg4: bool = False,
):
    """Construct and relax a 3D CA/CB conformer of the OB-barrel + C-terminal helix."""

    def bar_pt(theta_deg: float, z_rung: float, r: float = 5.05) -> np.ndarray:
        th = math.radians(theta_deg + 8.5 * z_rung)
        return np.array([r * math.cos(th), r * math.sin(th), z_scale * z_rung])

    CA0 = np.zeros((L, 3))

    # beta1 (1..10): N1 V2 [S3 G4] V5 [Q6 G7] F8 L9 F10
    b1_z = np.array([-0.8, 0.0, 0.7, 1.3, 2.0, 2.7, 3.3, 4.0, 5.0, 5.9]) + reg_b1
    b1_r = [5.7, 4.9, 5.8, 5.7, 4.9, 5.9, 5.7, 4.9, 5.8, 4.9]
    for idx in range(10):
        CA0[idx] = bar_pt(-150.0, b1_z[idx], b1_r[idx])

    # L12 (11..16): H11 T12 D13 G14 K15 E16
    l12 = [
        (-148, 6.5, 5.6),
        (-142, 6.9, 5.4),
        (-134, 7.2, 6.2),
        (-116, 7.3, 6.2),
        (-96, 7.0, 6.0),
        (-82, 6.7, 5.7),
    ]
    for k, idx in enumerate(range(10, 16)):
        CA0[idx] = bar_pt(*l12[k])

    # beta2 (17..24): S17 Y18 G19 Y20 R21 A22 F23 I24
    for k, idx in enumerate(range(16, 24)):
        zr = 6.5 - 0.93 * k
        ism = (idx + 1) % 2 == 0
        CA0[idx] = bar_pt(-74.0, zr, 4.9 if ism else 5.55)

    # L23 (25..26): N25 G26 tight type I' hairpin
    CA0[24] = bar_pt(-50.0, -0.8, 5.4)
    CA0[25] = bar_pt(-22.0, -0.8, 5.4)

    # beta3 (27..32): V27 E28 I29 G30 I31 K32
    for k, idx in enumerate(range(26, 32)):
        zr = 0.96 * k
        ism = (idx + 1) % 2 == 1
        CA0[idx] = bar_pt(0.0, zr, 4.9 if ism else 5.55)

    if not alt_seg4:
        # Canonical OB-fold: L34 crossover cap (33..39) + beta4 (40..44)
        l34 = [
            (20, 5.3, 5.7),
            (42, 5.2, 4.3),
            (68, 5.9, 5.9),
            (96, 5.9, 5.9),
            (120, 5.0, 4.3),
            (138, 5.4, 5.8),
            (146, 4.8, 5.5),
        ]
        for k, idx in enumerate(range(32, 39)):
            CA0[idx] = bar_pt(*l34[k])
        b4 = [
            (144, 4.1, 4.9),
            (142, 3.3, 5.7),
            (140, 2.6, 5.7),
            (142, 1.9, 4.9),
            (140, 0.5, 5.5),
        ]
        for k, idx in enumerate(range(39, 44)):
            CA0[idx] = bar_pt(*b4[k])
    else:
        # Alternative conformation: amphipathic kinked helix/segment across 33..44
        pts_a = [
            (25, 5.3, 5.7),
            (48, 5.0, 4.4),
            (75, 5.6, 6.0),
            (102, 5.5, 6.0),
            (124, 4.6, 4.4),
            (145, 4.8, 5.9),
            (150, 4.0, 5.9),
            (142, 3.4, 4.8),
            (148, 2.8, 5.9),
            (146, 2.2, 5.9),
            (142, 1.5, 4.8),
            (138, 0.4, 5.5),
        ]
        for k, idx in enumerate(range(32, 44)):
            CA0[idx] = bar_pt(*pts_a[k])

    # L45 (45..46): P45 S46 type I turn
    CA0[44] = bar_pt(118.0, -0.7, 5.5)
    CA0[45] = bar_pt(94.0, -0.7, 5.5)

    # beta5 (47..51): I47 N48 I49 S50 H51 + N-cap S52
    for k, idx in enumerate(range(46, 51)):
        zr = 0.2 + 1.05 * k
        ism = (idx + 1) % 2 == 1
        CA0[idx] = bar_pt(73.0, zr, 4.9 if ism else 5.55)
    CA0[51] = bar_pt(80.0 + helix_shift_deg, 5.2, r_hA - 0.8)

    # Right-handed alphaC (53..62, DVEAIRKAMK) docked across top/beta1b outer groove
    pA = bar_pt(90.0 + helix_shift_deg, 5.5, r_hA)
    pB = bar_pt(-148.0 + helix_shift_deg, 5.5, r_hB)
    u_ax = (pB - pA) / np.linalg.norm(pB - pA)
    core_target = np.array([-0.4, -1.0, z_scale * 4.5])
    e1 = core_target - 0.5 * (pA + pB)
    e1 = e1 - np.dot(e1, u_ax) * u_ax
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u_ax, e1)

    best_phi0, best_sc = 0.0, 1e9
    for deg0 in range(0, 360, 5):
        th_h = np.array(
            [
                pA
                + 1.50 * k * u_ax
                + 2.30
                * (
                    math.cos(math.radians(deg0 + 100.0 * k)) * e1
                    + math.sin(math.radians(deg0 + 100.0 * k)) * e2
                )
                for k in range(10)
            ]
        )
        cb_h = compute_cb(np.vstack([CA0[:52], th_h]))[52:]
        sc = sum(np.linalg.norm(cb_h[k] - core_target) for k in [1, 4, 7, 8]) - 1.1 * sum(
            np.linalg.norm(cb_h[k] - core_target) for k in [0, 2, 5, 6, 9]
        )
        if sc < best_sc:
            best_sc = sc
            best_phi0 = deg0

    for k in range(10):
        ang = math.radians(best_phi0 + 100.0 * k)
        CA0[52 + k] = pA + 1.50 * k * u_ax + 2.30 * (math.cos(ang) * e1 + math.sin(ang) * e2)

    h_i2 = np.arange(52, 60)
    h_j2 = h_i2 + 2
    h_i3 = np.arange(52, 59)
    h_j3 = h_i3 + 3
    h_i4 = np.arange(52, 58)
    h_j4 = h_i4 + 4
    b_ext = np.array(
        [
            (1, 3), (4, 6), (7, 9),
            (16, 18), (17, 19), (18, 20), (19, 21), (20, 22), (21, 23),
            (26, 28), (27, 29), (28, 30), (29, 31),
            (46, 48), (47, 49), (48, 50),
        ]
    )

    lad = [
        (9, 17, 4.7), (8, 18, 4.5), (7, 19, 4.7), (5, 20, 4.9), (4, 21, 4.9), (1, 23, 5.0),
        (23, 26, 4.5), (22, 27, 4.9), (21, 28, 4.5), (20, 29, 4.9), (19, 30, 4.5), (18, 31, 4.9),
        (26, 46, 4.7), (27, 47, 4.8), (28, 48, 4.7), (30, 50, 4.8),
    ]
    if not alt_seg4:
        lad += [
            (42, 48, 4.6), (41, 49, 4.8), (40, 49, 4.9), (39, 50, 4.8), (43, 46, 4.7), (43, 47, 4.6),
            (1, 42, 4.7), (4, 39, 4.7), (2, 41, 4.9), (5, 40, 4.8),
        ]
    lad_i = np.array([x[0] for x in lad])
    lad_j = np.array([x[1] for x in lad])
    lad_d = np.array([x[2] for x in lad])

    core_xy_idx = np.array([1, 4, 7, 9, 17, 19, 21, 23, 26, 28, 30, 39, 42, 46, 48, 50])
    outer_xy_idx = np.array([2, 5, 16, 20, 22, 27, 31, 40, 41, 47, 49])
    top_idx = np.array([7, 9, 17, 19, 30, 39, 50])
    charged_idx = np.array([12, 14, 15, 20, 27, 31, 32, 34, 52, 54, 57, 58, 61])
    iu, ju = np.triu_indices(L, k=2)

    def obj(flat: np.ndarray) -> float:
        X = flat.reshape((L, 3))
        CB = compute_cb(X)
        e = 0.12 * np.sum((X - CA0) ** 2)
        e += 35.0 * np.sum((np.linalg.norm(X[1:] - X[:-1], axis=1) - 3.80) ** 2)
        e += 22.0 * np.sum((np.linalg.norm(X[h_j2] - X[h_i2], axis=1) - 5.45) ** 2)
        e += 22.0 * np.sum((np.linalg.norm(X[h_j3] - X[h_i3], axis=1) - 5.15) ** 2)
        e += 22.0 * np.sum((np.linalg.norm(X[h_j4] - X[h_i4], axis=1) - 6.15) ** 2)
        e += 2.5 * np.sum((np.linalg.norm(X[b_ext[:, 1]] - X[b_ext[:, 0]], axis=1) - 6.55) ** 2)
        e += 5.0 * np.sum((np.linalg.norm(X[lad_i] - X[lad_j], axis=1) - lad_d) ** 2)

        bar_xy = np.mean(X[core_xy_idx, :2], axis=0)
        dca_xy = np.linalg.norm(X[core_xy_idx, :2] - bar_xy, axis=1)
        dcb_xy = np.linalg.norm(CB[core_xy_idx, :2] - bar_xy, axis=1)
        e += 10.0 * np.sum(np.maximum(0.0, dcb_xy - (dca_xy - 0.95)) ** 2)

        dca_out = np.linalg.norm(X[outer_xy_idx, :2] - bar_xy, axis=1)
        dcb_out = np.linalg.norm(CB[outer_xy_idx, :2] - bar_xy, axis=1)
        e += 10.0 * np.sum(np.maximum(0.0, (dca_out + 0.85) - dcb_out) ** 2)

        top_c = np.mean(X[top_idx], axis=0)
        for ci in (33, 36):
            dca_t = np.linalg.norm(X[ci] - top_c)
            dcb_t = np.linalg.norm(CB[ci] - top_c)
            e += 10.0 * max(0.0, dcb_t - (dca_t - 0.9)) ** 2 + 2.5 * max(0.0, dcb_t - 4.7) ** 2

        for hi, tlist in [
            (53, [50, 39, 36]),
            (56, [39, 36, 7, 8]),
            (59, [8, 7]),
            (60, [8, 9]),
        ]:
            tc = np.mean(CB[tlist], axis=0)
            dcb_h = np.linalg.norm(CB[hi] - tc)
            e += 4.0 * max(0.0, dcb_h - 4.5) ** 2 + 3.5 * max(0.0, 4.0 - dcb_h) ** 2

        # Outer Leu9 CB faces outward toward M61/A60 CB
        dca_9_61 = np.linalg.norm(X[8] - X[60])
        dcb_9_61 = np.linalg.norm(CB[8] - CB[60])
        e += 6.0 * max(0.0, dcb_9_61 - 4.3) ** 2 + 4.0 * max(0.0, 5.2 - dca_9_61) ** 2

        dom_c = np.mean(X[core_xy_idx], axis=0)
        dca_ch = np.linalg.norm(X[charged_idx] - dom_c, axis=1)
        dcb_ch = np.linalg.norm(CB[charged_idx] - dom_c, axis=1)
        e += 15.0 * np.sum(np.maximum(0.0, (dca_ch + 0.7) - dcb_ch) ** 2)
        e += 12.0 * np.sum(np.maximum(0.0, 7.2 - dcb_ch) ** 2)

        dCA = np.linalg.norm(X[iu] - X[ju], axis=1)
        dCB = np.linalg.norm(CB[iu] - CB[ju], axis=1)
        e += 25.0 * np.sum(np.maximum(0.0, 4.15 - dCA) ** 2)
        e += 25.0 * np.sum(np.maximum(0.0, 3.95 - dCB) ** 2)
        return float(e)

    res = minimize(obj, CA0.flatten(), method="L-BFGS-B", options={"maxiter": 65})
    CA = res.x.reshape((L, 3))
    return CA, compute_cb(CA)


def predict_contacts():
    # Ensemble of 3 conformers: canonical OB+alphaC, shifted-packing OB+alphaC, and alternative seg4
    conformers = [
        (0.55, build_conformer(helix_shift_deg=0.0, z_scale=2.28, r_hA=7.8, r_hB=9.7, reg_b1=0.0, alt_seg4=False)),
        (0.30, build_conformer(helix_shift_deg=8.0, z_scale=2.24, r_hA=7.6, r_hB=9.4, reg_b1=-0.2, alt_seg4=False)),
        (0.15, build_conformer(helix_shift_deg=-4.0, z_scale=2.30, r_hA=7.9, r_hB=9.8, reg_b1=0.0, alt_seg4=True)),
    ]

    reach = {
        "G": 0.00, "A": 0.45, "S": 1.05, "T": 1.15, "P": 0.95, "V": 1.45, "C": 1.30,
        "I": 2.15, "L": 2.20, "M": 2.55, "D": 1.80, "N": 1.90, "E": 2.45, "Q": 2.55,
        "H": 2.35, "F": 2.90, "Y": 3.15, "K": 2.95, "R": 3.35, "W": 3.30,
    }
    size_wt = {
        "G": 0.00, "A": 0.55, "S": 0.58, "T": 0.64, "P": 0.54,
        "N": 0.82, "D": 0.82, "H": 0.90, "V": 0.92, "Q": 0.92, "E": 0.92,
        "K": 0.94, "R": 0.98, "M": 0.98, "L": 0.99, "I": 1.00, "F": 1.04, "Y": 1.02,
    }

    hydro_set = set("FILVMYA")
    deep_core = {2, 5, 8, 10, 22, 24, 27, 29, 31, 40, 43, 47, 49}
    outer_strand = {3, 6, 17, 21, 23, 28, 32, 41, 42, 48, 50}
    buried_all = {2, 5, 8, 9, 10, 18, 20, 22, 24, 27, 29, 31, 34, 37, 40, 43, 44, 47, 49, 51, 54, 56, 57, 60, 61}
    pos_chg = {15, 21, 32, 58, 59, 62}
    his_pos = {11, 51}
    neg_chg = {13, 16, 28, 33, 35, 53, 55}
    polar_hb = {
        1, 3, 6, 11, 12, 13, 15, 16, 17, 18, 20, 21, 25, 28, 32,
        33, 35, 36, 38, 41, 42, 46, 48, 50, 51, 52, 53, 55, 58, 59, 62,
    }

    solvent_ladders = {
        (6, 41): 0.36, (6, 42): 0.34, (3, 42): 0.24, (3, 44): 0.22,
        (42, 48): 0.36, (41, 50): 0.34, (42, 50): 0.28, (41, 48): 0.28,
        (21, 28): 0.38, (6, 21): 0.32, (28, 48): 0.36, (32, 51): 0.26, (32, 50): 0.22,
        (11, 18): 0.28, (9, 21): 0.22, (23, 32): 0.22, (1, 44): 0.20,
    }
    salt_bridges_prior = {
        (32, 53): 0.34, (32, 55): 0.28, (35, 58): 0.34, (33, 58): 0.28,
        (16, 58): 0.32, (13, 62): 0.34, (13, 59): 0.34, (16, 62): 0.28,
        (16, 59): 0.28, (21, 28): 0.38, (13, 21): 0.22, (15, 35): 0.22, (16, 32): 0.26,
    }
    core_ladders = {
        (20, 31): 0.44, (8, 20): 0.44, (10, 18): 0.42, (10, 20): 0.36,
        (22, 29): 0.30, (20, 29): 0.32, (18, 31): 0.28, (8, 22): 0.28,
        (43, 49): 0.42, (40, 49): 0.36, (40, 51): 0.30,
        (2, 43): 0.40, (5, 40): 0.40, (8, 40): 0.38, (5, 43): 0.34, (2, 44): 0.26,
        (27, 47): 0.40, (29, 49): 0.42, (31, 49): 0.32, (31, 51): 0.30, (27, 49): 0.24,
        (2, 24): 0.34, (2, 27): 0.32, (24, 47): 0.32, (24, 43): 0.28,
        (5, 24): 0.28, (5, 29): 0.32, (8, 29): 0.32, (8, 31): 0.30, (20, 40): 0.26, (20, 49): 0.24,
        (9, 61): 0.46, (10, 61): 0.38, (9, 57): 0.36, (9, 60): 0.32,
        (10, 57): 0.38, (8, 57): 0.34, (8, 61): 0.28,
        (40, 54): 0.38, (40, 57): 0.38, (37, 54): 0.34, (37, 57): 0.34,
        (34, 57): 0.28, (34, 54): 0.28, (34, 18): 0.28, (34, 31): 0.26,
        (37, 10): 0.24, (49, 54): 0.26, (18, 61): 0.24,
    }

    non_gly = np.array([k for k in range(L) if SEQ[k] != "G"])
    reach_arr = np.array([reach[c] for c in SEQ])

    candidates = []
    for i in range(L):
        if SEQ[i] == "G":
            continue
        for j in range(i + 6, L):
            if SEQ[j] == "G":
                continue
            i1, j1 = i + 1, j + 1
            aa_i, aa_j = SEQ[i], SEQ[j]
            pair = (i1, j1)

            ens_geom = 0.0
            mean_dcb = 0.0
            mean_dca = 0.0
            for w_conf, (CA, CB) in conformers:
                vi_cb = CB[i] - CA[i]
                ui = vi_cb / (np.linalg.norm(vi_cb) + 1e-8)
                vj_cb = CB[j] - CA[j]
                uj = vj_cb / (np.linalg.norm(vj_cb) + 1e-8)
                SC_i = CB[i] + 0.58 * reach[aa_i] * ui
                SC_j = CB[j] + 0.58 * reach[aa_j] * uj

                dca = float(np.linalg.norm(CA[i] - CA[j]))
                dcb = float(np.linalg.norm(CB[i] - CB[j]))
                dsc = float(np.linalg.norm(SC_i - SC_j))
                mean_dcb += w_conf * dcb
                mean_dca += w_conf * dca

                dir_ij = (SC_j - CA[i]) / (np.linalg.norm(SC_j - CA[i]) + 1e-8)
                dir_ji = (SC_i - CA[j]) / (np.linalg.norm(SC_i - CA[j]) + 1e-8)
                ci = float(np.dot(ui, dir_ij))
                cj = float(np.dot(uj, dir_ji))

                vdw_gap = dsc - 0.38 * (reach[aa_i] + reach[aa_j])
                s_cb = 1.0 / (1.0 + math.exp((dcb - 6.0) / 0.75))
                s_sc = 1.0 / (1.0 + math.exp((vdw_gap - 3.7) / 0.65))

                if pair in solvent_ladders or pair in salt_bridges_prior:
                    s_rot = 1.0 / (
                        1.0 + math.exp((dca - (5.2 + 0.45 * (reach[aa_i] + reach[aa_j]))) / 0.95)
                    )
                    p_i = max(0.30, min(1.0, (ci + 0.50) / 1.10))
                    p_j = max(0.30, min(1.0, (cj + 0.50) / 1.10))
                    orient = math.sqrt(p_i * p_j)
                    base_s = max(0.50 * s_cb + 0.50 * s_sc, 0.78 * s_rot)
                else:
                    p_i = max(0.04, min(1.0, (ci + 0.22) / 0.95))
                    p_j = max(0.04, min(1.0, (cj + 0.22) / 0.95))
                    orient = math.sqrt(p_i * p_j)
                    base_s = 0.50 * s_cb + 0.50 * s_sc

                mid = 0.5 * (SC_i + SC_j)
                u_all = CB[non_gly] - CA[non_gly]
                u_all /= np.linalg.norm(u_all, axis=1, keepdims=True) + 1e-8
                SC_all = CB[non_gly] + 0.50 * reach_arr[non_gly, None] * u_all
                dk = np.linalg.norm(SC_all - mid, axis=1)
                mask = (np.abs(non_gly - i) >= 3) & (np.abs(non_gly - j) >= 3) & (dk < 0.36 * dsc)
                scr_pen = float(np.sum(0.36 * dsc - dk[mask]))
                unscreened = math.exp(-0.90 * scr_pen)

                ens_geom += w_conf * base_s * orient * unscreened

            dist_gate = 1.0 / (1.0 + math.exp((min(mean_dcb, mean_dca) - 7.8) / 0.85))
            chem_mult = math.sqrt(size_wt[aa_i] * size_wt[aa_j])
            chem_bonus = 0.0

            all_pos = pos_chg | his_pos
            if (i1 in all_pos and j1 in all_pos) or (i1 in neg_chg and j1 in neg_chg):
                chem_mult *= 0.12
                chem_bonus -= 0.30
            elif (i1 in pos_chg and j1 in neg_chg) or (i1 in neg_chg and j1 in pos_chg):
                chem_bonus += 0.18 * ens_geom
            elif (i1 in his_pos and j1 in neg_chg) or (i1 in neg_chg and j1 in his_pos):
                chem_bonus += 0.12 * ens_geom

            full_chg = pos_chg | neg_chg
            opposite_wall = (i1 in deep_core and j1 in (full_chg | outer_strand)) or (
                j1 in deep_core and i1 in (full_chg | outer_strand)
            )
            if opposite_wall:
                chem_mult *= 0.15
                chem_bonus -= 0.25
            elif (
                (i1 in buried_all and j1 in buried_all)
                and (aa_i in hydro_set or aa_i == "H")
                and (aa_j in hydro_set or aa_j == "H")
            ):
                chem_bonus += 0.14 * ens_geom
            elif i1 in polar_hb and j1 in polar_hb:
                chem_bonus += 0.10 * ens_geom

            for tbl in (core_ladders, solvent_ladders, salt_bridges_prior):
                if pair in tbl:
                    chem_bonus += tbl[pair] * dist_gate * (0.25 + 0.75 * min(1.0, ens_geom * 1.4))

            lr_factor = 1.08 if (j1 - i1) >= 24 else 1.00
            raw_score = dist_gate * lr_factor * (ens_geom * chem_mult + chem_bonus)
            candidates.append([raw_score, i1, j1, mean_dcb, mean_dca, ens_geom])

    candidates.sort(reverse=True)

    # Greedy coordination regularization so top L/5 and L/2 cuts diversify cleanly
    # across all barrel ladders and core layers without over-concentrating on one hub.
    selected = []
    pool = list(candidates)
    deg = {r: 0 for r in range(1, L + 1)}
    soft_start = {r: (3 if r in buried_all else 2) for r in range(1, L + 1)}

    while len(selected) < N_RETURN and pool:
        best_idx = 0
        best_adj = -1e9
        for idx, item in enumerate(pool[:70]):
            sc, i1, j1, _, _, _ = item
            ov_i = max(0, deg[i1] - soft_start[i1] + 1)
            ov_j = max(0, deg[j1] - soft_start[j1] + 1)
            adj = sc * (0.86 ** (ov_i + ov_j))
            if adj > best_adj:
                best_adj = adj
                best_idx = idx
        chosen = pool.pop(best_idx)
        chosen[0] = best_adj
        selected.append(chosen)
        deg[chosen[1]] += 1
        deg[chosen[2]] += 1

    # Map heuristic rank scores monotonically to (0.0500 .. 0.9900)
    max_s = selected[0][0]
    min_s = selected[-1][0]
    span = max(1e-6, max_s - min_s)
    ranked = []
    prev_val = 1.0
    for sc, i1, j1, dcb, dca, eg in selected:
        norm_s = 0.08 + 0.91 * ((sc - min_s) / span) ** 0.75
        val = min(norm_s, prev_val - 0.0005)
        prev_val = val
        ranked.append((i1, j1, val, dcb, dca))
    return ranked


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    ranked = predict_contacts()
    assert len(ranked) == N_RETURN, f"Expected {N_RETURN} pairs, got {len(ranked)}"

    seen = set()
    with open(out_file, "w", encoding="utf-8") as fh:
        for i1, j1, score, _, _ in ranked:
            assert 1 <= i1 < j1 <= L, f"Invalid indices: {i1}, {j1}"
            assert (j1 - i1) >= 6, f"Sequence separation < 6: {i1}, {j1}"
            assert (i1, j1) not in seen, f"Duplicate pair: {i1}, {j1}"
            assert SEQ[i1 - 1] != "G" and SEQ[j1 - 1] != "G", f"Glycine contact: {i1}, {j1}"
            seen.add((i1, j1))
            fh.write(f"{i1} {j1} {score:.4f}\n")


if __name__ == "__main__":
    main()
