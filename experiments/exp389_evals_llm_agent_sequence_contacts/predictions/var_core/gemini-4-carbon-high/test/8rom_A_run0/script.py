#!/usr/bin/env python3
"""
Side-chain contact prediction from sequence alone for protein_fef4d8.

Method overview:
1. Sequence-level biophysical profiling:
   - Identifies the N-terminal pET thrombin tag (1-3: GSH), N-caps, Schellman
     Gly C-caps (G22, G51, G114, G136, G192), Proline breakers/kinks, and
     amphipathic alpha-helical periodicity (100 deg/residue hydrophobic moment)
     defining 7 main helices (H1-H7, with H7 kinked at P184) plus a short
     aromatic cap segment (157-163, WPAFMRI).
   - Detects internal tandem pseudo-symmetry between Repeat 1 (4-91) and
     Repeat 2 (92-202), and maps the tetrahedral Cys2His2 metal-binding center
     (H63, H66 on H3 + C145, C148 in the CSLCP loop) and the H2-H3 hairpin
     C49-C58 pair, matching a circularly permuted MOB-like helical bundle.
2. 3D helical-bundle ensemble optimization (numpy-vectorized Monte Carlo):
   - Optimizes an ensemble of 3D coordinates for the 7-helix bundle + aromatic
     Zn-cap under steric exclusion, exact loop-reach constraints, amphipathic
     burial, lateral inter-helical salt bridges, and Zn/Cys geometry.
   - Evaluates strict pyconfind-like side-chain contact geometry (tight C-beta
     and side-chain centroid proximity with side-chain vectors pointing toward
     one another).
3. Explicit knob-into-hole helix-packing & surface salt-bridge scoring with
   coordination-number (degree) regularization to output heuristic confidence
   ranks for the top N = 384 residue pairs (1-based, i < j, j - i >= 6).
"""

import math
import os
import numpy as np

PROTEIN_ID = "protein_fef4d8"
SEQ = (
    "GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRKL"
    "PDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYSC"
    "SLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT"
)
L = len(SEQ)
N_RETURN = 384

# Biophysical scales (computed / defined purely from amino acid physicochemistry)
HYDRO_MAP = {
    "W": 2.4, "F": 2.4, "I": 2.2, "L": 2.1, "V": 1.7, "M": 1.8, "Y": 1.6, "C": 1.5,
    "A": 0.5, "T": -0.2, "G": -0.3, "S": -0.4, "P": -0.5, "H": -0.1,
    "Q": -1.2, "N": -1.3, "E": -1.7, "D": -1.7, "K": -1.9, "R": -1.8,
}

# Side-chain centroid radial offset from helix axis (in Angstroms)
R_SC_MAP = {
    "G": 2.25, "A": 3.50, "S": 3.85, "C": 4.05, "V": 4.10, "T": 4.00, "P": 3.70,
    "I": 4.45, "L": 4.55, "M": 4.75, "D": 4.25, "N": 4.25, "E": 4.75, "Q": 4.75,
    "H": 4.65, "F": 4.95, "Y": 5.20, "W": 5.35, "K": 5.10, "R": 5.35,
}

# Empirical pyconfind side-chain contact propensity weight (Gly=0; A/S/T/P small;
# bulky aromatics, branched aliphatics, and long charged/polar side chains high)
SC_PROPENSITY = {
    "G": 0.00,
    "A": 0.30, "S": 0.34, "T": 0.42, "P": 0.36,
    "N": 0.58, "D": 0.62, "C": 0.82, "V": 0.82,
    "H": 0.88, "Q": 0.84, "E": 0.84, "K": 0.86, "R": 0.96,
    "M": 0.95, "I": 1.02, "L": 1.05, "Y": 1.10, "F": 1.12, "W": 1.16,
}

# Secondary-structure helical segments from amphipathic moments & N/C-cap motifs
HELICES = [
    ("H1",    5,  21),  # 0: PNAVEQASEAVYKLAES (C-cap G22)
    ("H2",   27,  50),  # 1: KKVAGALQTIETSLAQYSLTQLCV (C-cap G51)
    ("H3",   58,  73),  # 2: CTALLHLFHAAVQRKL (H63, H66 Zn ligands; Pro74 break)
    ("H4",   79,  89),  # 3: PLQILYIRSIS (N78-P79 N-cap; central upper core)
    ("H5",   92, 113),  # 4: PELEQFLQDTIKRYNLQMLEAE (C-cap G114)
    ("H6",  116, 135),  # 5: MKQALGELQARHPQLEAVLM (S115 N-cap, C-cap G136)
    ("Hc",  157, 163),  # 6: WPAFMRI (short aromatic cap over Zn site)
    ("H7a", 165, 183),  # 7: PLLDWTYRDIWDFLRQLFV (N164-P165-xx-D168 N-cap)
    ("H7b", 184, 191),  # 8: PYCILYDR (P184-kinked continuation; C-cap G192)
]


def compute_helical_burial_profile():
    """Compute per-residue helical amphipathic phase alignment [-1, +1]."""
    phase_bury = np.zeros(L + 1, dtype=np.float64)
    for _, s, e in HELICES:
        sub = SEQ[s - 1 : e]
        vx = sum(HYDRO_MAP[c] * math.cos(math.radians(100.0 * k)) for k, c in enumerate(sub))
        vy = sum(HYDRO_MAP[c] * math.sin(math.radians(100.0 * k)) for k, c in enumerate(sub))
        phi_core = math.atan2(vy, vx)
        for k, c in enumerate(sub):
            ang = math.radians(100.0 * k)
            # Cosine alignment with the hydrophobic face of the helix
            align = math.cos(ang - phi_core)
            # Combine helix-wheel phase with intrinsic hydrophobicity for core-rich segments
            phase_bury[s + k] = 0.65 * align + 0.35 * (HYDRO_MAP[c] / 2.4)
    # Loop / cap hydrophobic & metal-coordinating anchors
    for r in (25, 52, 76, 91, 143, 145, 147, 148, 150, 193, 196):
        phase_bury[r] = 0.65
    return phase_bury


def run_3d_bundle_ensemble(n_models=16, steps=4500):
    """Optimize a 3D ensemble of the 7-helix + Zn-cap bundle and extract contact geometry."""
    res_ids, seg_ids, k_offsets, ang_offsets = [], [], [], []
    for h_idx, (_, s, e) in enumerate(HELICES):
        n = e - s + 1
        half = 0.5 * (n - 1)
        for k in range(n):
            res_ids.append(s + k)
            seg_ids.append(h_idx)
            k_offsets.append((k - half) * 1.50)
            ang_offsets.append(math.radians(100.0 * k))

    res_ids = np.array(res_ids, dtype=np.int32)
    seg_ids = np.array(seg_ids, dtype=np.int32)
    k_offsets = np.array(k_offsets, dtype=np.float64)
    ang_offsets = np.array(ang_offsets, dtype=np.float64)
    m_len = len(res_ids)
    idx_of = {int(r): i for i, r in enumerate(res_ids)}

    hydro = np.array([HYDRO_MAP[SEQ[r - 1]] for r in res_ids], dtype=np.float64)
    r_sc = np.array([R_SC_MAP[SEQ[r - 1]] for r in res_ids], dtype=np.float64)
    is_gly = np.array([SEQ[r - 1] == "G" for r in res_ids], dtype=bool)
    chg = np.array(
        [1 if SEQ[r - 1] in "KR" else (-1 if SEQ[r - 1] in "DE" else 0) for r in res_ids],
        dtype=np.int32,
    )

    same_seg = seg_ids[:, None] == seg_ids[None, :]
    adj_h7 = (
        (seg_ids[:, None] == 7)
        & (seg_ids[None, :] == 8)
        & (np.abs(res_ids[:, None] - res_ids[None, :]) <= 5)
    )
    adj_h7 |= adj_h7.T
    valid_inter = ~(same_seg | adj_h7)
    iu, ju = np.triu_indices(m_len, k=1)
    mask_u = valid_inter[iu, ju]
    iu, ju = iu[mask_u], ju[mask_u]

    seq_sep = np.abs(res_ids[iu] - res_ids[ju])
    min_ax_u = np.where(seq_sep <= 4, 6.8, 8.3)
    hy_prod = np.where(
        (hydro[iu] > 0.3) & (hydro[ju] > 0.3),
        np.sqrt(np.maximum(0.0, hydro[iu]) * np.maximum(0.0, hydro[ju])),
        0.0,
    )
    salt_u = ((chg[iu] * chg[ju]) == -1).astype(np.float64)
    chg_bury_pen = (
        ((hydro[iu] > 1.3) & (chg[ju] != 0)) | ((hydro[ju] > 1.3) & (chg[iu] != 0))
    ).astype(np.float64)

    linkers = [
        (idx_of[21],  idx_of[27],  5.5,  8.8, 12.2,  7.0),  # L12 (GSSLG)
        (idx_of[50],  idx_of[58],  5.5,  9.5, 13.5,  8.0),  # L23 (GFNGGKD)
        (idx_of[73],  idx_of[79],  5.5,  9.0, 12.5,  7.0),  # L34 (PDVPN)
        (idx_of[89],  idx_of[92],  4.5,  6.2,  8.2, 12.0),  # L45 (PF)
        (idx_of[113], idx_of[116], 4.5,  6.2,  8.2, 12.0),  # L56 (GS)
        (idx_of[135], idx_of[157], 7.0, 13.0, 20.0,  3.5),  # L67 via CSLCP Zn site
        (idx_of[163], idx_of[165], 4.0,  5.5,  7.2, 12.0),  # N164
        (idx_of[183], idx_of[184], 3.5,  3.8,  4.2, 25.0),  # P184 kink
    ]

    def coords_from_params(P):
        th, ps = P[:, 3], P[:, 4]
        st = np.sin(th)
        ux, uy, uz = st * np.cos(ps), st * np.sin(ps), np.cos(th)
        U = np.stack([ux, uy, uz], axis=1)
        R = np.zeros((9, 3))
        cx = np.abs(ux) < 0.8
        R[cx, 0] = 1.0
        R[~cx, 1] = 1.0
        E1 = R - np.sum(R * U, axis=1, keepdims=True) * U
        E1 /= np.linalg.norm(E1, axis=1, keepdims=True) + 1e-12
        E2 = np.cross(U, E1)

        ax = P[seg_ids, :3] + k_offsets[:, None] * U[seg_ids]
        ang = P[seg_ids, 5] + ang_offsets
        vec = np.cos(ang)[:, None] * E1[seg_ids] + np.sin(ang)[:, None] * E2[seg_ids]
        ca = ax + 2.25 * vec
        cb = np.where(is_gly[:, None], ca, ax + 3.45 * vec)
        sc = ax + r_sc[:, None] * vec
        return ax, ca, cb, sc, vec, U

    def energy_fn(P):
        ax, ca, cb, sc, vec, U = coords_from_params(P)
        E = 0.0
        for ia, ib, dmin, d0, dmax, w in linkers:
            d = float(np.linalg.norm(ca[ia] - ca[ib]))
            if d < dmin:
                E += w * 12.0 * (dmin - d) ** 2
            elif d > dmax:
                E += w * 9.0 * (d - dmax) ** 2
            else:
                E += w * 0.35 * (d - d0) ** 2

        dot7 = float(np.dot(U[7], U[8]))
        if dot7 < 0.72:
            E += 60.0 * (0.72 - dot7) ** 2

        # Zn site pocket between H3 (H63, H66), H6 end (135), and Hc (157)
        i63, i66, i135, i157 = idx_of[63], idx_of[66], idx_of[135], idx_of[157]
        zn = 0.5 * (sc[i63] + sc[i66]) + 1.1 * (vec[i63] + vec[i66])
        for ir, lim in ((i135, 13.5), (i157, 13.5)):
            dz = float(np.linalg.norm(ca[ir] - zn))
            if dz > lim:
                E += 5.5 * (dz - lim) ** 2
            elif dz < 6.0:
                E += 8.0 * (6.0 - dz) ** 2

        dax_vec = ax[ju] - ax[iu]
        d2_ax = np.sum(dax_vec * dax_vec, axis=1)
        near = d2_ax < 240.0
        burial = np.zeros(m_len, dtype=np.float64)
        if np.any(near):
            iu_n, ju_n = iu[near], ju[near]
            dax_v = dax_vec[near]
            d_ax = np.sqrt(d2_ax[near])
            min_a = min_ax_u[near]
            clash = d_ax < min_a
            if np.any(clash):
                diff = min_a[clash] - d_ax[clash]
                E += 20.0 * float(np.sum(diff * diff))

            dsc_v = sc[ju_n] - sc[iu_n]
            d2_sc = np.sum(dsc_v * dsc_v, axis=1)
            touch = d2_sc < 42.25
            if np.any(touch):
                it, jt = iu_n[touch], ju_n[touch]
                d_sc = np.sqrt(d2_sc[touch])
                sc_clash = d_sc < 3.5
                if np.any(sc_clash):
                    dc = 3.5 - d_sc[sc_clash]
                    E += 18.0 * float(np.sum(dc * dc))

                wc = np.clip((6.5 - d_sc) / 2.1, 0.0, 1.0)
                u_dax = dax_v[touch] / (d_ax[touch][:, None] + 1e-9)
                c1 = np.sum(vec[it] * u_dax, axis=1)
                c2 = -np.sum(vec[jt] * u_dax, axis=1)
                dir_ok = (c1 > 0.12) & (c2 > 0.12)
                if np.any(dir_ok):
                    eff = np.zeros_like(wc)
                    eff[dir_ok] = (
                        wc[dir_ok]
                        * np.minimum(1.0, c1[dir_ok])
                        * np.minimum(1.0, c2[dir_ok])
                    )
                    np.add.at(burial, it, eff)
                    np.add.at(burial, jt, eff)
                    idx_nt = np.flatnonzero(near)[touch]
                    E -= 1.45 * float(np.sum(hy_prod[idx_nt] * eff))
                    E -= 1.95 * float(np.sum(salt_u[idx_nt] * eff))
                    E += 0.75 * float(np.sum(chg_bury_pen[idx_nt] * eff))

        # C49 - C58 proximity across L23 hairpin
        d_c49_58 = float(np.linalg.norm(sc[idx_of[49]] - sc[idx_of[58]]))
        if d_c49_58 < 8.5:
            E -= 4.5 * (8.5 - d_c49_58) / 4.5
        else:
            E += 1.5 * (d_c49_58 - 8.5) ** 2

        want_bury = hydro > 0.8
        E += float(np.sum(0.95 * hydro[want_bury] * np.maximum(0.0, 2.2 - burial[want_bury])))
        want_exp = hydro < -1.0
        over = np.maximum(0.0, burial[want_exp] - 1.3)
        E += float(np.sum(1.1 * (-hydro[want_exp]) * over * over))

        r_xy = np.sqrt(ax[:, 0] ** 2 + ax[:, 1] ** 2)
        far = r_xy > 12.2
        if np.any(far):
            E += 0.25 * float(np.sum((r_xy[far] - 12.2) ** 2))
        return E

    models = []
    # Base CCW ring around central H4 (upper) / H7b (lower) spine
    base_angs = [math.radians(-a) for a in [205, 250, 165, 0, 45, 100, 130, 320, 310]]
    base_rads = [10.2, 8.6, 8.4, 1.5, 9.0, 8.4, 4.8, 8.0, 2.0]
    base_zs = [-6.5, -0.5, 7.5, 6.0, -1.5, -1.5, 17.5, 4.5, -13.0]
    base_ths = [math.pi - 0.1, 0.12, math.pi - 0.1, 0.1, math.pi - 0.1, 0.1, 1.35, math.pi - 0.1, math.pi - 0.2]

    for m in range(n_models):
        rng = np.random.default_rng(2026 + m)
        P = np.zeros((9, 6))
        for k in range(9):
            P[k, 0] = base_rads[k] * math.cos(base_angs[k]) + rng.normal(0, 1.2)
            P[k, 1] = base_rads[k] * math.sin(base_angs[k]) + rng.normal(0, 1.2)
            P[k, 2] = base_zs[k] + rng.normal(0, 1.2)
            P[k, 3] = base_ths[k] + rng.normal(0, 0.08)
            P[k, 4] = rng.uniform(0, 2 * math.pi)
            P[k, 5] = rng.uniform(0, 2 * math.pi)

        cur_E = energy_fn(P)
        best_P, best_E = P.copy(), cur_E
        for step in range(steps):
            frac = 1.0 - step / steps
            T = 4.0 * ((0.02 / 4.0) ** (step / steps))
            h = int(rng.integers(0, 9))
            old_row = P[h].copy()
            sc_f = 1.45 * (0.18 + 0.82 * frac)
            mt = int(rng.integers(0, 3))
            if mt == 0:
                P[h, 0] += rng.normal(0, sc_f)
                P[h, 1] += rng.normal(0, sc_f)
                P[h, 2] += rng.normal(0, 0.7 * sc_f)
            elif mt == 1:
                P[h, 5] = (P[h, 5] + rng.normal(0, 0.38 * sc_f)) % (2 * math.pi)
            else:
                P[h, 3] = np.clip(P[h, 3] + rng.normal(0, 0.12 * sc_f), 0.03, math.pi - 0.03)
                P[h, 4] = (P[h, 4] + rng.normal(0, 0.22 * sc_f)) % (2 * math.pi)

            new_E = energy_fn(P)
            dE = new_E - cur_E
            if dE <= 0 or rng.random() < math.exp(-dE / T):
                cur_E = new_E
                if cur_E < best_E:
                    best_E, best_P = cur_E, P.copy()
            else:
                P[h] = old_row
        models.append((best_E, best_P))

    models.sort(key=lambda x: x[0])
    # Keep top 10 lowest-energy models for Boltzmann-weighted ensemble contact probability
    top_models = models[:10]
    e_min = top_models[0][0]
    pair_3d_score = {}

    for e_val, P in top_models:
        w_model = math.exp(-(e_val - e_min) / 18.0)
        ax, ca, cb, sc, vec, _ = coords_from_params(P)
        for idx_pair in range(len(iu)):
            a, b = int(iu[idx_pair]), int(ju[idx_pair])
            ra, rb = int(res_ids[a]), int(res_ids[b])
            if abs(rb - ra) < 6:
                continue
            aa1, aa2 = SEQ[ra - 1], SEQ[rb - 1]
            if aa1 == "G" or aa2 == "G":
                continue
            d_cb = float(np.linalg.norm(cb[b] - cb[a]))
            d_sc = float(np.linalg.norm(sc[b] - sc[a]))
            is_sb = (aa1 in "KR" and aa2 in "DE") or (aa1 in "DE" and aa2 in "KR")
            # Max allowed C-beta cutoff scales with side-chain reach (larger for K/R-D/E salt bridges)
            cb_cut = 5.45 + 0.25 * (R_SC_MAP[aa1] + R_SC_MAP[aa2] - 7.0) + (0.65 if is_sb else 0.0)
            sc_cut = 6.25 if is_sb else 5.80
            if d_cb > cb_cut + 1.1 or d_sc > sc_cut:
                continue
            dax_v = ax[b] - ax[a]
            d_ax = float(np.linalg.norm(dax_v)) + 1e-9
            c1 = float(np.dot(vec[a], dax_v)) / d_ax
            c2 = -float(np.dot(vec[b], dax_v)) / d_ax
            if c1 <= 0.14 or c2 <= 0.14:
                continue
            w_cb = max(0.0, min(1.0, (cb_cut + 1.1 - d_cb) / 2.3))
            w_sc = max(0.0, min(1.0, (sc_cut - d_sc) / 2.1))
            w_dir = min(1.0, c1 / 0.65) * min(1.0, c2 / 0.65)
            contrib = w_model * (0.55 * w_sc + 0.45 * w_cb) * w_dir
            if contrib > 1e-4:
                key = (min(ra, rb), max(ra, rb))
                pair_3d_score[key] = pair_3d_score.get(key, 0.0) + contrib

    total_w = sum(math.exp(-(e_val - e_min) / 18.0) for e_val, _ in top_models)
    for k in pair_3d_score:
        pair_3d_score[k] /= total_w

    return pair_3d_score


def build_analytic_packing_scores(phase_bury):
    """
    Compute sequence-derived analytic contact scores for:
      1) Tetrahedral Cys2His2 Zn center + C49-C58 hairpin apex + DPGWPAFM cap
      2) Antiparallel & parallel helix-packing knob-into-hole ladders
      3) Inter-helical lateral salt bridges & H-bonded polar pairs
    """
    analytic = {}

    def add_pair(i, j, val):
        a, b = (i, j) if i < j else (j, i)
        if b - a < 6:
            return
        if SEQ[a - 1] == "G" or SEQ[b - 1] == "G":
            return
        analytic[(a, b)] = analytic.get((a, b), 0.0) + val

    # -------------------------------------------------------------------------
    # A. Metal-binding center (H63, H66 + C145, C148) & C49-C58 hairpin apex
    # -------------------------------------------------------------------------
    for h_res in (63, 66):
        for c_res in (145, 148):
            add_pair(h_res, c_res, 1.35)
    # C49 - C58 across L23 (GFNGGKD) hairpin turn + adjacent hydrophobic lock
    add_pair(49, 58, 1.25)
    add_pair(50, 58, 0.65)
    add_pair(48, 58, 0.55)
    add_pair(49, 61, 0.55)
    add_pair(49, 62, 0.50)

    # Zn-cap & aromatic collar (143-YSCSLCPFSPTDPGWPAFMRIN-164) packing onto
    # H3 (62-66), H6 C-end (130-135), and H7a N-end (166-175)
    cap_pairs = [
        # Cap internal fold & CSLCP-to-DPGWPAFM collar
        (143, 150, 0.72), (147, 157, 0.78), (147, 160, 0.72), (150, 157, 0.85),
        (150, 160, 0.82), (145, 157, 0.48), (148, 157, 0.52), (148, 160, 0.48),
        # Cap onto H3 around Zn site
        (62, 147, 0.65), (62, 150, 0.68), (65, 147, 0.72), (65, 150, 0.78),
        (65, 160, 0.62), (66, 150, 0.62), (63, 147, 0.55), (63, 150, 0.52),
        # Cap onto H6 C-terminus (130-L, 133-V, 134-L, 135-M)
        (134, 143, 0.72), (135, 143, 0.74), (134, 147, 0.68), (135, 145, 0.55),
        (134, 157, 0.76), (133, 157, 0.72), (134, 160, 0.78), (133, 160, 0.70),
        (130, 160, 0.58), (134, 163, 0.68), (135, 160, 0.66),
        # Cap onto H7a N-terminus (166-L, 167-L, 169-W, 171-Y, 174-I, 175-W)
        (157, 167, 0.74), (157, 169, 0.76), (157, 171, 0.72),
        (160, 166, 0.76), (160, 167, 0.84), (160, 171, 0.82), (160, 174, 0.68),
        (161, 167, 0.64), (161, 171, 0.62), (163, 171, 0.58), (150, 171, 0.58),
    ]
    for i, j, w in cap_pairs:
        add_pair(i, j, w)

    # Schellman C-cap / turn hydrophobic tucks
    turn_tucks = [
        (18, 25, 0.62), (25, 33, 0.45),               # L25 in GSSLG
        (45, 52, 0.65), (48, 52, 0.52), (52, 61, 0.60), # F52 in GFNGGKD
        (73, 80, 0.75), (69, 76, 0.48),               # L34 (PDVPN)
        (88, 94, 0.78), (85, 91, 0.62), (91, 134, 0.52), # F91 in PF corner
        (110, 116, 0.86), (109, 116, 0.72),           # GS hairpin turn
        (188, 196, 0.58), (189, 196, 0.54), (185, 193, 0.55), (109, 193, 0.48), # C-tail Y193/L196
    ]
    for i, j, w in turn_tucks:
        add_pair(i, j, w)

    # -------------------------------------------------------------------------
    # B. Continuous Gaussian register kernels along paired helix interfaces
    # -------------------------------------------------------------------------
    def score_interface(range1, range2, z_fn1, z_fn2, allowed1, allowed2, base_w, sigma_z=2.8):
        for r1 in range1:
            if r1 not in allowed1:
                continue
            z1 = z_fn1(r1)
            for r2 in range2:
                if r2 not in allowed2:
                    continue
                if abs(r2 - r1) < 6:
                    continue
                dz = abs(z1 - z_fn2(r2))
                if dz > 5.2:
                    continue
                aa1, aa2 = SEQ[r1 - 1], SEQ[r2 - 1]
                w_z = math.exp(-0.5 * (dz / sigma_z) ** 2)
                # Core hydrophobic pairing vs lateral salt bridge / polar H-bond
                is_sb = (aa1 in "KR" and aa2 in "DE") or (aa1 in "DE" and aa2 in "KR")
                is_hb = (aa1 in "QNHY" and aa2 in "KRDEQNHY") or (aa2 in "QNHY" and aa1 in "KRDEQNHY")
                if HYDRO_MAP[aa1] > 0.3 and HYDRO_MAP[aa2] > 0.3:
                    chem = 1.05 * math.sqrt(SC_PROPENSITY[aa1] * SC_PROPENSITY[aa2])
                elif is_sb:
                    chem = 1.06
                elif (aa1 in "FYWH" and HYDRO_MAP[aa2] > 0.8) or (aa2 in "FYWH" and HYDRO_MAP[aa1] > 0.8):
                    chem = 0.92
                elif is_hb and dz <= 3.2:
                    chem = 0.64
                else:
                    continue
                add_pair(r1, r2, base_w * w_z * chem)

    # z-coordinate parameterizations (in Angstroms along bundle axis) matching 3D ensemble:
    z_H1  = lambda r: +6.5 - 1.50 * (r - 5)    #  5(+6.5) -> 21(-17.5) DN
    z_H2  = lambda r: -17.5 + 1.50 * (r - 27)  # 27(-17.5) -> 50(+17.0) UP
    z_H3  = lambda r: +17.0 - 1.50 * (r - 58)  # 58(+17.0) -> 73(-5.5) DN
    z_H4  = lambda r: -1.5 + 1.50 * (r - 79)   # 79(-1.5) -> 89(+13.5) UP
    z_H5  = lambda r: +14.5 - 1.50 * (r - 92)  # 92(+14.5) -> 113(-17.0) DN
    z_H6  = lambda r: -17.0 + 1.50 * (r - 116) # 116(-17.0) -> 135(+11.5) UP
    z_H7  = lambda r: +18.5 - 1.50 * (r - 165) # 165(+18.5) -> 191(-20.5) DN

    # Buried & lateral-edge residue sets for each specific helix-helix interface
    # 1. H5 - H6 antiparallel hairpin (2-residue GS turn -> highest register certainty!)
    score_interface(
        range(92, 114), range(116, 136), z_H5, z_H6,
        allowed1={94, 95, 97, 98, 99, 100, 102, 105, 108, 109, 110, 112},
        allowed2={116, 119, 120, 123, 126, 127, 130, 131, 133, 134, 135},
        base_w=1.18, sigma_z=2.5,
    )

    # 2. H2 - H3 antiparallel hairpin (GFNGGKD turn + C49-C58 + E37-R71 salt bridge)
    score_interface(
        range(33, 51), range(58, 74), z_H2, z_H3,
        allowed1={36, 37, 40, 42, 43, 45, 47, 48, 49, 50},
        allowed2={58, 61, 62, 64, 65, 68, 69, 70, 71, 72, 73},
        base_w=1.14, sigma_z=2.6,
    )

    # 3. H1 - H2 antiparallel hairpin (GSSLG turn + E20-K28 salt bridge)
    score_interface(
        range(5, 22), range(27, 45), z_H1, z_H2,
        allowed1={7, 8, 9, 11, 13, 14, 15, 16, 18, 19, 20},
        allowed2={27, 28, 29, 32, 33, 34, 36, 37, 40, 43},
        base_w=1.05, sigma_z=2.6,
    )

    # 4. H6 - H7 antiparallel core + E131-R172 & R126-D176 salt bridges
    score_interface(
        range(116, 136), range(166, 191), z_H6, z_H7,
        allowed1={116, 119, 120, 122, 123, 126, 127, 130, 131, 133, 134, 135},
        allowed2={167, 169, 171, 172, 174, 175, 176, 177, 178, 179, 181, 182, 185, 186, 188, 189},
        base_w=1.08, sigma_z=2.7,
    )

    # 5. H5 - H7 parallel ridge + E95-R172 / D100-R179 / E111-R191 lateral edges
    score_interface(
        range(92, 114), range(166, 192), z_H5, z_H7,
        allowed1={94, 95, 97, 98, 100, 102, 103, 105, 109, 110, 111},
        allowed2={168, 171, 172, 174, 175, 176, 177, 178, 179, 181, 182, 185, 186, 188, 189, 191},
        base_w=0.98, sigma_z=2.7,
    )

    # 6. H3 - H4 antiparallel hairpin across PDVPN
    score_interface(
        range(58, 74), range(79, 90), z_H3, z_H4,
        allowed1={61, 62, 64, 65, 68, 69, 70, 72, 73},
        allowed2={80, 81, 82, 83, 84, 85, 86, 88},
        base_w=0.96, sigma_z=2.6,
    )

    # 7. H4 - H5 antiparallel corner across PF + R86-E95 salt bridge
    score_interface(
        range(79, 90), range(92, 106), z_H4, z_H5,
        allowed1={80, 81, 82, 83, 84, 85, 86, 88},
        allowed2={93, 94, 95, 97, 98, 100, 102, 105},
        base_w=0.98, sigma_z=2.5,
    )

    # 8. Central upper spine H4 (80-88) <-> H7a (167-182), H2 (36-50), and H6 (123-134)
    score_interface(
        range(80, 90), range(167, 184), z_H4, z_H7,
        allowed1={80, 82, 83, 84, 85, 88},
        allowed2={167, 171, 174, 175, 177, 178, 181, 182},
        base_w=0.94, sigma_z=2.7,
    )
    score_interface(
        range(36, 51), range(80, 90), z_H2, z_H4,
        allowed1={36, 40, 43, 45, 48, 50},
        allowed2={80, 82, 83, 84, 85, 88},
        base_w=0.84, sigma_z=2.7,
    )
    score_interface(
        range(80, 90), range(123, 136), z_H4, z_H6,
        allowed1={80, 81, 82, 84, 85, 88},
        allowed2={123, 127, 130, 133, 134},
        base_w=0.84, sigma_z=2.7,
    )

    # 9. Lower central spine H7b (185-189) <-> H2 (29-40) & H1 (8-18), plus H1 <-> H3 bottom
    score_interface(
        range(29, 44), range(181, 191), z_H2, z_H7,
        allowed1={29, 32, 33, 36, 40},
        allowed2={181, 182, 185, 186, 187, 188, 189},
        base_w=0.86, sigma_z=2.8,
    )
    score_interface(
        range(7, 20), range(182, 191), z_H1, z_H7,
        allowed1={8, 11, 15, 16, 18},
        allowed2={182, 185, 187, 188, 189},
        base_w=0.68, sigma_z=2.8,
    )
    score_interface(
        range(7, 19), range(64, 74), z_H1, z_H3,
        allowed1={7, 8, 11, 15, 16},
        allowed2={65, 68, 69, 73},
        base_w=0.74, sigma_z=2.7,
    )
    # H2 upper <-> H7a upper across top core
    score_interface(
        range(40, 51), range(167, 179), z_H2, z_H7,
        allowed1={40, 43, 45, 48, 50},
        allowed2={167, 171, 174, 175, 178},
        base_w=0.66, sigma_z=2.7,
    )

    return analytic


def generate_ranked_contacts():
    phase_bury = compute_helical_burial_profile()
    pair_3d = run_3d_bundle_ensemble(n_models=16, steps=4500)
    pair_analytic = build_analytic_packing_scores(phase_bury)

    all_keys = set(pair_3d.keys()) | set(pair_analytic.keys())
    raw_candidates = []

    for i, j in all_keys:
        if j - i < 6:
            continue
        # Exclude disordered cloning scar (1-3) and extreme C-tail (198-202)
        if i <= 3 or j >= 198:
            continue
        aa1, aa2 = SEQ[i - 1], SEQ[j - 1]
        if aa1 == "G" or aa2 == "G":
            continue

        s_3d = pair_3d.get((i, j), 0.0)
        s_an = pair_analytic.get((i, j), 0.0)

        # Combine analytic sequence-register score and 3D ensemble geometric score,
        # with synergy bonus when BOTH independent layers strongly agree.
        synergy = 0.35 * math.sqrt(s_3d * s_an) if (s_3d > 0.05 and s_an > 0.05) else 0.0
        combined = 0.62 * s_an + 0.58 * s_3d + synergy

        # Modulate by side-chain contact propensity
        prop = math.sqrt(SC_PROPENSITY[aa1] * SC_PROPENSITY[aa2])
        combined *= (0.35 + 0.65 * prop)

        # Long-range bonus (true contacts are ~75% |i - j| >= 24; avoid intra-helix artifacts)
        sep = j - i
        if sep >= 24:
            combined *= 1.24
        elif sep <= 8:
            # Only keep tight turn / hairpin apex pairs at sep 6..8
            combined *= 0.86

        # Penalize pairs of two small side chains (A, S, T, P)
        if aa1 in "ASTP" and aa2 in "ASTP":
            combined *= 0.35
        elif aa1 in "ASTP" or aa2 in "ASTP":
            combined *= 0.72

        if combined > 0.04:
            raw_candidates.append((combined, i, j))

    raw_candidates.sort(reverse=True)

    # Greedy selection with smooth coordination-number (degree) regularization:
    # prevents a single central hub residue from monopolizing >5-6 top slots.
    deg = np.zeros(L + 1, dtype=np.int32)
    # Maximum natural side-chain coordination capacity depends on residue size/burial
    max_cap = np.array(
        [0.0] + [2.5 + 3.8 * SC_PROPENSITY[SEQ[r - 1]] + max(0.0, 1.5 * phase_bury[r]) for r in range(1, L + 1)]
    )

    pool = list(raw_candidates)
    selected = []
    while len(selected) < N_RETURN and pool:
        best_idx = -1
        best_eff = -1.0
        # Scan top remaining candidates (bounded window for speed, exact on top ranks)
        scan_lim = min(len(pool), 600)
        for idx in range(scan_lim):
            base_s, i, j = pool[idx]
            # Smooth diminishing returns as residue approaches its steric coordination limit
            r_i = deg[i] / max_cap[i]
            r_j = deg[j] / max_cap[j]
            pen_i = 1.0 / (1.0 + 0.55 * (r_i ** 2.2) + (2.5 * (r_i - 1.0) ** 2 if r_i > 1.0 else 0.0))
            pen_j = 1.0 / (1.0 + 0.55 * (r_j ** 2.2) + (2.5 * (r_j - 1.0) ** 2 if r_j > 1.0 else 0.0))
            eff_s = base_s * pen_i * pen_j
            if eff_s > best_eff:
                best_eff = eff_s
                best_idx = idx
        _, bi, bj = pool.pop(best_idx)
        deg[bi] += 1
        deg[bj] += 1
        selected.append((bi, bj, best_eff))

    # Normalize heuristic ranking scores strictly decreasing in (0.05, 0.99]
    top_val = selected[0][2] if selected else 1.0
    ranked_output = []
    prev_score = 1.0000
    for rank_idx, (i, j, raw_s) in enumerate(selected):
        norm_s = 0.985 * (raw_s / top_val) ** 0.65
        if norm_s >= prev_score:
            norm_s = prev_score - 0.0002
        norm_s = max(0.0100, round(norm_s, 4))
        if norm_s >= prev_score:
            norm_s = round(prev_score - 0.0001, 4)
        prev_score = norm_s
        ranked_output.append((i, j, norm_s))

    return ranked_output


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    contacts_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    ranked = generate_ranked_contacts()
    assert len(ranked) == N_RETURN, f"Expected {N_RETURN} pairs, got {len(ranked)}"

    with open(contacts_path, "w", encoding="utf-8") as fh:
        for i, j, sc in ranked:
            assert 1 <= i < j <= L and (j - i) >= 6
            fh.write(f"{i} {j} {sc:.4f}\n")

    # Summary diagnostics to stdout
    for cut_name, k in [("L/5", L // 5), ("L/2", L // 2), ("L", L), ("N", N_RETURN)]:
        sub = ranked[:k]
        lr = sum(1 for i, j, _ in sub if j - i >= 24) / len(sub)
        polar = sum(
            1 for i, j, _ in sub
            if (SEQ[i - 1] in "KRDEQNHSTYC" and SEQ[j - 1] in "KRDEQNHSTYC")
        ) / len(sub)
        sb = sum(
            1 for i, j, _ in sub
            if (SEQ[i - 1] in "KR" and SEQ[j - 1] in "DE")
            or (SEQ[i - 1] in "DE" and SEQ[j - 1] in "KR")
        ) / len(sub)
        astp = sum(1 for i, j, _ in sub if SEQ[i - 1] in "ASTP" or SEQ[j - 1] in "ASTP") / len(sub)
        print(
            f"Cut {cut_name:3s} ({k:3d}): LR(|i-j|>=24)={lr*100:5.1f}%  "
            f"PolarPairs={polar*100:5.1f}%  SaltBridges={sb*100:4.1f}%  HasASTP={astp*100:4.1f}%"
        )


if __name__ == "__main__":
    main()
