#!/usr/bin/env python3
"""
Ab initio side-chain contact prediction for protein_21209f from sequence alone.

Method:
1. Identify secondary-structure segments, helix-capping motifs (N-caps, Schellman
   C-caps, Proline kinks, and hydrophobic staples), and amphipathic burial phases
   from sequence periodicity and internal repeat homology.
2. Pack the helical segments into an ensemble of chain-locked 3D conformations of
   a curved right-handed two-layer HEAT/ARM-like solenoid (plus minor weight on a
   compact folded-hinge bundle variant), relaxing helix positions, tilts, and
   rotational phases under hydrophobic burial, steric exclusion, salt-bridge
   electrostatics, and peptide-loop closure restraints.
3. Score residue pairs (i < j, j - i >= 6) for tight pyconfind-like side-chain
   contact (C-beta proximity <= ~6.5 A, inward side-chain pointing vectors,
   side-chain centroid convergence, hydrophobic core packing, and surface/rim
   salt bridges & polar H-bonds), apply per-residue valency regularization, and
   write the top 291 heuristic-ranked pairs to protein_21209f_contacts.txt.
"""

import math
from pathlib import Path
import numpy as np

PROTEIN_ID = "protein_21209f"
SEQ = (
    "GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLT"
    "KMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAG"
    "MQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA"
)
N_RETURN = 291


def compute_periodicity_burial(seq: str, seg_defs: list) -> np.ndarray:
    """Compute intrinsic segment-periodicity burial propensity for each residue."""
    L = len(seq)
    hyd_scale = {
        "I": 2.4, "L": 2.4, "V": 2.1, "F": 2.5, "M": 2.0, "Y": 1.4, "A": 0.5,
        "T": -0.3, "S": -0.5, "G": -0.4, "P": -0.8, "N": -1.5, "Q": -1.4,
        "D": -2.2, "E": -2.0, "K": -2.1, "R": -2.3,
    }
    burial = np.zeros(L, dtype=float)
    omega = math.radians(100.0)
    for _, s, e in seg_defs:
        sub = seq[s - 1 : e]
        rx = sum(hyd_scale[c] * math.cos(k * omega) for k, c in enumerate(sub))
        ry = sum(hyd_scale[c] * math.sin(k * omega) for k, c in enumerate(sub))
        phi0 = math.atan2(ry, rx)
        for k, c in enumerate(sub):
            pos0 = s - 1 + k
            phase_align = math.cos(k * omega - phi0)
            # Combine helical hydrophobic face alignment with intrinsic hydrophobicity
            burial[pos0] = 0.55 * phase_align + 0.25 * hyd_scale[c]
    # Hydrophobic staple N'/C'' cap residues tucked into core
    for cap_pos in (29, 50, 100, 135):
        burial[cap_pos - 1] = max(burial[cap_pos - 1], 0.85)
    return burial


def build_interaction_matrices(seq: str):
    """Build physicochemical pair matrices for energy relaxation and contact scoring."""
    L = len(seq)
    hyd = np.array([
        {"I": 2.4, "L": 2.4, "V": 2.1, "F": 2.5, "M": 2.0, "Y": 1.4, "A": 0.5,
         "T": -0.3, "S": -0.5, "G": -0.4, "P": -0.8, "N": -1.5, "Q": -1.4,
         "D": -2.2, "E": -2.0, "K": -2.1, "R": -2.3}[c]
        for c in seq
    ])
    sc_reach = np.array([
        {"G": 0.0, "A": 1.53, "S": 1.95, "T": 2.05, "P": 1.90, "V": 2.15,
         "I": 2.65, "L": 2.75, "D": 2.55, "N": 2.55, "M": 3.05, "E": 3.05,
         "Q": 3.00, "F": 3.20, "Y": 3.45, "K": 3.45, "R": 3.75}[c]
        for c in seq
    ])

    is_hyd = np.array([c in "LIVMFY" for c in seq])
    is_ala = np.array([c == "A" for c in seq])
    is_pos = np.array([c in "KR" for c in seq])
    is_neg = np.array([c in "DE" for c in seq])
    is_pol = np.array([c in "QNST" for c in seq])
    is_gly = np.array([c == "G" for c in seq])

    # M_energy drives 3D folding; M_contact weights pyconfind side-chain contact propensity
    M_energy = np.zeros((L, L), dtype=float)
    M_contact = np.zeros((L, L), dtype=float)
    d0_cb = np.full((L, L), 5.00, dtype=float)
    sig_cb = np.full((L, L), 1.18, dtype=float)

    # Individual pyconfind side-chain size factor (G=0; A,S,T,P small; large side chains favored)
    size_w = {
        "G": 0.00, "A": 0.34, "S": 0.38, "T": 0.44, "P": 0.36,
        "N": 0.72, "D": 0.78, "V": 0.88, "Q": 0.92, "E": 0.94,
        "K": 0.96, "I": 1.00, "L": 1.04, "M": 1.04, "R": 1.05,
        "Y": 1.08, "F": 1.12,
    }

    for i in range(L):
        for j in range(L):
            if abs(i - j) < 6 or is_gly[i] or is_gly[j]:
                continue
            # Disordered N-terminal tag remnant (G1-S2-A3-K4)
            if i < 4 or j < 4:
                continue
            ai, aj = seq[i], seq[j]
            sw = math.sqrt(size_w[ai] * size_w[aj])

            if is_hyd[i] and is_hyd[j]:
                e_val = 3.05 + (0.25 if (ai in "FY" or aj in "FY") else 0.0)
                c_val = 2.85 * sw
                d0_cb[i, j], sig_cb[i, j] = 4.95, 1.18
            elif (is_hyd[i] and is_ala[j]) or (is_hyd[j] and is_ala[i]):
                e_val = 0.95
                c_val = 0.85 * sw
                d0_cb[i, j], sig_cb[i, j] = 4.60, 0.95
            elif (is_pos[i] and is_neg[j]) or (is_neg[i] and is_pos[j]):
                # Oppositely charged inter-helical salt bridge
                e_val = 2.45
                c_val = 2.45 * sw
                d0_cb[i, j], sig_cb[i, j] = 5.55, 1.32
            elif (is_pos[i] and is_pos[j]) or (is_neg[i] and is_neg[j]):
                # Like-charge repulsion: side chains point away from each other
                e_val = -3.60
                c_val = 0.0
            elif (ai == "Y" and (is_neg[j] or is_pos[j] or aj in "QNST")) or (
                aj == "Y" and (is_neg[i] or is_pos[i] or ai in "QNST")
            ):
                e_val = 1.35
                c_val = 1.65 * sw
                d0_cb[i, j], sig_cb[i, j] = 5.35, 1.25
            elif (ai in "QN" and (is_neg[j] or is_pos[j] or aj in "QN")) or (
                aj in "QN" and (is_neg[i] or is_pos[i] or ai in "QN")
            ):
                # Polar H-bond across helices
                e_val = 1.25
                c_val = 1.65 * sw
                d0_cb[i, j], sig_cb[i, j] = 5.35, 1.25
            elif (is_hyd[i] and ai != "V" and aj in "KREQ") or (
                is_hyd[j] and aj != "V" and ai in "KREQ"
            ):
                # Aliphatic methylene stem of K/R/E/Q packing at hydrophobic boundary
                e_val = -0.25
                c_val = 0.62 * sw
                d0_cb[i, j], sig_cb[i, j] = 5.15, 1.05
            elif (is_hyd[i] and (is_pos[j] or is_neg[j])) or (
                is_hyd[j] and (is_pos[i] or is_neg[i])
            ):
                e_val = -1.20
                c_val = 0.18 * sw
            elif (ai in "ST" and (is_neg[j] or is_pos[j] or is_pol[j])) or (
                aj in "ST" and (is_neg[i] or is_pos[i] or is_pol[i])
            ):
                e_val = 0.55
                c_val = 0.65 * sw
                d0_cb[i, j], sig_cb[i, j] = 4.75, 1.00
            else:
                e_val = 0.20
                c_val = 0.35 * sw
                d0_cb[i, j], sig_cb[i, j] = 4.70, 0.95

            M_energy[i, j] = e_val
            M_contact[i, j] = c_val

    return hyd, sc_reach, is_gly, is_hyd, is_pos, is_neg, is_pol, M_energy, M_contact, d0_cb, sig_cb


def main():
    L = len(SEQ)
    assert L == 153

    # Secondary-structure helical segments (1-based inclusive):
    # Repeat 0 (N-cap unit): H1a (6-14) - kink(15-17) - H1b (18-29, Schellman L29-G30)
    # Repeat 1 (ARM/HEAT 1): H2a (31-41) - kink(42-43) - H2b (44-50) - N51 - H3a (52-67) - H3b (68-76) - G77
    # Repeat 2 (ARM/HEAT 2): H4a (78-86) - kink(87-88) - H4b (89-96) - PQPL(97-100) - H5 (101-116) - GAAG(117-120)
    # Repeat 3 (C-hairpin):  H6  (121-135, P133 kink / I135 cap) - QG(136-137) - H7 (138-153)
    seg_defs = [
        ("H1a",   6,  14),
        ("H1b",  18,  29),
        ("H2a",  31,  41),
        ("H2b",  44,  50),
        ("H3a",  52,  67),
        ("H3b",  68,  76),
        ("H4a",  78,  86),
        ("H4b",  89,  96),
        ("H5",  100, 116),
        ("H6",  121, 135),
        ("H7",  138, 153),
    ]
    n_segs = len(seg_defs)

    burial_1d = compute_periodicity_burial(SEQ, seg_defs)
    (
        hyd, sc_reach, is_gly, is_hyd, is_pos, is_neg, is_pol,
        M_energy, M_contact, d0_cb, sig_cb
    ) = build_interaction_matrices(SEQ)

    active_idx = []
    seg_of_active = []
    seg_slices = []
    for s_idx, (_, s, e) in enumerate(seg_defs):
        st = len(active_idx)
        for p in range(s - 1, e):
            active_idx.append(p)
            seg_of_active.append(s_idx)
        seg_slices.append((st, len(active_idx)))

    active_idx = np.array(active_idx, dtype=int)
    seg_of_active = np.array(seg_of_active, dtype=int)
    N_act = len(active_idx)
    pos_to_act = {int(r): k for k, r in enumerate(active_idx)}

    M_act = M_energy[np.ix_(active_idx, active_idx)]
    same_seg = seg_of_active[:, None] == seg_of_active[None, :]
    seq_sep = np.abs(active_idx[:, None] - active_idx[None, :])
    valid_pair = (
        (~same_seg)
        & (seq_sep >= 6)
        & (~is_gly[active_idx][:, None])
        & (~is_gly[active_idx][None, :])
    )
    hyd_act = hyd[active_idx]

    # Peptide chain closure restraints between consecutive helical segments (1-based endpoints)
    links_1based = [
        (14,  18, 4.8, 7.0,  9.8),
        (29,  31, 4.8, 5.8,  6.7),
        (41,  44, 4.8, 6.5,  8.8),
        (50,  52, 4.8, 5.8,  6.7),
        (67,  68, 3.5, 3.8,  4.2),
        (76,  78, 4.8, 5.8,  6.7),
        (86,  89, 4.8, 6.5,  8.8),
        (96, 100, 4.8, 7.2, 10.5),
        (116,121, 5.0, 8.0, 11.8),
        (135,138, 4.8, 6.4,  8.8),
    ]
    links = [
        (pos_to_act[r1 - 1], pos_to_act[r2 - 1], dmin, dide, dmax)
        for r1, r2, dmin, dide, dmax in links_1based
    ]

    def build_active_coords(params: np.ndarray):
        ca = np.zeros((N_act, 3), dtype=float)
        cb = np.zeros((N_act, 3), dtype=float)
        sc = np.zeros((N_act, 3), dtype=float)
        ax = np.zeros((N_act, 3), dtype=float)
        centers = params[:, :3]

        for idx, (name, s, e) in enumerate(seg_defs):
            st, en = seg_slices[idx]
            n = en - st
            _, _, _, tx, ty, uz_sign, phi0 = params[idx]
            u = np.array([tx, ty, uz_sign], dtype=float)
            e3 = u / np.linalg.norm(u)
            proj = np.array([1.0, 0.0, 0.0]) - e3 * e3[0]
            if np.linalg.norm(proj) < 1e-6:
                proj = np.array([0.0, 1.0, 0.0]) - e3 * e3[1]
            e1 = proj / np.linalg.norm(proj)
            e2 = np.cross(e3, e1)

            ks = np.arange(n, dtype=float)
            z_off = (ks - 0.5 * (n - 1)) * 1.50
            ths = np.radians(phi0 + ks * 100.0)

            # Cap / kink local geometry refinements:
            if name == "H1b":
                # L29 (k=11) is Schellman C-cap before G30, tucking inward toward L27 face
                ths[-1] -= np.radians(52.0)
                z_off[-1] -= 0.35
            elif name == "H5":
                # L100 (k=0) is Serrano N'-staple residue before T101-E102-E103-E104,
                # whose side chain tucks onto the same core face as N4 (V105, k=5)
                ths[0] += np.radians(140.0)
                z_off[0] += 0.85
            elif name == "H6":
                # P133 (k=12) bends C-terminal turn so I135 (k=14) forms Schellman C'' cap
                ths[12:] -= np.radians(24.0)

            rads = np.cos(ths)[:, None] * e1[None, :] + np.sin(ths)[:, None] * e2[None, :]
            ax_pts = centers[idx][None, :] + z_off[:, None] * e3[None, :]
            ca_pts = ax_pts + 2.28 * rads
            sc_raw = 0.92 * rads - 0.35 * e3[None, :]
            sc_dirs = sc_raw / np.linalg.norm(sc_raw, axis=1, keepdims=True)
            is_g = is_gly[active_idx[st:en]]
            cb_pts = np.where(is_g[:, None], ca_pts, ca_pts + 1.53 * sc_dirs)

            ca[st:en] = ca_pts
            cb[st:en] = cb_pts
            sc[st:en] = sc_dirs
            ax[st:en] = ax_pts
        return ca, cb, sc, ax

    def interpolate_full_chain(ca_act: np.ndarray, cb_act: np.ndarray, sc_act: np.ndarray):
        """Extend active segment coordinates to all 153 residues including short loops."""
        ca_full = np.zeros((L, 3), dtype=float)
        cb_full = np.zeros((L, 3), dtype=float)
        sc_full = np.zeros((L, 3), dtype=float)
        known = np.zeros(L, dtype=bool)

        for k, r0 in enumerate(active_idx):
            ca_full[r0] = ca_act[k]
            cb_full[r0] = cb_act[k]
            sc_full[r0] = sc_act[k]
            known[r0] = True

        # Global centroid of structured core for orienting loop side chains outward
        core_center = ca_act.mean(axis=0)

        # N-terminal 1..5 leading into P6 (index 5)
        u_start = ca_full[5] - ca_full[7]
        u_start /= np.linalg.norm(u_start) + 1e-9
        for r0 in range(4, -1, -1):
            ca_full[r0] = ca_full[r0 + 1] + 3.2 * u_start
            out_dir = ca_full[r0] - core_center
            out_dir /= np.linalg.norm(out_dir) + 1e-9
            sc_full[r0] = out_dir
            cb_full[r0] = ca_full[r0] if is_gly[r0] else ca_full[r0] + 1.53 * out_dir
            known[r0] = True

        # Internal connectors between segments
        i = 0
        while i < L:
            if not known[i]:
                j = i
                while j < L and not known[j]:
                    j += 1
                left = i - 1
                right = j
                span = right - left
                # Slight outward bow from core_center so loops do not pierce helices
                mid_pt = 0.5 * (ca_full[left] + ca_full[right])
                bow = mid_pt - core_center
                bow /= np.linalg.norm(bow) + 1e-9
                for pos in range(i, j):
                    t = (pos - left) / float(span)
                    arch = 4.0 * t * (1.0 - t) * (1.1 * span)
                    ca_p = (1.0 - t) * ca_full[left] + t * ca_full[right] + arch * bow
                    ca_full[pos] = ca_p
                    # Loop side chain points along local C_alpha curvature (outward/rim)
                    sc_d = bow.copy()
                    sc_full[pos] = sc_d
                    cb_full[pos] = ca_p if is_gly[pos] else ca_p + 1.53 * sc_d
                    known[pos] = True
                i = j
            else:
                i += 1
        return ca_full, cb_full, sc_full

    def eval_energy(params: np.ndarray) -> float:
        ca, cb, sc, ax = build_active_coords(params)
        E = 0.0

        # 1. Peptide chain connectivity restraints
        for a1, a2, dmin, dide, dmax in links:
            d = float(np.linalg.norm(ca[a2] - ca[a1]))
            if d < dmin:
                E -= 28.0 * (dmin - d) ** 2
            elif d > dmax:
                E -= 28.0 * (d - dmax) ** 2
            else:
                E -= 1.25 * ((d - dide) / 1.9) ** 2

        # 2. Segment hydrophobic moment alignment toward local 3-helix neighbor centroid
        centers = params[:, :3]
        for idx in range(n_segs):
            st, en = seg_slices[idx]
            other_c = np.delete(centers, idx, axis=0)
            d_c = np.linalg.norm(other_c - centers[idx][None, :], axis=1)
            near3 = other_c[np.argsort(d_c)[:3]].mean(axis=0)
            vec = near3[None, :] - ax[st:en]
            vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
            dots = np.sum(sc[st:en] * vec, axis=1)
            E += 0.52 * float(np.sum(hyd_act[st:en] * dots))

        # 3. Steric exclusion + oriented side-chain pair energy
        diff_ca = ca[None, :, :] - ca[:, None, :]
        dca = np.linalg.norm(diff_ca, axis=2)
        clash_ca = (~same_seg) & (seq_sep > 2) & (dca < 4.45)
        if np.any(clash_ca):
            E -= 10.0 * float(np.sum((4.45 - dca[clash_ca]) ** 2))

        diff_cb = cb[None, :, :] - cb[:, None, :]
        dcb = np.linalg.norm(diff_cb, axis=2)
        clash_cb = valid_pair & (dcb < 3.80)
        if np.any(clash_cb):
            E -= 9.5 * float(np.sum((3.80 - dcb[clash_cb]) ** 2))

        mask = np.triu(valid_pair & (dcb >= 3.80) & (dcb <= 6.85), k=1)
        ii, jj = np.where(mask)
        if len(ii) > 0:
            u_ij = diff_ca[ii, jj] / (dca[ii, jj][:, None] + 1e-9)
            d1 = np.sum(sc[ii] * u_ij, axis=1)
            d2 = -np.sum(sc[jj] * u_ij, axis=1)
            ok = (d1 > 0.12) & (d2 > 0.12)
            if np.any(ok):
                ii, jj, d1, d2 = ii[ok], jj[ok], d1[ok], d2[ok]
                dc = dcb[ii, jj]
                r_i = active_idx[ii]
                r_j = active_idx[jj]
                w = np.exp(-((dc - d0_cb[r_i, r_j]) / sig_cb[r_i, r_j]) ** 2) * ((d1 * d2) ** 0.65)
                E += float(np.sum(M_act[ii, jj] * w))
        return E

    # Sample an ensemble of 28 conformations:
    # - 24 models of the primary curved right-handed 2-layer HEAT/ARM solenoid
    # -  4 models of the compact folded-back C-terminal hairpin variant
    rng = np.random.default_rng(21209)
    solenoid_models = []
    alt_models = []

    n_total_runs = 28
    for run_id in range(n_total_runs):
        is_alt = run_id >= 24
        dx = rng.uniform(9.15, 9.85)
        hy = rng.uniform(8.05, 8.80)
        # Crescent curvature bends inner UP-layer (H1, H3, H5, H7) into a compact arc
        arc = rng.uniform(0.8, 2.6)

        if not is_alt:
            init = np.array([
                [0.00 * dx,  0.4 + 1.4 * arc,  7.5,  0.05,  0.00, +1.0,  50.0],  # H1a
                [0.02 * dx,  0.4 + 1.4 * arc, 24.0,  0.05,  0.00, +1.0, 240.0],  # H1b
                [0.50 * dx,  hy + 0.5 * arc,  24.0,  0.00,  0.00, -1.0,  32.0],  # H2a
                [0.50 * dx,  hy + 0.5 * arc,   9.5,  0.00,  0.00, -1.0,  95.0],  # H2b
                [1.00 * dx,  0.0,             12.5,  0.00,  0.00, +1.0, 130.0],  # H3a
                [1.05 * dx,  1.8,             28.5,  0.10,  0.20, +1.0, 272.0],  # H3b
                [1.50 * dx,  hy,              25.5,  0.00,  0.00, -1.0, 185.0],  # H4a
                [1.50 * dx,  hy,              11.0,  0.00,  0.00, -1.0, 165.0],  # H4b
                [2.00 * dx,  0.0 + 0.3 * arc, 11.8,  0.00,  0.00, +1.0, 215.0],  # H5 (starts at 100)
                [2.48 * dx,  hy + 0.6 * arc,  11.2, -0.05,  0.00, -1.0, 166.0],  # H6
                [2.92 * dx,  0.8 + 1.8 * arc, 12.5, -0.08,  0.05, +1.0, 235.0],  # H7
            ], dtype=float)
        else:
            # Alternative topology: GAAG hinge (117-120) folds H6-H7 back across H3/H5 groove
            init = np.array([
                [0.00 * dx,  0.8,  7.5,  0.05,  0.00, +1.0,  50.0],
                [0.02 * dx,  0.8, 24.0,  0.05,  0.00, +1.0, 240.0],
                [0.50 * dx,  hy,  24.0,  0.00,  0.00, -1.0,  32.0],
                [0.50 * dx,  hy,   9.5,  0.00,  0.00, -1.0,  95.0],
                [1.00 * dx,  0.0, 12.5,  0.00,  0.00, +1.0, 130.0],
                [1.05 * dx,  1.8, 28.5,  0.10,  0.20, +1.0, 272.0],
                [1.50 * dx,  hy,  25.5,  0.00,  0.00, -1.0, 185.0],
                [1.50 * dx,  hy,  11.0,  0.00,  0.00, -1.0, 165.0],
                [2.00 * dx,  0.0, 11.8,  0.00,  0.00, +1.0, 215.0],
                [1.75 * dx, -7.8, 11.5,  0.05,  0.05, -1.0,  15.0],  # H6 folded to -y side
                [1.15 * dx, -7.8, 12.5,  0.05,  0.05, +1.0,  85.0],  # H7 folded toward H3/H5
            ], dtype=float)

        # Analytically align each segment's initial helical phase phi0 toward its 3 nearest neighbor helices
        centers_init = init[:, :3]
        for idx in range(n_segs):
            st, en = seg_slices[idx]
            other_c = np.delete(centers_init, idx, axis=0)
            d_c = np.linalg.norm(other_c - centers_init[idx][None, :], axis=1)
            near3 = other_c[np.argsort(d_c)[:3]].mean(axis=0)
            best_phi, best_b = 0.0, -1e9
            probe = init.copy()
            for phi_try in range(0, 360, 6):
                probe[idx, 6] = float(phi_try)
                _, _, sc_try, ax_try = build_active_coords(probe)
                vec = near3[None, :] - ax_try[st:en]
                vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
                b_sc = float(np.sum(hyd_act[st:en] * np.sum(sc_try[st:en] * vec, axis=1)))
                if b_sc > best_b:
                    best_b = b_sc
                    best_phi = float(phi_try)
            init[idx, 6] = (best_phi + rng.normal(0.0, 12.0)) % 360.0

        cur = init.copy()
        cur_E = eval_energy(cur)

        n_steps = 1750
        for step in range(n_steps):
            T = 2.3 * ((0.025 / 2.3) ** (step / float(n_steps)))
            idx = int(rng.integers(0, n_segs))
            cand = cur.copy()
            r = rng.random()
            if r < 0.42:
                cand[idx, 6] = (cand[idx, 6] + rng.normal(0.0, 16.0)) % 360.0
            elif r < 0.78:
                cand[idx, :3] += rng.normal(0.0, 0.55, size=3)
            else:
                cand[idx, 3:5] = np.clip(cand[idx, 3:5] + rng.normal(0.0, 0.11, size=2), -0.65, 0.65)
            e_new = eval_energy(cand)
            if e_new >= cur_E or rng.random() < math.exp((e_new - cur_E) / T):
                cur, cur_E = cand, e_new

        ca_a, cb_a, sc_a, _ = build_active_coords(cur)
        ca_f, cb_f, sc_f = interpolate_full_chain(ca_a, cb_a, sc_a)
        if not is_alt:
            solenoid_models.append((cur_E, ca_f, cb_f, sc_f))
        else:
            alt_models.append((cur_E, ca_f, cb_f, sc_f))

    solenoid_models.sort(key=lambda x: -x[0])
    alt_models.sort(key=lambda x: -x[0])

    # Keep top 16 primary solenoid conformations (weight 0.92) + top 2 alternative conformations (weight 0.08)
    selected = [(0.92 / 16.0, m) for m in solenoid_models[:16]] + [
        (0.08 / 2.0, m) for m in alt_models[:2]
    ]

    # Map every residue to its segment index (-1 for inter-segment loops)
    res_seg = np.full(L, -1, dtype=int)
    for s_idx, (_, s, e) in enumerate(seg_defs):
        res_seg[s - 1 : e] = s_idx
    same_helix = (res_seg[:, None] >= 0) & (res_seg[:, None] == res_seg[None, :])
    sep_mat = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    eligible = np.triu((~same_helix) & (sep_mat >= 6) & (M_contact > 0.01), k=6)
    ei, ej = np.where(eligible)

    raw_tight = np.zeros(len(ei), dtype=float)
    raw_broad = np.zeros(len(ei), dtype=float)

    for w_mod, (_, ca, cb, sc) in selected:
        diff_ca = ca[ej] - ca[ei]
        dca = np.linalg.norm(diff_ca, axis=1)
        diff_cb = cb[ej] - cb[ei]
        dcb = np.linalg.norm(diff_cb, axis=1)

        tips = ca + sc_reach[:, None] * sc
        dtip = np.linalg.norm(tips[ej] - tips[ei], axis=1)

        u_ij = diff_ca / (dca[:, None] + 1e-9)
        d1 = np.sum(sc[ei] * u_ij, axis=1)
        d2 = -np.sum(sc[ej] * u_ij, axis=1)

        # Strict pyconfind-like contact kernel: C-beta <= ~6.6 A, inward vectors, converging side-chain tips
        dir_ok = (d1 > 0.16) & (d2 > 0.16) & (dtip < dca - 0.50)
        w_ang = np.where(dir_ok, (np.maximum(0.0, d1) * np.maximum(0.0, d2)) ** 0.62, 0.0)

        d0 = d0_cb[ei, ej]
        sg = sig_cb[ei, ej]
        w_cb = np.exp(-((dcb - d0) / sg) ** 2) * np.where(dcb <= 6.75, 1.0, np.exp(-((dcb - 6.75) / 0.55) ** 2))
        w_tip = np.exp(-((dtip - 3.70) / 1.55) ** 2)

        tight_k = M_contact[ei, ej] * (0.65 * w_cb + 0.35 * w_tip) * w_ang
        raw_tight += w_mod * tight_k

        # Soft broad kernel (6.5 - 9.0 A) to ensure smooth ranking out to 291 pairs
        dir_soft = (d1 > 0.02) & (d2 > 0.02) & (dtip < dca - 0.10)
        w_ang_s = np.where(dir_soft, (np.maximum(0.0, d1) * np.maximum(0.0, d2)) ** 0.50, 0.0)
        w_cb_s = np.exp(-((dcb - 5.4) / 2.25) ** 2)
        raw_broad += w_mod * M_contact[ei, ej] * w_cb_s * w_ang_s

    # Modulate slightly by Stage-1 sequence burial / rim-pair compatibility and long-range prior
    bur_i = burial_1d[ei]
    bur_j = burial_1d[ej]
    seq_compat = np.ones(len(ei), dtype=float)
    for k in range(len(ei)):
        i0, j0 = int(ei[k]), int(ej[k])
        if is_hyd[i0] and is_hyd[j0]:
            # Both hydrophobic residues should lie on buried helical faces
            b_fac = 1.0 + 0.18 * (max(-0.5, bur_i[k]) + max(-0.5, bur_j[k]))
            seq_compat[k] = max(0.55, b_fac)
        elif (is_pos[i0] and is_neg[j0]) or (is_neg[i0] and is_pos[j0]):
            # Rim salt bridges sit near interface edges (neither deep solvent opposite nor deep core clash)
            seq_compat[k] = 1.06
        # Modest globular prior: ~3/4 of true contacts have |j - i| >= 24
        if ej[k] - ei[k] >= 24:
            seq_compat[k] *= 1.08

    combined = (raw_tight + 0.08 * raw_broad) * seq_compat

    # Filter candidates with positive support and apply iterative valency regularization
    # so no single hub residue monopolizes top contact slots beyond physical coordination limits.
    cand_idx = np.where(combined > 1e-4)[0]
    if len(cand_idx) < N_RETURN:
        # Fallback: include additional sequence-compatible inter-helix pairs if needed
        extra = np.argsort(-M_contact[ei, ej] * seq_compat)
        seen = set(int(x) for x in cand_idx)
        extra_list = list(cand_idx)
        for x in extra:
            if int(x) not in seen:
                extra_list.append(int(x))
                seen.add(int(x))
                if len(extra_list) >= N_RETURN + 50:
                    break
        cand_idx = np.array(extra_list, dtype=int)

    # Max natural side-chain coordination capacity before soft diminishing returns
    soft_cap = np.array([
        4.2 if c in "LIVMFY" else (2.2 if c in "KREQN" else (1.8 if c == "D" else 1.2))
        for c in SEQ
    ])

    deg = np.zeros(L, dtype=float)
    used = np.zeros(len(cand_idx), dtype=bool)
    base_scores = combined[cand_idx]
    c_i = ei[cand_idx]
    c_j = ej[cand_idx]

    selected_pairs = []
    for _ in range(N_RETURN):
        pen_i = 1.0 / (1.0 + 0.28 * np.maximum(0.0, deg[c_i] - soft_cap[c_i] + 1.5) ** 1.4)
        pen_j = 1.0 / (1.0 + 0.28 * np.maximum(0.0, deg[c_j] - soft_cap[c_j] + 1.5) ** 1.4)
        eff = np.where(used, -1.0, base_scores * pen_i * pen_j)
        best_k = int(np.argmax(eff))
        best_val = float(eff[best_k])
        used[best_k] = True
        ri, rj = int(c_i[best_k]), int(c_j[best_k])
        deg[ri] += 1.0
        deg[rj] += 1.0
        selected_pairs.append((ri + 1, rj + 1, best_val))

    # Normalize heuristic rank scores strictly monotonically into (0.05, 0.99]
    top_val = max(selected_pairs[0][2], 1e-6)
    out_lines = []
    prev_sc = 1.0000
    for rank_idx, (i1, j1, raw_s) in enumerate(selected_pairs):
        norm_s = 0.985 * ((raw_s / top_val) ** 0.55)
        norm_s = min(norm_s, prev_sc - 0.0003)
        norm_s = max(norm_s, 0.0100 + (N_RETURN - rank_idx) * 0.0001)
        prev_sc = norm_s
        out_lines.append(f"{i1} {j1} {norm_s:.4f}")

    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / f"{PROTEIN_ID}_contacts.txt"
    out_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
