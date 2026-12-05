#!/usr/bin/env python3
"""
Sequence-only side-chain contact prediction for protein_bc2093 (L = 170, N = 323).

Approach (pure sequence analysis + biophysical 3D packing):
1. Secondary structure & burial periodicity from the single sequence:
   - N-terminal 5-stranded antiparallel beta-meander:
       b1 (1-6, UP) - [7-SKSG-10] - b2 (11-15, DOWN) - [15-KPRE-18] -
       b3 (18-26, UP) - [27-DG-28] - b4 (29-34, DOWN) - [35-DG-36] - b5 (37-44, UP)
   - Right-handed front (+Z) crossover subdomain:
       collar (45-49) - H1 (50-59, G60 C-cap) - [61-EP-62] - H2 (63-71, G72 Schellman C-cap) -
       collar bridge (78-83: C78,V79,V80,L83 buried; K81,E82 solvent) - [84-PP-85] -
       H3 (85-94) - [95-PNR-97]
   - C-terminal beta-strands completing an 8-stranded mixed beta-sheet (b5 || b6):
       b6 (98-104, UP, both faces hydrophobic) - [105-GFQ-107] -
       back (-Z) antiparallel helical hairpin H4 (108-117, G118 C-cap) - [119-E] - H5 (120-129) -
       [130-PG-131] - b7 (132-137, DOWN) - [138-GKG-140] -
       b8 (141-150, UP, with A145-A146 beta-bulge restoring amphipathic phase) -
       [151-RNEPCL-156, L156 N'-staple, T157-R158-E159-E160 capping box] -
       H6 (156-170, DOWN on front +Z face across b6-b7-b8).
   - Three front-face Cys-Cys bridges / core pairs: C40-C78, C134-C155, C99-C168.
2. Construct H-bonded Chothia-twisted 3D coordinates for the 8-strand beta-sheet, dock
   all amphipathic helices simultaneously under steric exclusion, chain-connectivity tethers,
   hydrophobic core packing, polar desolvation repulsion, and salt-bridge restraints, and
   evaluate side-chain contact geometry across a 32-member structural uncertainty ensemble.
3. Combine 3D side-chain proximity & pointing orientation with rotamer chemical compatibility
   (hydrophobic packing, Cys-Cys bridges, cross-strand polar pairs, and surface salt bridges),
   secondary-structure confidence, alternative face-to-face beta-sandwich hedging, and soft
   per-residue coordination saturation to output 323 heuristic-ranked residue pairs.
"""

import math
import os
from collections import Counter
import numpy as np
from scipy.optimize import minimize

PROTEIN_ID = "protein_bc2093"
SEQ = (
    "MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTG"
    "EPPELIKRVKAGKYPENCVVKELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGET"
    "LAVARLIDEPGKVCRFAGKGNYKVAAVKLKRNEPCLTREEFLKKVEECRK"
)
L = len(SEQ)
N_PAIRS = 323


def place_atom(a, b, c, bond_len, bond_ang_deg, torsion_deg):
    """NeRF atom placement from three preceding atoms."""
    bc = c - b
    bc_u = bc / np.linalg.norm(bc)
    ab = b - a
    n = np.cross(ab, bc_u)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc_u)
    ang = math.radians(180.0 - bond_ang_deg)
    tor = math.radians(torsion_deg)
    return c + bond_len * (
        bc_u * math.cos(ang)
        + m * math.sin(ang) * math.cos(tor)
        + n * math.sin(ang) * math.sin(tor)
    )


def build_ideal_segment(res_list, phi, psi):
    """Build ideal L-polypeptide backbone + C-beta coordinates for a secondary-structure segment."""
    n_res = len(res_list)
    n0 = np.array([0.0, 0.0, 0.0])
    ca0 = np.array([1.458, 0.0, 0.0])
    c0 = place_atom(np.array([0.0, 1.0, 0.0]), n0, ca0, 1.525, 111.2, 0.0)
    tmp = {("N", 0): n0, ("CA", 0): ca0, ("C", 0): c0}
    out = {}
    for k, rnum in enumerate(res_list):
        ni, cai, ci = tmp[("N", k)], tmp[("CA", k)], tmp[("C", k)]
        oi = place_atom(ni, cai, ci, 1.231, 120.8, psi + 180.0)
        n_next = place_atom(ni, cai, ci, 1.329, 116.2, psi)
        ca_next = place_atom(cai, ci, n_next, 1.458, 121.7, 180.0)
        c_next = place_atom(ci, n_next, ca_next, 1.525, 111.2, phi)
        cb_i = None
        for t_cb in (122.6, -122.6):
            cb_try = place_atom(n_next, ci, cai, 1.53, 110.5, t_cb)
            h_vec = -((ni - cai) / 1.458 + (ci - cai) / 1.525 + (cb_try - cai) / 1.53)
            v = -h_vec / np.linalg.norm(h_vec)
            if (
                np.dot(np.cross(ci - cai, cb_try - cai), v) > 0
                and np.dot(np.cross(cb_try - cai, ni - cai), v) > 0
            ):
                cb_i = cb_try
                break
        out[("N", rnum)] = ni
        out[("CA", rnum)] = cai
        out[("C", rnum)] = ci
        out[("O", rnum)] = oi
        out[("CB", rnum)] = cb_i
        if k + 1 < n_res:
            tmp[("N", k + 1)], tmp[("CA", k + 1)], tmp[("C", k + 1)] = n_next, ca_next, c_next
    return out


def rot_vec(rvec):
    """Rodrigues rotation matrix from 3-vector axis-angle."""
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-8:
        return np.eye(3)
    k = rvec / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * kx + (1.0 - math.cos(theta)) * (kx @ kx)


def build_model():
    """Assemble the 8-strand H-bonded beta-sheet, 6 helices, and collar/loop segments."""
    beta_phi, beta_psi = -133.0, 135.0
    b3_raw = build_ideal_segment(list(range(18, 27)), phi=beta_phi, psi=beta_psi)
    ey = b3_raw[("CA", 26)] - b3_raw[("CA", 18)]
    ey /= np.linalg.norm(ey)
    cb22 = b3_raw[("CB", 22)] - b3_raw[("CA", 22)]
    ez = cb22 - np.dot(cb22, ey) * ey
    ez /= np.linalg.norm(ez)
    ex = np.cross(ey, ez)
    r0 = np.vstack([ex, ey, ez])
    atoms = {k: r0 @ (v - b3_raw[("CA", 22)]) for k, v in b3_raw.items()}

    def place_strand(res_list, direction_up, hbonds, init_x_shift, align_post_bulge=False):
        raw = build_ideal_segment(res_list, phi=beta_phi, psi=beta_psi)
        mid = res_list[len(res_list) // 2]
        ey_s = raw[("CA", res_list[-1])] - raw[("CA", res_list[0])]
        ey_s /= np.linalg.norm(ey_s)
        cb_m = raw[("CB", mid)] - raw[("CA", mid)]
        ez_s = cb_m - np.dot(cb_m, ey_s) * ey_s
        ez_s /= np.linalg.norm(ez_s)
        ex_s = np.cross(ey_s, ez_s)
        rs = np.vstack([ex_s, ey_s, ez_s])
        if not direction_up:
            rs = np.diag([-1.0, -1.0, 1.0]) @ rs
        centered = {k: rs @ (v - raw[("CA", mid)]) for k, v in raw.items()}

        best_sol = None
        for flip_y in (0.0, math.pi):
            fy = rot_vec(np.array([0.0, flip_y, 0.0]))

            def obj(p):
                m_rot = rot_vec(p[3:]) @ fy
                t = p[:3]
                err = 0.0
                for o_res, n_res in hbonds:
                    o_pt = atoms[("O", o_res)] if ("O", o_res) in atoms else (m_rot @ centered[("O", o_res)] + t)
                    c_pt = atoms[("C", o_res)] if ("C", o_res) in atoms else (m_rot @ centered[("C", o_res)] + t)
                    n_pt = atoms[("N", n_res)] if ("N", n_res) in atoms else (m_rot @ centered[("N", n_res)] + t)
                    ca_pt = atoms[("CA", n_res)] if ("CA", n_res) in atoms else (m_rot @ centered[("CA", n_res)] + t)
                    err += (np.linalg.norm(o_pt - n_pt) - 2.90) ** 2
                    err += 0.5 * (np.linalg.norm(c_pt - n_pt) - 4.05) ** 2
                    err += 0.3 * (np.linalg.norm(o_pt - ca_pt) - 3.85) ** 2
                if align_post_bulge:
                    c145 = atoms[("C", 145)]
                    n146 = m_rot @ centered[("N", 146)] + t
                    err += 3.0 * (np.linalg.norm(c145 - n146) - 1.45) ** 2
                    dir_b7 = atoms[("CA", 132)] - atoms[("CA", 137)]
                    dir_b7 /= np.linalg.norm(dir_b7)
                    dir_b8 = (m_rot @ centered[("CA", 150)]) - (m_rot @ centered[("CA", 146)])
                    dir_b8 /= np.linalg.norm(dir_b8)
                    err += 10.0 * np.sum((dir_b8 - dir_b7) ** 2)
                    err += 1.5 * (np.linalg.norm((m_rot @ centered[("CA", 147)] + t) - atoms[("CA", 132)]) - 4.75) ** 2
                    cb147 = (m_rot @ (centered[("CB", 147)] - centered[("CA", 147)])) / 1.53
                    cb144 = (atoms[("CB", 144)] - atoms[("CA", 144)]) / 1.53
                    err += 8.0 * np.sum((cb147 - cb144) ** 2)
                return err

            sol = minimize(obj, [init_x_shift, 0.0, 0.0, 0.0, 0.0, 0.0], method="BFGS")
            if best_sol is None or sol.fun < best_sol[0]:
                best_sol = (sol.fun, fy, sol.x)
        _, fy, p = best_sol
        m_rot = rot_vec(p[3:]) @ fy
        t = p[:3]
        for k, v in centered.items():
            atoms[k] = m_rot @ v + t

    # Assemble 8-stranded mixed sheet: b1-b2-b3-b4-b5 (antiparallel) || b6 - b7 - b8 (antiparallel)
    place_strand(list(range(11, 16)), False, [(19, 14), (14, 19), (21, 12), (12, 21)], -4.6)
    place_strand(list(range(1, 7)), True, [(11, 6), (6, 11), (13, 4), (4, 13), (15, 2), (2, 15)], -9.2)
    place_strand(list(range(29, 35)), False, [(26, 29), (29, 26), (24, 31), (31, 24), (22, 33), (33, 22)], +4.6)
    place_strand(list(range(37, 45)), True, [(34, 37), (37, 34), (32, 39), (39, 32), (30, 41), (41, 30)], +9.2)
    place_strand(list(range(98, 105)), True, [(98, 38), (38, 100), (100, 40), (40, 102), (102, 42), (42, 104)], +13.8)
    place_strand(list(range(132, 138)), False, [(99, 136), (136, 99), (101, 134), (134, 101), (103, 132), (132, 103)], +18.4)
    place_strand(list(range(141, 146)), True, [(137, 141), (141, 137), (135, 143), (143, 135)], +23.0)
    place_strand(list(range(146, 151)), True, [(133, 146)], +22.5, align_post_bulge=True)

    # Six canonical amphipathic alpha-helices (78-83 modeled as extended collar bridge)
    helix_defs = [
        ("H1", list(range(50, 60)), [53, 56], [24, 31], [20, 22], [20, 22, 24, 31, 33]),
        ("H2", list(range(63, 72)), [65, 66, 69, 71], [4, 13], [11, 24], [4, 11, 13, 20, 22]),
        ("H3", list(range(85, 95)), [86, 90, 93], [40, 101], [38, 99], [38, 40, 99, 101]),
        ("H4", list(range(108, 118)), [110, 111, 113, 114], [25, 30, 41], [23, 32], [23, 25, 30, 32, 39, 41]),
        ("H5", list(range(120, 130)), [121, 123, 126, 127], [39, 100], [102, 133], [39, 41, 100, 102, 133]),
        ("H6", list(range(156, 171)), [156, 161, 162, 165, 168], [132, 147], [99], [99, 101, 134, 136, 142, 144]),
    ]

    h_init = []
    for name, rlist, cres, sanc, eanc, nres in helix_defs:
        raw = build_ideal_segment(rlist, phi=-60.0, psi=-45.0)
        p0_ax = np.mean([raw[("CA", r)] for r in rlist[:4]], axis=0)
        p1_ax = np.mean([raw[("CA", r)] for r in rlist[-4:]], axis=0)
        c0 = 0.5 * (p0_ax + p1_ax)
        ax_raw = p1_ax - p0_ax
        ax_raw /= np.linalg.norm(ax_raw)
        v_core = np.zeros(3)
        for r in cres:
            u = raw[("CB", r)] - raw[("CA", r)]
            v_core += u - np.dot(u, ax_raw) * ax_raw
        v_core /= np.linalg.norm(v_core)
        w_raw = np.cross(ax_raw, v_core)
        r_raw = np.vstack([v_core, ax_raw, w_raw])

        nrm = np.mean([(atoms[("CB", r)] - atoms[("CA", r)]) / 1.53 for r in nres], axis=0)
        nrm /= np.linalg.norm(nrm)
        p_start = np.mean([atoms[("CA", r)] for r in sanc], axis=0) + 8.7 * nrm
        p_end = np.mean([atoms[("CA", r)] for r in eanc], axis=0) + 8.7 * nrm
        ax_des = p_end - p_start
        ax_des /= np.linalg.norm(ax_des)
        mid_des = 0.5 * (p_start + p_end)
        v_des = -nrm - np.dot(-nrm, ax_des) * ax_des
        v_des /= np.linalg.norm(v_des)
        w_des = np.cross(ax_des, v_des)
        r_des = np.column_stack([v_des, ax_des, w_des])

        bca = np.array([r_des @ r_raw @ (raw[("CA", r)] - c0) for r in rlist])
        bcb = np.array([r_des @ r_raw @ (raw[("CB", r)] - c0) for r in rlist])
        h_init.append((name, rlist, bca, bcb, mid_des))

    sheet_res = sorted({r for (nm, r) in atoms if nm == "CA"})
    sh_ca = np.array([atoms[("CA", r)] for r in sheet_res])
    sh_cb = np.array([atoms[("CB", r)] for r in sheet_res])
    all_h_res = [r for _, rlist, _, _, _, _ in helix_defs for r in rlist]
    all_placed = sheet_res + all_h_res
    idx_of = {r: k for k, r in enumerate(all_placed)}
    n_sh = len(sheet_res)
    n_tot = len(all_placed)

    hyd_set = set("VILMFYWC")
    chg_set = set("DEKR")

    restraints = [
        (53, 24, 5.0, 2.5), (53, 31, 5.0, 2.5),
        (56, 22, 5.0, 2.5), (56, 33, 5.0, 2.5),
        (65, 13, 5.0, 2.5), (65, 4, 5.2, 1.8),
        (66, 20, 5.0, 2.5), (66, 56, 5.1, 2.2),
        (69, 11, 5.0, 2.5), (69, 22, 5.2, 1.8), (69, 53, 5.1, 2.2),
        (67, 57, 5.3, 1.5), (68, 54, 5.4, 1.5),
        (86, 101, 5.0, 2.5), (86, 40, 5.2, 2.0), (86, 103, 5.3, 1.8),
        (90, 38, 5.1, 2.2), (90, 40, 5.2, 1.8), (90, 99, 5.1, 2.2), (90, 101, 5.1, 2.2),
        (93, 38, 5.0, 2.5), (93, 99, 5.0, 2.5),
        (110, 30, 5.1, 2.2), (110, 41, 5.2, 1.8),
        (111, 41, 5.0, 2.2), (113, 25, 5.2, 1.8), (113, 23, 5.2, 1.8),
        (114, 32, 4.9, 2.8), (114, 39, 5.0, 2.5),
        (116, 121, 4.8, 2.5), (114, 123, 5.2, 1.8), (111, 126, 5.2, 1.8),
        (123, 100, 4.9, 2.8), (123, 39, 5.3, 1.8),
        (126, 102, 4.9, 2.8), (127, 133, 5.0, 2.5),
        (115, 125, 5.2, 1.8), (112, 125, 5.4, 1.5), (115, 37, 5.4, 1.2), (128, 135, 5.4, 1.2),
        (168, 99, 4.2, 6.0), (168, 136, 5.0, 2.5),
        (165, 136, 4.9, 2.8), (165, 134, 5.0, 2.5), (165, 142, 5.2, 1.8),
        (161, 134, 4.9, 2.8), (161, 103, 5.2, 1.8), (161, 101, 5.4, 1.5),
        (162, 144, 5.0, 2.5), (162, 147, 5.0, 2.5),
        (156, 147, 5.1, 2.2), (156, 149, 5.2, 1.8),
    ]
    rest_i = np.array([idx_of[a] for a, b, _, _ in restraints])
    rest_j = np.array([idx_of[b] for a, b, _, _ in restraints])
    rest_d = np.array([d for _, _, d, _ in restraints])
    rest_w = np.array([w for _, _, _, w in restraints])

    tethers = [
        (44, 50, 5.5, 16.5), (59, 63, 4.5, 11.5), (71, 85, 9.0, 26.0),
        (94, 98, 4.5, 12.5), (104, 108, 4.5, 12.5), (117, 120, 4.2, 9.8),
        (129, 132, 4.2, 9.8), (150, 156, 5.5, 16.5),
    ]
    teth_i = np.array([idx_of[a] for a, b, _, _ in tethers])
    teth_j = np.array([idx_of[b] for a, b, _, _ in tethers])
    teth_min = np.array([mn for _, _, mn, _ in tethers])
    teth_max = np.array([mx for _, _, _, mx in tethers])

    h_to_all_mask = np.zeros((n_tot - n_sh, n_tot), dtype=bool)
    hyd_chg_mask = np.zeros((n_tot - n_sh, n_tot), dtype=bool)
    cys_cys_mask = np.zeros((n_tot - n_sh, n_tot), dtype=bool)
    for hi, r1 in enumerate(all_h_res):
        for j, r2 in enumerate(all_placed):
            if abs(r1 - r2) >= 5 and (j < n_sh or j > n_sh + hi):
                h_to_all_mask[hi, j] = True
                if SEQ[r1 - 1] == "C" and SEQ[r2 - 1] == "C":
                    cys_cys_mask[hi, j] = True
                if (SEQ[r1 - 1] in hyd_set and SEQ[r2 - 1] in chg_set) or (
                    SEQ[r1 - 1] in chg_set and SEQ[r2 - 1] in hyd_set
                ):
                    hyd_chg_mask[hi, j] = True

    def unpack_coords(x):
        ca_all = np.empty((n_tot, 3))
        cb_all = np.empty((n_tot, 3))
        ca_all[:n_sh] = sh_ca
        cb_all[:n_sh] = sh_cb
        offset = n_sh
        for hk, (_, rlist, bca, bcb, mid_des) in enumerate(h_init):
            p = x[6 * hk : 6 * hk + 6]
            m_rot = rot_vec(p[3:])
            t = mid_des + p[:3]
            m_len = len(rlist)
            ca_all[offset : offset + m_len] = bca @ m_rot.T + t
            cb_all[offset : offset + m_len] = bcb @ m_rot.T + t
            offset += m_len
        return ca_all, cb_all

    def global_loss(x):
        ca_all, cb_all = unpack_coords(x)
        xr = x.reshape(-1, 6)
        err = 0.02 * np.sum(xr[:, :3] ** 2) + 0.15 * np.sum(xr[:, 3:] ** 2)
        d_r = np.linalg.norm(cb_all[rest_i] - cb_all[rest_j], axis=1)
        err += np.sum(rest_w * (d_r - rest_d) ** 2)
        ui = (cb_all[rest_i] - ca_all[rest_i]) / 1.53
        uj = (cb_all[rest_j] - ca_all[rest_j]) / 1.53
        vij = ca_all[rest_j] - ca_all[rest_i]
        vij /= np.linalg.norm(vij, axis=1, keepdims=True) + 1e-6
        err += np.sum(2.5 * rest_w * np.maximum(0.0, 0.30 - np.sum(ui * vij, axis=1)) ** 2)
        err += np.sum(2.5 * rest_w * np.maximum(0.0, 0.30 - np.sum(uj * (-vij), axis=1)) ** 2)
        d_t = np.linalg.norm(ca_all[teth_i] - ca_all[teth_j], axis=1)
        err += 5.0 * np.sum(np.maximum(0.0, d_t - teth_max) ** 2 + np.maximum(0.0, teth_min - d_t) ** 2)
        h_ca = ca_all[n_sh:]
        h_cb = cb_all[n_sh:]
        dca = np.linalg.norm(h_ca[:, None, :] - ca_all[None, :, :], axis=2)
        dcb = np.linalg.norm(h_cb[:, None, :] - cb_all[None, :, :], axis=2)
        min_cb = np.where(cys_cys_mask, 3.6, 4.15)
        err += 15.0 * np.sum(np.where(h_to_all_mask, np.maximum(0.0, 4.75 - dca) ** 2, 0.0))
        err += 15.0 * np.sum(np.where(h_to_all_mask, np.maximum(0.0, min_cb - dcb) ** 2, 0.0))
        err += 4.5 * np.sum(np.where(hyd_chg_mask, np.maximum(0.0, 6.0 - dcb) ** 2, 0.0))
        return err

    sol = minimize(global_loss, np.zeros(6 * len(h_init)), method="BFGS", options={"maxiter": 300})
    ca_opt, cb_opt = unpack_coords(sol.x)

    ca_dict = {all_placed[k]: ca_opt[k] for k in range(n_tot)}
    cb_dict = {all_placed[k]: cb_opt[k] for k in range(n_tot)}

    # Place extended collar bridge 78-83 across top front face (C78->C40, V79->F31, V80->C40/I101, K81/E82->out, L83->F103/I86)
    nrm_40 = (cb_dict[40] - ca_dict[40]) / 1.53
    p78_start = cb_dict[31] + 5.2 * nrm_40 + np.array([1.2, 2.0, 0.0])
    p83_end = cb_dict[103] + 4.8 * ((cb_dict[103] - ca_dict[103]) / 1.53) + np.array([-1.0, 0.0, 0.0])
    collar_targets = {
        78: [40, 31],
        79: [31, 24, 53],
        80: [40, 101, 86],
        83: [103, 101, 86],
    }
    for idx_c, r in enumerate(range(78, 84)):
        f = idx_c / 5.0
        ca_r = (1.0 - f) * p78_start + f * p83_end
        if r == 78:
            ca_r = cb_dict[40] + 5.0 * nrm_40 + np.array([-0.6, 0.8, 0.0])
        if r in collar_targets:
            t_pt = np.mean([cb_dict[t] for t in collar_targets[r]], axis=0)
            u_dir = t_pt - ca_r
            u_dir /= np.linalg.norm(u_dir) + 1e-6
        else:
            u_dir = nrm_40  # K81, E82 point out to solvent
        ca_dict[r] = ca_r
        cb_dict[r] = ca_r + 1.53 * u_dir

    # Place N-cap anchor C155 along local sheet normal above C134/V144, connected to L156
    nrm_134 = (cb_dict[134] - ca_dict[134]) / 1.53
    ca_155 = 0.35 * ca_dict[156] + 0.65 * (cb_dict[134] + 4.4 * nrm_134)
    u_155 = cb_dict[134] - ca_155
    u_155 /= np.linalg.norm(u_155) + 1e-6
    ca_dict[155] = ca_155
    cb_dict[155] = ca_155 + 1.53 * u_155

    # Interpolate remaining short turn/loop segments
    def interp_loop(r_start, r_end, pull_targets=None):
        pa, pb = ca_dict[r_start], ca_dict[r_end]
        n_gap = r_end - r_start
        center_prot = np.mean(list(ca_dict.values()), axis=0)
        for step in range(1, n_gap):
            r = r_start + step
            if r in ca_dict:
                continue
            f = step / n_gap
            mid = (1.0 - f) * pa + f * pb
            out_dir = mid - center_prot
            out_dir /= np.linalg.norm(out_dir) + 1e-6
            ca_r = mid + 1.4 * math.sin(math.pi * f) * out_dir
            if pull_targets and r in pull_targets:
                tgt_pts = [cb_dict[t] for t in pull_targets[r] if t in cb_dict]
                t_vec = np.mean(tgt_pts, axis=0) - mid
                t_dir = t_vec / (np.linalg.norm(t_vec) + 1e-6)
                ca_r = mid + 0.5 * t_dir
                cb_r = ca_r + 1.53 * t_dir
            else:
                cb_r = ca_r + 1.53 * out_dir
            ca_dict[r] = ca_r
            cb_dict[r] = cb_r

    interp_loop(6, 11)
    interp_loop(15, 18)
    interp_loop(26, 29)
    interp_loop(34, 37)
    interp_loop(44, 50, {46: [31, 40], 48: [31, 53, 79]})
    interp_loop(59, 63)
    interp_loop(71, 78, {74: [66, 56]})
    interp_loop(83, 85)
    interp_loop(94, 98, {97: [166, 167]})
    interp_loop(104, 108, {106: [102, 41, 111, 126]})
    interp_loop(117, 120, {119: [37, 98]})
    interp_loop(129, 132)
    interp_loop(137, 141)
    interp_loop(150, 155, {153: [132]})

    return ca_dict, cb_dict, sol.x, unpack_coords, all_placed, n_sh, n_tot, helix_defs


def predict_contacts():
    ca_dict, cb_dict, x_opt, unpack_coords, all_placed, n_sh, n_tot, helix_defs = build_model()

    structured_set = set(all_placed) | {78, 79, 80, 83, 155}
    loop_res = set(range(1, L + 1)) - structured_set

    hyd_set = set("VILMFYWC")
    chg_set = set("DEKR")
    pos_set = set("KRH")
    neg_set = set("DE")
    pol_set = set("DEKRHNQST")

    aa_prop = {
        "G": 0.00, "A": 0.34, "S": 0.40, "P": 0.36, "T": 0.50,
        "C": 0.96, "V": 0.88, "I": 0.96, "L": 0.96, "M": 0.96,
        "F": 1.05, "Y": 1.02, "W": 1.05, "H": 0.78,
        "K": 0.82, "R": 0.90, "E": 0.82, "D": 0.72, "Q": 0.78, "N": 0.66,
    }
    aa_reach = {
        "G": 0.0, "A": 0.0, "S": 0.25, "T": 0.35, "P": 0.25, "C": 0.55, "V": 0.50,
        "I": 0.90, "L": 1.00, "M": 1.20, "D": 0.70, "N": 0.70, "E": 1.10, "Q": 1.10,
        "H": 1.10, "F": 1.40, "Y": 1.45, "K": 1.30, "R": 1.50,
    }
    aa_cap = {
        "F": 4.2, "Y": 4.0, "L": 3.8, "I": 3.8, "M": 3.6, "V": 3.2, "C": 3.4,
        "R": 2.8, "K": 2.5, "E": 2.5, "D": 2.2, "H": 2.5, "Q": 2.2, "N": 2.0,
        "T": 2.0, "S": 1.8, "A": 2.0, "P": 1.8, "G": 0.0,
    }

    def chem_compat(a, b, both_sheet_same_row=False):
        if a == "G" or b == "G":
            return 0.0
        if a == "C" and b == "C":
            return 1.60
        if a in hyd_set and b in hyd_set:
            return 1.25
        if (a in hyd_set and b == "A") or (b in hyd_set and a == "A"):
            return 0.75
        if (a in pos_set and b in neg_set) or (b in pos_set and a in neg_set):
            return 1.18
        if (a in pos_set and b in pos_set) or (a in neg_set and b in neg_set):
            return 0.06 if not both_sheet_same_row else 0.18
        if (a in pos_set and b in "YF") or (b in pos_set and a in "YF"):
            return 0.90 if both_sheet_same_row else 0.62
        if a in pol_set and b in pol_set:
            return 0.88 if both_sheet_same_row else 0.50
        if (a in "YH" and b in pol_set) or (b in "YH" and a in pol_set):
            return 0.72 if both_sheet_same_row else 0.42
        if (a in chg_set and b in "VILMC") or (b in chg_set and a in "VILMC"):
            return 0.42 if both_sheet_same_row else 0.10
        if (a in "STNQ" and b in hyd_set) or (b in "STNQ" and a in hyd_set):
            return 0.52 if both_sheet_same_row else 0.28
        return 0.35

    strand_info = {}
    for p in range(1, 7):
        strand_info[p] = (1, p + 16, +1 if (p + 16) % 2 == 0 else -1)
    for p in range(11, 16):
        strand_info[p] = (2, 33 - p, +1 if (33 - p) % 2 == 0 else -1)
    for p in range(18, 27):
        strand_info[p] = (3, p, +1 if p % 2 == 0 else -1)
    for p in range(29, 35):
        strand_info[p] = (4, 55 - p, +1 if (55 - p) % 2 == 0 else -1)
    for p in range(37, 45):
        strand_info[p] = (5, p - 16, +1 if (p - 16) % 2 == 0 else -1)
    for p in range(98, 105):
        strand_info[p] = (6, p - 77, +1 if (p - 77) % 2 == 0 else -1)
    for p in range(132, 138):
        strand_info[p] = (7, 158 - p, +1 if (158 - p) % 2 == 0 else -1)
    for p in range(141, 145):
        strand_info[p] = (8, p - 120, +1 if (p - 120) % 2 == 0 else -1)
    strand_info[145] = (8, 25, -1)
    strand_info[146] = (8, 25, -1)
    for p in range(147, 151):
        strand_info[p] = (8, p - 121, +1 if (p - 121) % 2 == 0 else -1)

    # Structural ensemble (32 conformations reflecting sheet < helix < collar < loop positional uncertainty)
    rng = np.random.default_rng(2093)
    ens_ca, ens_cb = [ca_dict.copy()], [cb_dict.copy()]
    n_h = len(helix_defs)
    for _ in range(31):
        dx = np.zeros_like(x_opt)
        for hk in range(n_h):
            dx[6 * hk : 6 * hk + 3] = rng.normal(0.0, 0.78, 3)
            dx[6 * hk + 3 : 6 * hk + 6] = rng.normal(0.0, 0.08, 3)
        ca_p, cb_p = unpack_coords(x_opt + dx)
        ca_d, cb_d = {}, {}
        for k in range(n_tot):
            r = all_placed[k]
            jit = rng.normal(0.0, 0.18, 3) if k < n_sh else np.zeros(3)
            ca_d[r] = ca_p[k] + jit
            cb_d[r] = cb_p[k] + jit
        for r in (78, 79, 80, 81, 82, 83, 155):
            cjit = rng.normal(0.0, 0.85, 3)
            ca_d[r] = ca_dict[r] + cjit
            cb_d[r] = cb_dict[r] + cjit
        for r in loop_res - {81, 82}:
            ljit = rng.normal(0.0, 1.55, 3)
            ca_d[r] = ca_dict[r] + ljit
            cb_d[r] = cb_dict[r] + ljit
        ens_ca.append(ca_d)
        ens_cb.append(cb_d)

    # Alternative topology hedge: face-to-face two-sheet beta-sandwich (BACK face of b3-b5 vs b6-b7)
    alt_sandwich_pairs = {
        (23, 100): 0.22, (32, 100): 0.24, (39, 100): 0.18,
        (25, 102): 0.22, (30, 102): 0.24, (41, 102): 0.18,
        (30, 133): 0.20, (32, 133): 0.20, (23, 102): 0.16, (32, 102): 0.18,
    }

    candidates = []
    for i in range(1, L + 1):
        ai = SEQ[i - 1]
        if ai == "G":
            continue
        for j in range(i + 6, L + 1):
            aj = SEQ[j - 1]
            if aj == "G":
                continue

            both_sh = (i in strand_info) and (j in strand_info)
            same_row_adj = False
            topo_mult = 1.0
            if both_sh:
                s1, r1, f1 = strand_info[i]
                s2, r2, f2 = strand_info[j]
                if s1 == s2 or f1 != f2:
                    continue
                ds = abs(s2 - s1)
                dr = abs(r2 - r1)
                if ds == 1 and dr == 0:
                    same_row_adj = True
                    topo_mult = 1.38 if (min(s1, s2), max(s1, s2)) != (5, 6) else 1.15
                elif ds == 1 and dr <= 2:
                    topo_mult = 0.85
                elif (i, j) in alt_sandwich_pairs:
                    topo_mult = 0.58
                else:
                    topo_mult = 0.22

            if any((i in rlist and j in rlist) for _, rlist, _, _, _, _ in helix_defs):
                continue

            compat = chem_compat(ai, aj, both_sheet_same_row=same_row_adj)
            if compat < 0.08:
                continue

            reach_bonus = 0.34 * (aa_reach[ai] + aa_reach[aj])
            base_cut = 5.95 if same_row_adj else 5.55
            d_cut = base_cut + reach_bonus

            probs = []
            for m_idx in range(len(ens_cb)):
                ca_i, cb_i = ens_ca[m_idx][i], ens_cb[m_idx][i]
                ca_j, cb_j = ens_ca[m_idx][j], ens_cb[m_idx][j]
                dcb = float(np.linalg.norm(cb_j - cb_i))
                if dcb > d_cut + 3.2:
                    probs.append(0.0)
                    continue
                if both_sh:
                    orient = 1.0
                else:
                    ui = (cb_i - ca_i) / 1.53
                    uj = (cb_j - ca_j) / 1.53
                    vij = ca_j - ca_i
                    vij /= np.linalg.norm(vij) + 1e-6
                    ci = float(np.dot(ui, vij))
                    cj = float(np.dot(uj, -vij))
                    if ci < -0.20 or cj < -0.20:
                        probs.append(0.0)
                        continue
                    orient = min(1.0, max(0.0, (ci + 0.25) / 0.80)) * min(
                        1.0, max(0.0, (cj + 0.25) / 0.80)
                    )
                p_dist = 1.0 / (1.0 + math.exp((dcb - d_cut) / 0.65))
                probs.append(p_dist * orient)

            geom_prob = float(np.mean(probs)) + alt_sandwich_pairs.get((i, j), 0.0)
            if geom_prob < 0.004:
                continue

            ni_loop = i in loop_res
            nj_loop = j in loop_res
            if ni_loop and nj_loop:
                ss_conf = 0.50
            elif ni_loop or nj_loop:
                ss_conf = 0.72
            elif i in (78, 79, 80, 83, 155) or j in (78, 79, 80, 83, 155):
                ss_conf = 0.90
            else:
                ss_conf = 1.00

            lobe_mult = 1.10 if ((i <= 72 and j <= 72) or (i >= 98 and j >= 98)) else 0.98
            if (j - i) >= 24:
                sep_mult = 1.12
            elif same_row_adj:
                sep_mult = 0.98
            else:
                sep_mult = 0.85

            base_sc = (
                geom_prob
                * compat
                * math.sqrt(aa_prop[ai] * aa_prop[aj])
                * topo_mult
                * ss_conf
                * lobe_mult
                * sep_mult
            )
            candidates.append([base_sc, i, j])

    # Greedy selection with soft coordination saturation
    deg_count = Counter()
    selected = []
    pool = candidates.copy()
    for _ in range(min(N_PAIRS, len(pool))):
        best_idx = -1
        best_eff = -1.0
        for idx, (base_sc, i, j) in enumerate(pool):
            ai, aj = SEQ[i - 1], SEQ[j - 1]
            ov_i = max(0.0, deg_count[i] - aa_cap[ai] + 1.0)
            ov_j = max(0.0, deg_count[j] - aa_cap[aj] + 1.0)
            damp = 1.0 / ((1.0 + 0.42 * ov_i) * (1.0 + 0.42 * ov_j))
            eff = base_sc * damp
            if eff > best_eff:
                best_eff = eff
                best_idx = idx
        _, i, j = pool.pop(best_idx)
        deg_count[i] += 1
        deg_count[j] += 1
        selected.append((best_eff, i, j))

    # Rescale heuristic scores monotonically into [0.0500, 0.9900]
    max_sc = selected[0][0]
    min_sc = selected[-1][0]
    out_rows = []
    prev_val = 1.0
    for rank_idx, (raw_sc, i, j) in enumerate(selected):
        norm = (raw_sc - min_sc) / (max_sc - min_sc + 1e-12)
        h_score = 0.05 + 0.94 * (norm ** 0.75)
        if h_score >= prev_val:
            h_score = prev_val - 0.0001
        prev_val = round(h_score, 4)
        out_rows.append((i, j, prev_val))

    return out_rows


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    contacts_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    rows = predict_contacts()
    assert len(rows) == N_PAIRS, f"Expected {N_PAIRS} pairs, got {len(rows)}"
    with open(contacts_path, "w", encoding="utf-8") as fh:
        for i, j, sc in rows:
            fh.write(f"{i} {j} {sc:.4f}\n")
    print(f"Wrote {len(rows)} ranked contacts to {contacts_path}")


if __name__ == "__main__":
    main()
