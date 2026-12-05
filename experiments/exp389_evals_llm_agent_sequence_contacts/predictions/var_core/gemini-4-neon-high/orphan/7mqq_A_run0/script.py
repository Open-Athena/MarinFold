#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_91ecfe from sequence alone.

Structural hypothesis:
  PH-domain-like fold (7-stranded orthogonal antiparallel beta-sandwich +
  C-terminal amphipathic alpha-helix), with a long polar/Pro-Gly-rich surface
  insertion in the beta2-beta3 loop (residues 21-48).

  Secondary structure assignment (1-based):
    beta1 :  5-10  (RSLIKT)       [Sheet A, Pole2 -> Pole1; core: 6S, 8I, 10T]
    L12   : 11-14  (DWSG)         [Pole1 turn, W12]
    beta2 : 15-20  (SEYTIL)       [Sheet A, Pole1 -> Pole2; core: 15S, 17Y, 19I]
    L23   : 21-48  (GANHY...GRSP) [Long Pole2 surface loop]
    beta3 : 49-55  (YIVRKLR)      [Sheet A, Pole2 -> Pole1; core: 49Y, 51V]
    L34   : 56-59  (NSSG)         [Pole1 4-residue beta-turn]
    beta4 : 60-66  (KRFYVFT)      [Sheet A, Pole1 -> Pole2; core: 62F, 64V, 66T]
    L45   : 67-72  (DHPQQP)       [Pole2 crossover loop]
    beta5 : 73-76  (IIWN)         [Sheet B, short strand; core: 73I, 75W]
    L56   : 77-80  (PHEE)         [Pole2 acidic turn]
    beta6 : 81-86  (IEIQFS)       [Sheet B, Pole2 -> Pole1; core: 81I, 83I, 85F]
    L67   : 87-88  (RK)           [Pole1 basic tight turn]
    beta7 : 89-95  (YLIAVLT)      [Sheet B, Pole1 -> Pole2; core: 89Y, 91I, 93V, 95T]
    L7a   : 96-100 (EFEAD)        [Pole2 turn + helix N-cap, F97 tucked in core]
    alpha1:101-113 (SKVFTHFARRQHR)[Pole2 C-term helix; core: V103, F104, F107, A108]

Scores are heuristic confidence ranks (not calibrated probabilities), computed
from a clash-free 3D geometric ensemble of this fold combined with side-chain
reach, chemical complementarity, burial/orientation filtering, and soft
coordination-number regularization.
"""

import math
import os
from collections import Counter
import numpy as np

SEQ = (
    "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGK"
    "RFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
)
L = len(SEQ)
N_PAIRS = 215

# Effective side-chain reach beyond C-beta (Angstroms)
REACH = {
    "G": 0.00,
    "A": 0.65, "S": 0.80, "P": 1.00, "T": 1.15, "C": 1.35,
    "V": 1.55, "D": 1.55, "N": 1.55,
    "I": 1.95, "L": 1.95, "E": 1.95, "Q": 1.95, "M": 1.95, "H": 2.00,
    "K": 2.15, "F": 2.25, "Y": 2.35, "R": 2.35, "W": 2.55,
}

# Side-chain contact propensity (reflects pyconfind contact frequencies)
PROP = {
    "G": 0.00,
    "A": 0.28, "S": 0.30, "P": 0.42, "T": 0.52, "C": 0.88,
    "D": 0.80, "N": 0.82, "V": 0.96,
    "E": 0.96, "Q": 0.94, "H": 0.98, "M": 0.98, "K": 0.96,
    "L": 1.06, "I": 1.09, "R": 1.05, "F": 1.16, "Y": 1.16, "W": 1.24,
}

HYDRO = set("ILVFM")
AROM = set("FWY")
POS = set("KR")
NEG = set("DE")
POLAR = set("STNQH")


def chem_bonus(a, b, in_core=True):
    """Heuristic pairwise chemical complementarity weight."""
    if (a in HYDRO | AROM) and (b in HYDRO | AROM):
        if a in AROM and b in AROM:
            return 1.24 if in_core else 1.10
        return 1.20 if in_core else 1.08
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        return 1.42 if not in_core else 0.95
    if (a in POS and b in AROM) or (a in AROM and b in POS):
        return 1.24 if not in_core else 0.78
    if (a in POS | NEG | POLAR) and (b in POS | NEG | POLAR):
        if (a in POS and b in POS) or (a in NEG and b in NEG):
            return 0.45
        return 1.18 if not in_core else 0.72
    if (a in AROM and b in POLAR | NEG) or (b in AROM and a in POLAR | NEG):
        return 0.90
    if (a in HYDRO and b in POS | NEG) or (b in HYDRO and a in POS | NEG):
        return 0.48 if in_core else 0.78
    if (a in HYDRO and b in POLAR) or (b in HYDRO and a in POLAR):
        return 0.88
    return 0.82


def make_twisted_sheet(strands, z_sign=1.0, curv=0.032, twist_deg_per_res=7.5):
    """Construct C-alpha, C-beta, and side-chain direction vectors for a twisted beta-sheet."""
    n_s = len(strands)
    res_step = 3.3
    ca, cb, cdir, is_core_map = {}, {}, {}, {}
    for s_idx, (res_list, y_list, is_core) in enumerate(strands):
        x0 = (s_idx - (n_s - 1) / 2.0) * 4.7
        for r, y in zip(res_list, y_list):
            tw = math.radians(twist_deg_per_res * (y / res_step) * 0.45)
            z_curv = z_sign * curv * (x0 ** 2)
            x = x0 * math.cos(tw) + z_curv * math.sin(tw)
            z = -x0 * math.sin(tw) + z_curv * math.cos(tw)
            nx0 = -z_sign * 2.0 * curv * x0
            nz0 = 1.0
            nx = nx0 * math.cos(tw) + nz0 * math.sin(tw)
            nz = -nx0 * math.sin(tw) + nz0 * math.cos(tw)
            nvec = np.array([nx, 0.0, nz])
            nvec /= np.linalg.norm(nvec)
            core = is_core(r)
            d = (z_sign if core else -z_sign) * nvec
            ca[r] = np.array([x, y, z])
            cb[r] = ca[r] + 1.53 * d
            cdir[r] = d
            is_core_map[r] = core
    return ca, cb, cdir, is_core_map


def build_ph_model(theta_deg=34.0, z_sep=10.2, h_dy=0.0, h_dx=0.0, b4_shift=0, b7_shift=0):
    """Build one 3D conformation of the PH-like fold."""
    res_step = 3.3

    # Sheet A: beta1(5-10) - beta2(15-20) - beta3(49-55) - beta4(60-66)
    # b4_shift = 0 -> primary register sum=115 (51V-64V, 50I-65F, 52R-63Y, 53K-62F)
    # b4_shift = -1 -> alt register sum=114 (49Y-65F, 50I-64V, 51V-63Y, 52R-62F)
    b4_core = (lambda r: r % 2 == 0) if b4_shift == 0 else (lambda r: r % 2 == 1)
    sheetA_def = [
        (list(range(5, 11)), [(8 - r) * res_step for r in range(5, 11)], lambda r: r % 2 == 0),
        (list(range(15, 21)), [(r - 17) * res_step for r in range(15, 21)], lambda r: r % 2 == 1),
        (list(range(49, 56)), [(51 - r) * res_step for r in range(49, 56)], lambda r: r % 2 == 1),
        (list(range(60, 67)), [(r - (64 + b4_shift)) * res_step for r in range(60, 67)], b4_core),
    ]
    caA, cbA, dirA, coreA = make_twisted_sheet(sheetA_def, z_sign=1.0, curv=0.032, twist_deg_per_res=7.0)

    # Sheet B: beta7(89-95) - beta6(81-86) - beta5(73-76)
    # b7_shift = 0 -> primary register sum=174 (85F-89Y, 83I-91I, 81I-93V)
    # b7_shift = +2 -> alt same-parity register sum=176 (85F-91I, 83I-93V, 81I-95T)
    sheetB_def = [
        (list(range(89, 96)), [(r - (91 + b7_shift)) * res_step for r in range(89, 96)], lambda r: r % 2 == 1),
        (list(range(81, 87)), [(83 - r) * res_step for r in range(81, 87)], lambda r: r % 2 == 1),
        (list(range(73, 77)), [(r - 75) * res_step for r in range(73, 77)], lambda r: r % 2 == 1),
    ]
    caB_loc, cbB_loc, dirB_loc, coreB = make_twisted_sheet(sheetB_def, z_sign=-1.0, curv=0.032, twist_deg_per_res=7.0)

    th = math.radians(theta_deg)
    Rz = np.array([
        [math.cos(th), -math.sin(th), 0.0],
        [math.sin(th),  math.cos(th), 0.0],
        [0.0,           0.0,          1.0],
    ])
    phi = math.radians(-10.0)
    Ry = np.array([
        [ math.cos(phi), 0.0, math.sin(phi)],
        [ 0.0,           1.0, 0.0],
        [-math.sin(phi), 0.0, math.cos(phi)],
    ])
    M = Ry @ Rz
    transB = np.array([-0.4, 0.2, z_sep])
    caB = {r: M @ p + transB for r, p in caB_loc.items()}
    cbB = {r: M @ p + transB for r, p in cbB_loc.items()}
    dirB = {r: M @ p for r, p in dirB_loc.items()}

    # C-terminal alpha-helix alpha1 (101..113) wedged cleanly along the diagonal Pole-2 cleft
    # (from beta7/beta1 corner near 93V/95T across to beta3/beta4/beta5 near 49Y/66T/75W)
    u = np.array([0.89, 0.36, -0.22])
    u /= np.linalg.norm(u)
    v_target = np.array([0.15, -0.92, -0.35])
    v1 = v_target - np.dot(v_target, u) * u
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)

    origin_h = np.array([-7.6 + h_dx, 9.6 + h_dy, 7.2])
    caH, cbH, dirH, coreH = {}, {}, {}, {}
    for r in range(101, 114):
        ang = math.radians((r - 101) * 100.0 - 270.0)
        rad = math.cos(ang) * v1 + math.sin(ang) * v2
        ca_pos = origin_h + (r - 101) * 1.5 * u + 2.3 * rad
        d = rad - 0.18 * u
        d /= np.linalg.norm(d)
        caH[r] = ca_pos
        cbH[r] = ca_pos + 1.53 * d
        dirH[r] = d
        coreH[r] = r in (103, 104, 107, 108)

    ca = {**caA, **caB, **caH}
    cb = {**cbA, **cbB, **cbH}
    cdir = {**dirA, **dirB, **dirH}
    is_core = {**coreA, **coreB, **coreH}

    # N-terminal extension 4A, 3M arching slightly outward away from alpha1
    ca[4] = ca[5] + np.array([-1.6, 2.8, -1.8])
    d4 = np.array([0.4, 0.0, 0.9]); d4 /= np.linalg.norm(d4)
    cb[4], cdir[4], is_core[4] = ca[4] + 1.53 * d4, d4, True
    ca[3] = ca[4] + np.array([-1.2, 2.6, -1.4])
    d3 = np.array([0.2, -0.2, 0.95]); d3 /= np.linalg.norm(d3)
    cb[3], cdir[3], is_core[3] = ca[3] + 1.53 * d3, d3, False

    # Short turns / loops with realistic arching
    def add_loop(r_start, r_end, res_list, arch_vec, core_set=(), side_in=None, side_out=None):
        p0, p1 = ca[r_start], ca[r_end]
        n = len(res_list)
        for idx, r in enumerate(res_list, start=1):
            t = idx / (n + 1.0)
            pos = (1.0 - t) * p0 + t * p1 + arch_vec * math.sin(math.pi * t)
            c = r in core_set
            d = np.array(side_in if c else side_out, dtype=float)
            d /= np.linalg.norm(d)
            ca[r], cb[r], cdir[r], is_core[r] = pos, pos + 1.53 * d, d, c

    # L7a: 96E-97F-98E-99A-100D (F97 tucks into Pole-2 core)
    add_loop(95, 101, [96, 97, 98, 99, 100], np.array([-2.2, 1.8, 2.2]),
             core_set=(97,), side_in=[0.55, -0.75, -0.35], side_out=[-0.5, 0.7, 0.5])
    # L56: 77P-78H-79E-80E (Pole-2 acidic turn)
    add_loop(76, 81, [77, 78, 79, 80], np.array([0.0, 3.0, 2.4]),
             core_set=(), side_in=[0.0, -0.5, -0.8], side_out=[0.0, 0.6, 0.8])
    # L12: 11D-12W-13S-14G (Pole-1 turn; W12 tucks partially toward sheet edge)
    add_loop(10, 15, [11, 12, 13, 14], np.array([0.0, -3.4, -1.0]),
             core_set=(12,), side_in=[0.2, 0.3, 0.9], side_out=[0.0, -0.7, -0.7])
    # L34: 56N-57S-58S-59G (Pole-1 turn)
    add_loop(55, 60, [56, 57, 58, 59], np.array([0.0, -3.6, -1.0]),
             core_set=(), side_in=[0.0, 0.3, 0.9], side_out=[0.0, -0.7, -0.7])
    # L45: 67D-68H-69P-70Q-71Q-72P (Pole-2 crossover loop)
    add_loop(66, 73, [67, 68, 69, 70, 71, 72], np.array([3.0, 1.6, 0.5]),
             core_set=(), side_in=[-0.6, -0.4, 0.0], side_out=[0.8, 0.4, 0.4])
    # L67: 87R-88K (Pole-1 tight basic turn)
    add_loop(86, 89, [87, 88], np.array([0.0, -2.4, 1.2]),
             core_set=(), side_in=[0.0, 0.5, -0.8], side_out=[0.0, -0.7, 0.7])

    return ca, cb, cdir, is_core


def get_sse(r):
    if 3 <= r <= 10: return "b1"
    if 11 <= r <= 14: return "L12"
    if 15 <= r <= 20: return "b2"
    if 21 <= r <= 48: return "L23"
    if 49 <= r <= 55: return "b3"
    if 56 <= r <= 59: return "L34"
    if 60 <= r <= 66: return "b4"
    if 67 <= r <= 72: return "L45"
    if 73 <= r <= 76: return "b5"
    if 77 <= r <= 80: return "L56"
    if 81 <= r <= 86: return "b6"
    if 87 <= r <= 88: return "L67"
    if 89 <= r <= 95: return "b7"
    if 96 <= r <= 100: return "L7a"
    if 101 <= r <= 113: return "a1"
    return "tag"


SHEET_A = {"b1", "b2", "b3", "b4"}
SHEET_B = {"b5", "b6", "b7"}
ADJ_SHEETS = {
    ("b1", "b2"), ("b2", "b3"), ("b3", "b4"),
    ("b5", "b6"), ("b6", "b7"),
    ("b1", "b7"),
}
HAIRPINS = {("b1", "b2"), ("b3", "b4"), ("b5", "b6"), ("b6", "b7")}

# Charged residues at Pole-1 edge of beta3/beta4 should not be treated as buried hydrophobic core
OPEN_EDGE_CHARGED = {53, 55, 60}


def score_conformation(ca, cb, cdir, is_core):
    """Score all candidate side-chain pairs (i < j, j - i >= 6) in one 3D conformation."""
    keys = sorted(ca.keys())
    scores = {}
    for idx_a, i in enumerate(keys):
        ai = SEQ[i - 1]
        if ai == "G":
            continue
        si = get_sse(i)
        for j in keys[idx_a + 1:]:
            if j - i < 6:
                continue
            aj = SEQ[j - 1]
            if aj == "G":
                continue
            sj = get_sse(j)
            if si == sj:
                continue  # Same strand/helix with sep >= 6 does not touch side chains

            pair_sse = tuple(sorted((si, sj)))
            same_A = (si in SHEET_A) and (sj in SHEET_A)
            same_B = (si in SHEET_B) and (sj in SHEET_B)
            intersheet = (si in SHEET_A and sj in SHEET_B) or (si in SHEET_B and sj in SHEET_A)
            helix_sheet = (sj == "a1" and si in (SHEET_A | SHEET_B))

            # Opposite faces of the same beta-sheet cannot make side-chain contacts
            if (same_A or same_B) and (is_core[i] != is_core[j]):
                continue

            v_cb = cb[j] - cb[i]
            d_cb = float(np.linalg.norm(v_cb))
            u_cb = v_cb / (d_cb + 1e-9)

            tip_i = cb[i] + 0.65 * REACH[ai] * cdir[i]
            tip_j = cb[j] + 0.65 * REACH[aj] * cdir[j]
            d_tip = float(np.linalg.norm(tip_j - tip_i))

            dot_i = float(np.dot(cdir[i], u_cb))
            dot_j = float(np.dot(cdir[j], -u_cb))

            # Determine whether this interaction is inside the hydrophobic core or on the solvent surface
            in_core = bool(is_core[i] and is_core[j])
            if (i in OPEN_EDGE_CHARGED) or (j in OPEN_EDGE_CHARGED):
                in_core = False

            if (same_A or same_B) and (pair_sse in ADJ_SHEETS):
                # Cross-strand beta-ladder contacts (both direct ~4.7A and right-handed diagonal ~6.0-7.5A)
                if d_cb > 9.6:
                    continue
                # Direct pair has d_cb ~ 4.3-5.6; diagonal same-face pair has d_cb ~ 6.2-8.2
                # Right-handed sheet twist shortens diagonals by ~0.7A in real structures
                d_eff = d_cb - (0.55 if d_cb > 5.9 else 0.0)
                geo = math.exp(-((max(0.0, d_eff - 4.7) / 2.35) ** 2))
                if pair_sse in HAIRPINS:
                    topo_w = 1.30 if is_core[i] else 1.18
                else:  # b2-b3 central Sheet A interface
                    topo_w = 1.22 if is_core[i] else 1.14
            elif same_A or same_B:
                # Non-adjacent strands in the same sheet (e.g., b1-b3, b5-b7): rarely touch
                continue
            elif intersheet:
                # Sheet A vs Sheet B across the sandwich interior (or b1-b7 closed corner)
                if pair_sse != ("b1", "b7") and not (is_core[i] and is_core[j]):
                    continue
                if pair_sse == ("b1", "b7") and not (is_core[i] or is_core[j]):
                    # Outer b1-b7 edge (e.g. 7L-94L or 5R-96E) allowed only if very close
                    if d_cb > 8.5:
                        continue
                # Penalize burying open-edge charged residues (K53, R55, K60) against Sheet B core
                edge_pen = 0.30 if ((i in OPEN_EDGE_CHARGED) or (j in OPEN_EDGE_CHARGED)) else 1.0
                # Penalize opposite-edge inter-sheet pairs separated by two intervening strands (b4-b7, b1-b5)
                if pair_sse in (("b4", "b7"), ("b1", "b5")):
                    edge_pen *= 0.35
                if d_tip > 9.5 and d_cb > 10.5:
                    continue
                orient = 0.5 + 0.25 * (dot_i + dot_j)
                if orient < 0.22:
                    continue
                geo = math.exp(-((max(0.0, d_tip - 3.8) / 2.65) ** 2)) * (0.65 + 0.50 * orient) * edge_pen
                topo_w = 1.15
            elif helix_sheet:
                # C-terminal alpha1 packing into Pole-2 cleft
                both_core = is_core[i] and is_core[j]
                is_surface_sb = ((ai in POS and aj in NEG) or (ai in NEG and aj in POS)) and not both_core
                if not (both_core or is_surface_sb):
                    continue
                if d_tip > 9.5 and d_cb > 10.5:
                    continue
                orient = 0.5 + 0.25 * (dot_i + dot_j)
                if orient < 0.20 and not is_surface_sb:
                    continue
                geo = math.exp(-((max(0.0, d_tip - 3.9) / 2.75) ** 2)) * (0.68 + 0.45 * max(0.0, orient))
                topo_w = 1.12 if both_core else 0.85
            else:
                # Loop-core or loop-helix or loop-loop (Pole-1/Pole-2 salt bridges, F97 core anchor, W12)
                if d_tip > 8.5 and d_cb > 9.5:
                    continue
                is_sb = (ai in POS and aj in NEG) or (ai in NEG and aj in POS)
                is_f97_core = (i == 97 or j == 97) and (is_core[i] and is_core[j])
                is_w12 = (i == 12 or j == 12) and ((ai in HYDRO | AROM | POS) and (aj in HYDRO | AROM | POS))
                if not (is_sb or is_f97_core or is_w12):
                    continue
                geo = math.exp(-((max(0.0, d_tip - 4.2) / 2.6) ** 2))
                topo_w = 0.92 if is_f97_core else (0.86 if is_sb else 0.72)

            # Mild penalty for open-edge charged beta3/beta4 ends and chain termini
            term_w = 1.0
            if i <= 4 or j >= 111:
                term_w *= 0.72
            if (i in OPEN_EDGE_CHARGED) or (j in OPEN_EDGE_CHARGED):
                term_w *= 0.85

            sc = geo * PROP[ai] * PROP[aj] * chem_bonus(ai, aj, in_core=in_core) * topo_w * term_w
            if sc > 0.01:
                scores[(i, j)] = sc
    return scores


def main():
    # Ensemble of clash-free PH-like conformations spanning plausible inter-sheet angle,
    # helix translation, and minor +/-1 register uncertainty on beta4 and beta7.
    ensemble_cfg = [
        # (weight, theta_deg, z_sep, h_dy, h_dx, b4_shift, b7_shift)
        (0.30, 34.0, 10.2,  0.0,  0.0,  0, 0),   # Central canonical PH model
        (0.18, 25.0, 10.0, -0.8, -0.8,  0, 0),   # Tighter orthogonal angle, alpha1 closer to b7/b1
        (0.18, 44.0, 10.4, +0.8, +0.8,  0, 0),   # Wider orthogonal angle, alpha1 closer to b3/b4
        (0.12, 34.0,  9.6, -1.0, +0.5,  0, 0),   # Tighter sandwich core
        (0.12, 34.0, 10.2,  0.0,  0.0, -1, 0),   # Beta4 register hedge (sum=114: 49Y-65F, 50I-64V, 51V-63Y)
        (0.10, 34.0, 10.2,  0.0,  0.0,  0, 2),   # Beta7 register hedge (sum=176: 85F-91I, 83I-93V, 81I-95T)
    ]

    agg = Counter()
    for w, th, zs, dy, dx, b4s, b7s in ensemble_cfg:
        ca, cb, cdir, is_core = build_ph_model(th, zs, dy, dx, b4s, b7s)
        sc_map = score_conformation(ca, cb, cdir, is_core)
        for pair, val in sc_map.items():
            agg[pair] += w * val

    # Add a small set of physically plausible Pole-2 surface loop-anchor & salt-bridge
    # candidates (low heuristic scores) for the tail of the 215-pair list
    tail_candidates = [
        # Pole-2 b7-a1 & b5-b6 & b4-b5 salt bridges / polar contacts
        (5, 96, 0.34), (5, 98, 0.30), (5, 100, 0.25),
        (79, 102, 0.38), (80, 102, 0.42), (96, 102, 0.45), (82, 102, 0.36),
        (67, 106, 0.32), (67, 109, 0.36), (67, 110, 0.30),
        (79, 106, 0.28), (79, 109, 0.26), (80, 106, 0.30),
        # Pole-1 basic/acidic & aromatic interactions (b1-b2, b3-b4, b6-b7)
        (11, 52, 0.34), (11, 53, 0.36), (11, 87, 0.30), (11, 88, 0.32),
        (12, 85, 0.35), (12, 89, 0.34), (12, 51, 0.28), (12, 53, 0.26),
        (16, 53, 0.42), (16, 87, 0.24), (16, 88, 0.26),
        # Pole-2 F97 and b7-a1 / b1-b7 corner core packing
        (8, 97, 0.46), (19, 97, 0.44), (81, 97, 0.46), (97, 103, 0.48), (97, 104, 0.52),
        (7, 93, 0.40), (7, 94, 0.34), (7, 91, 0.32), (7, 97, 0.30),
        # Long b2-b3 loop (21-48) hydrophobic anchors F36, M40, Y25 near Pole-2 (low confidence!)
        (19, 36, 0.14), (20, 36, 0.16), (36, 49, 0.18), (36, 104, 0.15), (36, 107, 0.14),
        (20, 40, 0.15), (40, 49, 0.18), (40, 107, 0.13), (25, 40, 0.12), (25, 49, 0.14),
        (25, 36, 0.13), (20, 26, 0.12), (25, 104, 0.11),
    ]
    for i, j, base_sc in tail_candidates:
        if j - i >= 6 and SEQ[i - 1] != "G" and SEQ[j - 1] != "G":
            if agg[(i, j)] < base_sc:
                agg[(i, j)] = base_sc

    # Greedy selection with soft coordination-number regularization so no single residue
    # dominates the top ranks unrealistically (buried residues typically form ~5-9 contacts).
    remaining = dict(agg)
    deg = Counter()
    ranked = []

    while remaining and len(ranked) < N_PAIRS:
        best_pair = None
        best_eff = -1.0
        for (i, j), raw_sc in remaining.items():
            over_i = max(0, deg[i] - 3)
            over_j = max(0, deg[j] - 3)
            eff = raw_sc / (1.0 + 0.08 * (over_i + over_j))
            if eff > best_eff:
                best_eff = eff
                best_pair = (i, j)
        ranked.append((best_pair[0], best_pair[1], best_eff))
        deg[best_pair[0]] += 1
        deg[best_pair[1]] += 1
        del remaining[best_pair]

    # Normalize heuristic scores smoothly to (0, 1] preserving strict rank order
    max_sc = ranked[0][2]
    final_list = []
    prev_s = 1.0001
    for i, j, eff in ranked:
        s = round(eff / max_sc, 4)
        if s >= prev_s:
            s = round(prev_s - 0.0001, 4)
        s = max(0.0001, s)
        prev_s = s
        final_list.append((i, j, s))

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_91ecfe_contacts.txt")
    with open(out_path, "w") as f:
        for i, j, s in final_list:
            f.write(f"{i} {j} {s:.4f}\n")

    print(f"Wrote {len(final_list)} pairs to {out_path}")
    for cut in (23, 57, 113, N_PAIRS):
        sub = final_list[:cut]
        lr = sum(1 for i, j, _ in sub if j - i >= 24) / len(sub)
        any_pol = sum(1 for i, j, _ in sub if (SEQ[i-1] not in HYDRO|AROM or SEQ[j-1] not in HYDRO|AROM)) / len(sub)
        both_pol = sum(1 for i, j, _ in sub if (SEQ[i-1] not in HYDRO|AROM and SEQ[j-1] not in HYDRO|AROM)) / len(sub)
        sb = sum(1 for i, j, _ in sub if ((SEQ[i-1] in POS and SEQ[j-1] in NEG) or (SEQ[i-1] in NEG and SEQ[j-1] in POS)))
        gly = sum(1 for i, j, _ in sub if SEQ[i-1] == "G" or SEQ[j-1] == "G")
        ast = sum(1 for i, j, _ in sub if SEQ[i-1] in "AST" or SEQ[j-1] in "AST")
        d = Counter()
        for i, j, _ in sub:
            d[i] += 1; d[j] += 1
        topd = [(f"{r}{SEQ[r-1]}", c) for r, c in d.most_common(5)]
        print(f"Cut {cut:3d}: LR={lr:.2f} anyPol={any_pol:.2f} bothPol={both_pol:.2f} SB={sb:2d} G={gly} AST={ast:2d} topDeg={topd}")

    print("\n--- TOP 60 CONTACTS ---")
    for rank, (i, j, s) in enumerate(final_list[:60], 1):
        si, sj = get_sse(i), get_sse(j)
        lr = "LR" if j - i >= 24 else "MR"
        print(f"{rank:3d}. {i:3d}{SEQ[i-1]} - {j:3d}{SEQ[j-1]} | sep={j-i:3d}({lr}) | {si:3s}-{sj:3s} | {s:.4f}")


if __name__ == "__main__":
    main()
