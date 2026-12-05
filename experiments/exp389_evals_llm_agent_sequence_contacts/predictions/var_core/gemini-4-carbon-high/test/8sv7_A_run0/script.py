#!/usr/bin/env python3
"""
Sequence-only side-chain contact prediction for protein_000550 (L = 276, N = 524).

Method:
1. Compute residue burial, amphipathic alpha-helical hydrophobic moments (100 deg/res,
   excluding charged residues from the core face), and beta-strand i,i+2 alternation
   directly from the amino-acid sequence.
2. Assemble a 3D coarse-grained C-alpha / C-beta / side-chain-vector fold model:
   - Central 9-stranded curved mixed beta-sheet:
       S3(90-98, up) || S2(60-66, up) || S1(1-8, up) || S4(133-137, up)
       anti S5(146-149, down) anti S7(225-230, up) anti S8(240-244, down)
       anti S9(249-255, up) anti S10(268-275, down)
   - Right-handed beta-alpha-beta crossover placement of amphipathic helices:
       Front (+Z): H1(16-30), H1b(34-41), H2a(69-78)+E2b(79-86), H5(188-198),
                   H5b(215-224), H6(256-267)
       Back  (-Z): H3a(102-112), H3b(119-130), H4a(155-162), H4(170-184)
       (Back face of S9-S10 remains solvent-exposed, matching its polar odd residues.)
   - Tetrahedral metal/cofactor cluster on Top-Back coordinated by C135, C168, C228, C231
     (with C228-V229-R230-C231-P232-G233 forming a canonical CxxCPG knuckle).
3. Score candidate pairs (i < j, j - i >= 6, excluding Gly) using tight C-beta and
   side-chain tip geometry, side-chain pointing vectors, hydrophobic burial, cross-strand
   salt-bridge / polar ladder pairing, active-site salt bridges, structural element
   confidence weights, and steric coordination-number regularization.
"""

import math
import os
from collections import Counter

SEQ = (
    "MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGL"
    "DMEEGKEGGTWLGISTRGKLAALTNYLQPQLDWQARGRGELVTHFLTTDV"
    "DSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTP"
    "GTYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNE"
    "EAQLPDPAIEDQGGEYVQPMLSKYAAVCVRCPGYGTRTNTIILVDADGHV"
    "TFTERSMMDKDLSHWETRTYEFTLQS"
)
L = len(SEQ)
N_CONTACTS = 524
assert L == 276

BURIAL = {
    "W": 3.2, "F": 3.5, "Y": 2.3, "I": 4.2, "L": 3.8, "V": 3.6,
    "M": 2.9, "C": 3.0, "A": 1.0, "T": 0.1, "S": -0.5, "G": -0.5,
    "P": -1.0, "H": -0.4, "Q": -2.0, "N": -2.0, "E": -2.6, "D": -2.6,
    "K": -3.0, "R": -2.8,
}

SC_PROP = {
    "G": 0.00,
    "A": 0.25, "S": 0.28, "T": 0.42, "P": 0.46,
    "C": 0.85, "D": 0.76, "N": 0.70, "H": 0.82, "V": 0.90,
    "Q": 0.88, "E": 0.92, "K": 0.92, "R": 0.98, "M": 0.94,
    "I": 0.99, "L": 1.00, "Y": 1.04, "F": 1.08, "W": 1.12,
}

SC_REACH = {
    "G": 0.0, "A": 0.3, "S": 0.7, "T": 0.9, "C": 1.1, "P": 0.9,
    "V": 1.1, "D": 1.4, "N": 1.3, "I": 1.5, "L": 1.6, "M": 1.8,
    "H": 1.7, "E": 1.9, "Q": 1.9, "K": 2.2, "R": 2.4, "F": 2.0,
    "Y": 2.2, "W": 2.4,
}

ELEM_CONF = {
    "S1": 1.00, "S2": 0.94, "S3": 0.92, "S4": 1.00, "S5": 0.98,
    "S7": 1.00, "S8": 1.00, "S9": 1.00, "S10": 0.98,
    "H1": 0.93, "H2a": 0.92, "H3b": 0.95, "H4": 0.93, "H5": 0.94, "H6": 0.92,
    "H1b": 0.78, "H2b": 0.85, "H3a": 0.82, "H4a": 0.83, "H5b": 0.85,
    "S2a": 0.62, "H1c": 0.58,
    "L1": 0.74, "L1b": 0.60, "L1c": 0.58, "L2n": 0.62, "L2t": 0.76,
    "L3n": 0.65, "L3t": 0.78, "L3m": 0.64, "L4n": 0.68, "L4t": 0.78,
    "L5b": 0.64, "L5t": 0.82, "L6b": 0.66, "L6t": 0.58, "L7t": 0.80,
    "L8b": 0.74, "Cterm": 0.60,
}


def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vmul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vnorm(a):
    n = math.sqrt(vdot(a, a))
    return n if n > 1e-9 else 1e-9


def vunit(a):
    n = vnorm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def vdist(a, b):
    return vnorm(vsub(a, b))


def best_helix_phi_rad(r1, r2):
    """Find helical wheel phase angle burying hydrophobic residues and excluding D/E/K/R."""
    sub = SEQ[r1 - 1 : r2]
    best_sc = -1e9
    best_deg = 0
    for deg in range(360):
        sc = 0.0
        for k, c in enumerate(sub):
            da = abs((100.0 * k - deg + 180.0) % 360.0 - 180.0)
            if da < 65.0:
                w = math.cos(math.radians(da * 90.0 / 65.0))
                if c in "DEKR":
                    sc -= 6.0 * w
                elif c in "NQ":
                    sc -= 2.5 * w
                else:
                    sc += BURIAL[c] * w
            elif da > 120.0 and BURIAL[c] > 2.5:
                sc -= 1.2 * BURIAL[c]
        if sc > best_sc:
            best_sc = sc
            best_deg = deg
    return math.radians(best_deg)


def build_fold_model():
    ca = {}
    u_sc = {}
    ss_info = {}  # r -> (kind, elem_name, face, s_idx_or_none, row_or_none)

    def sheet_surface_xz(s_idx_f):
        theta = (s_idx_f - 3.5) * 0.10
        x = s_idx_f * 4.68 * math.cos(theta * 0.35)
        z = -1.5 * math.cos((s_idx_f - 3.5) * 0.26)
        nx = math.sin(theta * 0.5)
        nz = math.cos(theta * 0.5)
        return x, z, vunit((nx, 0.0, nz))

    def sheet_point(s_idx, row_y, z_sign):
        x0, z0, n_front = sheet_surface_xz(s_idx)
        twist = (s_idx - 3.5) * 0.045
        y = row_y * 3.28
        x = x0 + (y - 10.0) * math.sin(twist)
        z = z0 + (y - 10.0) * 0.04 * (s_idx - 3.5)
        # Slight alternating NHB/HB cross-strand tilt toward interior for realistic ~4.6 A Cb-Cb
        uv = vmul(n_front, z_sign)
        return (x, y, z), uv

    strand_defs = [
        ("S3",  0, list(range(90, 99)),   0.0, +1.0, +1.0),
        ("S2",  1, list(range(60, 67)),   1.0, +1.0, -1.0),
        ("S1",  2, list(range(1, 9)),     0.0, +1.0, +1.0),
        ("S4",  3, list(range(133, 138)), 1.0, +1.0, -1.0),
        ("S5",  4, list(range(146, 150)), 4.0, -1.0, +1.0),
        ("S7",  5, list(range(225, 231)), 0.0, +1.0, +1.0),
        ("S8",  6, list(range(240, 245)), 5.0, -1.0, -1.0),
        ("S9",  7, list(range(249, 256)), 1.0, +1.0, -1.0),
        ("S10", 8, list(range(268, 276)), 6.0, -1.0, +1.0),
    ]
    for name, s_idx, rlist, r0, rstep, z0 in strand_defs:
        for k, r in enumerate(rlist):
            z_sgn = z0 if (k % 2 == 0) else -z0
            row = r0 + k * rstep
            pt, uv = sheet_point(s_idx, row, z_sgn)
            ca[r] = pt
            u_sc[r] = uv
            ss_info[r] = ("S", name, "F" if z_sgn > 0 else "B", s_idx, row)

    pt276, uv276 = sheet_point(8, -1.6, +1.0)
    ca[276] = pt276
    u_sc[276] = uv276
    ss_info[276] = ("L", "Cterm", "F", None, None)

    # Curve C135 (S4) and C228 (S7) slightly inward toward the shared Back-Top metal pocket
    ca[135] = vadd(ca[135], (0.85, 0.7, -0.7))
    ca[228] = vadd(ca[228], (-0.85, 0.7, -0.7))

    def helix_end(s_idx_f, y_val, z_sign, extra_z=0.0):
        x0, z0, n_front = sheet_surface_xz(s_idx_f)
        offset = 10.0 + extra_z
        pt = vadd((x0, y_val, z0), vmul(n_front, z_sign * offset))
        return pt, (x0, y_val, z0)

    def place_helix(name, r1, r2, s1_f, y1, s2_f, y2, z_sign, face_tag, extra_z=0.0):
        p1, t1 = helix_end(s1_f, y1, z_sign, extra_z)
        p2, t2 = helix_end(s2_f, y2, z_sign, extra_z)
        target_mid = vmul(vadd(t1, t2), 0.5)
        n = r2 - r1 + 1
        axis = vunit(vsub(p2, p1))
        mid = vmul(vadd(p1, p2), 0.5)
        to_tgt = vsub(target_mid, mid)
        proj = vsub(to_tgt, vmul(axis, vdot(to_tgt, axis)))
        e1 = vunit(proj)
        e2 = vunit((
            axis[1] * e1[2] - axis[2] * e1[1],
            axis[2] * e1[0] - axis[0] * e1[2],
            axis[0] * e1[1] - axis[1] * e1[0],
        ))
        phi0 = best_helix_phi_rad(r1, r2)
        for k in range(n):
            r = r1 + k
            t = k / max(1, n - 1)
            center = vadd(vmul(p1, 1.0 - t), vmul(p2, t))
            ang = math.radians(100.0 * k) - phi0
            radial = vunit(vadd(vmul(e1, math.cos(ang)), vmul(e2, math.sin(ang))))
            ca[r] = vadd(center, vmul(radial, 2.25))
            sc_dir = vunit(vadd(radial, vmul(axis, -0.15)))
            u_sc[r] = sc_dir
            ss_info[r] = ("H", name, face_tag, 0.5 * (s1_f + s2_f), None)

    # FRONT (+Z) helices
    place_helix("H1",  16,  30, 1.85, 20.5, 1.50,  1.8, +1.0, "F")
    place_helix("H1b", 34,  41, 1.05,  2.8, 0.85, 12.8, +1.0, "F", extra_z=4.2)
    for k, r in enumerate(range(46, 51)):
        pt, _ = helix_end(-0.25, 14.2 - 2.3 * k, +1.0, extra_z=-1.2)
        ca[r] = pt
        _, _, nf = sheet_surface_xz(0.0)
        u_sc[r] = vmul(nf, -1.0 if k % 2 == 0 else +1.0)
        ss_info[r] = ("E", "S2a", "F", -0.25, None)
    place_helix("H1c", 51,  57, 0.15,  5.0, 0.65,  0.8, +1.0, "F", extra_z=2.5)
    place_helix("H2a", 69,  78, 0.45, 20.8, 0.25,  9.8, +1.0, "F")
    # 79-86 (PQLDWQAR): extended amphipathic segment (L81, W83, A85 facing sheet; Q80,D82,Q84,R86 solvent)
    for k, r in enumerate(range(79, 87)):
        pt, _ = helix_end(0.28 - 0.03 * k, 8.4 - 1.05 * k, +1.0, extra_z=-1.8)
        ca[r] = pt
        _, _, nf = sheet_surface_xz(0.20)
        inward = r in (81, 83, 85)
        u_sc[r] = vmul(nf, -1.0 if inward else +1.0)
        ss_info[r] = ("E", "H2b", "F", 0.20, None)

    place_helix("H5",  188, 198, 4.10,  2.5, 4.45, 16.8, +1.0, "F")
    place_helix("H5b", 215, 224, 6.05, 16.2, 5.65,  2.2, +1.0, "F")
    # H6 (256-267) arches across Top-Front from S9 top (R255, s=7, y=22.9) to S10 top (R268, s=8, y=19.7)
    place_helix("H6",  256, 267, 6.75, 20.8, 7.85, 17.6, +1.0, "F", extra_z=-0.8)

    # BACK (-Z) helices
    place_helix("H3a", 102, 112, 0.20, 19.5, 1.05, 13.5, -1.0, "B")
    place_helix("H3b", 119, 130, 2.15, 18.5, 2.55,  2.5, -1.0, "B")
    place_helix("H4a", 155, 162, 3.45,  3.2, 3.35, 13.5, -1.0, "B", extra_z=1.5)
    place_helix("H4",  170, 184, 4.85, 17.8, 5.25,  2.0, -1.0, "B")

    def interp_loop(r1, r2, p_prev, p_next, bulge_vec, name, face_tag):
        n = r2 - r1 + 1
        for k in range(n):
            r = r1 + k
            t = (k + 1) / (n + 1)
            base = vadd(vmul(p_prev, 1.0 - t), vmul(p_next, t))
            pt = vadd(base, vmul(bulge_vec, math.sin(math.pi * t)))
            ca[r] = pt
            if BURIAL[SEQ[r - 1]] > 1.2 or SEQ[r - 1] in "CH":
                u_sc[r] = vunit(vsub((16.0, 12.5, 0.0), pt))
            else:
                # Polar active-site/turn side chains orient laterally toward neighboring loops/strands
                u_sc[r] = vunit(vadd(bulge_vec, (0.0, -0.4, 0.0)))
            ss_info[r] = ("L", name, face_tag, None, None)

    interp_loop(9,   15, ca[8],   ca[16],  (0.8,  2.4,  1.6), "L1",  "T")
    interp_loop(31,  33, ca[30],  ca[34],  (-0.5, -1.5, 1.2), "L1b", "F")
    interp_loop(42,  45, ca[41],  ca[46],  (-1.0, 1.8,  1.2), "L1c", "F")
    interp_loop(58,  59, ca[57],  ca[60],  (0.0, -1.5,  0.8), "L2n", "B")
    interp_loop(67,  68, ca[66],  ca[69],  (0.0,  1.6,  1.6), "L2t", "T")
    interp_loop(87,  89, ca[86],  ca[90],  (-0.5, -1.6, 1.0), "L3n", "B")
    interp_loop(99,  101, ca[98], ca[102], (0.6,  1.8, -1.5), "L3t", "T")
    interp_loop(113, 118, ca[112], ca[119], (0.5, 2.2, -1.8), "L3m", "B")
    interp_loop(131, 132, ca[130], ca[133], (0.3, -1.4, -1.5), "L4n", "B")
    interp_loop(138, 145, ca[137], ca[146], (0.6, 2.6, -1.2), "L4t", "T")
    interp_loop(150, 154, ca[149], ca[155], (0.5, -2.2, -2.0), "L5b", "B")
    interp_loop(163, 169, ca[162], ca[170], (0.4, 1.5, -1.5), "L5t", "T")
    interp_loop(185, 187, ca[184], ca[188], (0.5, -1.8, 0.0), "L6b", "B")
    interp_loop(199, 214, ca[198], ca[215], (1.2, 3.6,  2.4), "L6t", "T")
    interp_loop(231, 239, ca[230], ca[240], (0.5, 2.6, -1.6), "L7t", "T")
    interp_loop(245, 248, ca[244], ca[249], (0.3, -2.2, -0.4), "L8b", "B")

    # Symmetric tetrahedral metal coordination shell for C135, C168, C228, C231 (~4.6-5.2 A dCb)
    zn_mid = vadd(vmul(vadd(ca[135], ca[228]), 0.5), (0.0, 2.2, -2.6))
    ca[168] = vadd(zn_mid, (-2.6, 2.5, -2.4))
    ca[167] = vadd(ca[168], (-2.0, -1.5, -1.6))
    ca[169] = vadd(ca[168], (1.8, 1.2, -1.8))
    ca[231] = vadd(zn_mid, (2.6, 2.5, -2.0))
    ca[230] = vmul(vadd(ca[229], ca[231]), 0.5)
    for c_res in (135, 168, 228, 231):
        u_sc[c_res] = vunit(vsub(zn_mid, ca[c_res]))

    cb = {}
    sc_tip = {}
    for r in range(1, L + 1):
        aa = SEQ[r - 1]
        d_cb = 0.0 if aa == "G" else 1.53
        cb[r] = vadd(ca[r], vmul(u_sc[r], d_cb))
        sc_tip[r] = vadd(cb[r], vmul(u_sc[r], SC_REACH[aa]))

    return ca, cb, sc_tip, u_sc, ss_info


def score_contacts():
    ca, cb, sc_tip, u_sc, ss_info = build_fold_model()
    zn_cys = {135, 168, 228, 231}

    # Register-hedging pairs that are tight contacts under alternative canonical turn registers
    # (e.g. Type I' Asx-Gly turn vs 2:2 turn on S8-S9, and shift=0 vs shift=-2 on S9-S10)
    register_hedge_pairs = {
        (243, 252): 1.55,  # L243-F252 (S8-S9: straight-across in Type I' DG turn & close diag in 2:2)
        (252, 272): 1.55,  # F252-F272 (S9-S10: straight-across in shift=0 & close diag in shift=-2)
        (250, 274): 1.20,  # V250-L274 (S9-S10: straight-across in shift=0)
        (242, 252): 0.95,  # I242-F252 (S8-S9: straight-across in 3:5 G1-bulge)
        (244, 250): 0.90,  # V244-V250 (S8-S9: straight-across in 3:5 G1-bulge)
        (137, 146): 0.70,  # Y137-I146 (S4-S5: straight-across in shift=+1)
        (249, 275): 0.95,  # H249-Q275 (S9-S10: solvent-face polar ladder in shift=0)
    }

    candidates = []
    for i in range(1, L + 1):
        ai = SEQ[i - 1]
        if ai == "G":
            continue
        ki, ei, fi, si, ri = ss_info[i]
        ci = ELEM_CONF[ei]

        for j in range(i + 6, L + 1):
            aj = SEQ[j - 1]
            if aj == "G":
                continue
            kj, ej, fj, sj, rj = ss_info[j]
            cj = ELEM_CONF[ej]

            if ki == "H" and kj == "H" and ei == ej:
                continue

            d_cb = vdist(cb[i], cb[j])
            d_tip = vdist(sc_tip[i], sc_tip[j])
            d_cb_clamped = max(d_cb, 4.0)
            d_tip_clamped = max(d_tip, 2.2)

            v_ij = vunit(vsub(ca[j], ca[i]))
            proj_i = vdot(u_sc[i], v_ij)
            proj_j = vdot(u_sc[j], vmul(v_ij, -1.0))

            conf_w = math.sqrt(ci * cj)
            prop_w = math.sqrt(SC_PROP[ai] * SC_PROP[aj])
            lr_bonus = 0.78 if (j - i) >= 24 else 0.0

            score = 0.0

            # 1. Tetrahedral C135-C168-C228-C231 metal/cofactor coordination site
            if i in zn_cys and j in zn_cys:
                score = 10.65 - 0.06 * d_cb_clamped

            # 2. Adjacent strands in the 9-stranded beta-sheet
            elif ki == "S" and kj == "S" and abs(si - sj) == 1:
                is_hedge = (i, j) in register_hedge_pairs
                if fi != fj and not is_hedge:
                    continue
                dr = abs(ri - rj)
                if dr > 2.2 and not is_hedge:
                    continue

                if dr < 0.5:
                    geom = 6.50
                elif dr < 1.5 and fi == fj:
                    geom = 4.20
                else:
                    # Diagonal (dr == 2): in real beta-sheets dCb ~ 7.5-8.5 A only touches for bulky
                    # aromatics/long side chains on the compressed twist diagonal, or register-hedge pairs
                    if not is_hedge and (SC_REACH[ai] + SC_REACH[aj] < 3.6 or d_cb > 8.1):
                        geom = 1.65
                    else:
                        geom = 3.55 - 0.25 * max(0.0, d_cb_clamped - 6.8)

                pair_set = {ei, ej}
                if pair_set in ({"S8", "S9"}, {"S7", "S8"}, {"S9", "S10"}, {"S4", "S5"}, {"S1", "S4"}):
                    geom += 1.45
                elif pair_set == {"S5", "S7"}:
                    geom += 1.10
                else:
                    geom += 0.80

                if BURIAL[ai] > 0.8 and BURIAL[aj] > 0.8:
                    chem = 1.65 + 0.13 * (BURIAL[ai] + BURIAL[aj])
                elif (ai in "KRH" and aj in "DE") or (aj in "KRH" and ai in "DE"):
                    chem = 2.85  # Cross-strand salt bridge
                elif BURIAL[ai] <= 0.2 and BURIAL[aj] <= 0.2 and not (ai in "KR" and aj in "KR") and not (ai in "DE" and aj in "DE"):
                    chem = 2.05  # Solvent-face polar beta-ladder pair
                elif (ai in "KR" and aj in "FWY") or (aj in "KR" and ai in "FWY"):
                    chem = 1.90
                else:
                    chem = 0.60

                score = (geom + chem + lr_bonus) * conf_w * prop_w
                if is_hedge:
                    score += register_hedge_pairs[(i, j)] * prop_w

            # 3. Helix-sheet, helix-helix, active-site salt bridges, and loop-core contacts
            else:
                is_salt = (ai in "KRH" and aj in "DE") or (aj in "KRH" and ai in "DE")
                max_cb = 8.4 if is_salt else 9.6
                max_tip = 6.2 if is_salt else 7.4
                if d_cb > max_cb and d_tip > max_tip:
                    continue
                if not is_salt:
                    if proj_i < -0.20 or proj_j < -0.20:
                        continue
                    if proj_i + proj_j < 0.22:
                        continue
                else:
                    # Flexible long charged side chains (K/R/E/D) at loop/helix rims can rotamer-bridge
                    # provided C-beta atoms are within ~7.2 A and not pointing 180 deg opposite
                    if d_cb > 7.4 or proj_i < -0.40 or proj_j < -0.40:
                        continue

                d_eff = 0.58 * d_cb_clamped + 0.42 * d_tip_clamped
                if d_eff > 8.4:
                    continue

                geom = max(0.2, 5.55 - 0.72 * max(0.0, d_eff - 3.7))
                geom += 0.55 * max(-0.2, min(1.2, proj_i + proj_j - 0.35))

                if ki in ("S", "H", "E") and kj in ("S", "H", "E"):
                    geom += 0.70
                elif ki in ("S", "H", "E") or kj in ("S", "H", "E"):
                    geom += 0.15
                else:
                    geom -= 0.20

                if BURIAL[ai] > 1.0 and BURIAL[aj] > 1.0:
                    chem = 1.50 + 0.12 * (BURIAL[ai] + BURIAL[aj])
                elif is_salt:
                    chem = 2.60
                elif (ai in "KR" and aj in "FWY") or (aj in "KR" and ai in "FWY"):
                    chem = 1.60
                elif BURIAL[ai] <= 0.2 and BURIAL[aj] <= 0.2 and not (ai in "KR" and aj in "KR") and not (ai in "DE" and aj in "DE"):
                    chem = 1.05
                elif (BURIAL[ai] > 2.2 and aj in "DEKR") or (BURIAL[aj] > 2.2 and ai in "DEKR"):
                    chem = -1.40
                else:
                    chem = 0.25

                score = (geom + chem + lr_bonus) * conf_w * prop_w
                if (i, j) in register_hedge_pairs:
                    score += register_hedge_pairs[(i, j)] * prop_w

            if score > 0.25:
                candidates.append((score, i, j))

    candidates.sort(reverse=True)
    assert len(candidates) >= N_CONTACTS, f"Insufficient candidate pool: {len(candidates)}"

    # Full-pool steric coordination-number regularization
    deg = Counter()
    selected = []
    pool = list(candidates)
    while len(selected) < N_CONTACTS:
        best_idx = 0
        best_adj = -1e9
        for idx, (sc, i, j) in enumerate(pool):
            pen_i = max(0, deg[i] - 3) * 0.55 + max(0, deg[i] - 5) * 0.95
            pen_j = max(0, deg[j] - 3) * 0.55 + max(0, deg[j] - 5) * 0.95
            adj = sc - pen_i - pen_j
            if adj > best_adj:
                best_adj = adj
                best_idx = idx
        sc, i, j = pool.pop(best_idx)
        deg[i] += 1
        deg[j] += 1
        selected.append((best_adj, i, j))

    # Map monotonically decreasing heuristic rank scores into (0.0800, 0.9920)
    max_s = selected[0][0]
    min_s = selected[-1][0]
    span = max(max_s - min_s, 1e-6)
    output_rows = []
    prev_val = 1.0
    for rank_idx, (adj, i, j) in enumerate(selected):
        norm = 0.0800 + 0.9120 * ((adj - min_s) / span)
        val = min(norm, prev_val - 0.0001) if rank_idx > 0 else norm
        val = max(val, 0.0100)
        prev_val = val
        output_rows.append((i, j, val))

    return output_rows, ss_info


def main():
    rows, _ = score_contacts()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_000550_contacts.txt")
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, sc in rows:
            assert 1 <= i < j <= L and (j - i) >= 6
            fh.write(f"{i} {j} {sc:.4f}\n")


if __name__ == "__main__":
    main()
