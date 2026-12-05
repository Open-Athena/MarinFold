#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_fef4d8 (202 aa, including 4-aa GSHM tag).

Structural analysis:
- Recognized from conserved sequence motifs (FNGGKDCT PP-loop, FPE after beta-2,
  GTRRT Arg-loop after beta-4, DPYSCSLCP...DPGWPAFMRINP flavin flap, LLDWTYRDIWDFLRQLF
  helix alpha-4, and YCILYDRGYTSLG after beta-5) as the C-terminal FMN adenylyltransferase
  (FMNAT / FAD synthetase, FLAD1/FAD1) domain, belonging to the PAPS-reductase / HUP
  5-stranded parallel Rossmann-fold superfamily.
- Core topology: 5-stranded parallel beta-sheet (order b3-b2-b1-b4-b5) flanked by
  4 helices on Face A (a2 over b3-b2, a1 over b2-b1, aN2 over b1-b4, aN1 over b5/flanking aN2)
  and 2 helices on Face B (a3 crossing b3->b4 diagonally, a4 over b4-b5).
- Coordinates are constructed from a 3D coarse-grained (Ca, Cb, side-chain centroid)
  Rossmann-fold model with right-handed beta-sheet twist and clash-free helix packing,
  combined with side-chain size/contact propensity, hydrophobic/electrostatic complementarity,
  and conserved active-site/loop-turn restraints.
- Output scores are heuristic confidence ranks (not calibrated probabilities).
"""

import math
import os
import numpy as np

SEQ = (
    "GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRK"
    "LPDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYS"
    "CSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT"
)
L = len(SEQ)
N_PAIRS = 384  # round(1.9 * 202) = 384

# Residue physicochemical properties
CORE = {
    "I": 1.00, "L": 1.00, "V": 0.95, "F": 1.00, "W": 0.90, "M": 0.85,
    "C": 0.85, "Y": 0.60, "A": 0.50, "T": 0.20, "H": 0.10, "S": 0.00,
    "G": 0.00, "P": -0.20, "Q": -0.50, "N": -0.50, "E": -0.70, "D": -0.70,
    "K": -0.80, "R": -0.80,
}

# Effective side-chain reach from Ca along Ca->Cb direction (Angstroms)
REACH = {
    "G": 0.0, "A": 1.5, "S": 1.9, "C": 2.2, "T": 2.2, "V": 2.3, "P": 2.2,
    "D": 2.6, "N": 2.6, "I": 2.8, "L": 2.9, "E": 3.1, "Q": 3.1, "M": 3.2,
    "H": 3.3, "K": 3.6, "F": 3.6, "Y": 3.8, "R": 3.9, "W": 4.1,
}

# Side-chain contact propensity weight (pyconfind: large residues form the most;
# Ala/Ser/Thr form few; Gly essentially never forms contacts)
SC_WEIGHT = {
    "G": 0.00, "A": 0.72, "S": 0.72, "T": 0.78, "P": 0.80, "C": 0.92,
    "V": 0.96, "N": 0.88, "D": 0.88, "I": 1.04, "L": 1.04, "M": 1.02,
    "Q": 0.95, "E": 0.94, "H": 1.00, "K": 0.96, "R": 1.04, "F": 1.08,
    "Y": 1.08, "W": 1.10,
}

CHARGE = {"K": +1.0, "R": +1.0, "H": +0.35, "D": -1.0, "E": -1.0}
POLAR = set("RKHDENQYST")


def build_3d_core_model():
    """Construct clash-free 3D Ca/Cb/SC-centroid model of the 5-strand + 6-helix core."""
    k_twist = 0.015
    z0 = 10.0

    # Parallel 5-stranded Rossmann beta-sheet (order b3 - b2 - b1 - b4 - b5)
    # Columns 0..6: even columns point to Face A (+y), odd columns to Face B (-y).
    strands = {
        "b3": (-2, [None, 106, 107, 108, 109, 110, 111]),
        "b2": (-1, [80,   81,  82,  83,  84,  85,  86]),
        "b1": ( 0, [47,   48,  49,  50,  51,  52,  53]),
        "b4": (+1, [131,  132, 133, 134, 135, 136, 137]),
        "b5": (+2, [184,  185, 186, 187, 188, 189, 190]),
    }

    ca, cb, sc, fd, sse = {}, {}, {}, {}, {}
    strand_meta = {}  # r -> (strand_name, sx, col, face_sign)

    for name, (sx, reslist) in strands.items():
        x = sx * 4.7
        for col, r in enumerate(reslist):
            if r is None:
                continue
            z = col * 3.3
            y = k_twist * x * (z - z0) - 0.02 * (x ** 2)
            n = np.array([-k_twist * (z - z0) + 0.04 * x, 1.0, -k_twist * x])
            n /= np.linalg.norm(n)
            sign = +1.0 if (col % 2 == 0) else -1.0
            d = sign * n + np.array([0.0, 0.0, -0.12])
            d /= np.linalg.norm(d)
            pos = np.array([x, y + 0.35 * sign, z])
            ca[r] = pos
            cb[r] = pos + 1.53 * d
            sc[r] = pos + REACH[SEQ[r - 1]] * d
            fd[r] = d
            sse[r] = name
            strand_meta[r] = (name, sx, col, sign)

    # Clash-free optimized helix placements (Face A: a2, a1, aN2, aN1; Face B: a3, a4)
    helix_defs = [
        ("a2",  93, 103, [-9.4,  +9.0, 10.6], [-0.04, -0.32, -1.00], [+0.20, -0.98, 0.0],  +1.0),
        ("a1",  59,  72, [-1.4, +10.5, 10.2], [-0.15, -0.18, -1.00], [-0.05, -1.00, 0.0],  -5.0),
        ("aN2", 26,  43, [+7.8,  +9.2, 10.2], [-0.08, -0.10, -1.00], [-0.20, -0.98, 0.0], +12.0),
        ("aN1",  6,  20, [+15.0, +5.8, 10.8], [+0.08, +0.10, +1.00], [-0.68, -0.73, 0.0],  -2.0),
        ("a3", 115, 126, [-2.2,  -9.5,  9.4], [+0.42, +0.15, -0.82], [ 0.00, +1.00, 0.0],  +3.0),
        ("a4", 168, 182, [+8.4, -10.8,  9.2], [+0.16, +0.18, -1.00], [-0.10, +0.99, 0.0],  -8.0),
    ]

    helix_rel_ang = {}
    for name, rs, re, mid0, u0, b0, dphi in helix_defs:
        r_lo = 61 if name == "a1" else rs
        r_hi = 69 if name == "a1" else re
        sx = sum(CORE[SEQ[r - 1]] * math.cos(math.radians(100 * (r - rs))) for r in range(r_lo, r_hi + 1))
        sy = sum(CORE[SEQ[r - 1]] * math.sin(math.radians(100 * (r - rs))) for r in range(r_lo, r_hi + 1))
        hang = math.degrees(math.atan2(sy, sx))
        u = np.array(u0, dtype=float)
        u /= np.linalg.norm(u)
        ideal_len = (re - rs) * 1.5
        p0 = np.array(mid0, dtype=float) - 0.5 * ideal_len * u
        b = np.array(b0, dtype=float)
        e1 = b - np.dot(b, u) * u
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        for r in range(rs, re + 1):
            rel_deg = ((100 * (r - rs) - hang + dphi + 180.0) % 360.0) - 180.0
            ang = math.radians(rel_deg)
            rad = math.cos(ang) * e1 + math.sin(ang) * e2
            pos = p0 + (r - rs) * 1.5 * u + 2.3 * rad
            d = rad - 0.22 * u
            d /= np.linalg.norm(d)
            ca[r] = pos
            cb[r] = pos + 1.53 * d
            sc[r] = pos + REACH[SEQ[r - 1]] * d
            fd[r] = d
            sse[r] = name
            helix_rel_ang[r] = rel_deg

    return ca, cb, sc, fd, sse, strand_meta, helix_rel_ang


def pair_interaction_bonus(aa1, aa2):
    """Physicochemical compatibility multiplier for side-chain contact."""
    c1, c2 = CORE[aa1], CORE[aa2]
    q1, q2 = CHARGE.get(aa1, 0.0), CHARGE.get(aa2, 0.0)
    # Hydrophobic-hydrophobic core packing
    if c1 >= 0.45 and c2 >= 0.45:
        return 1.12 + 0.08 * min(c1, c2)
    # Salt bridge
    if q1 * q2 <= -0.9:
        return 1.18
    # His-acid or polar-charged H-bond
    if q1 * q2 < -0.2:
        return 1.10
    # Same-charge repulsion
    if q1 * q2 >= 0.9:
        return 0.60
    # Polar-polar H-bond
    if aa1 in POLAR and aa2 in POLAR:
        return 1.00
    # Mixed hydrophobic-polar (amphipathic / aliphatic stem packing)
    if max(c1, c2) >= 0.6 and min(c1, c2) < 0:
        return 0.88
    return 0.92


def generate_contacts():
    ca, cb, sc, fd, sse, strand_meta, helix_rel_ang = build_3d_core_model()
    scores = {}

    def add_score(i, j, val):
        if i == j:
            return
        if i > j:
            i, j = j, i
        if j - i < 6:
            return
        # Exclude expression tag (1-4: GSHM) and Glycine (no side chain)
        if i <= 4 or j <= 4:
            return
        if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
            return
        if (i, j) not in scores or val > scores[(i, j)]:
            scores[(i, j)] = val

    # ------------------------------------------------------------------
    # 1. PARALLEL BETA-SHEET LADDER CONTACTS (direct + twist diagonals)
    # ------------------------------------------------------------------
    # Adjacent strand pairs in order b3(-2) - b2(-1) - b1(0) - b4(+1) - b5(+2)
    # Note: b3-b2, b2-b1, b4-b5 are invariant across alternative b1-b4 shifts.
    strand_pair_conf = {
        ("b2", "b3"): 1.00,
        ("b1", "b2"): 1.00,
        ("b4", "b5"): 0.99,
        ("b1", "b4"): 0.94,
    }

    sheet_res = sorted(strand_meta.keys())
    for idx1, i in enumerate(sheet_res):
        s1, sx1, c1, f1 = strand_meta[i]
        for j in sheet_res[idx1 + 1:]:
            s2, sx2, c2, f2 = strand_meta[j]
            if abs(sx1 - sx2) != 1:
                continue
            if f1 != f2:
                continue  # Opposite faces of beta-sheet never touch!
            aa1, aa2 = SEQ[i - 1], SEQ[j - 1]
            if aa1 == "G" or aa2 == "G":
                continue

            pair_key = tuple(sorted([s1, s2]))
            conf = strand_pair_conf[pair_key]
            w_sc = math.sqrt(SC_WEIGHT[aa1] * SC_WEIGHT[aa2])
            w_int = pair_interaction_bonus(aa1, aa2)

            # Edge penalty for col 0 (N-term entry) and col 6 (C-term loop entry)
            edge_pen = 1.00
            if c1 == 0 or c2 == 0:
                edge_pen *= 0.82
            if c1 == 6 or c2 == 6:
                # R86-E111 is a conserved salt bridge; others enter active-site loops
                if {i, j} == {86, 111}:
                    edge_pen *= 0.98
                else:
                    edge_pen *= 0.84
            # Slight discount for P184 (turn entry) and L80 (loop entry)
            if i in (80, 184) or j in (80, 184):
                edge_pen *= 0.88

            if c1 == c2:
                # Direct same-face parallel beta-ladder contact (Cb-Cb ~ 4.7-5.1 A)
                raw = conf * w_sc * w_int
                val = (0.72 + 0.22 * raw) * edge_pen
                add_score(i, j, min(0.995, val))
            elif abs(c1 - c2) == 2:
                # Right-handed sheet twist diagonal:
                # Order left(smaller sx) vs right(larger sx):
                if sx1 < sx2:
                    c_left, c_right = c1, c2
                else:
                    c_left, c_right = c2, c1
                # Face A (+1): (c_left, c_right = c_left + 2) favored
                # Face B (-1): (c_left = c_right + 2, c_right) favored
                favored = (f1 > 0 and c_right == c_left + 2) or (f1 < 0 and c_left == c_right + 2)
                if favored:
                    base = 0.68 * conf * w_sc * w_int * edge_pen
                else:
                    base = 0.38 * conf * w_sc * w_int * edge_pen
                add_score(i, j, min(0.84, base))

    # ------------------------------------------------------------------
    # 2. 3D CORE HELIX-SHEET AND HELIX-HELIX CONTACTS
    # ------------------------------------------------------------------
    # Structural confidence per interface (core Rossmann > N-term cap)
    iface_conf = {
        ("a1", "b1"): 0.95, ("a1", "b2"): 0.97,
        ("a2", "b2"): 0.95, ("a2", "b3"): 0.96,
        ("a3", "b1"): 0.96, ("a3", "b2"): 0.96, ("a3", "b3"): 0.94, ("a3", "b4"): 0.88,
        ("a4", "b4"): 0.95, ("a4", "b5"): 0.96, ("a4", "b1"): 0.78,
        ("a1", "a2"): 0.90, ("a3", "a4"): 0.83,
        ("aN2", "b4"): 0.86, ("aN2", "b1"): 0.84, ("aN2", "b5"): 0.76,
        ("aN1", "aN2"): 0.84, ("aN1", "b5"): 0.81, ("aN1", "b4"): 0.75,
        ("a1", "aN2"): 0.82,
    }

    all_res = sorted(ca.keys())
    for idx1, i in enumerate(all_res):
        s1 = sse[i]
        aa1 = SEQ[i - 1]
        if aa1 == "G":
            continue
        for j in all_res[idx1 + 1:]:
            s2 = sse[j]
            if s1 == s2:
                continue
            if s1.startswith("b") and s2.startswith("b"):
                continue  # Already handled with exact sheet geometry
            if j - i < 6:
                continue
            aa2 = SEQ[j - 1]
            if aa2 == "G":
                continue

            key = tuple(sorted([s1, s2]))
            if key not in iface_conf:
                continue

            dcb = float(np.linalg.norm(cb[i] - cb[j]))
            dsc = float(np.linalg.norm(sc[i] - sc[j]))
            if dsc > 9.2 or dcb > 12.0:
                continue

            vij = (ca[j] - ca[i]) / np.linalg.norm(ca[j] - ca[i])
            f_i = float(np.dot(fd[i], vij))
            f_j = float(np.dot(fd[j], -vij))
            # Require side chains not pointing sharply away from each other
            if f_i < -0.35 or f_j < -0.35:
                continue
            facing = 0.55 + 0.45 * max(0.0, min(1.0, 0.5 * (f_i + f_j) + 0.35))

            # Distance score: sweet spot dsc <= 4.5 A, dcb <= 6.5 A
            g_sc = math.exp(-max(0.0, dsc - 3.4) ** 2 / (2.0 * 1.95 ** 2))
            g_cb = math.exp(-max(0.0, dcb - 4.8) ** 2 / (2.0 * 2.15 ** 2))
            dist_score = 0.62 * g_sc + 0.38 * g_cb

            # Discount flexible helix-terminal / sheet-entry edge residues
            edge_pen = 1.0
            if i == 72 or j == 72:
                edge_pen *= 0.72
            if i in (47, 80, 131, 184) or j in (47, 80, 131, 184):
                edge_pen *= 0.84
            # Slight boost for core helix buried face (|rel_ang| < 60 deg)
            bur_boost = 1.0
            if i in helix_rel_ang and abs(helix_rel_ang[i]) < 60:
                bur_boost *= 1.03
            if j in helix_rel_ang and abs(helix_rel_ang[j]) < 60:
                bur_boost *= 1.03

            w_sc = math.sqrt(SC_WEIGHT[aa1] * SC_WEIGHT[aa2])
            w_int = pair_interaction_bonus(aa1, aa2)

            raw = iface_conf[key] * dist_score * facing * w_sc * w_int * edge_pen * bur_boost
            # Smoothly map into <= 0.925 (below top direct beta-ladder pairs, no flat ties)
            val = 0.925 * math.tanh(raw / 0.85)
            if val >= 0.12:
                add_score(i, j, val)

    # ------------------------------------------------------------------
    # 3. CONSERVED ACTIVE-SITE, TIGHT-TURN, AND FLAP/C-TERM CONTACTS
    # ------------------------------------------------------------------
    # Curated contacts involving residues outside the regular 11 core SSEs
    # (PP-loop 53-58, turns 25/45/73-76/87-92/104-105/127-130/183, Arg-loop
    # 137-141, Pro-rich flavin flap 142-167, and C-term flavin motif 191-198),
    # plus high-confidence core/active-site pairs where local loop geometry
    # brings side chains into direct pyconfind contact.
    curated = [
        # --- High-confidence conserved active-site & core turn contacts ---
        (138, 190, 0.80),  # R138(GTRR) - D190(end of b5) conserved salt bridge
        (139, 190, 0.75),  # R139(GTRR) - D190(end of b5) salt bridge
        ( 86,  93, 0.74),  # R86(b2) - E93(N-term a2) salt bridge across tight turn
        ( 52,  61, 0.75),  # F52(b1) - L61(a1) hydrophobic packing under PP-loop
        ( 53,  61, 0.69),  # N53(PP-loop) - L61(a1)
        ( 57, 138, 0.72),  # D57(PP-loop) - R138(GTRR) active-site salt bridge
        ( 57, 139, 0.68),  # D57(PP-loop) - R139(GTRR) active-site salt bridge
        ( 53, 138, 0.65),  # N53(PP-loop) - R138(GTRR)
        ( 56, 190, 0.66),  # K56(PP-loop) - D190(b5) active-site salt bridge
        ( 56,  63, 0.63),  # K56(PP-loop) - H63(a1)
        ( 57,  63, 0.66),  # D57(PP-loop) - H63(a1)
        ( 52,  58, 0.62),  # F52(b1) - C58(PP-loop)
        ( 58, 138, 0.61),  # C58(PP-loop) - R138(GTRR)

        # --- Core helix-sheet pairs where axial flexibility allows tight contact ---
        ( 49,  65, 0.84),  # C49(b1) - F65(a1) central Face A core
        ( 65,  82, 0.83),  # F65(a1) - I82(b2) central Face A core
        ( 62,  84, 0.82),  # L62(a1) - Y84(b2) Face A core
        ( 49,  69, 0.79),  # C49(b1) - V69(a1) Face A core
        ( 94,  84, 0.82),  # L94(a2) - Y84(b2) Face A core
        ( 98, 107, 0.83),  # L98(a2) - L107(b3) Face A core
        ( 82, 102, 0.80),  # I82(b2) - I102(a2) Face A core
        ( 94, 109, 0.79),  # L94(a2) - M109(b3) Face A core
        (134, 177, 0.82),  # L134(b4) - F177(a4) Face B core
        (134, 178, 0.80),  # L134(b4) - L178(a4) Face B core
        (174, 189, 0.81),  # I174(a4) - Y189(b5) Face B core
        (177, 185, 0.77),  # F177(a4) - Y185(b5) Face B core
        (181, 187, 0.78),  # L181(a4) - I187(b5) Face B core (sep=6)
        (123, 132, 0.75),  # L123(a3) - A132(b4) Face B core
        ( 40,  49, 0.76),  # L40(aN2) - C49(b1) Face A core
        ( 18,  29, 0.75),  # L18(aN1) - V29(aN2) hairpin core
        ( 15,  33, 0.74),  # V15(aN1) - L33(aN2) hairpin core
        ( 15,  36, 0.75),  # V15(aN1) - I36(aN2) hairpin core
        (  8,  40, 0.73),  # V8(aN1) - L40(aN2) hairpin core
        ( 36,  64, 0.72),  # I36(aN2) - L64(a1) Face A helix-helix
        ( 40,  69, 0.70),  # L40(aN2) - V69(a1) Face A helix-helix
        ( 37,  71, 0.64),  # E37(aN2) - R71(a1) salt bridge
        ( 37,  66, 0.61),  # E37(aN2) - H66(a1) polar pair
        ( 20,  27, 0.65),  # E20(aN1) - K27(aN2) hairpin-turn salt bridge
        ( 20,  28, 0.63),  # E20(aN1) - K28(aN2) hairpin-turn salt bridge
        ( 69, 102, 0.73),  # V69(a1) - I102(a2) Face A helix-helix
        ( 63,  93, 0.67),  # H63(a1) - E93(a2) polar pair
        (123, 177, 0.74),  # L123(a3) - F177(a4) Face B helix-helix
        (123, 181, 0.69),  # L123(a3) - L181(a4) Face B helix-helix
        (124, 173, 0.66),  # Q124(a3) - D173(a4) Face B polar pair
        (126, 173, 0.63),  # R126(a3) - D173(a4) Face B salt bridge
        (117, 173, 0.59),  # K117(a3) - D173(a4) Face B salt bridge
        (175, 187, 0.67),  # W175(a4) - I187(b5) outer Face B edge
        (175, 189, 0.68),  # W175(a4) - Y189(b5) outer Face B edge

        # --- Tight-turn buried hydrophobic anchors ---
        # Y105 (a2-b3 turn)
        ( 82, 105, 0.73),  # I82(b2) - Y105(turn)
        ( 80, 105, 0.63),  # L80(b2-start) - Y105(turn)
        ( 98, 105, 0.68),  # L98(a2) - Y105(turn) (sep=7)
        ( 69, 105, 0.61),  # V69(a1) - Y105(turn)
        ( 73, 105, 0.59),  # L73(a1-b2 loop) - Y105(turn)
        # L73 & V76 (a1-b2 loop)
        ( 73,  82, 0.71),  # L73 - I82(b2)
        ( 49,  73, 0.67),  # C49(b1) - L73
        ( 73,  80, 0.66),  # L73 - L80 (sep=7)
        ( 73, 102, 0.62),  # L73 - I102(a2)
        ( 76,  82, 0.60),  # V76 - I82(b2) (sep=6)
        ( 48,  76, 0.54),  # L48(b1) - V76
        ( 73, 107, 0.55),  # L73 - L107(b3)
        # F91 & I88 (b2-a2 FPE loop)
        ( 84,  91, 0.70),  # Y84(b2) - F91(FPE) (sep=7)
        ( 91, 109, 0.69),  # F91(FPE) - M109(b3)
        ( 91, 110, 0.65),  # F91(FPE) - L110(b3)
        ( 91,  97, 0.67),  # F91(FPE) - F97(a2) (sep=6)
        ( 62,  91, 0.64),  # L62(a1) - F91(FPE)
        ( 65,  91, 0.62),  # F65(a1) - F91(FPE)
        ( 66,  91, 0.60),  # H66(a1) - F91(FPE)
        ( 85,  91, 0.61),  # I85(b2) - F91(FPE) (sep=6)
        ( 88,  94, 0.66),  # I88 - L94(a2) (sep=6)
        ( 88,  97, 0.63),  # I88 - F97(a2) (sep=9)
        ( 88, 109, 0.64),  # I88 - M109(b3)
        ( 88, 110, 0.62),  # I88 - L110(b3)
        ( 61,  91, 0.57),  # L61(a1) - F91(FPE)
        ( 63,  91, 0.56),  # H63(a1) - F91(FPE)
        # L130 (a3-b4 turn on Face B)
        ( 48, 130, 0.70),  # L48(b1) - L130(turn)
        ( 50, 130, 0.64),  # V50(b1) - L130(turn)
        (123, 130, 0.68),  # L123(a3) - L130(turn) (sep=7)
        (130, 181, 0.69),  # L130 - L181(a4)
        (130, 182, 0.66),  # L130 - F182(a4)
        (130, 183, 0.65),  # L130 - V183(a4-b5 turn)
        (130, 185, 0.68),  # L130 - Y185(b5)
        (130, 177, 0.61),  # L130 - F177(a4)
        # V183 (a4-b5 turn on Face B)
        (132, 183, 0.67),  # A132(b4) - V183
        (134, 183, 0.64),  # L134(b4) - V183
        (123, 183, 0.58),  # L123(a3) - V183
        (177, 183, 0.61),  # F177(a4) - V183 (sep=6)
        ( 48, 183, 0.55),  # L48(b1) - V183
        # L45 (aN2-b1 turn)
        ( 45, 132, 0.63),  # L45 - A132(b4)
        ( 45, 133, 0.65),  # L45 - V133(b4)
        ( 45,  69, 0.62),  # L45 - V69(a1)
        ( 45,  73, 0.59),  # L45 - L73(a1-b2)
        (  8,  45, 0.60),  # V8(aN1) - L45
        ( 45, 130, 0.57),  # L45 - L130
        ( 45,  82, 0.55),  # L45 - I82(b2)
        # L25 (aN1-aN2 turn)
        ( 18,  25, 0.65),  # L18(aN1) - L25 (sep=7)
        ( 19,  25, 0.60),  # A19(aN1) - L25 (sep=6)
        ( 25,  32, 0.62),  # L25 - A32(aN2) (sep=7)
        ( 25,  33, 0.64),  # L25 - L33(aN2) (sep=8)
        ( 25, 135, 0.56),  # L25 - M135(b4)
        ( 25, 188, 0.57),  # L25 - L188(b5)

        # --- a4 N-cap (L166, L167, D168, W169) & C-terminal flavin motif (R191-L196) ---
        (167, 189, 0.68),  # L167(a4-N) - Y189(b5)
        (166, 189, 0.64),  # L166 - Y189(b5)
        (169, 189, 0.66),  # W169(a4-N) - Y189(b5)
        (167, 187, 0.63),  # L167 - I187(b5)
        (134, 167, 0.64),  # L134(b4) - L167
        (135, 167, 0.60),  # M135(b4) - L167
        ( 52, 167, 0.61),  # F52(b1) - L167
        ( 52, 170, 0.62),  # F52(b1) - T170(a4)
        ( 52, 174, 0.59),  # F52(b1) - I174(a4)
        (169, 193, 0.65),  # W169(a4) - Y193(DRGYTSL) flavin-pocket aromatic stacking
        (171, 193, 0.66),  # Y171(a4) - Y193(DRGYTSL)
        (175, 193, 0.63),  # W175(a4) - Y193(DRGYTSL)
        (171, 196, 0.62),  # Y171(a4) - L196(DRGYTSL)
        (175, 196, 0.64),  # W175(a4) - L196(DRGYTSL)
        (169, 196, 0.60),  # W169(a4) - L196(DRGYTSL)
        (187, 193, 0.61),  # I187(b5) - Y193 (sep=6)
        (189, 196, 0.62),  # Y189(b5) - L196 (sep=7)
        (187, 196, 0.58),  # I187(b5) - L196 (sep=9)
        (138, 193, 0.62),  # R138(GTRR) - Y193(DRGYTSL)
        (139, 193, 0.60),  # R139(GTRR) - Y193(DRGYTSL)
        (138, 189, 0.63),  # R138(GTRR) - Y189(b5)
        (141, 191, 0.59),  # D141 - R191 salt bridge
        (139, 168, 0.58),  # R139 - D168(a4 N-cap) salt bridge
        (138, 169, 0.56),  # R138 - W169(a4)
        (139, 169, 0.57),  # R139 - W169(a4)
        ( 29, 193, 0.53),  # V29(aN2) - Y193
        ( 18, 193, 0.52),  # L18(aN1) - Y193

        # --- Pro-rich flavin flap internal hairpin & packing (142-167) ---
        # D154-P155-G156 forms a tight turn folding 143-150 against 157-167
        (150, 157, 0.61),  # F150 - W157 (sep=7)
        (150, 160, 0.63),  # F150 - F160 (sep=10)
        (147, 160, 0.62),  # L147 - F160 (sep=13)
        (147, 157, 0.59),  # L147 - W157 (sep=10)
        (148, 157, 0.58),  # C148 - W157 (sep=9)
        (148, 160, 0.57),  # C148 - F160 (sep=12)
        (147, 161, 0.58),  # L147 - M161 (sep=14)
        (145, 161, 0.55),  # C145 - M161 (sep=16)
        (143, 161, 0.56),  # Y143 - M161 (sep=18)
        (143, 163, 0.57),  # Y143 - I163 (sep=20)
        (147, 163, 0.56),  # L147 - I163 (sep=16)
        (150, 161, 0.57),  # F150 - M161 (sep=11)
        (160, 166, 0.62),  # F160 - L166 (sep=6)
        (160, 167, 0.63),  # F160 - L167 (sep=7)
        (160, 169, 0.62),  # F160 - W169 (sep=9)
        (161, 167, 0.60),  # M161 - L167 (sep=6)
        (161, 169, 0.61),  # M161 - W169 (sep=8)
        (163, 169, 0.61),  # I163 - W169 (sep=6)
        (163, 171, 0.57),  # I163 - Y171 (sep=8)
        (157, 166, 0.57),  # W157 - L166 (sep=9)
        (157, 169, 0.58),  # W157 - W169 (sep=12)
        (157, 163, 0.56),  # W157 - I163 (sep=6)
        (143, 150, 0.55),  # Y143 - F150 (sep=7)
        (145, 163, 0.54),  # C145 - I163 (sep=18)
        (162, 168, 0.58),  # R162 - D168 salt bridge (sep=6)
        (154, 162, 0.56),  # D154 - R162 salt bridge (sep=8)
        (141, 162, 0.54),  # D141 - R162 salt bridge
        # Flap packing onto active-site rim (b4/b5/PP-loop/a4)
        (143, 189, 0.56),  # Y143 - Y189(b5)
        (143, 193, 0.55),  # Y143 - Y193(C-term)
        (147, 189, 0.55),  # L147 - Y189(b5)
        (150, 189, 0.54),  # F150 - Y189(b5)
        (160, 189, 0.57),  # F160 - Y189(b5)
        (161, 189, 0.56),  # M161 - Y189(b5)
        (163, 189, 0.57),  # I163 - Y189(b5)
        (163, 134, 0.54),  # I163 - L134(b4)
        (161, 134, 0.53),  # M161 - L134(b4)
        (160, 193, 0.55),  # F160 - Y193
        (157, 193, 0.54),  # W157 - Y193
        (143,  58, 0.52),  # Y143 - C58(PP-loop)
        (147,  58, 0.51),  # L147 - C58(PP-loop)
        (150,  58, 0.51),  # F150 - C58(PP-loop)
        (143,  61, 0.52),  # Y143 - L61(a1)
        (147,  61, 0.50),  # L147 - L61(a1)
        (150,  61, 0.50),  # F150 - L61(a1)
        (141,  56, 0.54),  # D141 - K56(PP-loop) salt bridge
        (166, 134, 0.58),  # L166 - L134(b4)
        (166,  52, 0.56),  # L166 - F52(b1)
        (166, 174, 0.55),  # L166 - I174(a4) (sep=8)
        (167, 174, 0.56),  # L167 - I174(a4) (sep=7)
        (166, 120, 0.52),  # L166 - L120(a3)
        (167, 120, 0.53),  # L167 - L120(a3)
    ]

    for i, j, val in curated:
        add_score(i, j, val)

    # Sort descending by score (tie-break deterministically by i, j)
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    assert len(ranked) >= N_PAIRS, f"Only generated {len(ranked)} pairs, need {N_PAIRS}"
    return ranked[:N_PAIRS]


def main():
    ranked = generate_contacts()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_fef4d8_contacts.txt")
    with open(out_path, "w") as f:
        for (i, j), sc in ranked:
            f.write(f"{i} {j} {sc:.4f}\n")
    print(f"Wrote {len(ranked)} contacts to {out_path}")

    # Diagnostics
    n_lr = sum(1 for (i, j), _ in ranked if j - i >= 24)
    n_lr_202 = sum(1 for (i, j), _ in ranked[:L] if j - i >= 24)
    n_pol_40 = sum(1 for (i, j), _ in ranked[:40] if SEQ[i-1] in POLAR or SEQ[j-1] in POLAR)
    n_pol_202 = sum(1 for (i, j), _ in ranked[:L] if SEQ[i-1] in POLAR or SEQ[j-1] in POLAR)
    n_gly = sum(1 for (i, j), _ in ranked if SEQ[i-1] == "G" or SEQ[j-1] == "G")
    print(f"Long-range (>=24): top L={n_lr_202}/{L} ({100*n_lr_202/L:.1f}%), all={n_lr}/{N_PAIRS} ({100*n_lr/N_PAIRS:.1f}%)")
    print(f"Polar/charged incl.: top 40={n_pol_40}/40 ({100*n_pol_40/40:.1f}%), top L={n_pol_202}/{L} ({100*n_pol_202/L:.1f}%)")
    print(f"Glycine pairs: {n_gly}")
    print("\n--- TOP 45 (L/5 = 40) ---")
    for idx, ((i, j), sc) in enumerate(ranked[:45], 1):
        print(f"{idx:3d}: {SEQ[i-1]}{i:3d} - {SEQ[j-1]}{j:3d}  (sep={j-i:3d})  {sc:.4f}")
    print("\n--- RANKS 46-105 (L/2 = 101) ---")
    for idx, ((i, j), sc) in enumerate(ranked[45:105], 46):
        print(f"{idx:3d}: {SEQ[i-1]}{i:3d} - {SEQ[j-1]}{j:3d}  (sep={j-i:3d})  {sc:.4f}")


if __name__ == "__main__":
    main()
