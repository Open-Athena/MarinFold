#!/usr/bin/env python3
"""
Side-chain residue-residue contact predictor for protein_025123 (300 aa).

Structural analysis from sequence alone:
1. Self-alignment reveals a clear 2-fold tandem internal duplication:
   - Domain 1: residues 1-148
   - Domain 2: residues 149-300
   with ~35% sequence identity across the C-terminal ~55 residues of each domain
   (EPALRRRL..DL..DGIAFVGVP..GVAP..ALSMFADLVP vs
    EPADKRKL..DL..DGVADLGFP..GVSVP..AFETFAEMLAYWSP)
   and seven conserved proline positions aligned 1-to-1 across both domains.

2. Combined hydrophobicity, amphipathicity (alpha/beta moments), and helical-wheel
   analysis of the aligned halves identifies a conserved ~150-aa alpha/beta fold:
     b1 - (L1) - a1 - b2 - (L2) - b3 - a2a - a2b - b4 - b5/L4 - a3
   with a 19-residue amphipathic beta-hairpin insertion (162-180) in D2-L1 and
   a 13-residue amphipathic edge beta-strand b5' (270-282) in D2.

3. Geometric constraints (3-4 aa a1->b2 turn forces parallel b1-b2; 7 aa L2 in D2
   forces antiparallel b2-b3; antiparallel helix-hairpin a2a-a2b across conserved
   EP turn lands at the N-terminus of parallel b4; aligned C-terminal prolines
   at b1, b2, b4; all-hydrophobic b1, b2, b4 cores vs alternating b5') specify a
   3-layer alpha/beta/alpha sandwich (mixed Rossmann-like sheet: b3v-b2^-b1^-b4^-b5v)
   with a1 and a3 on Face A and the a2a-a2b helix hairpin on Face B.

All scores are heuristic ranks (not calibrated probabilities).
"""

import math
import os

SEQ = (
    "MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDR"
    "PIPMKPKMDVLDFWTIIRPELPGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGV"
    "PRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQGRFEFKCERGATYGMTQLLY"
    "SDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRL"
    "AGLEPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG"
)
L = len(SEQ)
N_OUT = 570

# Eisenberg consensus hydrophobicity
EH = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81, "M": 0.64,
    "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26, "P": 0.12, "T": -0.05,
    "S": -0.18, "H": -0.40, "E": -0.74, "N": -0.78, "Q": -0.85,
    "D": -0.90, "K": -1.50, "R": -2.53,
}

# Side-chain contact propensity (pyconfind-like: Gly ~0, Ala/Ser/Thr small,
# large hydrophobics/aromatics/long polars highest)
SIZE_W = {
    "W": 1.28, "F": 1.25, "Y": 1.22, "I": 1.18, "L": 1.18, "M": 1.15,
    "V": 1.08, "R": 1.12, "K": 1.05, "H": 1.08, "Q": 1.02, "E": 1.00,
    "C": 1.05, "D": 0.92, "N": 0.92, "P": 0.72, "T": 0.70, "A": 0.58,
    "S": 0.52, "G": 0.0,
}

HYD_CORE = set("ILVFMWHYC")
AROM = set("FWYH")
ALIPH = set("ILVM")
POS = set("KRH")
NEG = set("DE")
POL = set("QNSTHDEKR")


def aa(i):
    return SEQ[i - 1]


def pair_chem_score(a, b, env="core"):
    """Heuristic side-chain interaction compatibility given environment."""
    if a == "G" or b == "G":
        return 0.0
    sw = math.sqrt(SIZE_W[a] * SIZE_W[b])
    if env == "core":
        if a in HYD_CORE and b in HYD_CORE:
            bonus = 1.24
            if (a in AROM and b in (AROM | ALIPH)) or (b in AROM and a in (AROM | ALIPH)):
                bonus = 1.30
            elif a in ALIPH and b in ALIPH:
                bonus = 1.26
            return sw * bonus
        if (a in HYD_CORE and b in set("ATQPC")) or (b in HYD_CORE and a in set("ATQPC")):
            return sw * 0.90
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return sw * 1.12
        if (a in HYD_CORE and b in set("KRDE")) or (b in HYD_CORE and a in set("KRDE")):
            if a in "RKEQ" or b in "RKEQ":
                return sw * 0.70
            return sw * 0.52
        if (a in NEG and b in NEG) or (a in POS and b in POS):
            return sw * 0.22
        return sw * 0.72
    elif env == "polar":
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            if (a in "RK" and b in "DE") or (b in "RK" and a in "DE"):
                return sw * 1.35
            return sw * 1.18
        if (a in POL and b in POL) and not ((a in NEG and b in NEG) or (a in POS and b in POS)):
            return sw * 1.06
        if (a in AROM and b in POS) or (b in AROM and a in POS):
            return sw * 1.08
        if a in HYD_CORE and b in HYD_CORE:
            return sw * 1.02
        if (a in NEG and b in NEG) or (a in POS and b in POS):
            return sw * 0.18
        return sw * 0.72
    else:  # mixed / sheet-edge
        if a in HYD_CORE and b in HYD_CORE:
            return sw * 1.18
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            return sw * 1.22
        if (a in POL and b in POL) and not ((a in NEG and b in NEG) or (a in POS and b in POS)):
            return sw * 0.96
        if (a in NEG and b in NEG) or (a in POS and b in POS):
            return sw * 0.20
        return sw * 0.78


def helix_face_angles(start, end):
    """Compute helical-wheel hydrophobic moment angle and per-residue offsets."""
    sub = SEQ[start - 1 : end]
    sx = sum(EH[c] * math.cos(k * math.radians(100)) for k, c in enumerate(sub))
    sy = sum(EH[c] * math.sin(k * math.radians(100)) for k, c in enumerate(sub))
    hyd_ang = math.degrees(math.atan2(sy, sx)) % 360.0
    res_info = {}
    for k, c in enumerate(sub):
        pos = start + k
        ang = (k * 100.0) % 360.0
        diff = min(abs(ang - hyd_ang), 360.0 - abs(ang - hyd_ang))
        sdiff = ((ang - hyd_ang + 180.0) % 360.0) - 180.0
        res_info[pos] = (diff, sdiff)
    return hyd_ang, res_info


class ContactModel:
    def __init__(self):
        self.scores = {}
        self.reasons = {}

    def add(self, i, j, score, reason=""):
        if i == j:
            return
        if i > j:
            i, j = j, i
        if j - i < 6:
            return
        if i < 1 or j > L:
            return
        if aa(i) == "G" or aa(j) == "G":
            return
        if score <= 0:
            return
        key = (i, j)
        if key in self.scores:
            prev = self.scores[key]
            hi, lo = (score, prev) if score >= prev else (prev, score)
            self.scores[key] = hi + 0.08 * lo
            if score > prev:
                self.reasons[key] = reason
        else:
            self.scores[key] = score
            self.reasons[key] = reason

    def add_beta_pair(self, s1_res, s2_res, base_w, face_envs, diag_scale=0.66, tag=""):
        """Cross-strand same-face direct (k,k) and diagonal (k,k+-2) contacts."""
        n = len(s1_res)
        for k in range(n):
            r1 = s1_res[k]
            r2 = s2_res[k]
            env = face_envs[k]
            if r1 is not None and r2 is not None:
                cs = pair_chem_score(aa(r1), aa(r2), env=env)
                end_pen = 0.92 if (k == 0 or k == n - 1) else 1.0
                self.add(r1, r2, base_w * cs * end_pen, f"{tag}_direct")
            for dk in (-2, 2):
                k2 = k + dk
                if 0 <= k2 < n and r1 is not None and s2_res[k2] is not None:
                    r2d = s2_res[k2]
                    cs = pair_chem_score(aa(r1), aa(r2d), env=face_envs[k])
                    self.add(r1, r2d, base_w * diag_scale * cs, f"{tag}_diag")

    def add_helix_strand(
        self,
        h_start,
        h_end,
        h_dir,
        strand_z_map,
        base_w,
        env="core",
        tag="",
        angle_offset=0.0,
    ):
        """Pack amphipathic helix buried face against matching beta-strand face."""
        _, hinfo = helix_face_angles(h_start, h_end)
        hlen = max(1, h_end - h_start)
        for hr in range(h_start, h_end + 1):
            if aa(hr) == "G":
                continue
            _, sdiff = hinfo[hr]
            adiff = abs(((sdiff - angle_offset + 180.0) % 360.0) - 180.0)
            if adiff > 88.0:
                continue
            # Gentler angular attenuation across the ~160 deg buried hemisphere
            face_w = math.cos(math.radians(adiff * 0.55))
            frac = (hr - h_start) / hlen
            hz = frac if h_dir > 0 else (1.0 - frac)
            for sr, (sz, match_face) in strand_z_map.items():
                if not match_face or aa(sr) == "G":
                    continue
                dz = abs(hz - sz)
                if dz > 0.36:
                    continue
                z_w = math.exp(-((dz / 0.28) ** 2))
                cs = pair_chem_score(aa(hr), aa(sr), env=env)
                self.add(hr, sr, base_w * face_w * z_w * cs, tag)

    def add_helix_helix(
        self,
        h1_start,
        h1_end,
        h1_dir,
        h2_start,
        h2_end,
        h2_dir,
        base_w,
        tag="",
        h1_ang_off=0.0,
        h2_ang_off=0.0,
        include_salt_bridges=True,
    ):
        """Pack two helices side-by-side (core hydrophobic + rim salt bridges)."""
        _, hi1 = helix_face_angles(h1_start, h1_end)
        _, hi2 = helix_face_angles(h2_start, h2_end)
        len1 = max(1, h1_end - h1_start)
        len2 = max(1, h2_end - h2_start)
        for r1 in range(h1_start, h1_end + 1):
            if aa(r1) == "G":
                continue
            _, sd1 = hi1[r1]
            ad1 = abs(((sd1 - h1_ang_off + 180.0) % 360.0) - 180.0)
            f1 = (r1 - h1_start) / len1
            z1 = f1 if h1_dir > 0 else (1.0 - f1)
            for r2 in range(h2_start, h2_end + 1):
                if aa(r2) == "G":
                    continue
                _, sd2 = hi2[r2]
                ad2 = abs(((sd2 - h2_ang_off + 180.0) % 360.0) - 180.0)
                f2 = (r2 - h2_start) / len2
                z2 = f2 if h2_dir > 0 else (1.0 - f2)
                dz = abs(z1 - z2)
                if dz > 0.34:
                    continue
                z_w = math.exp(-((dz / 0.26) ** 2))
                if ad1 <= 85.0 and ad2 <= 85.0:
                    fw = math.cos(math.radians(ad1 * 0.55)) * math.cos(math.radians(ad2 * 0.55))
                    cs = pair_chem_score(aa(r1), aa(r2), env="core")
                    self.add(r1, r2, base_w * fw * z_w * cs, f"{tag}_core")
                if include_salt_bridges and ((aa(r1) in POS and aa(r2) in NEG) or (aa(r1) in NEG and aa(r2) in POS)):
                    if 50.0 <= ad1 <= 165.0 and 50.0 <= ad2 <= 165.0 and dz <= 0.30:
                        cs = pair_chem_score(aa(r1), aa(r2), env="polar")
                        self.add(r1, r2, base_w * 0.72 * z_w * cs, f"{tag}_sb")


def build_contacts():
    m = ContactModel()

    # =========================================================================
    # 1. BETA-SHEET CROSS-STRAND CONTACTS (HIGHEST CONFIDENCE)
    # Sheet topology in both domains: b3(down) - b2(up) - b1(up) - b4(up) - b5(down)
    # =========================================================================

    # --- 1A. b2(up) - b3(down) ANTIPARALLEL HAIRPIN (topology-invariant!) ---
    m.add_beta_pair(
        [44, 45, 46, 47, 48, 49, 50],
        [77, 76, 75, 74, 73, 72, 71],
        base_w=0.98,
        face_envs=["core", "core", "core", "core", "core", "mixed", "core"],
        diag_scale=0.68,
        tag="D1_b2_b3_R1",
    )
    m.add_beta_pair(
        [202, 203, 204, 205, 206, 207, 208],
        [223, 222, 221, 220, 219, 218, 217],
        base_w=1.00,
        face_envs=["mixed", "core", "core", "core", "mixed", "core", "core"],
        diag_scale=0.68,
        tag="D2_b2_b3_R1",
    )
    # Secondary register R2 hedge (shifted by 1, lower weight)
    m.add_beta_pair(
        [45, 46, 47, 48, 49, 50],
        [77, 76, 75, 74, 73, 72],
        base_w=0.46,
        face_envs=["core", "core", "polar", "core", "core", "mixed"],
        diag_scale=0.42,
        tag="D1_b2_b3_R2",
    )
    m.add_beta_pair(
        [203, 204, 205, 206, 207, 208],
        [223, 222, 221, 220, 219, 218],
        base_w=0.46,
        face_envs=["mixed", "core", "core", "core", "mixed", "core"],
        diag_scale=0.42,
        tag="D2_b2_b3_R2",
    )

    # --- 1B. b1(up) - b4(up) PARALLEL CENTRAL PAIR ---
    m.add_beta_pair(
        [6, 7, 8, 9, 10, 11],
        [115, 116, 117, 118, 119, 120],
        base_w=0.96,
        face_envs=["core", "core", "core", "core", "core", "core"],
        diag_scale=0.68,
        tag="D1_b1_b4",
    )
    m.add_beta_pair(
        [148, 149, 150, 151, 152, 153],
        [263, 264, 265, 266, 267, 268],
        base_w=0.96,
        face_envs=["mixed", "core", "mixed", "core", "core", "core"],
        diag_scale=0.68,
        tag="D2_b1_b4",
    )

    # --- 1C. b1(up) - b2(up) PARALLEL CENTRAL PAIR ---
    m.add_beta_pair(
        [6, 7, 8, 9, 10, 11],
        [45, 46, 47, 48, 49, 50],
        base_w=0.94,
        face_envs=["core", "core", "core", "core", "core", "core"],
        diag_scale=0.66,
        tag="D1_b1_b2",
    )
    m.add_beta_pair(
        [148, 149, 150, 151, 152, 153],
        [203, 204, 205, 206, 207, 208],
        base_w=0.94,
        face_envs=["mixed", "core", "core", "core", "core", "core"],
        diag_scale=0.66,
        tag="D2_b1_b2",
    )

    # --- 1D. b4(up) - b5(down) ANTIPARALLEL EDGE PAIR (topology-invariant!) ---
    m.add_beta_pair(
        [263, 264, 265, 266, 267, 268],
        [279, 278, 277, 276, 275, 274],
        base_w=0.92,
        face_envs=["mixed", "core", "polar", "core", "polar", "core"],
        diag_scale=0.66,
        tag="D2_b4_b5_R1",
    )
    m.add_beta_pair(
        [263, 264, 265, 266, 267, 268],
        [277, 276, 275, 274, 273, 272],
        base_w=0.66,
        face_envs=["mixed", "core", "polar", "core", "polar", "core"],
        diag_scale=0.50,
        tag="D2_b4_b5_R2",
    )
    m.add(265, 273, 0.80 * pair_chem_score(aa(265), aa(273), "polar"), "D2_b4_b5_sb")
    # D1 b4 - L4/b5
    m.add_beta_pair(
        [115, 116, 117, 118, 119, 120],
        [133, 132, 131, 130, 129, 128],
        base_w=0.56,
        face_envs=["mixed", "core", "mixed", "core", "polar", "mixed"],
        diag_scale=0.50,
        tag="D1_b4_b5",
    )
    m.add(118, 132, 0.68 * pair_chem_score(aa(118), aa(132), "core"), "D1_b4_b5_core")
    m.add(120, 132, 0.64 * pair_chem_score(aa(120), aa(132), "core"), "D1_b4_b5_core")
    m.add(117, 130, 0.64 * pair_chem_score(aa(117), aa(130), "mixed"), "D1_b4_b5_arom")
    m.add(118, 124, 0.56 * pair_chem_score(aa(118), aa(124), "core"), "D1_b4_L4")
    m.add(117, 124, 0.54 * pair_chem_score(aa(117), aa(124), "core"), "D1_b4_L4")

    # --- 1E. D2-L1 LOCAL BETA-HAIRPIN INSERTION (162-180, topology-invariant!) ---
    m.add_beta_pair(
        [162, 163, 164, 165, 166, 167, 168],
        [178, 177, 176, 175, 174, 173, 172],
        base_w=0.88,
        face_envs=["polar", "core", "polar", "core", "polar", "core", "polar"],
        diag_scale=0.64,
        tag="D2_hp_R1",
    )
    m.add_beta_pair(
        [162, 163, 164, 165, 166, 167, 168],
        [179, 178, 177, 176, 175, 174, 173],
        base_w=0.64,
        face_envs=["polar", "core", "polar", "core", "polar", "core", "polar"],
        diag_scale=0.48,
        tag="D2_hp_R2",
    )

    # =========================================================================
    # 2. ANTIPARALLEL HELIX-TURN-HELIX HAIRPIN: a2a(up) - a2b(down)
    # =========================================================================
    m.add_helix_helix(84, 96, +1, 98, 112, -1, base_w=0.90, tag="D1_a2a_a2b")
    m.add_helix_helix(229, 243, +1, 245, 260, -1, base_w=0.92, tag="D2_a2a_a2b")

    # =========================================================================
    # 3. HELIX-TO-SHEET PACKING (FACE A: a1, a3; FACE B: a2a, a2b)
    # =========================================================================
    d1_b1_A = {6: (0.05, False), 7: (0.22, True), 8: (0.40, False), 9: (0.58, True), 10: (0.76, False), 11: (0.94, True)}
    d1_b1_B = {r: (z, not f) for r, (z, f) in d1_b1_A.items()}

    d1_b2_A = {45: (0.05, False), 46: (0.22, True), 47: (0.40, False), 48: (0.58, True), 49: (0.76, False), 50: (0.94, True)}
    d1_b2_B = {r: (z, not f) for r, (z, f) in d1_b2_A.items()}

    d1_b3_B = {70: (1.0, False), 71: (0.90, False), 72: (0.75, True), 73: (0.58, False), 74: (0.42, True), 75: (0.25, False), 76: (0.10, True), 77: (0.0, False)}

    d1_b4_A = {115: (0.05, False), 116: (0.22, True), 117: (0.40, False), 118: (0.58, True), 119: (0.76, False), 120: (0.94, True)}
    d1_b4_B = {r: (z, not f) for r, (z, f) in d1_b4_A.items()}

    d2_b1_A = {149: (0.15, True), 150: (0.35, False), 151: (0.55, True), 152: (0.75, False), 153: (0.95, True)}
    d2_b1_B = {r: (z, not f) for r, (z, f) in d2_b1_A.items()}

    d2_b2_A = {201: (0.0, False), 202: (0.08, True), 203: (0.15, False), 204: (0.30, True), 205: (0.46, False), 206: (0.62, True), 207: (0.78, False), 208: (0.94, True)}
    d2_b2_B = {r: (z, not f) for r, (z, f) in d2_b2_A.items()}

    d2_b3_B = {217: (0.92, False), 218: (0.76, True), 219: (0.58, False), 220: (0.42, True), 221: (0.25, False), 222: (0.10, True), 223: (0.0, False)}

    d2_b4_A = {263: (0.05, False), 264: (0.22, True), 265: (0.40, False), 266: (0.58, True), 267: (0.76, False), 268: (0.94, True)}
    d2_b4_B = {r: (z, not f) for r, (z, f) in d2_b4_A.items()}

    d2_b5_A = {272: (0.98, True), 273: (0.88, False), 274: (0.78, True), 275: (0.68, False), 276: (0.56, True), 277: (0.44, False), 278: (0.34, True), 279: (0.24, False), 280: (0.14, True), 282: (0.02, True)}

    # --- 3A. a2a(up) packed on Face B of b3(down) and b2(up) ---
    m.add_helix_strand(84, 96, +1, d1_b3_B, base_w=0.88, tag="D1_a2a_b3")
    m.add_helix_strand(84, 96, +1, d1_b2_B, base_w=0.82, tag="D1_a2a_b2")
    m.add_helix_strand(84, 96, +1, {71: (0.90, True), 73: (0.58, True)}, base_w=0.66, tag="D1_a2a_b3edge")
    m.add_helix_strand(229, 243, +1, d2_b3_B, base_w=0.90, tag="D2_a2a_b3")
    m.add_helix_strand(229, 243, +1, d2_b2_B, base_w=0.84, tag="D2_a2a_b2")
    m.add_helix_strand(229, 243, +1, {217: (0.92, True), 221: (0.25, True)}, base_w=0.68, tag="D2_a2a_b3edge")

    # --- 3B. a2b(down) packed on Face B of b4(up), b1(up), b2(up) ---
    m.add_helix_strand(98, 112, -1, d1_b4_B, base_w=0.88, tag="D1_a2b_b4")
    m.add_helix_strand(98, 112, -1, d1_b1_B, base_w=0.86, tag="D1_a2b_b1")
    m.add_helix_strand(98, 112, -1, d1_b2_B, base_w=0.76, tag="D1_a2b_b2")
    m.add_helix_strand(245, 260, -1, d2_b4_B, base_w=0.88, tag="D2_a2b_b4")
    m.add_helix_strand(245, 260, -1, {266: (0.58, True), 268: (0.94, True)}, base_w=0.64, tag="D2_a2b_b4tw")
    m.add_helix_strand(245, 260, -1, d2_b1_B, base_w=0.86, tag="D2_a2b_b1")
    m.add_helix_strand(245, 260, -1, d2_b2_B, base_w=0.78, tag="D2_a2b_b2")

    # --- 3C. a1(down) packed on Face A of b1(up) and b2(up) ---
    m.add_helix_strand(22, 40, -1, d1_b1_A, base_w=0.86, tag="D1_a1_b1")
    m.add_helix_strand(22, 40, -1, d1_b2_A, base_w=0.88, tag="D1_a1_b2")
    m.add_helix_strand(22, 40, -1, {45: (0.05, True), 6: (0.05, True)}, base_w=0.70, tag="D1_a1_bot")

    m.add_helix_strand(181, 196, -1, d2_b1_A, base_w=0.88, tag="D2_a1_b1")
    m.add_helix_strand(181, 196, -1, d2_b2_A, base_w=0.88, tag="D2_a1_b2")
    m.add_helix_strand(181, 196, -1, {201: (0.0, True), 203: (0.15, True), 205: (0.46, True)}, base_w=0.74, tag="D2_a1_b2bot")

    # --- 3D. a3(up) packed on Face A of b5(down), b4(up), b1(up) ---
    m.add_helix_strand(135, 146, +1, d1_b4_A, base_w=0.88, tag="D1_a3_b4")
    m.add_helix_strand(135, 146, +1, d1_b1_A, base_w=0.84, tag="D1_a3_b1")
    m.add_helix_strand(284, 296, +1, d2_b5_A, base_w=0.88, tag="D2_a3_b5")
    m.add_helix_strand(284, 296, +1, d2_b4_A, base_w=0.88, tag="D2_a3_b4")
    m.add_helix_strand(284, 296, +1, d2_b1_A, base_w=0.84, tag="D2_a3_b1")

    # =========================================================================
    # 4. FACE-A HELIX-HELIX PACKING: a1(down) - a3(up)
    # =========================================================================
    m.add_helix_helix(22, 40, -1, 135, 146, +1, base_w=0.82, tag="D1_a1_a3")
    m.add_helix_helix(181, 196, -1, 284, 296, +1, base_w=0.84, tag="D2_a1_a3")

    # =========================================================================
    # 5. D2-L1 HAIRPIN (162-180) PACKING AGAINST a1' AND b1' (moderate weights)
    # =========================================================================
    hp_a1_pairs = [
        (178, 184, 0.62), (178, 185, 0.60), (179, 185, 0.62), (179, 187, 0.60),
        (175, 184, 0.58), (175, 185, 0.56), (175, 187, 0.56),
        (173, 184, 0.56), (173, 187, 0.56),
        (165, 184, 0.58), (165, 185, 0.58), (165, 187, 0.56),
        (163, 185, 0.56), (163, 188, 0.56),
        (153, 178, 0.58), (153, 179, 0.58), (153, 165, 0.56), (153, 163, 0.56),
        (151, 178, 0.52), (152, 179, 0.52),
    ]
    for r1, r2, w in hp_a1_pairs:
        cs = pair_chem_score(aa(r1), aa(r2), "core")
        m.add(r1, r2, w * cs, "D2_hp_pack")

    # =========================================================================
    # 6. HIGH-CONFIDENCE SURFACE & CREVICE SALT BRIDGES / POLAR CONTACTS
    # =========================================================================
    polar_pairs = [
        # Helix-helix salt bridges (a2a-a2b, a1-a3)
        (238, 247, 0.76, "D2_a2_sb"),
        (239, 247, 0.76, "D2_a2_sb"),
        (238, 254, 0.70, "D2_a2_sb"),
        (235, 249, 0.74, "D2_a2_sb"),
        (235, 250, 0.70, "D2_a2_sb"),
        (233, 257, 0.70, "D2_a2_sb"),
        (233, 258, 0.74, "D2_a2_sb"),
        (234, 254, 0.56, "D2_a2_pol"),
        (96, 102, 0.68, "D1_a2_sb"),
        (96, 103, 0.74, "D1_a2_sb"),
        (97, 103, 0.68, "D1_a2_sb"),
        (85, 106, 0.68, "D1_a2_sb"),
        (189, 290, 0.74, "D2_a1a3_sb"),
        (193, 286, 0.74, "D2_a1a3_sb"),
        (194, 286, 0.68, "D2_a1a3_sb"),
        (189, 286, 0.66, "D2_a1a3_sb"),
        (190, 294, 0.56, "D2_a1a3_pol"),
        (30, 143, 0.72, "D1_a1a3_sb"),
        (31, 143, 0.70, "D1_a1a3_sb"),
        (34, 136, 0.66, "D1_a1a3_sb"),
        # Helix-strand / sheet-edge salt bridges
        (258, 265, 0.74, "D2_a2b4_sb"),
        (257, 265, 0.68, "D2_a2b4_sb"),
        (258, 275, 0.58, "D2_a2b5_sb"),
        (257, 275, 0.56, "D2_a2b5_sb"),
        # D1 top crevice salt bridges (L1 - b2/L4)
        (16, 47, 0.58, "D1_top_sb"),
        (16, 122, 0.62, "D1_top_sb"),
        (19, 122, 0.60, "D1_top_sb"),
        (22, 126, 0.62, "D1_top_sb"),
        (22, 128, 0.62, "D1_top_sb"),
        (23, 122, 0.60, "D1_top_sb"),
        (24, 122, 0.54, "D1_top_pol"),
        (27, 122, 0.56, "D1_top_sb"),
        (19, 130, 0.54, "D1_top_sb"),
        (16, 130, 0.54, "D1_top_sb"),
        # D2 top crevice salt bridges (L1 - L2/b4/b5)
        (156, 265, 0.64, "D2_top_sb"),
        (156, 275, 0.64, "D2_top_sb"),
        (157, 273, 0.62, "D2_top_sb"),
        (159, 273, 0.62, "D2_top_sb"),
        (162, 275, 0.62, "D2_top_sb"),
        (156, 212, 0.60, "D2_top_sb"),
        (157, 210, 0.62, "D2_top_sb"),
        (159, 210, 0.62, "D2_top_sb"),
        (159, 214, 0.60, "D2_top_sb"),
        (164, 210, 0.58, "D2_top_sb"),
        (166, 212, 0.58, "D2_top_sb"),
        # L2 - b3/L3 salt bridges
        (55, 78, 0.58, "D1_L2_sb"),
        (56, 78, 0.58, "D1_L2_sb"),
        (60, 72, 0.58, "D1_L2_sb"),
        (65, 72, 0.60, "D1_L2_sb"),
        (55, 65, 0.54, "D1_L2_sb"),
        (56, 65, 0.54, "D1_L2_sb"),
        (210, 224, 0.62, "D2_L2_sb"),
        (214, 224, 0.62, "D2_L2_sb"),
        (212, 223, 0.56, "D2_L2_pol"),
        # Bottom-turn salt bridges
        (38, 44, 0.58, "D1_bot_sb"),
        (44, 80, 0.56, "D1_bot_sb"),
        (44, 113, 0.58, "D1_bot_sb"),
        (80, 101, 0.58, "D1_bot_sb"),
        (85, 113, 0.60, "D1_bot_sb"),
        (102, 113, 0.56, "D1_bot_sb"),
        (193, 200, 0.60, "D2_bot_sb"),
        (194, 200, 0.62, "D2_bot_sb"),
        (196, 258, 0.58, "D2_bot_sb"),
        (198, 224, 0.58, "D2_bot_sb"),
        (198, 261, 0.60, "D2_bot_sb"),
    ]
    for r1, r2, w, tag in polar_pairs:
        cs = pair_chem_score(aa(r1), aa(r2), "polar")
        m.add(r1, r2, w * cs, tag)

    # =========================================================================
    # 7. LOOP-TO-CORE HYDROPHOBIC ANCHORS & INTER-DOMAIN HINGE CONTACTS
    # =========================================================================
    loop_core_pairs = [
        (3, 45, 0.54, "D1_Nterm"),
        (3, 115, 0.54, "D1_Nterm"),
        (41, 48, 0.56, "D1_L_core"),
        (41, 8, 0.54, "D1_L_core"),
        (53, 73, 0.54, "D1_L2_core"),
        (53, 74, 0.56, "D1_L2_core"),
        (54, 74, 0.56, "D1_L2_core"),
        (54, 71, 0.54, "D1_L2_core"),
        (64, 74, 0.54, "D1_L2_core"),
        (68, 74, 0.56, "D1_L2_core"),
        (81, 74, 0.54, "D1_L3_core"),
        (81, 87, 0.54, "D1_L3_core"),
        (124, 141, 0.60, "D1_L4_a3"),
        (124, 144, 0.58, "D1_L4_a3"),
        (132, 138, 0.58, "D1_L4_a3"),
        (132, 141, 0.60, "D1_L4_a3"),
        (211, 217, 0.56, "D2_L2_b3"),
        (211, 220, 0.54, "D2_L2_b3"),
        (215, 221, 0.56, "D2_L2_b3"),
        (215, 208, 0.56, "D2_L2_b2"),
        (270, 278, 0.54, "D2_b5_loop"),
        (270, 292, 0.58, "D2_b5_a3"),
        (270, 295, 0.58, "D2_b5_a3"),
        # Inter-domain hinge (146P-147N-148R-149G): D1-a3 <-> D2-b1'
        (144, 151, 0.54, "hinge"),
        (144, 152, 0.54, "hinge"),
        (145, 151, 0.54, "hinge"),
        (145, 152, 0.54, "hinge"),
        (141, 151, 0.52, "hinge"),
        (141, 152, 0.52, "hinge"),
        (145, 153, 0.52, "hinge"),
        (143, 156, 0.50, "hinge_sb"),
        (148, 261, 0.50, "hinge_sb"),
    ]
    for r1, r2, w, tag in loop_core_pairs:
        env = "polar" if "sb" in tag else "core"
        cs = pair_chem_score(aa(r1), aa(r2), env)
        m.add(r1, r2, w * cs, tag)

    # =========================================================================
    # 8. SECONDARY SHELL & ALTERNATIVE FERREDOXIN TOPOLOGY HEDGE (Ranks > 300)
    # =========================================================================
    m.add_beta_pair(
        [6, 7, 8, 9, 10, 11],
        [76, 75, 74, 73, 72, 71],
        base_w=0.40,
        face_envs=["core", "core", "core", "core", "mixed", "core"],
        diag_scale=0.52,
        tag="alt_D1_b1_b3",
    )
    m.add_beta_pair(
        [148, 149, 150, 151, 152, 153],
        [222, 221, 220, 219, 218, 217],
        base_w=0.40,
        face_envs=["mixed", "core", "core", "mixed", "core", "core"],
        diag_scale=0.52,
        tag="alt_D2_b1_b3",
    )
    m.add_beta_pair(
        [6, 7, 8, 9, 10, 11],
        [120, 119, 118, 117, 116, 115],
        base_w=0.38,
        face_envs=["core", "core", "core", "core", "core", "core"],
        diag_scale=0.52,
        tag="alt_D1_b1_b4anti",
    )
    m.add_beta_pair(
        [148, 149, 150, 151, 152, 153],
        [268, 267, 266, 265, 264, 263],
        base_w=0.38,
        face_envs=["mixed", "core", "mixed", "core", "core", "core"],
        diag_scale=0.52,
        tag="alt_D2_b1_b4anti",
    )
    # Secondary helix-strand contacts (next-strand packing across sheet)
    m.add_helix_strand(84, 96, +1, d1_b1_B, base_w=0.52, tag="D1_a2a_b1_sec")
    m.add_helix_strand(229, 243, +1, d2_b1_B, base_w=0.52, tag="D2_a2a_b1_sec")
    m.add_helix_strand(22, 40, -1, d1_b4_A, base_w=0.50, tag="D1_a1_b4_sec")
    m.add_helix_strand(181, 196, -1, d2_b4_A, base_w=0.50, tag="D2_a1_b4_sec")

    # =========================================================================
    # 9. REMOVE ANY INTRA-HELIX PAIRS WITH |i-j| >= 6
    # =========================================================================
    helices = [
        (22, 40), (84, 96), (98, 112), (135, 146),
        (181, 196), (229, 243), (245, 260), (284, 296),
    ]
    for hs, he in helices:
        for i in range(hs, he + 1):
            for j in range(i + 6, he + 1):
                m.scores.pop((i, j), None)

    return m


def main():
    m = build_contacts()
    ranked = sorted(m.scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    assert len(ranked) >= N_OUT, f"Only generated {len(ranked)} pairs, need {N_OUT}"
    top = ranked[:N_OUT]

    max_s = top[0][1]
    min_s = top[-1][1]
    out_lines = []
    for (i, j), s in top:
        norm = 0.05 + 0.94 * (s - min_s) / (max_s - min_s) if max_s > min_s else 0.5
        out_lines.append((i, j, norm, m.reasons[(i, j)]))

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_025123_contacts.txt")
    with open(out_path, "w") as f:
        for i, j, norm, _ in out_lines:
            f.write(f"{i} {j} {norm:.6f}\n")

    print(f"Wrote {len(out_lines)} contacts to {out_path} (total candidates: {len(ranked)})")
    for cut in [60, 150, 300, 570]:
        sub = out_lines[:cut]
        lr = sum(1 for i, j, _, _ in sub if j - i >= 24)
        mr = sum(1 for i, j, _, _ in sub if 6 <= j - i < 24)
        pol = sum(1 for i, j, _, _ in sub if aa(i) in POL or aa(j) in POL)
        gly = sum(1 for i, j, _, _ in sub if aa(i) == "G" or aa(j) == "G")
        d1 = sum(1 for i, j, _, _ in sub if j <= 148)
        d2 = sum(1 for i, j, _, _ in sub if i >= 149)
        inter = cut - d1 - d2
        print(
            f"Top {cut:3d}: LR(>=24)={lr:3d} ({100*lr/cut:4.1f}%), "
            f"MR(6-23)={mr:3d}, Polar/Charged={pol:3d} ({100*pol/cut:4.1f}%), "
            f"Gly={gly}, D1={d1:3d}, D2={d2:3d}, Inter={inter:2d}"
        )

    print("\nTop 60 predicted contacts:")
    for rank, (i, j, norm, reason) in enumerate(out_lines[:60], 1):
        print(f"  {rank:2d}. {i:3d}{aa(i)} - {j:3d}{aa(j)} (d={j-i:3d})  {norm:.4f}  [{reason}]")


if __name__ == "__main__":
    main()
