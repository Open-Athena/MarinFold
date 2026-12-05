#!/usr/bin/env python3
"""
Predict ranked side-chain contacts (|i - j| >= 6) for protein_4c435d from sequence alone.

Structural model:
  protein_4c435d (260 aa; residues 1-14 = N-terminal His6-tag MGSSHHHHHHSQAS)
  belongs to the HAD (Haloacid Dehalogenase) superfamily, C1A-cap phosphatase subfamily
  (closely matching bacterial phosphoglycolate phosphatase / Gph and beta-PGM).

  Conserved HAD core motifs:
    - Motif I  (end of beta1): D27-L28-D29-G30-V31  (after A23-C24-L25-F26-D27)
    - Motif II (end of beta2): S153 (in G148-V149-A150-V151-V152-S153-S154)
    - Motif III (loop -> alpha3): K188-P189-A190-P191-D192-S193-F194-...-L201
    - Motif IV (end of beta4): E212-D213 (in A207-A208-A209-V210-F211-E212-D213)

  Core Rossmannoid domain topology:
    6-stranded all-parallel beta-sheet: beta3 - beta2 - beta1 - beta4 - beta5 - beta6
      Face A (+Y): alpha1/Cap-H4 (135-145), alpha2 (157-175), C-term helix (255-260), Cap hinge
      Face B (-Y): alpha3 (192-201), alpha4 (213-222), alpha5 (236-247)

  C1A Cap domain (residues 32-145):
    Up-down-up-down 4-helix bundle:
      Cap-H1 (39-57, up), Cap-H2 (84-95, down), Cap-H3 (118-127, up), Cap-H4/alpha1 (135-145, down)
    plus two Gph-like cap insertions: 59-83 (with F62,V63,F65,Y71,Y74,V75) and 96-117 (with V109,Y110,L112).

Scores are heuristic confidence ranks (higher = more confident), not calibrated probabilities.
"""

import math
import os

SEQ = (
    "MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGE"
    "KFVPFDPAADYHTYVDGKKREDGVRSFLSSRAIEIPDGSPDDPGAAETVYGLGNRKNDML"
    "LKLMRDDGAQVFDGSRRYLEAVTAAGLGVAVVSSSANTRDVLATTGLDRFVQQRVDGVTL"
    "REEHIAGKPAPDSFMRAAEMLGVTPDAAAVFEDALSGVAAGRAGNFAVVVGINRTGRAAQ"
    "AAQLRRHGADVVVTDLAELL"
)
L = len(SEQ)
N_OUT = 494  # round(1.9 * 260)

# Side-chain contact size/propensity weights (reflecting pyconfind side-chain touch physics)
# Glycine has no side chain and is strictly excluded from predicted contacts.
SC_SIZE = {
    "W": 1.00, "F": 0.98, "Y": 0.96, "L": 0.95, "I": 0.95, "M": 0.92,
    "V": 0.90, "R": 0.90, "K": 0.85, "E": 0.84, "Q": 0.84, "H": 0.85,
    "D": 0.80, "N": 0.78, "C": 0.82, "P": 0.72,
    "T": 0.65, "S": 0.56, "A": 0.55, "G": 0.00,
}


def pair_bulk_mod(i: int, j: int, allow_active_polar: bool = False) -> float:
    """Multiplicative modifier based on side-chain sizes of residues i and j (1-based)."""
    ai, aj = SEQ[i - 1], SEQ[j - 1]
    if ai == "G" or aj == "G":
        return 0.0
    si, sj = SC_SIZE[ai], SC_SIZE[aj]
    if allow_active_polar and (i in (27, 29, 153, 188, 212, 213) or j in (27, 29, 153, 188, 212, 213)):
        si = max(si, 0.82)
        sj = max(sj, 0.82)
    geom = math.sqrt(si * sj)
    # Extra penalty when BOTH side chains are tiny (A/S/T) unless catalytic
    if ai in "AST" and aj in "AST" and not allow_active_polar:
        geom *= 0.65
    return geom


class ContactScorer:
    def __init__(self):
        self.scores = {}   # (i, j) -> best score
        self.reasons = {}  # (i, j) -> label

    def add(self, i: int, j: int, score: float, reason: str, allow_active_polar: bool = False):
        if i == j:
            return
        if i > j:
            i, j = j, i
        if i < 18 or j > L or (j - i) < 6:
            return
        if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
            return
        mod = pair_bulk_mod(i, j, allow_active_polar=allow_active_polar)
        if mod <= 0:
            return
        s = score * (0.55 + 0.45 * mod)
        # Small bonus for long-range contacts (|i-j| >= 24)
        if (j - i) >= 24:
            s += 0.005
        key = (i, j)
        if key not in self.scores or s > self.scores[key]:
            self.scores[key] = s
            self.reasons[key] = reason


def build_contacts() -> ContactScorer:
    cs = ContactScorer()

    # =========================================================================
    # 1. CORE 6-STRANDED PARALLEL BETA-SHEET: beta3 - beta2 - beta1 - beta4 - beta5 - beta6
    #    Columns 0..5 (N -> C); Face: +1 = Face A (alpha1/alpha2/Cap), -1 = Face B (alpha3/alpha4/alpha5)
    # =========================================================================
    # Strand dictionaries: col -> residue (1-based)
    beta3 = {0: 177, 1: 178, 2: 179, 3: 180, 4: 181}
    beta2 = {0: 148, 1: 149, 2: 150, 3: 151, 4: 152, 5: 153}
    beta1 = {0: 22,  1: 23,  2: 24,  3: 25,  4: 26,  5: 27}
    beta4 = {-1: 206, 0: 207, 1: 208, 2: 209, 3: 210, 4: 211, 5: 212}
    beta5 = {-1: 225, 0: 226, 1: 227, 2: 228, 3: 229, 4: 230, 5: 231}
    beta6 = {0: 249, 1: 250, 2: 251, 3: 252, 4: 253, 5: 254}

    col_face = {-1: +1, 0: -1, 1: +1, 2: -1, 3: +1, 4: -1, 5: +1}

    # Adjacent parallel strand pairs (Left -> Right in 3-2-1-4-5-6)
    sheet_pairs = [
        ("b1-b4", beta1, beta4, 1.00),  # central core pair (Motif I - Motif IV)
        ("b2-b1", beta2, beta1, 0.99),  # central core pair (Motif II - Motif I)
        ("b4-b5", beta4, beta5, 0.97),  # buried core pair
        ("b5-b6", beta5, beta6, 0.95),  # outer pair (very clean VVV-VVV register)
        ("b3-b2", beta3, beta2, 0.94),  # outer pair (GVTL-GVAV register)
    ]

    for label, sL, sR, base in sheet_pairs:
        # 1a. Direct k <-> k cross-strand contacts (same face, Cbeta-Cbeta ~4.8 A)
        for col in range(-1, 6):
            if col in sL and col in sR:
                rL, rR = sL[col], sR[col]
                # Slightly higher confidence in interior columns (1..4) and active-site col 5
                col_bonus = 0.020 if col in (3, 4) else (0.012 if col in (1, 2, 5) else -0.05)
                active = (col == 5 and label in ("b1-b4", "b2-b1"))
                score = base + col_bonus
                # Edge R181 on beta3 is slightly more flexible than buried Val/Leu
                if rL == 181 or rR == 181:
                    score -= 0.04
                if col == 0:
                    score -= 0.02
                if col == -1:
                    score -= 0.14  # N-cap polar D206-N225
                cs.add(rL, rR, score, f"sheet_direct_{label}_c{col}", allow_active_polar=active)

        # 1b. Same-face diagonal (k <-> k+-2) contacts due to right-handed twist:
        #     On Face A (+1): L(k) tilts closer to R(k+2)
        #     On Face B (-1): L(k+2) tilts closer to R(k)
        for col in range(0, 4):
            c2 = col + 2
            face = col_face[col]
            if face == +1:
                # Closer diagonal on Face A: L(col) - R(col+2)
                if col in sL and c2 in sR:
                    cs.add(sL[col], sR[c2], base - 0.25, f"sheet_diagClose_{label}_{col}_{c2}")
                # Farther diagonal on Face A: L(col+2) - R(col)
                if c2 in sL and col in sR:
                    cs.add(sL[c2], sR[col], base - 0.36, f"sheet_diagFar_{label}_{c2}_{col}")
            else:
                # Closer diagonal on Face B: L(col+2) - R(col)
                if c2 in sL and col in sR:
                    cs.add(sL[c2], sR[col], base - 0.25, f"sheet_diagClose_{label}_{c2}_{col}")
                # Farther diagonal on Face B: L(col) - R(col+2)
                if col in sL and c2 in sR:
                    cs.add(sL[col], sR[c2], base - 0.36, f"sheet_diagFar_{label}_{col}_{c2}")

    # N-cap polar/salt-bridge at bottom of sheet
    cs.add(22, 206, 0.72, "sheet_Ncap_R22_D206")
    cs.add(22, 149, 0.56, "sheet_Ncap_R22_V149")
    cs.add(21, 147, 0.62, "sheet_Ncap_V21_L147")
    cs.add(23, 147, 0.64, "sheet_Ncap_A23_L147")
    cs.add(147, 178, 0.62, "sheet_Ncap_L147_V178")

    # =========================================================================
    # 2. ULTRA-CONSERVED HAD ACTIVE-SITE / Mg2+ / CATALYTIC CONTACTS
    #    Motif I (D27, L28, D29), Motif II (S153, S154), Motif III (K188, P189, P191),
    #    Motif IV (E212, D213)
    # =========================================================================
    active_contacts = [
        (27, 213, 1.03, "active_Mg_D27_D213"),
        (27, 188, 1.02, "active_salt_D27_K188"),
        (188, 213, 1.02, "active_salt_K188_D213"),
        (153, 188, 0.98, "active_cat_S153_K188"),
        (29, 213, 0.96, "active_Mg_D29_D213"),
        (188, 212, 0.95, "active_salt_K188_E212"),
        (29, 153, 0.95, "active_cat_D29_S153"),
        (29, 188, 0.93, "active_cat_D29_K188"),
        (28, 211, 0.89, "active_core_L28_F211"),
        (28, 213, 0.84, "active_near_L28_D213"),
        (28, 212, 0.82, "active_near_L28_E212"),
        (29, 154, 0.78, "active_loop_D29_S154"),
        (27, 154, 0.75, "active_loop_D27_S154"),
        (153, 213, 0.74, "active_cat_S153_D213"),
        (153, 212, 0.70, "active_cat_S153_E212"),
        (29, 212, 0.72, "active_cat_D29_E212"),
        (154, 188, 0.70, "active_loop_S154_K188"),
        (188, 211, 0.74, "active_K188_F211"),
        (189, 211, 0.72, "active_P189_F211"),
        (189, 213, 0.70, "active_P189_D213"),
        (191, 211, 0.74, "active_P191_F211"),
        (191, 213, 0.72, "active_P191_D213"),
        (27, 189, 0.68, "active_D27_P189"),
        (28, 188, 0.74, "active_L28_K188"),
        (28, 194, 0.78, "active_L28_F194"),
        (28, 195, 0.76, "active_L28_M195"),
        (28, 215, 0.83, "active_L28_L215"),
        (26, 188, 0.72, "active_F26_K188"),
        (26, 213, 0.74, "active_F26_D213"),
        (152, 188, 0.70, "active_V152_K188"),
    ]
    for i, j, sc, rsn in active_contacts:
        cs.add(i, j, sc, rsn, allow_active_polar=True)

    # =========================================================================
    # 3. CORE HELIX-TO-BETA-SHEET PACKING (Z-aligned and helical-wheel checked!)
    # =========================================================================

    # --- 3A. Core alpha3 (192-201: DSFMRAAEML) on Face B over beta2, beta1, beta4 ---
    # Buried face: F194(z=+5.5), M195(z=+4.0), A197(z=+1.0), A198(z=-0.5), M200(z=-3.5), L201(z=-5.0)
    # Face B targets: V152(+5.0), A150(-1.6), F26(+5.0), C24(-1.6), R22(-8.2), F211(+5.0), A209(-1.6), A207(-8.2)
    a3_sheet = [
        (26, 194, 0.96, "core_a3_F26_F194"),
        (152, 194, 0.93, "core_a3_V152_F194"),
        (194, 211, 0.92, "core_a3_F194_F211"),
        (195, 211, 0.89, "core_a3_M195_F211"),
        (26, 198, 0.89, "core_a3_F26_A198"),
        (26, 195, 0.87, "core_a3_F26_M195"),
        (24, 201, 0.88, "core_a3_C24_L201"),
        (24, 198, 0.86, "core_a3_C24_A198"),
        (24, 200, 0.84, "core_a3_C24_M200"),
        (26, 197, 0.83, "core_a3_F26_A197"),
        (26, 201, 0.82, "core_a3_F26_L201"),
        (24, 197, 0.80, "core_a3_C24_A197"),
        (198, 209, 0.81, "core_a3_A198_A209"),
        (201, 209, 0.84, "core_a3_L201_A209"),
        (201, 207, 0.80, "core_a3_L201_A207"),
        (22, 201, 0.80, "core_a3_R22_L201"),
        (150, 197, 0.74, "core_a3_A150_A197"),
        (150, 200, 0.78, "core_a3_A150_M200"),
        (150, 201, 0.75, "core_a3_A150_L201"),
        (152, 197, 0.76, "core_a3_V152_A197"),
        (152, 198, 0.74, "core_a3_V152_A198"),
        (194, 185, 0.82, "core_a3_F194_I185"),  # I185 on beta3-MotifIII turn
        (152, 185, 0.84, "core_turn_V152_I185"),
        (181, 194, 0.74, "core_a3_R181_F194"),
        (195, 209, 0.75, "core_a3_M195_A209"),
        (198, 211, 0.76, "core_a3_A198_F211"),
        (200, 209, 0.78, "core_a3_M200_A209"),
        (200, 207, 0.75, "core_a3_M200_A207"),
        (201, 226, 0.76, "core_a3_L201_F226"),
        (203, 226, 0.74, "core_loop_V203_F226"),
        (22, 203, 0.72, "core_loop_R22_V203"),
        (24, 203, 0.70, "core_loop_C24_V203"),
    ]
    for i, j, sc, rsn in a3_sheet:
        cs.add(i, j, sc, rsn)

    # --- 3B. Core alpha1 / Cap-H4 (135-145: SRRYLEAVTAA) on Face A over beta1, beta2 ---
    # Buried face: Y138(z=+3.0), L139(z=+1.5), V142(z=-3.0), A145(z=-7.5)
    # Face A targets: L25(+1.6), A23(-5.0), V151(+1.6), V149(-5.0), V210(+1.6)
    a1_sheet = [
        (25, 139, 0.90, "core_a1_L25_L139"),
        (25, 142, 0.90, "core_a1_L25_V142"),
        (139, 151, 0.90, "core_a1_L139_V151"),
        (142, 151, 0.89, "core_a1_V142_V151"),
        (142, 149, 0.89, "core_a1_V142_V149"),
        (139, 149, 0.84, "core_a1_L139_V149"),
        (25, 138, 0.84, "core_a1_L25_Y138"),
        (138, 151, 0.83, "core_a1_Y138_V151"),
        (23, 142, 0.84, "core_a1_A23_V142"),
        (23, 145, 0.75, "core_a1_A23_A145"),
        (25, 145, 0.72, "core_a1_L25_A145"),
        (142, 210, 0.76, "core_a1_V142_V210"),
        (139, 210, 0.76, "core_a1_L139_V210"),
        (21, 142, 0.72, "core_a1_V21_V142"),
        (21, 145, 0.70, "core_a1_V21_A145"),
        (23, 139, 0.74, "core_a1_A23_L139"),
        (141, 149, 0.72, "core_a1_A141_V149"),
        (141, 151, 0.70, "core_a1_A141_V151"),
        (138, 153, 0.72, "core_a1_Y138_S153"),
    ]
    for i, j, sc, rsn in a1_sheet:
        cs.add(i, j, sc, rsn)

    # --- 3C. Core alpha2 (157-175: NTRDVLATTGLDRFVQQRV) on Face A over beta2, beta3 ---
    # Buried face: L167(z=+4.5), F170(z=0.0), V171(z=-1.5), V175(z=-7.5); top V161, L162, A163
    # Face A targets: V149(-5.0), V151(+1.6), V178(-5.0), L180(+1.6)
    a2_sheet = [
        (151, 170, 0.90, "core_a2_V151_F170"),
        (149, 170, 0.88, "core_a2_V149_F170"),
        (149, 171, 0.88, "core_a2_V149_V171"),
        (170, 178, 0.89, "core_a2_F170_V178"),
        (171, 178, 0.88, "core_a2_V171_V178"),
        (170, 180, 0.89, "core_a2_F170_L180"),
        (167, 180, 0.88, "core_a2_L167_L180"),
        (151, 167, 0.87, "core_a2_V151_L167"),
        (171, 180, 0.85, "core_a2_V171_L180"),
        (151, 171, 0.84, "core_a2_V151_V171"),
        (149, 175, 0.84, "core_a2_V149_V175"),
        (167, 178, 0.80, "core_a2_L167_V178"),
        (149, 167, 0.78, "core_a2_V149_L167"),
        (151, 162, 0.82, "core_a2_V151_L162"),
        (151, 161, 0.80, "core_a2_V151_V161"),
        (162, 180, 0.82, "core_a2_L162_L180"),
        (161, 180, 0.78, "core_a2_V161_L180"),
        (163, 180, 0.76, "core_a2_A163_L180"),
        (151, 163, 0.76, "core_a2_V151_A163"),
        (147, 175, 0.78, "core_a2_L147_V175"),
        (147, 171, 0.76, "core_a2_L147_V171"),
        (153, 161, 0.74, "core_a2_S153_V161"),
        (153, 162, 0.74, "core_a2_S153_L162"),
        (167, 185, 0.72, "core_a2_L167_I185"),
        (162, 185, 0.68, "core_a2_L162_I185"),
        (25, 170, 0.70, "core_a2_L25_F170"),
        (25, 167, 0.68, "core_a2_L25_L167"),
    ]
    for i, j, sc, rsn in a2_sheet:
        cs.add(i, j, sc, rsn)

    # --- 3D. Core alpha4 (213-222: DALSGVAAGR) on Face B over beta4, beta5 ---
    # Buried face: L215(z=+5.0), V218(z=+0.5), A219(z=-1.0), A220(z=-2.5)
    # Face B targets: F211(+5.0), A209(-1.6), A207(-8.2), V230(+5.0), V228(-1.6), F226(-8.2)
    a4_sheet = [
        (215, 230, 0.92, "core_a4_L215_V230"),
        (218, 228, 0.91, "core_a4_V218_V228"),
        (211, 218, 0.89, "core_a4_F211_V218"),
        (215, 228, 0.87, "core_a4_L215_V228"),
        (218, 230, 0.86, "core_a4_V218_V230"),
        (218, 226, 0.85, "core_a4_V218_F226"),
        (209, 218, 0.84, "core_a4_A209_V218"),
        (219, 226, 0.82, "core_a4_A219_F226"),
        (219, 228, 0.82, "core_a4_A219_V228"),
        (220, 226, 0.78, "core_a4_A220_F226"),
        (209, 215, 0.78, "core_a4_A209_L215"),
        (215, 226, 0.74, "core_a4_L215_F226"),
        (215, 232, 0.80, "core_a4_L215_I232"),
        (214, 230, 0.76, "core_a4_A214_V230"),
        (219, 209, 0.74, "core_a4_A219_A209"),
        (207, 218, 0.72, "core_a4_A207_V218"),
        (207, 220, 0.70, "core_a4_A207_A220"),
    ]
    for i, j, sc, rsn in a4_sheet:
        cs.add(i, j, sc, rsn)

    # --- 3E. Core alpha5 (236-247: GRAAQAAQLRRH) on Face B over beta5, beta6 ---
    # Buried face: A238(z=+4.5), A239(z=+3.0), A241(z=0.0), A242(z=-1.5), L244(z=-4.5)
    # Face B targets: F226(-8.2), V228(-1.6), V230(+5.0), A249(-8.2), V251(-1.6), V253(+5.0), I232(loop)
    a5_sheet = [
        (226, 244, 0.89, "core_a5_F226_L244"),
        (228, 244, 0.89, "core_a5_V228_L244"),
        (244, 251, 0.88, "core_a5_L244_V251"),
        (232, 253, 0.85, "core_loop_I232_V253"),
        (230, 238, 0.84, "core_a5_V230_A238"),
        (238, 253, 0.84, "core_a5_A238_V253"),
        (230, 241, 0.83, "core_a5_V230_A241"),
        (241, 251, 0.83, "core_a5_A241_V251"),
        (241, 253, 0.82, "core_a5_A241_V253"),
        (228, 241, 0.83, "core_a5_V228_A241"),
        (228, 242, 0.82, "core_a5_V228_A242"),
        (242, 251, 0.82, "core_a5_A242_V251"),
        (230, 239, 0.80, "core_a5_V230_A239"),
        (239, 253, 0.80, "core_a5_A239_V253"),
        (232, 238, 0.78, "core_loop_I232_A238"),
        (232, 241, 0.78, "core_loop_I232_A241"),
        (226, 241, 0.76, "core_a5_F226_A241"),
        (226, 242, 0.76, "core_a5_F226_A242"),
        (230, 244, 0.72, "core_a5_V230_L244"),
        (244, 253, 0.70, "core_a5_L244_V253"),
        (226, 245, 0.72, "core_a5_F226_R245"),
        (228, 245, 0.70, "core_a5_V228_R245"),
        (245, 251, 0.70, "core_a5_R245_V251"),
        (232, 251, 0.74, "core_loop_I232_V251"),
        (211, 232, 0.74, "core_loop_F211_I232"),
    ]
    for i, j, sc, rsn in a5_sheet:
        cs.add(i, j, sc, rsn)

    # =========================================================================
    # 4. CORE HELIX-HELIX PACKING (Face B: a3-a4, a4-a5; Face A: a1-a2)
    # =========================================================================
    core_hh = [
        # a3 (194,195,198,200,201) <-> a4 (215,218,219) on Face B
        (195, 215, 0.86, "core_hh_a3a4_M195_L215"),
        (194, 215, 0.85, "core_hh_a3a4_F194_L215"),
        (201, 218, 0.84, "core_hh_a3a4_L201_V218"),
        (198, 218, 0.83, "core_hh_a3a4_A198_V218"),
        (195, 218, 0.81, "core_hh_a3a4_M195_V218"),
        (200, 218, 0.78, "core_hh_a3a4_M200_V218"),
        (201, 219, 0.76, "core_hh_a3a4_L201_A219"),
        (194, 218, 0.74, "core_hh_a3a4_F194_V218"),
        # a4 (215,218,219) <-> a5 (238,239,241,242,244) on Face B
        (218, 244, 0.78, "core_hh_a4a5_V218_L244"),
        (218, 241, 0.76, "core_hh_a4a5_V218_A241"),
        (215, 238, 0.76, "core_hh_a4a5_L215_A238"),
        (215, 241, 0.75, "core_hh_a4a5_L215_A241"),
        (219, 244, 0.74, "core_hh_a4a5_A219_L244"),
        (218, 242, 0.73, "core_hh_a4a5_V218_A242"),
        # a1/Cap-H4 (138,139,142,145) <-> a2 (161,162,167,170,171) on Face A
        (139, 167, 0.84, "core_hh_a1a2_L139_L167"),
        (142, 170, 0.83, "core_hh_a1a2_V142_F170"),
        (142, 171, 0.82, "core_hh_a1a2_V142_V171"),
        (139, 170, 0.82, "core_hh_a1a2_L139_F170"),
        (138, 167, 0.81, "core_hh_a1a2_Y138_L167"),
        (138, 162, 0.80, "core_hh_a1a2_Y138_L162"),
        (139, 162, 0.79, "core_hh_a1a2_L139_L162"),
        (142, 167, 0.79, "core_hh_a1a2_V142_L167"),
        (139, 171, 0.76, "core_hh_a1a2_L139_V171"),
        (138, 161, 0.76, "core_hh_a1a2_Y138_V161"),
        (142, 175, 0.75, "core_hh_a1a2_V142_V175"),
        (145, 175, 0.72, "core_hh_a1a2_A145_V175"),
        # Polar/salt-bridge interactions on Face A/B helix surfaces
        (137, 160, 0.72, "salt_a1a2_R137_D160"),
        (140, 159, 0.72, "salt_a1a2_E140_R159"),
        (140, 169, 0.68, "salt_a1a2_E140_R169"),
        (196, 213, 0.68, "salt_a3a4_R196_D213"),
        (199, 222, 0.70, "salt_a3a4_E199_R222"),
        (192, 181, 0.72, "salt_a3b3_D192_R181"),
    ]
    for i, j, sc, rsn in core_hh:
        cs.add(i, j, sc, rsn)

    # =========================================================================
    # 5. C-TERMINAL SHORT HELIX (255-260: DLAELL) ON FACE A OF beta5/beta6/beta4
    # =========================================================================
    cterm_contacts = [
        (229, 256, 0.78, "cterm_V229_L256"),
        (229, 259, 0.80, "cterm_V229_L259"),
        (229, 260, 0.79, "cterm_V229_L260"),
        (252, 259, 0.80, "cterm_V252_L259"),
        (252, 260, 0.78, "cterm_V252_L260"),
        (253, 259, 0.74, "cterm_V253_L259"),
        (210, 259, 0.73, "cterm_V210_L259"),
        (210, 260, 0.72, "cterm_V210_L260"),
        (210, 256, 0.72, "cterm_V210_L256"),
        (230, 256, 0.72, "cterm_V230_L256"),
        (227, 259, 0.71, "cterm_A227_L259"),
        (227, 260, 0.71, "cterm_A227_L260"),
        (250, 259, 0.68, "cterm_D250_L259"),
        (250, 260, 0.68, "cterm_D250_L260"),
        (228, 259, 0.65, "cterm_V228_L259"),
        (251, 259, 0.66, "cterm_V251_L259"),
    ]
    for i, j, sc, rsn in cterm_contacts:
        cs.add(i, j, sc, rsn)

    # =========================================================================
    # 6. CAP-CORE HINGE & MOTIF I SQUIGGLE (V31, L32, L38)
    # =========================================================================
    hinge_contacts = [
        (25, 31, 0.84, "hinge_L25_V31"),
        (25, 32, 0.85, "hinge_L25_L32"),
        (31, 151, 0.83, "hinge_V31_V151"),
        (32, 151, 0.83, "hinge_L32_V151"),
        (31, 139, 0.81, "hinge_V31_L139"),
        (32, 139, 0.83, "hinge_L32_L139"),
        (32, 142, 0.80, "hinge_L32_V142"),
        (32, 138, 0.81, "hinge_L32_Y138"),
        (31, 138, 0.78, "hinge_V31_Y138"),
        (31, 210, 0.79, "hinge_V31_V210"),
        (32, 210, 0.76, "hinge_L32_V210"),
        (31, 43, 0.78, "hinge_V31_W43"),
        (32, 43, 0.80, "hinge_L32_W43"),
        (32, 46, 0.77, "hinge_L32_M46"),
        (31, 38, 0.76, "hinge_V31_L38"),
        (32, 38, 0.77, "hinge_L32_L38"),
        (38, 139, 0.80, "hinge_L38_L139"),
        (38, 142, 0.79, "hinge_L38_V142"),
        (38, 138, 0.78, "hinge_L38_Y138"),
        (38, 151, 0.75, "hinge_L38_V151"),
        (25, 38, 0.76, "hinge_L25_L38"),
        (25, 43, 0.72, "hinge_L25_W43"),
        (26, 32, 0.73, "hinge_F26_L32"),
        (31, 153, 0.72, "hinge_V31_S153"),
        (34, 136, 0.68, "salt_hinge_D34_R136"),
        (34, 137, 0.68, "salt_hinge_D34_R137"),
        (34, 159, 0.66, "salt_hinge_D34_R159"),
    ]
    for i, j, sc, rsn in hinge_contacts:
        cs.add(i, j, sc, rsn)

    # =========================================================================
    # 7. C1A CAP DOMAIN (4-HELIX BUNDLE: H1 up, H2 down, H3 up, H4 down)
    #    H1: 39-57  buried: W43, M46, F47, Y50, L51 (plus L38, A42)
    #    H2: 84-95  buried: V84, F87, L88, A92, I93, I95
    #    H3: 118-127 buried: M119, L120, L121, L123, M124
    #    H4: 135-145 buried: Y138, L139, V142, A145
    # =========================================================================

    # --- 7A. Cap H3 (118-127, up) <-> Cap H4 (135-145, down): tight 7-aa hairpin! ---
    h3_h4 = [
        (123, 138, 0.84, "cap_H3H4_L123_Y138"),
        (124, 138, 0.84, "cap_H3H4_M124_Y138"),
        (123, 139, 0.83, "cap_H3H4_L123_L139"),
        (124, 139, 0.82, "cap_H3H4_M124_L139"),
        (120, 139, 0.83, "cap_H3H4_L120_L139"),
        (120, 142, 0.82, "cap_H3H4_L120_V142"),
        (121, 139, 0.80, "cap_H3H4_L121_L139"),
        (121, 142, 0.79, "cap_H3H4_L121_V142"),
        (119, 142, 0.80, "cap_H3H4_M119_V142"),
        (120, 138, 0.79, "cap_H3H4_L120_Y138"),
        (119, 139, 0.77, "cap_H3H4_M119_L139"),
        (123, 142, 0.76, "cap_H3H4_L123_V142"),
        (121, 138, 0.76, "cap_H3H4_L121_Y138"),
        # H3-H4 turn loop (V131, F132) packing into H3/H4 ends
        (123, 132, 0.81, "cap_loop_L123_F132"),
        (124, 132, 0.81, "cap_loop_M124_F132"),
        (132, 138, 0.80, "cap_loop_F132_Y138"),
        (132, 139, 0.80, "cap_loop_F132_L139"),
        (123, 131, 0.78, "cap_loop_L123_V131"),
        (124, 131, 0.78, "cap_loop_M124_V131"),
        (131, 138, 0.78, "cap_loop_V131_Y138"),
        (131, 139, 0.77, "cap_loop_V131_L139"),
        (120, 132, 0.75, "cap_loop_L120_F132"),
        (126, 136, 0.70, "salt_H3H4_D126_R136"),
        (127, 136, 0.69, "salt_H3H4_D127_R136"),
        (125, 140, 0.70, "salt_H3H4_R125_E140"),
        (122, 140, 0.68, "salt_H3H4_K122_E140"),
    ]
    for i, j, sc, rsn in h3_h4:
        cs.add(i, j, sc, rsn)

    # --- 7B. Cap H1 (39-57, up) <-> Cap H4 (135-145, down): antiparallel hinge pair ---
    h1_h4 = [
        (43, 142, 0.83, "cap_H1H4_W43_V142"),
        (43, 139, 0.83, "cap_H1H4_W43_L139"),
        (46, 139, 0.82, "cap_H1H4_M46_L139"),
        (47, 139, 0.82, "cap_H1H4_F47_L139"),
        (47, 138, 0.82, "cap_H1H4_F47_Y138"),
        (46, 142, 0.80, "cap_H1H4_M46_V142"),
        (50, 138, 0.80, "cap_H1H4_Y50_Y138"),
        (51, 138, 0.79, "cap_H1H4_L51_Y138"),
        (43, 138, 0.77, "cap_H1H4_W43_Y138"),
        (47, 142, 0.77, "cap_H1H4_F47_V142"),
        (50, 139, 0.76, "cap_H1H4_Y50_L139"),
        (46, 138, 0.77, "cap_H1H4_M46_Y138"),
        (51, 139, 0.75, "cap_H1H4_L51_L139"),
        (42, 142, 0.75, "cap_H1H4_A42_V142"),
        (43, 145, 0.73, "cap_H1H4_W43_A145"),
        (47, 132, 0.74, "cap_H1loop_F47_F132"),
        (50, 132, 0.75, "cap_H1loop_Y50_F132"),
        (51, 132, 0.74, "cap_H1loop_L51_F132"),
        (48, 136, 0.68, "salt_H1H4_D48_R136"),
        (48, 137, 0.68, "salt_H1H4_D48_R137"),
        (44, 140, 0.68, "salt_H1H4_K44_E140"),
    ]
    for i, j, sc, rsn in h1_h4:
        cs.add(i, j, sc, rsn)

    # --- 7C. Cap H1 (up) <-> Cap H3 (up): parallel across bundle core ---
    h1_h3 = [
        (43, 120, 0.79, "cap_H1H3_W43_L120"),
        (43, 119, 0.78, "cap_H1H3_W43_M119"),
        (46, 120, 0.79, "cap_H1H3_M46_L120"),
        (47, 120, 0.80, "cap_H1H3_F47_L120"),
        (47, 123, 0.80, "cap_H1H3_F47_L123"),
        (47, 124, 0.79, "cap_H1H3_F47_M124"),
        (50, 123, 0.80, "cap_H1H3_Y50_L123"),
        (50, 124, 0.79, "cap_H1H3_Y50_M124"),
        (51, 123, 0.79, "cap_H1H3_L51_L123"),
        (51, 124, 0.78, "cap_H1H3_L51_M124"),
        (47, 121, 0.78, "cap_H1H3_F47_L121"),
        (46, 123, 0.77, "cap_H1H3_M46_L123"),
        (43, 121, 0.76, "cap_H1H3_W43_L121"),
        (46, 119, 0.76, "cap_H1H3_M46_M119"),
        (50, 120, 0.76, "cap_H1H3_Y50_L120"),
        (51, 120, 0.75, "cap_H1H3_L51_L120"),
        (43, 123, 0.74, "cap_H1H3_W43_L123"),
        (46, 124, 0.74, "cap_H1H3_M46_M124"),
        (50, 121, 0.74, "cap_H1H3_Y50_L121"),
        (51, 121, 0.73, "cap_H1H3_L51_L121"),
        (53, 125, 0.66, "salt_H1H3_E53_R125"),
        (54, 126, 0.66, "salt_H1H3_R54_D126"),
    ]
    for i, j, sc, rsn in h1_h3:
        cs.add(i, j, sc, rsn)

    # --- 7D. Cap H1 (up) <-> Cap H2 (84-95, down): antiparallel ---
    h1_h2 = [
        (47, 87, 0.79, "cap_H1H2_F47_F87"),
        (47, 88, 0.79, "cap_H1H2_F47_L88"),
        (50, 87, 0.79, "cap_H1H2_Y50_F87"),
        (50, 88, 0.78, "cap_H1H2_Y50_L88"),
        (51, 87, 0.78, "cap_H1H2_L51_F87"),
        (51, 84, 0.77, "cap_H1H2_L51_V84"),
        (50, 84, 0.77, "cap_H1H2_Y50_V84"),
        (46, 88, 0.77, "cap_H1H2_M46_L88"),
        (43, 93, 0.77, "cap_H1H2_W43_I93"),
        (43, 95, 0.76, "cap_H1H2_W43_I95"),
        (46, 93, 0.76, "cap_H1H2_M46_I93"),
        (47, 93, 0.76, "cap_H1H2_F47_I93"),
        (43, 88, 0.75, "cap_H1H2_W43_L88"),
        (51, 88, 0.76, "cap_H1H2_L51_L88"),
        (46, 87, 0.75, "cap_H1H2_M46_F87"),
        (46, 95, 0.74, "cap_H1H2_M46_I95"),
        (47, 95, 0.73, "cap_H1H2_F47_I95"),
        (43, 92, 0.73, "cap_H1H2_W43_A92"),
        (47, 84, 0.73, "cap_H1H2_F47_V84"),
        (50, 93, 0.72, "cap_H1H2_Y50_I93"),
        (53, 85, 0.66, "salt_H1H2_E53_R85"),
        (48, 91, 0.66, "salt_H1H2_D48_R91"),
        (44, 94, 0.66, "salt_H1H2_K44_E94"),
    ]
    for i, j, sc, rsn in h1_h2:
        cs.add(i, j, sc, rsn)

    # --- 7E. Cap H2 (down) <-> Cap H3 (up): antiparallel ---
    h2_h3 = [
        (87, 123, 0.78, "cap_H2H3_F87_L123"),
        (87, 124, 0.78, "cap_H2H3_F87_M124"),
        (88, 120, 0.78, "cap_H2H3_L88_L120"),
        (88, 123, 0.78, "cap_H2H3_L88_L123"),
        (87, 120, 0.77, "cap_H2H3_F87_L120"),
        (84, 123, 0.76, "cap_H2H3_V84_L123"),
        (84, 124, 0.76, "cap_H2H3_V84_M124"),
        (88, 124, 0.76, "cap_H2H3_L88_M124"),
        (88, 121, 0.76, "cap_H2H3_L88_L121"),
        (93, 120, 0.77, "cap_H2H3_I93_L120"),
        (93, 119, 0.76, "cap_H2H3_I93_M119"),
        (95, 119, 0.75, "cap_H2H3_I95_M119"),
        (95, 120, 0.75, "cap_H2H3_I95_L120"),
        (93, 121, 0.74, "cap_H2H3_I93_L121"),
        (93, 123, 0.74, "cap_H2H3_I93_L123"),
        (88, 119, 0.73, "cap_H2H3_L88_M119"),
        (92, 120, 0.72, "cap_H2H3_A92_L120"),
        (92, 119, 0.71, "cap_H2H3_A92_M119"),
        (87, 121, 0.74, "cap_H2H3_F87_L121"),
        (95, 121, 0.72, "cap_H2H3_I95_L121"),
        (94, 122, 0.66, "salt_H2H3_E94_K122"),
        (91, 118, 0.66, "salt_H2H3_R91_D118"),
        (85, 126, 0.65, "salt_H2H3_R85_D126"),
    ]
    for i, j, sc, rsn in h2_h3:
        cs.add(i, j, sc, rsn)

    # --- 7F. Cap H2 (down) <-> Cap H4 (down): parallel across bundle core ---
    h2_h4 = [
        (87, 138, 0.73, "cap_H2H4_F87_Y138"),
        (88, 138, 0.73, "cap_H2H4_L88_Y138"),
        (88, 139, 0.74, "cap_H2H4_L88_L139"),
        (93, 139, 0.74, "cap_H2H4_I93_L139"),
        (93, 142, 0.73, "cap_H2H4_I93_V142"),
        (95, 142, 0.72, "cap_H2H4_I95_V142"),
        (95, 139, 0.71, "cap_H2H4_I95_L139"),
        (84, 138, 0.70, "cap_H2H4_V84_Y138"),
        (87, 139, 0.72, "cap_H2H4_F87_L139"),
        (87, 132, 0.73, "cap_H2loop_F87_F132"),
        (88, 132, 0.73, "cap_H2loop_L88_F132"),
        (84, 132, 0.72, "cap_H2loop_V84_F132"),
    ]
    for i, j, sc, rsn in h2_h4:
        cs.add(i, j, sc, rsn)

    # =========================================================================
    # 8. CAP INSERTION SEGMENTS:
    #    Ins1 (62-76): F62, V63, F65, Y71, H72, Y74, V75  (between H1 and H2)
    #    Ins2 (105-112): V109, Y110, L112                (between H2 and H3)
    # =========================================================================
    cap_ins = [
        # Local packing inside Ins1 (62-75)
        (62, 71, 0.72, "cap_ins1_F62_Y71"),
        (62, 74, 0.73, "cap_ins1_F62_Y74"),
        (62, 75, 0.73, "cap_ins1_F62_V75"),
        (63, 74, 0.72, "cap_ins1_V63_Y74"),
        (63, 75, 0.72, "cap_ins1_V63_V75"),
        (65, 71, 0.74, "cap_ins1_F65_Y71"),
        (65, 74, 0.74, "cap_ins1_F65_Y74"),
        (65, 75, 0.73, "cap_ins1_F65_V75"),
        (63, 71, 0.70, "cap_ins1_V63_Y71"),
        # Ins1 <-> top of H1 (F47, Y50, L51)
        (50, 62, 0.72, "cap_ins1H1_Y50_F62"),
        (51, 62, 0.72, "cap_ins1H1_L51_F62"),
        (50, 65, 0.71, "cap_ins1H1_Y50_F65"),
        (51, 65, 0.71, "cap_ins1H1_L51_F65"),
        (50, 71, 0.71, "cap_ins1H1_Y50_Y71"),
        (51, 71, 0.71, "cap_ins1H1_L51_Y71"),
        (50, 74, 0.72, "cap_ins1H1_Y50_Y74"),
        (51, 74, 0.72, "cap_ins1H1_L51_Y74"),
        (50, 75, 0.71, "cap_ins1H1_Y50_V75"),
        (51, 75, 0.71, "cap_ins1H1_L51_V75"),
        (47, 74, 0.70, "cap_ins1H1_F47_Y74"),
        (47, 75, 0.70, "cap_ins1H1_F47_V75"),
        (47, 65, 0.69, "cap_ins1H1_F47_F65"),
        (47, 71, 0.69, "cap_ins1H1_F47_Y71"),
        # Ins1 <-> N-term of H2 (V84, F87, L88)
        (75, 84, 0.74, "cap_ins1H2_V75_V84"),
        (74, 84, 0.74, "cap_ins1H2_Y74_V84"),
        (71, 84, 0.73, "cap_ins1H2_Y71_V84"),
        (74, 87, 0.74, "cap_ins1H2_Y74_F87"),
        (75, 87, 0.74, "cap_ins1H2_V75_F87"),
        (74, 88, 0.73, "cap_ins1H2_Y74_L88"),
        (75, 88, 0.73, "cap_ins1H2_V75_L88"),
        (71, 87, 0.72, "cap_ins1H2_Y71_F87"),
        (71, 88, 0.72, "cap_ins1H2_Y71_L88"),
        (65, 84, 0.71, "cap_ins1H2_F65_V84"),
        (65, 87, 0.71, "cap_ins1H2_F65_F87"),
        (62, 87, 0.70, "cap_ins1H2_F62_F87"),
        (62, 84, 0.70, "cap_ins1H2_F62_V84"),
        (65, 88, 0.70, "cap_ins1H2_F65_L88"),
        # Ins2 (V109, Y110, L112) <-> H2 (L88, I93, I95) and H3 (M119, L120, L121, L123)
        (109, 119, 0.74, "cap_ins2H3_V109_M119"),
        (109, 120, 0.74, "cap_ins2H3_V109_L120"),
        (110, 119, 0.74, "cap_ins2H3_Y110_M119"),
        (110, 120, 0.74, "cap_ins2H3_Y110_L120"),
        (112, 119, 0.75, "cap_ins2H3_L112_M119"),
        (112, 120, 0.75, "cap_ins2H3_L112_L120"),
        (112, 121, 0.74, "cap_ins2H3_L112_L121"),
        (112, 123, 0.73, "cap_ins2H3_L112_L123"),
        (110, 123, 0.73, "cap_ins2H3_Y110_L123"),
        (109, 123, 0.72, "cap_ins2H3_V109_L123"),
        (110, 121, 0.72, "cap_ins2H3_Y110_L121"),
        (95, 109, 0.73, "cap_ins2H2_I95_V109"),
        (95, 110, 0.73, "cap_ins2H2_I95_Y110"),
        (95, 112, 0.72, "cap_ins2H2_I95_L112"),
        (93, 109, 0.73, "cap_ins2H2_I93_V109"),
        (93, 110, 0.73, "cap_ins2H2_I93_Y110"),
        (93, 112, 0.72, "cap_ins2H2_I93_L112"),
        (88, 109, 0.71, "cap_ins2H2_L88_V109"),
        (88, 110, 0.71, "cap_ins2H2_L88_Y110"),
        (88, 112, 0.71, "cap_ins2H2_L88_L112"),
        # Ins2 <-> H1/H4 bottom
        (43, 112, 0.70, "cap_ins2H1_W43_L112"),
        (43, 110, 0.70, "cap_ins2H1_W43_Y110"),
        (46, 112, 0.70, "cap_ins2H1_M46_L112"),
        (46, 110, 0.70, "cap_ins2H1_M46_Y110"),
        (112, 139, 0.70, "cap_ins2H4_L112_L139"),
        (112, 142, 0.70, "cap_ins2H4_L112_V142"),
        (110, 139, 0.69, "cap_ins2H4_Y110_L139"),
        (109, 142, 0.69, "cap_ins2H4_V109_V142"),
        # Ins1 <-> Ins2 (possible beta-ribbon / cap-edge packing)
        (71, 112, 0.69, "cap_ins12_Y71_L112"),
        (71, 110, 0.69, "cap_ins12_Y71_Y110"),
        (74, 109, 0.69, "cap_ins12_Y74_V109"),
        (74, 110, 0.69, "cap_ins12_Y74_Y110"),
        (75, 109, 0.69, "cap_ins12_V75_V109"),
        (75, 110, 0.68, "cap_ins12_V75_Y110"),
        (74, 112, 0.68, "cap_ins12_Y74_L112"),
        # Ins1 <-> H3 (top of bundle)
        (74, 123, 0.69, "cap_ins1H3_Y74_L123"),
        (74, 124, 0.69, "cap_ins1H3_Y74_M124"),
        (75, 123, 0.68, "cap_ins1H3_V75_L123"),
        (75, 124, 0.68, "cap_ins1H3_V75_M124"),
        (71, 124, 0.68, "cap_ins1H3_Y71_M124"),
    ]
    for i, j, sc, rsn in cap_ins:
        cs.add(i, j, sc, rsn)

    # =========================================================================
    # 9. SECONDARY CORE/CAP/LOOP CONTACTS (to reach 494 cleanly without noise)
    # =========================================================================
    secondary = [
        # Closed-conformation cap-to-active-site contacts (lower rank due to open/closed uncertainty)
        (43, 27, 0.66, "cap_core_W43_D27"),
        (43, 29, 0.66, "cap_core_W43_D29"),
        (43, 153, 0.66, "cap_core_W43_S153"),
        (43, 151, 0.68, "cap_core_W43_V151"),
        (46, 151, 0.67, "cap_core_M46_V151"),
        (47, 29, 0.65, "cap_core_F47_D29"),
        (41, 29, 0.65, "cap_core_K41_D29"),
        (41, 213, 0.64, "cap_core_K41_D213"),
        (44, 29, 0.64, "cap_core_K44_D29"),
        (39, 29, 0.65, "cap_core_H39_D29"),
        (39, 153, 0.65, "cap_core_H39_S153"),
        (38, 29, 0.66, "cap_core_L38_D29"),
        (38, 153, 0.66, "cap_core_L38_S153"),
        (32, 26, 0.72, "hinge_L32_F26"),
        (31, 24, 0.66, "hinge_V31_C24"),
        (32, 162, 0.67, "hinge_L32_L162"),
        (38, 162, 0.68, "hinge_L38_L162"),
        (38, 167, 0.67, "hinge_L38_L167"),
        # Local turn/loop hydrophobic contacts in core
        (175, 181, 0.66, "core_a2b3_V175_R181"),
        (167, 175, 0.67, "core_a2_L167_V175"),
        (162, 170, 0.69, "core_a2_L162_F170"),
        (161, 170, 0.68, "core_a2_V161_F170"),
        (180, 194, 0.68, "core_b3a3_L180_F194"),
        (181, 195, 0.67, "core_b3a3_R181_M195"),
        (185, 195, 0.74, "core_turn_I185_M195"),
        (185, 198, 0.70, "core_turn_I185_A198"),
        (185, 151, 0.70, "core_turn_I185_V151"),
        (185, 26, 0.70, "core_turn_I185_F26"),
        (184, 194, 0.66, "core_turn_H184_F194"),
        (181, 188, 0.66, "core_b3_R181_K188"),
        (203, 209, 0.73, "core_loop_V203_A209"),
        (203, 210, 0.71, "core_loop_V203_V210"),
        (203, 218, 0.72, "core_loop_V203_V218"),
        (203, 228, 0.69, "core_loop_V203_V228"),
        (200, 226, 0.70, "core_a3b5_M200_F226"),
        (198, 226, 0.68, "core_a3b5_A198_F226"),
        (201, 228, 0.70, "core_a3b5_L201_V228"),
        (201, 211, 0.69, "core_a3b4_L201_F211"),
        (194, 230, 0.68, "core_a3b5_F194_V230"),
        (195, 230, 0.69, "core_a3b5_M195_V230"),
        (26, 215, 0.71, "core_b1a4_F26_L215"),
        (26, 230, 0.67, "core_b1b5_F26_V230"),
        (24, 218, 0.68, "core_b1a4_C24_V218"),
        (25, 229, 0.66, "core_b1b5_L25_V229"),
        (25, 180, 0.65, "core_b1b3_L25_L180"),
        (23, 178, 0.64, "core_b1b3_A23_V178"),
        (210, 252, 0.66, "core_b4b6_V210_V252"),
        (211, 253, 0.66, "core_b4b6_F211_V253"),
        (215, 253, 0.67, "core_a4b6_L215_V253"),
        (218, 251, 0.68, "core_a4b6_V218_V251"),
        (228, 238, 0.72, "core_a5b5_V228_A238"),
        (228, 239, 0.71, "core_a5b5_V228_A239"),
        (230, 242, 0.71, "core_a5b5_V230_A242"),
        (242, 253, 0.70, "core_a5b6_A242_V253"),
        (238, 251, 0.70, "core_a5b6_A238_V251"),
        (239, 251, 0.70, "core_a5b6_A239_V251"),
        (241, 249, 0.68, "core_a5b6_A241_A249"),
        (242, 249, 0.68, "core_a5b6_A242_A249"),
        (232, 244, 0.69, "core_loop_I232_L244"),
        (232, 239, 0.73, "core_loop_I232_A239"),
        (232, 242, 0.70, "core_loop_I232_A242"),
        (226, 251, 0.73, "core_b5b6_F226_V251"),
        (226, 252, 0.65, "core_b5b6_F226_V252"),
        # Intra-helical i,i+6 / i,i+7 contacts in long helices (side chains 2 turns apart!)
        (43, 50, 0.68, "helix_2turn_W43_Y50"),
        (44, 51, 0.65, "helix_2turn_K44_L51"),
        (46, 53, 0.64, "helix_2turn_M46_E53"),
        (47, 54, 0.66, "helix_2turn_F47_R54"),
        (50, 57, 0.66, "helix_2turn_Y50_R57"),
        (161, 167, 0.66, "helix_2turn_V161_L167"),
        (162, 170, 0.69, "helix_2turn_L162_F170"),
        (167, 174, 0.64, "helix_2turn_L167_R174"),
        (168, 175, 0.64, "helix_2turn_D168_V175"),
        (194, 201, 0.70, "helix_2turn_F194_L201"),
        (194, 200, 0.66, "helix_2turn_F194_M200"),
        (192, 199, 0.60, "helix_2turn_D192_E199"),
        (138, 145, 0.65, "helix_2turn_Y138_A145"),
        (84, 91, 0.63, "helix_2turn_V84_R91"),
        (87, 94, 0.64, "helix_2turn_F87_E94"),
        (88, 95, 0.66, "helix_2turn_L88_I95"),
        # Additional N-terminal tail / beta1-beta4-beta2 contacts
        (21, 207, 0.66, "core_Nterm_V21_A207"),
        (21, 208, 0.67, "core_Nterm_V21_A208"),
        (21, 149, 0.69, "core_Nterm_V21_V149"),
        (21, 201, 0.68, "core_Nterm_V21_L201"),
        (22, 200, 0.68, "core_Nterm_R22_M200"),
        (22, 198, 0.66, "core_Nterm_R22_A198"),
        (22, 209, 0.67, "core_Nterm_R22_A209"),
        (22, 226, 0.68, "core_Nterm_R22_F226"),
        (20, 206, 0.65, "salt_Nterm_K20_D206"),
        (19, 222, 0.62, "salt_Nterm_E19_R222"),
        # Additional polar / salt bridges
        (159, 136, 0.60, "polar_R159_R136"),
        (160, 136, 0.67, "salt_D160_R136"),
        (160, 137, 0.68, "salt_D160_R137"),
        (168, 174, 0.65, "salt_a2_D168_R174"),
        (169, 176, 0.66, "salt_a2_R169_D176"),
        (174, 182, 0.66, "salt_a2b3_R174_E182"),
        (174, 183, 0.65, "salt_a2b3_R174_E183"),
        (182, 196, 0.64, "salt_b3a3_E182_R196"),
        (183, 196, 0.64, "salt_b3a3_E183_R196"),
        (206, 222, 0.65, "salt_b4a4_D206_R222"),
        (222, 245, 0.60, "polar_R222_R245"),
        (234, 255, 0.64, "salt_b5b6_R234_D255"),
        (237, 255, 0.64, "salt_a5b6_R237_D255"),
        (245, 250, 0.66, "salt_a5b6_R245_D250"),
        (246, 250, 0.65, "salt_a5b6_R246_D250"),
        (246, 258, 0.64, "salt_a5ct_R246_E258"),
        (247, 255, 0.64, "polar_a5b6_H247_D255"),
        (225, 250, 0.66, "polar_b5b6_N225_D250"),
        (225, 249, 0.65, "polar_b5b6_N225_A249"),
        (225, 244, 0.67, "core_b5a5_N225_L244"),
        (157, 138, 0.66, "polar_a2a1_N157_Y138"),
        (157, 140, 0.65, "polar_a2a1_N157_E140"),
        (157, 180, 0.64, "core_a2b3_N157_L180"),
        (161, 142, 0.67, "core_a2a1_V161_V142"),
        (162, 142, 0.68, "core_a2a1_L162_V142"),
        (167, 145, 0.65, "core_a2a1_L167_A145"),
        (170, 145, 0.67, "core_a2a1_F170_A145"),
        (171, 145, 0.67, "core_a2a1_V171_A145"),
        (175, 145, 0.69, "core_a2a1_V175_A145"),
        (175, 142, 0.72, "core_a2a1_V175_V142"),
        # Cap extra secondary pairs (between H1/H2/H3/H4/Ins1/Ins2)
        (42, 139, 0.70, "cap_H1H4_A42_L139"),
        (42, 120, 0.68, "cap_H1H3_A42_L120"),
        (42, 119, 0.68, "cap_H1H3_A42_M119"),
        (45, 139, 0.68, "cap_H1H4_A45_L139"),
        (45, 142, 0.68, "cap_H1H4_A45_V142"),
        (49, 138, 0.67, "cap_H1H4_A49_Y138"),
        (49, 123, 0.67, "cap_H1H3_A49_L123"),
        (52, 123, 0.67, "cap_H1H3_A52_L123"),
        (52, 124, 0.67, "cap_H1H3_A52_M124"),
        (52, 87, 0.67, "cap_H1H2_A52_F87"),
        (52, 84, 0.67, "cap_H1H2_A52_V84"),
        (55, 84, 0.65, "cap_H1H2_A55_V84"),
        (38, 120, 0.67, "cap_H1H3_L38_L120"),
        (38, 119, 0.67, "cap_H1H3_L38_M119"),
        (38, 145, 0.67, "cap_H1H4_L38_A145"),
        (43, 132, 0.69, "cap_H1loop_W43_F132"),
        (46, 132, 0.70, "cap_H1loop_M46_F132"),
        (47, 131, 0.70, "cap_H1loop_F47_V131"),
        (50, 131, 0.70, "cap_H1loop_Y50_V131"),
        (51, 131, 0.70, "cap_H1loop_L51_V131"),
        (87, 131, 0.69, "cap_H2loop_F87_V131"),
        (88, 131, 0.69, "cap_H2loop_L88_V131"),
        (84, 131, 0.68, "cap_H2loop_V84_V131"),
        (119, 132, 0.70, "cap_H3loop_M119_F132"),
        (121, 132, 0.72, "cap_H3loop_L121_F132"),
        (120, 131, 0.70, "cap_H3loop_L120_V131"),
        (121, 131, 0.71, "cap_H3loop_L121_V131"),
        (132, 142, 0.70, "cap_loopH4_F132_V142"),
        (131, 142, 0.68, "cap_loopH4_V131_V142"),
        (92, 123, 0.69, "cap_H2H3_A92_L123"),
        (92, 139, 0.68, "cap_H2H4_A92_L139"),
        (92, 142, 0.68, "cap_H2H4_A92_V142"),
        (84, 120, 0.69, "cap_H2H3_V84_L120"),
        (84, 121, 0.68, "cap_H2H3_V84_L121"),
        (95, 123, 0.68, "cap_H2H3_I95_L123"),
        (93, 124, 0.69, "cap_H2H3_I93_M124"),
        (93, 138, 0.68, "cap_H2H4_I93_Y138"),
        (62, 124, 0.66, "cap_ins1H3_F62_M124"),
        (62, 123, 0.66, "cap_ins1H3_F62_L123"),
        (65, 124, 0.67, "cap_ins1H3_F65_M124"),
        (65, 123, 0.67, "cap_ins1H3_F65_L123"),
        (63, 87, 0.67, "cap_ins1H2_V63_F87"),
        (63, 84, 0.67, "cap_ins1H2_V63_V84"),
        (63, 88, 0.66, "cap_ins1H2_V63_L88"),
        (62, 88, 0.67, "cap_ins1H2_F62_L88"),
        (72, 84, 0.66, "cap_ins1H2_H72_V84"),
        (72, 87, 0.66, "cap_ins1H2_H72_F87"),
        (72, 110, 0.65, "cap_ins12_H72_Y110"),
        (72, 112, 0.65, "cap_ins12_H72_L112"),
        (71, 109, 0.66, "cap_ins12_Y71_V109"),
        (75, 112, 0.66, "cap_ins12_V75_L112"),
        (109, 121, 0.68, "cap_ins2H3_V109_L121"),
        (110, 124, 0.68, "cap_ins2H3_Y110_M124"),
        (112, 124, 0.68, "cap_ins2H3_L112_M124"),
        (109, 139, 0.67, "cap_ins2H4_V109_L139"),
        (110, 142, 0.67, "cap_ins2H4_Y110_V142"),
        (110, 138, 0.67, "cap_ins2H4_Y110_Y138"),
        (112, 138, 0.67, "cap_ins2H4_L112_Y138"),
        (109, 43, 0.66, "cap_ins2H1_V109_W43"),
        (109, 46, 0.66, "cap_ins2H1_V109_M46"),
        (110, 47, 0.66, "cap_ins2H1_Y110_F47"),
        (112, 47, 0.67, "cap_ins2H1_L112_F47"),
        (87, 110, 0.66, "cap_ins2H2_F87_Y110"),
        (87, 109, 0.66, "cap_ins2H2_F87_V109"),
        (87, 112, 0.66, "cap_ins2H2_F87_L112"),
        (92, 109, 0.65, "cap_ins2H2_A92_V109"),
        (92, 110, 0.65, "cap_ins2H2_A92_Y110"),
        (105, 119, 0.64, "cap_ins2H3_A105_M119"),
        (106, 119, 0.64, "cap_ins2H3_A106_M119"),
        (105, 95, 0.65, "cap_ins2H2_A105_I95"),
        (106, 95, 0.65, "cap_ins2H2_A106_I95"),
        (108, 95, 0.64, "cap_ins2H2_T108_I95"),
        # Cap salt bridges
        (60, 78, 0.64, "salt_cap_E60_K78"),
        (60, 79, 0.64, "salt_cap_E60_K79"),
        (61, 70, 0.64, "salt_cap_K61_D70"),
        (61, 76, 0.64, "salt_cap_K61_D76"),
        (66, 78, 0.64, "salt_cap_D66_K78"),
        (66, 80, 0.64, "salt_cap_D66_R80"),
        (76, 85, 0.65, "salt_cap_D76_R85"),
        (81, 91, 0.64, "salt_cap_E81_R91"),
        (82, 91, 0.64, "salt_cap_D82_R91"),
        (91, 101, 0.64, "salt_cap_R91_D101"),
        (91, 102, 0.64, "salt_cap_R91_D102"),
        (94, 115, 0.64, "salt_cap_E94_R115"),
        (94, 116, 0.64, "salt_cap_E94_K116"),
        (101, 115, 0.64, "salt_cap_D101_R115"),
        (102, 116, 0.64, "salt_cap_D102_K116"),
        (107, 115, 0.64, "salt_cap_E107_R115"),
        (107, 116, 0.64, "salt_cap_E107_K116"),
        (107, 122, 0.64, "salt_cap_E107_K122"),
        (115, 126, 0.64, "salt_cap_R115_D126"),
        (116, 126, 0.64, "salt_cap_K116_D126"),
        (116, 127, 0.64, "salt_cap_K116_D127"),
        (122, 133, 0.64, "salt_cap_K122_D133"),
        (125, 133, 0.64, "salt_cap_R125_D133"),
        (56, 80, 0.63, "salt_cap_E56_R80"),
        (57, 70, 0.63, "salt_cap_R57_D70"),
        (54, 70, 0.63, "salt_cap_R54_D70"),
        # Extra core/sheet/helix fallbacks to guarantee >= 494 clean non-Gly pairs
        (149, 162, 0.65, "core_a2b2_V149_L162"),
        (149, 161, 0.64, "core_a2b2_V149_V161"),
        (178, 162, 0.64, "core_a2b3_V178_L162"),
        (180, 175, 0.64, "core_a2b3_L180_V175"),
        (147, 170, 0.66, "core_a2b2_L147_F170"),
        (147, 141, 0.65, "core_a1b2_L147_A141"),
        (147, 139, 0.66, "core_a1b2_L147_L139"),
        (147, 25, 0.67, "core_b1b2_L25_L147"),
        (147, 208, 0.63, "core_b2b4_L147_A208"),
        (23, 210, 0.67, "core_b1b4_A23_V210"),
        (25, 208, 0.66, "core_b1b4_L25_A208"),
        (24, 211, 0.68, "core_b1b4_C24_F211"),
        (26, 209, 0.68, "core_b1b4_F26_A209"),
        (26, 150, 0.67, "core_b1b2_F26_A150"),
        (24, 152, 0.68, "core_b1b2_C24_V152"),
        (25, 149, 0.68, "core_b1b2_L25_V149"),
        (23, 151, 0.67, "core_b1b2_A23_V151"),
        (207, 228, 0.66, "core_b4b5_A207_V228"),
        (209, 226, 0.67, "core_b4b5_A209_F226"),
        (209, 230, 0.67, "core_b4b5_A209_V230"),
        (211, 228, 0.72, "core_b4b5_F211_V228"),
        (210, 227, 0.66, "core_b4b5_V210_A227"),
        (208, 229, 0.66, "core_b4b5_A208_V229"),
        (228, 253, 0.72, "core_b5b6_V228_V253"),
        (230, 251, 0.72, "core_b5b6_V230_V251"),
        (229, 250, 0.65, "core_b5b6_V229_D250"),
        (229, 254, 0.64, "core_b5b6_V229_T254"),
        (227, 252, 0.66, "core_b5b6_A227_V252"),
        (149, 180, 0.71, "core_b2b3_V149_L180"),
        (151, 178, 0.71, "core_b2b3_V151_V178"),
        (150, 181, 0.66, "core_b2b3_A150_R181"),
        (152, 179, 0.66, "core_b2b3_V152_T179"),
        (153, 180, 0.67, "core_b2b3_S153_L180"),
        (27, 151, 0.68, "core_b1b2_D27_V151"),
        (27, 210, 0.68, "core_b1b4_D27_V210"),
        (25, 212, 0.67, "core_b1b4_L25_E212"),
        (25, 153, 0.67, "core_b1b2_L25_S153"),
        (194, 219, 0.64, "core_a3a4_F194_A219"),
        (195, 219, 0.65, "core_a3a4_M195_A219"),
        (197, 218, 0.66, "core_a3a4_A197_V218"),
        (197, 215, 0.66, "core_a3a4_A197_L215"),
        (198, 215, 0.68, "core_a3a4_A198_L215"),
        (200, 215, 0.65, "core_a3a4_M200_L215"),
        (201, 215, 0.65, "core_a3a4_L201_L215"),
        (215, 239, 0.68, "core_a4a5_L215_A239"),
        (215, 242, 0.66, "core_a4a5_L215_A242"),
        (215, 244, 0.66, "core_a4a5_L215_L244"),
        (218, 238, 0.66, "core_a4a5_V218_A238"),
        (218, 239, 0.66, "core_a4a5_V218_A239"),
        (219, 241, 0.66, "core_a4a5_A219_A241"),
        (219, 242, 0.66, "core_a4a5_A219_A242"),
        (220, 244, 0.67, "core_a4a5_A220_L244"),
        (214, 194, 0.68, "core_a3a4_F194_A214"),
        (214, 195, 0.68, "core_a3a4_M195_A214"),
        (214, 232, 0.66, "core_a4loop_A214_I232"),
        (213, 232, 0.65, "core_a4loop_D213_I232"),
        (232, 254, 0.65, "core_loop_I232_T254"),
        (232, 256, 0.65, "core_loop_I232_L256"),
        (212, 256, 0.64, "core_b4ct_E212_L256"),
        (230, 259, 0.66, "core_b5ct_V230_L259"),
        (230, 260, 0.65, "core_b5ct_V230_L260"),
        (228, 256, 0.64, "core_b5ct_V228_L256"),
        (251, 260, 0.64, "core_b6ct_V251_L260"),
        (253, 260, 0.66, "core_b6ct_V253_L260"),
        (244, 259, 0.63, "core_a5ct_L244_L259"),
        (244, 256, 0.63, "core_a5ct_L244_L256"),
        (25, 259, 0.60, "core_b1ct_L25_L259"),
        (208, 260, 0.62, "core_b4ct_A208_L260"),
        (208, 259, 0.62, "core_b4ct_A208_L259"),
        (227, 256, 0.63, "core_b5ct_A227_L256"),
        (138, 170, 0.69, "core_a1a2_Y138_F170"),
        (138, 171, 0.66, "core_a1a2_Y138_V171"),
        (141, 167, 0.66, "core_a1a2_A141_L167"),
        (141, 170, 0.67, "core_a1a2_A141_F170"),
        (141, 171, 0.66, "core_a1a2_A141_V171"),
        (144, 171, 0.65, "core_a1a2_A144_V171"),
        (144, 175, 0.66, "core_a1a2_A144_V175"),
        (145, 171, 0.66, "core_a1a2_A145_V171"),
        (139, 161, 0.68, "core_a1a2_L139_V161"),
        (139, 175, 0.66, "core_a1a2_L139_V175"),
        (138, 157, 0.66, "core_a1a2_Y138_N157"),
        (138, 163, 0.66, "core_a1a2_Y138_A163"),
        (139, 163, 0.66, "core_a1a2_L139_A163"),
        (142, 163, 0.65, "core_a1a2_V142_A163"),
        (25, 162, 0.64, "core_b1a2_L25_L162"),
        (23, 171, 0.65, "core_b1a2_A23_V171"),
        (23, 175, 0.65, "core_b1a2_A23_V175"),
        (21, 175, 0.64, "core_b1a2_V21_V175"),
        (23, 170, 0.65, "core_b1a2_A23_F170"),
        (25, 171, 0.65, "core_b1a2_L25_V171"),
        (185, 211, 0.66, "core_turn_I185_F211"),
        (185, 200, 0.64, "core_turn_I185_M200"),
        (185, 150, 0.64, "core_turn_I185_A150"),
        (185, 191, 0.65, "core_turn_I185_P191"),
        (186, 194, 0.65, "core_turn_A186_F194"),
        (186, 152, 0.64, "core_turn_A186_V152"),
        (181, 198, 0.63, "core_b3a3_R181_A198"),
        (179, 197, 0.63, "core_b3a3_T179_A197"),
        (179, 200, 0.64, "core_b3a3_T179_M200"),
        (179, 201, 0.63, "core_b3a3_T179_L201"),
        (203, 211, 0.64, "core_loop_V203_F211"),
        (203, 229, 0.64, "core_loop_V203_V229"),
        (203, 220, 0.65, "core_loop_V203_A220"),
        (203, 219, 0.66, "core_loop_V203_A219"),
        (205, 226, 0.65, "core_loop_P205_F226"),
        (205, 218, 0.64, "core_loop_P205_V218"),
        (191, 215, 0.68, "core_M3a4_P191_L215"),
        (191, 230, 0.64, "core_M3b5_P191_V230"),
        (189, 215, 0.64, "core_M3a4_P189_L215"),
        (189, 28, 0.66, "core_M3M1_L28_P189"),
        (190, 211, 0.64, "core_M3b4_A190_F211"),
        (190, 26, 0.64, "core_M3b1_F26_A190"),
        (191, 26, 0.66, "core_M3b1_F26_P191"),
        (191, 28, 0.67, "core_M3M1_L28_P191"),
        (28, 210, 0.68, "core_M1b4_L28_V210"),
        (28, 152, 0.69, "core_M1b2_L28_V152"),
        (28, 153, 0.68, "core_M1b2_L28_S153"),
        (28, 151, 0.66, "core_M1b2_L28_V151"),
        (31, 212, 0.66, "hinge_V31_E212"),
        (31, 211, 0.66, "hinge_V31_F211"),
        (31, 152, 0.67, "hinge_V31_V152"),
        (32, 152, 0.66, "hinge_L32_V152"),
        (32, 153, 0.67, "hinge_L32_S153"),
        (32, 149, 0.64, "hinge_L32_V149"),
        (32, 47, 0.68, "hinge_L32_F47"),
        (31, 46, 0.66, "hinge_V31_M46"),
        (31, 47, 0.65, "hinge_V31_F47"),
        (38, 46, 0.65, "hinge_L38_M46"),
        (38, 47, 0.66, "hinge_L38_F47"),
        (38, 149, 0.64, "hinge_L38_V149"),
        (38, 210, 0.63, "hinge_L38_V210"),
        (36, 43, 0.65, "hinge_A36_W43"),
        (36, 139, 0.64, "hinge_A36_L139"),
        (36, 142, 0.64, "hinge_A36_V142"),
        (39, 138, 0.65, "hinge_H39_Y138"),
        (39, 139, 0.65, "hinge_H39_L139"),
        (43, 162, 0.65, "cap_a2_W43_L162"),
        (43, 161, 0.64, "cap_a2_W43_V161"),
        (46, 162, 0.64, "cap_a2_M46_L162"),
        (119, 138, 0.68, "cap_H3H4_M119_Y138"),
        (119, 145, 0.66, "cap_H3H4_M119_A145"),
        (120, 145, 0.66, "cap_H3H4_L120_A145"),
        (121, 145, 0.64, "cap_H3H4_L121_A145"),
        (124, 142, 0.68, "cap_H3H4_M124_V142"),
        (123, 141, 0.64, "cap_H3H4_L123_A141"),
        (120, 141, 0.64, "cap_H3H4_L120_A141"),
        (124, 130, 0.64, "cap_loop_M124_Q130"),
        (123, 130, 0.64, "cap_loop_L123_Q130"),
        (131, 141, 0.63, "cap_loop_V131_A141"),
        (132, 141, 0.64, "cap_loop_F132_A141"),
        (131, 119, 0.64, "cap_loop_V131_M119"),
        (47, 119, 0.67, "cap_H1H3_F47_M119"),
        (50, 119, 0.64, "cap_H1H3_Y50_M119"),
        (51, 119, 0.63, "cap_H1H3_L51_M119"),
        (43, 124, 0.65, "cap_H1H3_W43_M124"),
        (46, 121, 0.68, "cap_H1H3_M46_L121"),
        (43, 87, 0.67, "cap_H1H2_W43_F87"),
        (43, 84, 0.63, "cap_H1H2_W43_V84"),
        (46, 84, 0.64, "cap_H1H2_M46_V84"),
        (46, 92, 0.65, "cap_H1H2_M46_A92"),
        (47, 92, 0.65, "cap_H1H2_F47_A92"),
        (50, 92, 0.63, "cap_H1H2_Y50_A92"),
        (51, 93, 0.65, "cap_H1H2_L51_I93"),
        (50, 95, 0.62, "cap_H1H2_Y50_I95"),
        (42, 93, 0.64, "cap_H1H2_A42_I93"),
        (42, 95, 0.64, "cap_H1H2_A42_I95"),
        (42, 88, 0.63, "cap_H1H2_A42_L88"),
        (84, 119, 0.63, "cap_H2H3_V84_M119"),
        (87, 119, 0.65, "cap_H2H3_F87_M119"),
        (95, 124, 0.64, "cap_H2H3_I95_M124"),
        (92, 121, 0.64, "cap_H2H3_A92_L121"),
        (92, 124, 0.63, "cap_H2H3_A92_M124"),
        (84, 139, 0.64, "cap_H2H4_V84_L139"),
        (88, 142, 0.66, "cap_H2H4_L88_V142"),
        (87, 142, 0.64, "cap_H2H4_F87_V142"),
        (93, 145, 0.63, "cap_H2H4_I93_A145"),
        (95, 145, 0.63, "cap_H2H4_I95_A145"),
        (95, 138, 0.63, "cap_H2H4_I95_Y138"),
        (65, 120, 0.63, "cap_ins1H3_F65_L120"),
        (62, 120, 0.62, "cap_ins1H3_F62_L120"),
        (71, 123, 0.65, "cap_ins1H3_Y71_L123"),
        (71, 120, 0.63, "cap_ins1H3_Y71_L120"),
        (74, 120, 0.64, "cap_ins1H3_Y74_L120"),
        (75, 120, 0.64, "cap_ins1H3_V75_L120"),
        (74, 132, 0.64, "cap_ins1loop_Y74_F132"),
        (75, 132, 0.64, "cap_ins1loop_V75_F132"),
        (71, 132, 0.63, "cap_ins1loop_Y71_F132"),
        (65, 132, 0.63, "cap_ins1loop_F65_F132"),
        (62, 132, 0.62, "cap_ins1loop_F62_F132"),
        (74, 138, 0.62, "cap_ins1H4_Y74_Y138"),
        (75, 138, 0.62, "cap_ins1H4_V75_Y138"),
        (65, 93, 0.62, "cap_ins1H2_F65_I93"),
        (74, 93, 0.63, "cap_ins1H2_Y74_I93"),
        (75, 93, 0.63, "cap_ins1H2_V75_I93"),
        (71, 93, 0.62, "cap_ins1H2_Y71_I93"),
        (62, 68, 0.62, "cap_ins1_F62_A68"),
        (63, 72, 0.62, "cap_ins1_V63_H72"),
        (65, 72, 0.63, "cap_ins1_F65_H72"),
        (68, 74, 0.63, "cap_ins1_A68_Y74"),
        (68, 75, 0.63, "cap_ins1_A68_V75"),
        (69, 75, 0.62, "cap_ins1_A69_V75"),
        (106, 112, 0.64, "cap_ins2_A106_L112"),
        (105, 112, 0.63, "cap_ins2_A105_L112"),
        (108, 120, 0.63, "cap_ins2H3_T108_L120"),
        (108, 119, 0.63, "cap_ins2H3_T108_M119"),
        (106, 120, 0.63, "cap_ins2H3_A106_L120"),
        (105, 120, 0.62, "cap_ins2H3_A105_L120"),
        (109, 124, 0.64, "cap_ins2H3_V109_M124"),
        (110, 132, 0.63, "cap_ins2loop_Y110_F132"),
        (112, 132, 0.64, "cap_ins2loop_L112_F132"),
        (109, 132, 0.62, "cap_ins2loop_V109_F132"),
        (112, 131, 0.64, "cap_ins2loop_L112_V131"),
        (110, 131, 0.63, "cap_ins2loop_Y110_V131"),
        (109, 138, 0.63, "cap_ins2H4_V109_Y138"),
        (110, 145, 0.62, "cap_ins2H4_Y110_A145"),
        (112, 145, 0.63, "cap_ins2H4_L112_A145"),
        (109, 47, 0.63, "cap_ins2H1_V109_F47"),
        (110, 50, 0.62, "cap_ins2H1_Y110_Y50"),
        (112, 50, 0.63, "cap_ins2H1_L112_Y50"),
        (112, 51, 0.62, "cap_ins2H1_L112_L51"),
        (112, 84, 0.62, "cap_ins2H2_L112_V84"),
        (110, 84, 0.62, "cap_ins2H2_Y110_V84"),
    ]
    for i, j, sc, rsn in secondary:
        cs.add(i, j, sc, rsn)

    return cs


def main():
    cs = build_contacts()
    # Sort descending by score, deterministic tie-breaker by separation then (i, j)
    ranked = sorted(
        cs.scores.items(),
        key=lambda kv: (-kv[1], -(kv[0][1] - kv[0][0]), kv[0][0], kv[0][1]),
    )
    print(f"Total unique valid candidate contacts: {len(ranked)}")
    assert len(ranked) >= N_OUT, f"Need at least {N_OUT} contacts, only got {len(ranked)}"

    top = ranked[:N_OUT]

    # Normalize heuristic rank scores smoothly into [0.0500, 0.9900] strictly monotone
    max_raw = top[0][1]
    min_raw = top[-1][1]
    out_lines = []
    for idx, ((i, j), raw) in enumerate(top):
        # Preserve relative gaps while guaranteeing strictly decreasing values
        norm = 0.05 + 0.94 * (raw - min_raw) / max(max_raw - min_raw, 1e-9)
        norm = norm - idx * 1e-6
        out_lines.append((i, j, norm, cs.reasons[(i, j)]))

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_4c435d_contacts.txt")
    with open(out_path, "w") as f:
        for i, j, sc, _ in out_lines:
            f.write(f"{i} {j} {sc:.4f}\n")

    print(f"Wrote {len(out_lines)} contacts to {out_path}")
    print("\n--- TOP 60 PREDICTED CONTACTS (L/5 = 52) ---")
    for k, (i, j, sc, rsn) in enumerate(out_lines[:60], 1):
        print(f"{k:3d}. {SEQ[i-1]}{i:3d} - {SEQ[j-1]}{j:3d}  (|d|={j-i:3d})  {sc:.4f}  {rsn}")
    print("\n--- RANKS 61-135 (L/2 = 130) ---")
    for k, (i, j, sc, rsn) in enumerate(out_lines[60:135], 61):
        print(f"{k:3d}. {SEQ[i-1]}{i:3d} - {SEQ[j-1]}{j:3d}  (|d|={j-i:3d})  {sc:.4f}  {rsn}")


if __name__ == "__main__":
    main()
