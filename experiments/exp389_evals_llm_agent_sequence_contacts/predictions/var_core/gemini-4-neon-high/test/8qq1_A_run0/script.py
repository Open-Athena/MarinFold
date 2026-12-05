#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_7469ad (221 aa).

Fold identification (from sequence motifs alone):
  Two-domain FNR / Cb5R / PDR / Hmp-subfamily FAD/NADH oxidoreductase:
  - Domain 1 (1-107): 6-stranded Greek-key antiparallel beta-barrel + 1 capping alpha-helix (Falpha1).
      Strand order around closed barrel: Fb1(down) - Fb2(up) - Fb5(down) - Fb4(up) - Fb3(down) - Fb6(up) - [Fb1]
      Hallmark motifs: N18-H19-D20-T21-R22 (Fb1-Fb2 hairpin), G37-Q38-F39-A40-F41-L42 (Fb3),
      P53-H54-P55-F56-S57-I58-S59 (Fb4-Fb5 FAD loop), G87-S88-K89-V90-T91-L92-D93 (Fb6).
  - Domain 2 (108-221): 5-stranded parallel Rossmann-like beta-sheet flanked by 4 helices/crossovers.
      Strand order (all parallel): Nb3(up) - Nb2(up) - Nb1(up) - Nb4(up) - Nb5(up).
      Face B helices: Nalpha1 (119-127), Nalpha2 (146-158).
      Face A elements: Nalpha3/crossover (174-182), Nalpha4 (193-207).
      Hallmark motifs: I111-A112-G113-G114-I115-G116-I117-T118-P119 (Nb1-Nalpha1 P-loop),
      R141-G142-D143-E144 (Nb2 ribose-binding loop), C191-G192-P193-I194-S195-M196-M197 (Nb4-Nalpha4).

Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import os
from collections import defaultdict

SEQ = (
    "QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFE"
    "SAPHPFSISGGHGQTLYFTVKTSGDHTKNIYDNLQAGSKVTLDRAYGHMI"
    "IEEGRENQVWIAGGIGITPFISYIREHPILDKQVHFYYSFRGDENAVYLD"
    "LLRNYAQKNPNFELHLIDSTKDGYLNFEQKEVPEHATVYMCGPISMMKAL"
    "AKQIKKQNPKTELIYEGWKFK"
)
L = len(SEQ)
N_PAIRS = 420

# Side-chain contact propensity (pyconfind: Gly has no side chain and essentially never forms contacts;
# Ala/Ser/Thr form noticeably fewer; medium-large hydrophobics and long polars form the most).
SC_SIZE = {
    "W": 1.04, "F": 1.03, "Y": 1.03, "I": 1.02, "L": 1.02, "M": 1.01,
    "V": 1.00, "C": 0.98, "R": 1.01, "K": 1.00, "H": 1.00, "E": 0.99,
    "Q": 0.98, "D": 0.96, "N": 0.95, "P": 0.93,
    "T": 0.87, "A": 0.85, "S": 0.83, "G": 0.00,
}

HYDROPHOBIC = set("ILVFMYWC")
AROMATIC = set("FWY")
POS_CHARGE = set("KR")
NEG_CHARGE = set("DE")
POLAR = set("QNHSTDEKR")


def aa(pos):
    return SEQ[pos - 1]


def pair_bonus(i, j, context="core"):
    """Gentle multiplicative adjustment for side-chain size and chemical complementarity."""
    a, b = aa(i), aa(j)
    if a == "G" or b == "G":
        return 0.0
    size_factor = (SC_SIZE[a] * SC_SIZE[b]) ** 0.50

    chem = 1.0
    if context == "core":
        if a in HYDROPHOBIC and b in HYDROPHOBIC:
            chem = 1.02
            if a in AROMATIC or b in AROMATIC:
                chem = 1.03
        elif a in POS_CHARGE or b in POS_CHARGE or a in NEG_CHARGE or b in NEG_CHARGE:
            chem = 0.93
    elif context == "surface_beta":
        if ((a in POS_CHARGE or a == "H") and b in NEG_CHARGE) or ((b in POS_CHARGE or b == "H") and a in NEG_CHARGE):
            chem = 1.05  # cross-strand salt bridge / His-acidic H-bond
        elif (a in AROMATIC and b in POLAR) or (b in AROMATIC and a in POLAR):
            chem = 1.03  # aromatic-polar / cation-pi / H-bond
        elif a == "H" and b == "H":
            chem = 1.02  # His-His aromatic/H-bond pairing
        elif a in POLAR and b in POLAR:
            if (a in POS_CHARGE and b in POS_CHARGE) or (a in NEG_CHARGE and b in NEG_CHARGE):
                chem = 0.82  # like-charge repulsion
            else:
                chem = 1.01
        elif a in HYDROPHOBIC and b in HYDROPHOBIC:
            chem = 1.00
        else:
            chem = 0.97
    elif context == "salt_bridge":
        if ((a in POS_CHARGE or a == "H") and b in NEG_CHARGE) or ((b in POS_CHARGE or b == "H") and a in NEG_CHARGE):
            chem = 1.05
        else:
            chem = 0.95
    elif context == "cleft":
        if a in HYDROPHOBIC and b in HYDROPHOBIC:
            chem = 1.02
        elif (a in POS_CHARGE and b in NEG_CHARGE) or (b in POS_CHARGE and a in NEG_CHARGE):
            chem = 1.02
        else:
            chem = 0.97

    return size_factor * chem


class ContactModel:
    def __init__(self):
        self.scores = defaultdict(float)
        self.reasons = defaultdict(list)

    def add(self, i, j, base_score, context="core", reason=""):
        if i == j:
            return
        if i > j:
            i, j = j, i
        if j - i < 6:
            return
        if aa(i) == "G" or aa(j) == "G":
            return
        sc = base_score * pair_bonus(i, j, context)
        if sc <= 0:
            return
        # Keep max score, with tiny boost if supported by multiple structural interactions
        if sc > self.scores[(i, j)]:
            if self.scores[(i, j)] > 0:
                sc = sc + 0.01 * min(self.scores[(i, j)], sc)
            self.scores[(i, j)] = sc
        else:
            self.scores[(i, j)] += 0.01 * sc
        if reason:
            self.reasons[(i, j)].append(reason)


def build_model():
    m = ContactModel()

    # =========================================================================
    # 1. DOMAIN 2: 5-STRANDED PARALLEL ROSSMANN BETA-SHEET (Nb3-Nb2-Nb1-Nb4-Nb5)
    # =========================================================================
    # Aligned parallel columns (index 0..6):
    #   Col:   0(B)   1(A)   2(B)   3(A)   4(B)   5(A)   6(B)
    #   Nb3:   162F   163E   164L   165H   166L   167I   168D
    #   Nb2:   134V   135H   136F   137Y   138Y   139S   140F
    #   Nb1:   108Q   109V   110W   111I   112A   (113G) (114G)
    #   Nb4:   186A   187T   188V   189Y   190M   191C   (192G)
    #   Nb5:   212E   213L   214I   215Y   216E   (217G) (218W)
    d2_strands = {
        "Nb3": [162, 163, 164, 165, 166, 167, 168],
        "Nb2": [134, 135, 136, 137, 138, 139, 140],
        "Nb1": [108, 109, 110, 111, 112, None, None],
        "Nb4": [186, 187, 188, 189, 190, 191, None],
        "Nb5": [212, 213, 214, 215, 216, None, None],
    }
    col_face = ["B", "A", "B", "A", "B", "A", "B"]

    adj_d2 = [
        ("Nb3", "Nb2", 0.99),
        ("Nb2", "Nb1", 1.00),
        ("Nb1", "Nb4", 0.995),
        ("Nb4", "Nb5", 0.985),
    ]

    for sL, sR, sheet_w in adj_d2:
        arrL, arrR = d2_strands[sL], d2_strands[sR]
        for c in range(7):
            u, v = arrL[c], arrR[c]
            if u is None or v is None:
                continue
            face = col_face[c]
            is_surface = (
                (sL == "Nb3" and face == "A" and c <= 3) or
                (sR == "Nb5" and face == "B" and c in (0, 4))
            )
            # N/C-terminal column mild taper; interior cols 1..4 are tightest
            end_pen = 0.96 if c == 0 else (0.91 if c == 6 else (0.97 if c == 5 else 1.00))
            if is_surface:
                # Solvent-face cross-strand pairs (e.g., 135H-163E, 137Y-165H) are very reliable!
                base = 0.96 if c in (1, 3) else 0.87
                m.add(u, v, base * sheet_w * end_pen, "surface_beta", f"D2_beta_direct_{sL}_{sR}")
            else:
                m.add(u, v, 0.99 * sheet_w * end_pen, "core", f"D2_beta_direct_{sL}_{sR}")

        # Same-face +/-2 diagonal pairs (right-handed parallel sheet twist):
        # On Face A (+z): (sL, c+2) with (sR, c) is closer than (sL, c) with (sR, c+2).
        # On Face B (-z): (sL, c) with (sR, c+2) is closer than (sL, c+2) with (sR, c).
        for c in range(5):
            face = col_face[c]
            u0, u2 = arrL[c], arrL[c + 2]
            v0, v2 = arrR[c], arrR[c + 2]
            if face == "A":
                if u2 and v0:
                    m.add(u2, v0, 0.74 * sheet_w, "core", f"D2_beta_diag_fav_{sL}_{sR}")
                if u0 and v2:
                    m.add(u0, v2, 0.63 * sheet_w, "core", f"D2_beta_diag_unfav_{sL}_{sR}")
            else:
                if u0 and v2:
                    m.add(u0, v2, 0.74 * sheet_w, "core", f"D2_beta_diag_fav_{sL}_{sR}")
                if u2 and v0:
                    m.add(u2, v0, 0.63 * sheet_w, "core", f"D2_beta_diag_unfav_{sL}_{sR}")

    # Specific C-end & N-end sheet edge contacts in Domain 2
    m.add(141, 168, 0.82, "salt_bridge", "D2_Nb2_Nb3_Cend_SB")
    m.add(133, 163, 0.72, "surface_beta", "D2_Nb2_Nb3_Nend")
    m.add(134, 164, 0.71, "core", "D2_Nb2_Nb3_diag")
    m.add(191, 215, 0.75, "core", "D2_Nb4_Nb5_Cend")
    m.add(191, 218, 0.77, "cleft", "D2_Nb4_Cterm_W218")
    m.add(190, 218, 0.68, "core", "D2_Nb4_Cterm_W218")
    m.add(111, 191, 0.75, "core", "D2_Nb1_Nb4_diag")
    m.add(112, 188, 0.71, "core", "D2_Nb1_Nb4_diag")

    # =========================================================================
    # 2. DOMAIN 1: 6-STRANDED ANTIPARALLEL GREEK-KEY BETA-BARREL
    # =========================================================================
    # Cyclic order around closed barrel:
    #   Fb1(down) - Fb2(up) - Fb5(down) - Fb4(up) - Fb3(down) - Fb6(up) - [Fb1]
    d1_direct_core = [
        # Fb2 - Fb5 (highest certainty, exact 7-residue overlap)
        (24, 70, 0.99, "D1_Fb2_Fb5_L1"),
        (26, 68, 1.00, "D1_Fb2_Fb5_L2"),
        (28, 66, 0.98, "D1_Fb2_Fb5_L3"),
        # Fb1 - Fb2 (hairpin H19-D20-T21-R22, classic beta-bulge at 15K-16R)
        (17, 24, 0.98, "D1_Fb1_Fb2_L1"),
        (14, 26, 0.97, "D1_Fb1_Fb2_L2"),
        (11, 28, 0.87, "D1_Fb1_Fb2_L3_bulge"),
        (12, 28, 0.81, "D1_Fb1_Fb2_L3_alt"),
        # Fb3 - Fb4 (hairpin F45-Q46-E47-G48; note 44-49 has sep=5 < 6 so excluded)
        (42, 51, 0.89, "D1_Fb3_Fb4_L2"),
        (40, 53, 0.74, "D1_Fb3_Fb4_L3"),
        # Fb4 - Fb5 (adjacent in barrel, linked by FAD arch)
        (49, 70, 0.96, "D1_Fb4_Fb5_L1"),
        (51, 68, 0.89, "D1_Fb4_Fb5_L2"),
        (49, 68, 0.89, "D1_Fb4_Fb5_shear"),
        # Fb3 - Fb6 (Sheet 2)
        (44, 90, 0.96, "D1_Fb3_Fb6_L1"),
        (42, 92, 0.97, "D1_Fb3_Fb6_L2"),
        (42, 90, 0.87, "D1_Fb3_Fb6_shear"),
        (40, 92, 0.85, "D1_Fb3_Fb6_shear2"),
        (44, 88, 0.77, "D1_Fb3_Fb6_bot"),
        # Fb1 - Fb6 (closing the barrel)
        (17, 90, 0.95, "D1_Fb1_Fb6_L1"),
        (14, 92, 0.96, "D1_Fb1_Fb6_L2"),
        (14, 90, 0.86, "D1_Fb1_Fb6_shear"),
        (11, 92, 0.86, "D1_Fb1_Fb6_L3"),
        (17, 88, 0.76, "D1_Fb1_Fb6_bot"),
    ]
    for u, v, w, tag in d1_direct_core:
        m.add(u, v, w, "core", tag)

    # Direct adjacent-strand SOLVENT-FACE polar/charged pairs in Domain 1
    d1_direct_surf = [
        # Fb2 - Fb5
        (23, 71, 0.95, "D1_Fb2_Fb5_SB"),
        (25, 69, 0.89, "D1_Fb2_Fb5_surf"),
        (27, 67, 0.95, "D1_Fb2_Fb5_surf"),
        (29, 65, 0.74, "D1_Fb2_Fb5_surf_top"),
        # Fb1 - Fb2
        (16, 25, 0.93, "D1_Fb1_Fb2_surf"),
        (15, 25, 0.83, "D1_Fb1_Fb2_bulge_surf"),
        (13, 27, 0.92, "D1_Fb1_Fb2_surf"),
        (16, 23, 0.84, "D1_Fb1_Fb2_SB_diag"),
        (15, 23, 0.76, "D1_Fb1_Fb2_SB_diag2"),
        # Fb3 - Fb4
        (43, 50, 0.96, "D1_Fb3_Fb4_SB"),
        (41, 52, 0.82, "D1_Fb3_Fb4_surf"),
        (39, 54, 0.79, "D1_Fb3_Fb4_top"),
        (41, 50, 0.73, "D1_Fb3_Fb4_diag"),
        # Fb4 - Fb5
        (50, 69, 0.84, "D1_Fb4_Fb5_surf"),
        (50, 71, 0.86, "D1_Fb4_Fb5_SB_diag"),
        (52, 67, 0.77, "D1_Fb4_Fb5_surf"),
        # Fb3 - Fb6
        (43, 91, 0.84, "D1_Fb3_Fb6_surf"),
        (41, 93, 0.80, "D1_Fb3_Fb6_surf"),
        (39, 93, 0.74, "D1_Fb3_Fb6_top"),
        (43, 93, 0.78, "D1_Fb3_Fb6_SB_diag"),
        # Fb1 - Fb6
        (13, 93, 0.83, "D1_Fb1_Fb6_surf"),
        (15, 91, 0.77, "D1_Fb1_Fb6_surf"),
        (16, 91, 0.75, "D1_Fb1_Fb6_surf"),
        (10, 93, 0.82, "D1_Fb1_Fb6_SB_top"),
        (15, 93, 0.79, "D1_Fb1_Fb6_SB_diag"),
        # End-2 / End-1 surface salt bridges & polar contacts
        (47, 89, 0.82, "D1_End2_Fb34_Fb6_SB"),
        (46, 89, 0.73, "D1_End2_Fb34_Fb6_pol"),
        (22, 75, 0.75, "D1_End2_turn_SB"),
        (30, 67, 0.74, "D1_End1_Fb23_Fb5_pol"),
        (38, 54, 0.72, "D1_End1_Fb3_Fb4_pol"),
    ]
    for u, v, w, tag in d1_direct_surf:
        m.add(u, v, w, "surface_beta", tag)

    # Adjacent-strand shear/diagonal core contacts in Domain 1
    d1_adj_diag = [
        (24, 68, 0.82), (26, 70, 0.80), (26, 66, 0.81), (28, 68, 0.82),
        (17, 26, 0.78), (14, 24, 0.79), (14, 28, 0.77), (11, 26, 0.75),
        (42, 49, 0.82), (44, 51, 0.74),
        (51, 70, 0.72), (51, 66, 0.72),
    ]
    for u, v, w in d1_adj_diag:
        m.add(u, v, w, "core", "D1_adj_diag")

    # Across-the-barrel core contacts (6-stranded barrel interior diameter ~10-12 A)
    layer1_core = [17, 24, 70, 49, 44, 90]
    layer2_core = [14, 26, 68, 51, 42, 92]
    layer3_core = [11, 28, 66, 58, 40, 92]

    for ring, l_w in [(layer1_core, 0.84), (layer2_core, 0.85), (layer3_core, 0.79)]:
        n = len(ring)
        for idx in range(n):
            for step in (2, 3):
                jdx = (idx + step) % n
                if step == 3 and idx >= 3:
                    continue
                u, v = ring[idx], ring[jdx]
                if u == v:
                    continue
                sw = l_w if step == 2 else (l_w - 0.05)
                m.add(u, v, sw, "core", f"D1_across_barrel_s{step}")

    # Cross-layer step-2 barrel core contacts
    d1_cross_layer = [
        (26, 49, 0.77), (14, 70, 0.74), (14, 49, 0.76), (42, 70, 0.75),
        (44, 68, 0.78), (26, 90, 0.75), (24, 90, 0.74), (68, 90, 0.75),
        (68, 92, 0.76), (26, 92, 0.76), (17, 68, 0.73), (28, 42, 0.74),
        (14, 44, 0.74), (17, 42, 0.73), (66, 42, 0.76), (66, 92, 0.75),
        (28, 92, 0.75),
    ]
    for u, v, w in d1_cross_layer:
        m.add(u, v, w, "core", "D1_cross_layer")

    # =========================================================================
    # 3. DOMAIN 1: Falpha1 CAP (End 2) & END-1 LOOPS / N-TERMINUS
    # =========================================================================
    falpha1_contacts = [
        # N-half of Falpha1 (80I, 81Y, 77T) near Fb5, Fb2, Fb4
        (70, 80, 0.91), (49, 80, 0.90), (24, 80, 0.89), (44, 80, 0.83),
        (70, 81, 0.84), (24, 81, 0.82), (49, 81, 0.80), (68, 80, 0.78),
        (26, 80, 0.72), (17, 80, 0.77), (70, 77, 0.76), (68, 81, 0.72),
        # C-half of Falpha1 (84L) near Fb6, Fb3, Fb1, Fb4
        (44, 84, 0.91), (84, 90, 0.90), (17, 84, 0.88), (49, 84, 0.87),
        (24, 84, 0.81), (42, 84, 0.76), (14, 84, 0.73), (70, 84, 0.76),
        (81, 90, 0.72), (44, 81, 0.72),
        # Hairpin turns near Falpha1
        (45, 84, 0.70), (22, 70, 0.68), (19, 84, 0.67),
    ]
    for u, v, w in falpha1_contacts:
        m.add(u, v, w, "core", "D1_Falpha1_cap")

    # End 1 FAD-binding arch & Fb2-Fb3 loop & N-terminal tail
    end1_contacts = [
        (58, 66, 0.89), (58, 68, 0.87), (28, 58, 0.86), (42, 58, 0.83),
        (26, 58, 0.79), (49, 58, 0.76), (58, 92, 0.76), (40, 58, 0.77),
        (56, 66, 0.83), (56, 68, 0.80), (28, 56, 0.77), (42, 56, 0.74),
        (32, 56, 0.73), (32, 58, 0.75), (34, 56, 0.72), (34, 58, 0.74),
        (28, 34, 0.75), (32, 40, 0.77), (32, 42, 0.80), (32, 66, 0.79),
        (34, 40, 0.74), (34, 42, 0.76), (34, 66, 0.77), (32, 92, 0.76),
        (31, 41, 0.70), (32, 39, 0.74), (32, 41, 0.73),
        (8, 28, 0.81), (8, 92, 0.82), (8, 66, 0.75), (8, 32, 0.76),
        (7, 28, 0.76), (7, 92, 0.78), (7, 32, 0.74), (7, 14, 0.72),
        (5, 92, 0.76), (5, 90, 0.73), (5, 14, 0.73), (5, 41, 0.72),
        (5, 39, 0.71), (7, 42, 0.71), (8, 14, 0.72), (8, 26, 0.73),
        (3, 92, 0.68), (5, 28, 0.71),
    ]
    for u, v, w in end1_contacts:
        m.add(u, v, w, "core", "D1_End1_cap")

    # =========================================================================
    # 4. DOMAIN 2: HELIX-TO-SHEET PACKING (FACE B: Nalpha1, Nalpha2; FACE A: Nalpha3, Nalpha4)
    # =========================================================================
    # --- Nalpha1 (119-127, Face B) + loop (128P-129I-130L) ---
    nalpha1_sheet = [
        # Dead-center core ridge: 120F, 124I, 121I, 123Y
        (110, 124, 0.93), (124, 136, 0.92), (110, 120, 0.91), (121, 138, 0.91),
        (120, 190, 0.90), (123, 188, 0.90), (110, 123, 0.89), (124, 138, 0.87),
        (123, 190, 0.86), (121, 140, 0.85), (120, 188, 0.85), (112, 120, 0.85),
        (120, 138, 0.83), (112, 121, 0.83), (110, 121, 0.81), (121, 136, 0.80),
        (124, 188, 0.82), (115, 121, 0.79), (120, 140, 0.77), (112, 123, 0.78),
        (123, 186, 0.76), (123, 214, 0.72), (108, 124, 0.74), (112, 124, 0.77),
        (124, 134, 0.77), (110, 127, 0.76), (108, 127, 0.74), (127, 188, 0.75),
        (127, 136, 0.74),
        # Loop 129I, 130L at N-end of Face B
        (110, 129, 0.79), (129, 136, 0.81), (108, 129, 0.72), (129, 188, 0.72),
        (110, 130, 0.78), (130, 136, 0.80), (130, 162, 0.73), (129, 162, 0.71),
        # P-loop 115I, 117I <-> Nb2 C-end, Nb4 C-end, Nalpha1
        (115, 138, 0.82), (115, 140, 0.81), (115, 190, 0.83), (115, 124, 0.77),
        (117, 138, 0.80), (117, 140, 0.79), (117, 190, 0.82), (117, 123, 0.75),
        (117, 124, 0.78), (115, 191, 0.76), (117, 191, 0.77), (118, 190, 0.72),
    ]
    for u, v, w in nalpha1_sheet:
        m.add(u, v, w, "core", "D2_Nalpha1_FaceB")

    # --- Nalpha2 (146-158, Face B) ---
    nalpha2_sheet = [
        # Dead-center core ridge: 148Y, 152L, 155Y, 151L
        (136, 152, 0.93), (152, 164, 0.92), (138, 148, 0.92), (148, 166, 0.91),
        (134, 155, 0.91), (155, 162, 0.88), (136, 151, 0.90), (136, 155, 0.89),
        (152, 166, 0.89), (155, 164, 0.88), (138, 151, 0.88), (138, 152, 0.87),
        (149, 166, 0.87), (140, 148, 0.84), (136, 148, 0.83), (148, 164, 0.80),
        (149, 164, 0.83), (138, 149, 0.81), (140, 149, 0.78), (151, 164, 0.82),
        (151, 166, 0.81), (134, 151, 0.79), (140, 151, 0.75), (134, 152, 0.83),
        (152, 162, 0.81), (156, 162, 0.82), (156, 164, 0.80), (134, 156, 0.77),
        (138, 147, 0.81), (140, 147, 0.79), (147, 166, 0.74), (148, 168, 0.72),
    ]
    for u, v, w in nalpha2_sheet:
        m.add(u, v, w, "core", "D2_Nalpha2_FaceB")

    # --- Nalpha1 <-> Nalpha2 lateral helix-helix packing (Face B) ---
    nalpha1_nalpha2 = [
        (121, 151, 0.88), (124, 151, 0.88), (121, 148, 0.87), (121, 147, 0.86),
        (124, 155, 0.85), (124, 148, 0.83), (124, 152, 0.81), (121, 152, 0.79),
        (124, 147, 0.78), (120, 147, 0.75), (120, 148, 0.74),
        (129, 155, 0.83), (130, 155, 0.84), (129, 151, 0.78), (130, 152, 0.77),
        (129, 152, 0.76), (127, 155, 0.74), (122, 147, 0.71),
    ]
    for u, v, w in nalpha1_nalpha2:
        m.add(u, v, w, "core", "D2_Nalpha1_Nalpha2")
    # Surface polar/salt bridge between Nalpha1-Nb2 turn and Nalpha2 C-end
    m.add(131, 158, 0.82, "salt_bridge", "D2_Nalpha1loop_Nalpha2_SB")
    m.add(125, 154, 0.74, "surface_beta", "D2_Nalpha1_Nalpha2_pol")

    # --- Nalpha4 (193-207, Face A) ---
    nalpha4_sheet = [
        # Dead-center core ridge: 197M, 200L, 204I, 194I, 196M
        (189, 197, 0.93), (197, 215, 0.92), (189, 200, 0.92), (200, 213, 0.92),
        (204, 213, 0.91), (111, 200, 0.90), (200, 215, 0.89), (111, 197, 0.89),
        (194, 215, 0.89), (189, 196, 0.88), (111, 196, 0.88), (109, 204, 0.88),
        (187, 200, 0.87), (187, 204, 0.87), (197, 213, 0.86), (109, 200, 0.85),
        (189, 204, 0.84), (187, 197, 0.83), (189, 194, 0.83), (201, 213, 0.84),
        (201, 215, 0.83), (194, 218, 0.81), (196, 215, 0.81), (191, 197, 0.80),
        (204, 215, 0.80), (189, 201, 0.78), (111, 204, 0.77), (187, 201, 0.76),
        (194, 213, 0.75), (197, 218, 0.74), (137, 196, 0.74),
        (111, 193, 0.74), (193, 215, 0.73), (193, 218, 0.76),
    ]
    for u, v, w in nalpha4_sheet:
        m.add(u, v, w, "core", "D2_Nalpha4_FaceA")

    # --- Nalpha3 / Face A crossover (174Y-175L-176N-177F-178E-179Q-180K-181E-182V) ---
    # More variable than canonical helices; keep solidly in Tier 2/3 rather than Top 44!
    nalpha3_contacts = [
        (111, 177, 0.85), (137, 177, 0.84), (177, 189, 0.84), (109, 177, 0.83),
        (137, 175, 0.84), (167, 175, 0.83), (111, 175, 0.82), (177, 200, 0.84),
        (177, 196, 0.82), (167, 174, 0.82), (137, 174, 0.82), (109, 182, 0.83),
        (182, 204, 0.83), (182, 200, 0.82), (182, 189, 0.80), (177, 197, 0.80),
        (177, 204, 0.79), (177, 187, 0.80), (165, 175, 0.79), (165, 174, 0.78),
        (135, 177, 0.79), (135, 175, 0.77), (139, 174, 0.78), (139, 175, 0.77),
        (111, 174, 0.78), (175, 189, 0.79), (175, 196, 0.76), (175, 200, 0.76),
        (174, 196, 0.74), (111, 182, 0.79), (182, 213, 0.76), (135, 182, 0.73),
        (165, 177, 0.75), (175, 182, 0.76), (174, 182, 0.73),
    ]
    for u, v, w in nalpha3_contacts:
        m.add(u, v, w, "core", "D2_Nalpha3_FaceA")
    # Surface polar contacts around Nalpha3/Nalpha4/Nb4-N-end
    m.add(184, 205, 0.72, "salt_bridge", "D2_Nb4N_Nalpha4_SB")
    m.add(185, 207, 0.71, "surface_beta", "D2_Nb4N_Nalpha4_pol")
    m.add(178, 198, 0.70, "salt_bridge", "D2_Nalpha3_Nalpha4_SB")

    # =========================================================================
    # 5. INTER-DOMAIN HINGE LINKER (94-107) & ACTIVE-SITE CLEFT (FAD-NAD INTERFACE)
    # =========================================================================
    hinge_contacts = [
        (90, 99, 0.76), (92, 99, 0.79), (92, 100, 0.80), (90, 100, 0.74),
        (92, 101, 0.75), (41, 96, 0.76), (39, 96, 0.75), (42, 96, 0.73),
        (11, 99, 0.74), (11, 100, 0.75), (14, 99, 0.73), (14, 100, 0.72),
        (5, 96, 0.72), (7, 96, 0.73), (8, 99, 0.74), (8, 100, 0.74),
        (41, 99, 0.73), (39, 99, 0.72), (40, 96, 0.72),
        (99, 109, 0.76), (99, 110, 0.79), (100, 109, 0.78), (100, 110, 0.80),
        (101, 109, 0.76), (101, 110, 0.78), (96, 110, 0.75), (96, 109, 0.73),
        (100, 188, 0.75), (101, 188, 0.74), (99, 188, 0.73), (100, 186, 0.71),
        (100, 123, 0.72), (100, 127, 0.70), (101, 123, 0.71),
        (96, 108, 0.70), (99, 111, 0.73), (100, 111, 0.74),
    ]
    for u, v, w in hinge_contacts:
        m.add(u, v, w, "cleft", "Hinge_linker")

    cleft_contacts = [
        (193, 218, 0.79), (194, 218, 0.80), (196, 218, 0.77), (191, 220, 0.74),
        (194, 220, 0.75), (196, 220, 0.74), (197, 220, 0.72), (189, 218, 0.75),
        (115, 218, 0.73), (117, 218, 0.74), (119, 218, 0.72), (120, 218, 0.71),
        (56, 218, 0.74), (58, 218, 0.75), (56, 220, 0.73), (58, 220, 0.72),
        (58, 117, 0.75), (58, 118, 0.74), (58, 119, 0.73), (58, 115, 0.73),
        (56, 117, 0.73), (56, 119, 0.72), (56, 120, 0.72), (56, 191, 0.73),
        (58, 191, 0.74), (58, 193, 0.72), (58, 194, 0.72), (56, 194, 0.71),
        (59, 191, 0.70), (57, 191, 0.69), (66, 117, 0.72), (66, 120, 0.71),
        (67, 119, 0.71), (67, 120, 0.72), (67, 117, 0.71), (68, 117, 0.70),
        (115, 193, 0.76), (117, 193, 0.78), (117, 194, 0.77), (118, 193, 0.74),
        (118, 191, 0.76), (119, 191, 0.74), (119, 194, 0.75), (120, 191, 0.75),
        (115, 196, 0.73), (117, 196, 0.74), (119, 196, 0.72),
        (204, 214, 0.75), (200, 214, 0.72), (188, 204, 0.74), (203, 213, 0.70),
        (207, 213, 0.71), (186, 204, 0.72), (185, 204, 0.70),
        (134, 160, 0.71), (155, 161, 0.70), (132, 162, 0.70), (130, 164, 0.72),
        (129, 164, 0.71), (130, 156, 0.72), (129, 156, 0.71),
        (140, 167, 0.72), (140, 166, 0.74), (141, 166, 0.69),
        (147, 168, 0.68), (148, 167, 0.70), (138, 167, 0.71),
    ]
    for u, v, w in cleft_contacts:
        m.add(u, v, w, "cleft", "ActiveSite_and_Loops")

    return m


def main():
    m = build_model()
    ranked = sorted(m.scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))

    if len(ranked) < N_PAIRS:
        raise RuntimeError(f"Only generated {len(ranked)} pairs; need at least {N_PAIRS}.")

    top = ranked[:N_PAIRS]

    max_s = top[0][1]
    min_s = top[-1][1]

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_7469ad_contacts.txt")

    with open(out_path, "w") as f:
        for (i, j), s in top:
            norm = 0.10 + 0.89 * (s - min_s) / (max_s - min_s) if max_s > min_s else 0.50
            f.write(f"{i} {j} {norm:.4f}\n")

    print(f"Wrote {len(top)} contacts to {out_path} (total candidates generated: {len(ranked)})")

    l5 = top[: L // 5]
    l2 = top[: L // 2]
    l1 = top[: L]
    for label, subset in [("Top L/5 (44)", l5), ("Top L/2 (110)", l2), ("Top L (221)", l1), ("All 420", top)]:
        lr = sum(1 for (i, j), _ in subset if j - i >= 24)
        pol = sum(
            1
            for (i, j), _ in subset
            if (aa(i) in POLAR or aa(j) in POLAR) and not (aa(i) in HYDROPHOBIC and aa(j) in HYDROPHOBIC)
        )
        d1 = sum(1 for (i, j), _ in subset if j <= 107)
        d2 = sum(1 for (i, j), _ in subset if i >= 108)
        inter = len(subset) - d1 - d2
        print(
            f"  {label:14s}: long-range(|i-j|>=24)={lr:3d} ({100*lr/len(subset):4.1f}%), "
            f"polar/charged={pol:3d} ({100*pol/len(subset):4.1f}%), "
            f"D1={d1:3d}, D2={d2:3d}, Inter={inter:3d}"
        )

    print("\n--- TOP 110 PREDICTED CONTACTS ---")
    for rank, ((i, j), s) in enumerate(top[:110], 1):
        norm = 0.10 + 0.89 * (s - min_s) / (max_s - min_s)
        rtag = ",".join(m.reasons[(i, j)])
        print(f"{rank:3d}. {i:3d}{aa(i)} - {j:3d}{aa(j)}  (sep={j-i:3d})  score={norm:.4f}  [{rtag}]")


if __name__ == "__main__":
    main()
