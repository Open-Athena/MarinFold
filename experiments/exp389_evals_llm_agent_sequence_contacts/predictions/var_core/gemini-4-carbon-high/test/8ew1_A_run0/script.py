#!/usr/bin/env python3
"""
De novo sequence-only side-chain contact prediction for protein_4da4f5.

Approach:
1. Identify unstructured N-terminal His6 expression tag (1-12: MGSSHHHHHHGS).
2. Map secondary structure elements and burial/solvent periodicity from sequence
   hydrophobicity, amphipathic moments (beta period 2 vs alpha period 3.6), and
   Pro/Gly/Asn/Asp turn boundaries:
   - N-terminal helical cap: beta1 (36-40), alpha1 (41-58), loop (59-69), alpha2 (70-81)
   - Sheet 1 (5-stranded antiparallel Greek-key sheet):
     beta3 (100-108) <-> beta4 (112-123) <-> beta5 (129-136) <-> beta6 (142-150) <-> beta2 (83-90)
   - Four-cysteine metal/disulfide knuckle at the Sheet 1 / Sheet 2 end:
     EDGCC (C83, C84) + ICENCPG (C149, C152)
   - Sheet 2 (6-stranded antiparallel sheet with edge Pro185/Pro191 negative design):
     beta8 (180-195) <-> beta9 (198-206) <-> beta10 (209-214) [excursion beta11 217-220 +
     alpha3 221-229] <-> beta12 (231-236) <-> beta13 (256-266) <-> beta7 (164-171)
3. Score candidate contacts across:
   - Cofactor/disulfide Cys4 cluster (C83, C84, C149, C152)
   - Same-face (core-core and solvent salt-bridge / polar / cation-pi) beta-ladders
   - Antiparallel alpha1-alpha2 helical cap packing and inter-helical salt bridges
   - Face-to-face inter-sheet hydrophobic core packing across the beta-sandwich
   - Active-cleft bridges, loop/flap hydrophobic anchors, and barrel-seam hedges
4. Apply per-residue contact-capacity soft regularization to enforce realistic
   side-chain coordination numbers and output the top 507 pairs.
"""

import math
import os
from collections import Counter, defaultdict

PROTEIN_ID = "protein_4da4f5"
SEQ = (
    "MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPN"
    "NPKWKGRQPTFFAKENTTFEDGCCVMRTYKPEAGSLPEGYTHTAGFLVSKELFLYGYFEA"
    "RLRPNDSPWVFGFWMSNNERNWWTLIDICENCPGNPANRHDLNSNVHVFKAPADKGDIKK"
    "HINFPAKYYIPFELQKDFHVWGLDWSKEYIRLYIDGVLYREIENKYWHQPLRINLNNESN"
    "KWFGALPDDNNMDSEYLIDYVRVWYKK"
)
L = len(SEQ)
N_PAIRS = 507

# Empirical pyconfind side-chain contact propensity by amino-acid type
SC_PROP = {
    "G": 0.00,  # No side chain
    "A": 0.26,
    "S": 0.32,
    "P": 0.30,
    "T": 0.42,
    "N": 0.62,
    "D": 0.76,
    "Q": 0.76,
    "C": 0.82,
    "E": 0.82,
    "H": 0.82,
    "K": 0.84,
    "V": 0.86,
    "R": 0.94,
    "M": 0.93,
    "I": 0.96,
    "L": 0.97,
    "Y": 0.98,
    "F": 1.00,
    "W": 1.03,
}

# Soft degree budget per residue (prevents hub over-saturation)
DEG_BUDGET = {
    "G": 0.0,
    "A": 1.4,
    "S": 1.5,
    "P": 1.3,
    "T": 1.8,
    "N": 2.3,
    "D": 2.6,
    "Q": 2.6,
    "E": 2.8,
    "K": 2.8,
    "H": 3.0,
    "C": 3.4,
    "V": 3.6,
    "R": 3.6,
    "M": 4.0,
    "I": 4.5,
    "L": 4.6,
    "Y": 4.6,
    "F": 4.8,
    "W": 5.0,
}

HYDRO = set("FWYLIMVC")
AROM = set("FWY")
POS = set("KRH")
NEG = set("DE")


def aa(pos: int) -> str:
    return SEQ[pos - 1]


def pair_chem_score(i: int, j: int, mode: str = "core") -> float:
    """Side-chain chemical and steric compatibility weight."""
    a, b = aa(i), aa(j)
    if a == "G" or b == "G":
        return 0.0
    base = math.sqrt(SC_PROP[a] * SC_PROP[b])

    if mode == "cys":
        return 1.32

    if mode == "core":
        if a in HYDRO and b in HYDRO:
            mult = 1.15
            if (a in AROM) ^ (b in AROM):
                mult += 0.05  # Aromatic-aliphatic core interdigitation
            elif a in AROM and b in AROM:
                mult += 0.02
            return base * mult
        if (a in HYDRO and b in "YTHA") or (b in HYDRO and a in "YTHA"):
            return base * 0.88
        if (a in HYDRO and b in "KRDE") or (b in HYDRO and a in "KRDE"):
            return base * 0.30
        return base * 0.68

    if mode == "polar_ladder":
        # Salt bridge across beta-ladder or alpha-hairpin
        if (a in "KR" and b in "DE") or (b in "KR" and a in "DE"):
            return base * 1.30
        if (a == "H" and b in "DE") or (b == "H" and a in "DE"):
            return base * 1.18
        # Cation-pi across beta-ladder
        if (a in "KR" and b in AROM) or (b in "KR" and a in AROM):
            return base * 1.14
        # Repulsive like charges
        if (a in "KR" and b in "KR") or (a in "DE" and b in "DE"):
            return base * 0.22
        # Cleft aromatic pair (W-W, Y-W, Y-Y)
        if a in AROM and b in AROM:
            return base * 1.08
        # Polar H-bonding side chains straight across ladder
        if a in "WYHQNERTKSD" and b in "WYHQNERTKSD":
            return base * 0.98
        return base * 0.58

    return base


def build_topology():
    """
    Assign sheet membership, axial coordinate z (0 at Cys-knuckle end, ~7.5 at opposite end),
    lateral strand index x, and side-chain face (+1 = sandwich core, -1 = solvent/cleft).
    """
    sheet = {}
    z_pos = {}
    x_pos = {}
    face = {}

    # --- Sheet 1: 5-stranded antiparallel Greek-key sheet ---
    # beta3 (100-108): z = 0 -> 8, EVEN = core (+1), ODD = solvent (-1)
    for i in range(100, 109):
        sheet[i] = 1
        x_pos[i] = 0.0
        z_pos[i] = float(i - 100)
        face[i] = +1 if (i % 2 == 0) else -1

    # beta4 (112-123): antiparallel to beta3 (K=220), EVEN = core (+1), ODD = solvent (-1)
    for i in range(112, 124):
        sheet[i] = 1
        x_pos[i] = 1.0
        z_pos[i] = float(120 - i)
        face[i] = +1 if (i % 2 == 0) else -1

    # beta5 (129-136): antiparallel to beta4 (K=251), ODD = core (+1), EVEN = cleft (-1)
    for i in range(129, 137):
        sheet[i] = 1
        x_pos[i] = 2.0
        z_pos[i] = float(i) - 130.5
        face[i] = +1 if (i % 2 == 1) else -1

    # beta6 (142-150): antiparallel to beta5 (K=279), EVEN = core (+1), ODD = cleft/Cys (-1)
    for i in range(142, 151):
        sheet[i] = 1
        x_pos[i] = 3.0
        z_pos[i] = 148.5 - float(i)
        face[i] = 0 if i == 149 else (+1 if (i % 2 == 0) else -1)

    # beta2 (83-90): antiparallel to beta6 (K=234), pinned at z~0 by C83-C84 / C149-C152
    for i in range(83, 91):
        sheet[i] = 1
        x_pos[i] = 4.0
        z_pos[i] = float(i) - 85.5
        if i in (83, 84):
            face[i] = 0
        elif i == 85:
            face[i] = +1
        else:
            face[i] = +1 if (i % 2 == 0) else -1

    # --- Sheet 2: 6-stranded antiparallel sheet folded over spine at x ~ 4 ---
    # beta7 (164-171): z = -1 -> +6
    for i in range(164, 172):
        sheet[i] = 2
        x_pos[i] = 4.1
        z_pos[i] = float(i - 165)
        face[i] = +1 if i in (166, 168, 169, 171) else -1

    # beta13 (256-266): antiparallel to beta7 (K=429) and beta12 (K=496/491), bulge at 260Y-261V
    b13_z = {
        266: -0.8, 265: 0.0, 264: 0.7, 263: 1.2, 262: 2.1,
        261: 3.0, 260: 3.7, 259: 4.8, 258: 5.8, 257: 6.6, 256: 7.4,
    }
    for i, zz in b13_z.items():
        sheet[i] = 2
        x_pos[i] = 3.4
        z_pos[i] = zz
        face[i] = +1 if i in (265, 263, 261, 260, 258, 257, 256) else -1

    # beta12 (231-236): ODD (231L, 233I, 235L) = core (+1), EVEN (232R, 234N, 236N) = solvent (-1)
    for i in range(231, 237):
        sheet[i] = 2
        x_pos[i] = 2.7
        z_pos[i] = float(i - 231) * 1.05 + 0.3
        face[i] = +1 if (i % 2 == 1) else -1

    # beta10 (209-214): EVEN (210I, 212L, 214I) = core (+1), ODD (209Y, 211R, 213Y) = solvent (-1)
    for i in range(209, 215):
        sheet[i] = 2
        x_pos[i] = 1.9
        z_pos[i] = float(214 - i) * 1.05 + 0.3
        face[i] = +1 if (i % 2 == 0) else -1

    # beta9 (198-206): ODD (201W, 203L, 205W) + 198F/200V = core (+1); EVEN (204D, 206S, 199H) = solvent (-1)
    for i in range(198, 207):
        sheet[i] = 2
        x_pos[i] = 1.0
        z_pos[i] = float(i - 201) * 1.05 + 0.3
        face[i] = +1 if i in (198, 200, 201, 203, 205) else -1

    # beta8 (180-195): edge strand (P185, P191 outward), EVEN = core (+1), ODD = solvent (-1)
    for i in range(186, 196):
        sheet[i] = 2
        x_pos[i] = 0.1
        z_pos[i] = float(194 - i) * 1.0 + 0.3
        face[i] = +1 if (i % 2 == 0) else -1
    for i in range(180, 186):
        sheet[i] = 2
        x_pos[i] = 0.3
        z_pos[i] = 7.4 + (185 - i) * 0.35
        face[i] = +1 if i in (182, 184) else -1

    return sheet, x_pos, z_pos, face


def generate_contacts():
    sheet, x_pos, z_pos, face = build_topology()
    scores = defaultdict(float)

    def add(i: int, j: int, val: float):
        if i > j:
            i, j = j, i
        # Exclude His-tag (1-12), short-range (<6), out-of-range, and Glycine
        if i < 13 or j > L or (j - i) < 6:
            return
        if aa(i) == "G" or aa(j) == "G":
            return
        if val <= 0.0:
            return
        prev = scores[(i, j)]
        if val > prev:
            scores[(i, j)] = val + 0.10 * prev
        else:
            scores[(i, j)] = prev + 0.10 * val

    def add_antiparallel_ladder(r1, r2, K: int, conf: float, diag_scale: float = 0.62):
        for i in r1:
            for delta, d_mult in ((0, 1.00), (-2, diag_scale), (+2, diag_scale)):
                if d_mult <= 0.0:
                    continue
                j = K - i + delta
                if j not in r2 or abs(j - i) < 6:
                    continue
                fi, fj = face.get(i, 0), face.get(j, 0)
                if fi * fj == -1:
                    continue  # Opposite faces of beta-sheet never touch
                if fi == +1 or fj == +1:
                    if delta != 0 and not (aa(i) in "FWYLIMV" and aa(j) in "FWYLIMV"):
                        continue
                    add(i, j, conf * d_mult * pair_chem_score(i, j, "core"))
                else:
                    # Solvent/cleft face: in-register touch, or close salt-bridge/aromatic diagonal
                    if delta != 0 and not (
                        (aa(i) in "KR" and aa(j) in "DE")
                        or (aa(j) in "KR" and aa(i) in "DE")
                        or (aa(i) in AROM and aa(j) in AROM)
                    ):
                        continue
                    sol_mult = 0.98 if delta == 0 else 0.50
                    add(i, j, conf * sol_mult * pair_chem_score(i, j, "polar_ladder"))

    # 1. Four-cysteine metal/disulfide cluster (EDGCC 83-84 + ICENCPG 149,152)
    for ci in (83, 84):
        for cj in (149, 152):
            w = 1.00 if (ci, cj) in ((83, 149), (84, 152)) else 0.97
            add(ci, cj, w * pair_chem_score(ci, cj, "cys"))

    # Knuckle pocket & flanking salt bridges / active cleft around Cys4
    cys_cleft_pairs = [
        (85, 149, 0.80, "core"),
        (83, 148, 0.76, "core"),
        (148, 162, 0.79, "core"),
        (85, 162, 0.72, "core"),
        (86, 162, 0.70, "core"),
        (149, 160, 0.74, "polar_ladder"),
        (152, 160, 0.72, "polar_ladder"),
        (84, 160, 0.68, "polar_ladder"),
        (150, 159, 0.76, "polar_ladder"),
        (80, 159, 0.72, "polar_ladder"),
        (81, 159, 0.71, "polar_ladder"),
        (87, 161, 0.73, "polar_ladder"),
        (87, 150, 0.70, "polar_ladder"),
        (160, 167, 0.66, "polar_ladder"),
        (162, 168, 0.66, "core"),
    ]
    for i, j, w, mode in cys_cleft_pairs:
        add(i, j, w * pair_chem_score(i, j, mode))

    # 2. Short-turn consecutive antiparallel beta-hairpins
    add_antiparallel_ladder(range(198, 207), range(209, 215), 415, 0.93)  # beta9-beta10 (turn KE)
    add_antiparallel_ladder(range(186, 196), range(198, 207), 395, 0.90)  # beta8-beta9 (turn KD)
    add_antiparallel_ladder(range(100, 109), range(112, 124), 220, 0.89)  # beta3-beta4 (turn SKE)
    add_antiparallel_ladder(range(112, 124), range(129, 137), 251, 0.90)  # beta4-beta5 (turn PNDSP)
    add_antiparallel_ladder(range(129, 137), range(142, 151), 279, 0.89)  # beta5-beta6 (turn NERN)

    # Local turn-adjacent / minor-register-hedge pairs on hairpins
    local_hairpin_extras = [
        (193, 199, 0.80, "polar_ladder"),
        (194, 198, 0.78, "core"),
        (192, 200, 0.76, "core"),
        (187, 204, 0.78, "polar_ladder"),
        (187, 205, 0.70, "polar_ladder"),
        (188, 204, 0.68, "polar_ladder"),
        (102, 119, 0.78, "polar_ladder"),
        (98, 121, 0.74, "polar_ladder"),
        (98, 123, 0.68, "polar_ladder"),
        (100, 122, 0.80, "core"),
        (100, 121, 0.72, "polar_ladder"),
        (107, 113, 0.78, "core"),
        (123, 129, 0.78, "polar_ladder"),
        (134, 143, 0.84, "polar_ladder"),
        (135, 142, 0.80, "core"),
        (135, 143, 0.72, "core"),
        # beta10 (209-214) <-> beta11/alpha3 excursion (217-229)
        (212, 219, 0.84, "core"),
        (213, 219, 0.82, "polar_ladder"),
        (212, 218, 0.82, "core"),
        (211, 221, 0.88, "polar_ladder"),
        (210, 222, 0.82, "core"),
        (212, 227, 0.76, "core"),
        (210, 226, 0.73, "core"),
        (209, 226, 0.72, "polar_ladder"),
        (218, 227, 0.70, "core"),
        (219, 227, 0.68, "core"),
        (227, 233, 0.75, "core"),
        (226, 235, 0.70, "core"),
        (221, 232, 0.72, "polar_ladder"),
        (223, 232, 0.66, "polar_ladder"),
    ]
    for i, j, w, mode in local_hairpin_extras:
        add(i, j, w * pair_chem_score(i, j, mode))

    # 3. Long-range (|j - i| >= 24) in-sheet antiparallel beta-ladders
    add_antiparallel_ladder(range(83, 91), range(142, 151), 234, 0.90)    # beta2-beta6 (Sheet 1)
    add(85, 148, 0.88 * pair_chem_score(85, 148, "core"))
    add(85, 146, 0.79 * pair_chem_score(85, 146, "core"))
    add(89, 143, 0.83 * pair_chem_score(89, 143, "polar_ladder"))
    add(90, 144, 0.68 * pair_chem_score(90, 144, "polar_ladder"))
    add(90, 139, 0.70 * pair_chem_score(90, 139, "polar_ladder"))

    add_antiparallel_ladder(range(231, 237), range(260, 267), 496, 0.88)  # beta12-beta13 post-bulge
    add_antiparallel_ladder(range(231, 237), range(256, 261), 491, 0.86)  # beta12-beta13 pre-bulge
    add_antiparallel_ladder(range(164, 172), range(256, 267), 429, 0.88)  # beta7-beta13
    add(169, 260, 0.84 * pair_chem_score(169, 260, "core"))
    add(167, 259, 0.78 * pair_chem_score(167, 259, "polar_ladder"))
    add(168, 258, 0.78 * pair_chem_score(168, 258, "core"))
    add(169, 257, 0.75 * pair_chem_score(169, 257, "core"))

    add_antiparallel_ladder(range(209, 215), range(231, 237), 445, 0.86)  # beta10-beta12

    # 4. N-terminal helical hairpin (beta1 36-40 + alpha1 41-58 + loop 59-69 <-> alpha2 70-81)
    #    and packing onto the beta-sandwich spine
    ncap_contacts = [
        (58, 71, 0.86, "core"),
        (57, 71, 0.84, "core"),
        (58, 72, 0.85, "core"),
        (52, 72, 0.83, "core"),
        (52, 71, 0.75, "core"),
        (47, 79, 0.85, "core"),
        (47, 72, 0.77, "core"),
        (37, 79, 0.84, "core"),
        (39, 79, 0.82, "core"),
        (38, 79, 0.75, "core"),
        (43, 77, 0.62, "core"),
        (52, 79, 0.70, "core"),
        (64, 71, 0.77, "core"),
        (57, 64, 0.76, "core"),
        (58, 64, 0.73, "core"),
        (37, 47, 0.73, "core"),
        (39, 47, 0.71, "core"),
        # Inter-helical salt bridges across antiparallel alpha1-alpha2
        (56, 75, 0.86, "polar_ladder"),
        (55, 74, 0.85, "polar_ladder"),
        (41, 80, 0.79, "polar_ladder"),
        (42, 81, 0.78, "polar_ladder"),
        (54, 74, 0.70, "polar_ladder"),
        (48, 75, 0.68, "polar_ladder"),
        (45, 74, 0.64, "polar_ladder"),
        (46, 78, 0.60, "polar_ladder"),
        (50, 75, 0.66, "polar_ladder"),
        (56, 68, 0.60, "polar_ladder"),
        (63, 75, 0.62, "polar_ladder"),
        (65, 92, 0.65, "polar_ladder"),
        (67, 98, 0.66, "polar_ladder"),
        # N-cap to beta-sandwich spine / Sheet 1 interface
        (79, 85, 0.80, "core"),
        (79, 86, 0.79, "core"),
        (72, 86, 0.74, "core"),
        (71, 89, 0.70, "polar_ladder"),
        (72, 96, 0.75, "core"),
        (71, 96, 0.73, "core"),
        (52, 96, 0.71, "core"),
        (58, 96, 0.68, "core"),
        (58, 108, 0.72, "core"),
        (57, 108, 0.68, "core"),
        (71, 106, 0.73, "core"),
        (72, 106, 0.71, "core"),
        (37, 85, 0.76, "core"),
        (39, 86, 0.74, "core"),
        (38, 85, 0.70, "core"),
        (37, 100, 0.73, "core"),
        (79, 100, 0.74, "core"),
        (79, 166, 0.72, "core"),
        (72, 168, 0.70, "core"),
        (71, 169, 0.71, "core"),
        (75, 87, 0.68, "polar_ladder"),
        (74, 92, 0.64, "polar_ladder"),
    ]
    for i, j, w, mode in ncap_contacts:
        add(i, j, w * pair_chem_score(i, j, mode))

    # 5. Inter-sheet Beta-Sandwich Core Packing (Sheet 1 core +1 <-> Sheet 2 core +1)
    s1_core = [i for i, s in sheet.items() if s == 1 and face.get(i) == +1]
    s2_core = [i for i, s in sheet.items() if s == 2 and face.get(i) == +1]

    for i in s1_core:
        for j in s2_core:
            dz = abs(z_pos[i] - z_pos[j])
            dx = abs(x_pos[i] - x_pos[j])
            # Allow both primary register (dz <= 2.2, dx <= 1.4) and broader core/shift neighborhood
            if dz <= 3.8 and dx <= 2.5:
                geom = math.exp(-0.19 * (dz * dz) - 0.28 * (dx * dx))
                central = (
                    1.05
                    if (0.8 <= x_pos[i] <= 3.5 and 0.8 <= x_pos[j] <= 3.6 and -0.5 <= z_pos[i] <= 6.0)
                    else 0.94
                )
                sc = 0.84 * central * geom * pair_chem_score(i, j, "core")
                if sc >= 0.20:
                    add(i, j, sc)

    # 6. Spine seam (beta6-beta7), alternative barrel-closure seam (beta3-beta13 / beta2-beta3),
    #    cleft polar network, opposite-end flap (237-255), and N-strap anchors (13-35)
    add_antiparallel_ladder(range(142, 151), range(164, 172), 314, 0.80, diag_scale=0.45)
    # Alternative barrel seam hedges (beta3 <-> beta13, beta8 <-> beta12)
    add_antiparallel_ladder(range(100, 109), range(256, 266), 364, 0.68, diag_scale=0.35)
    add_antiparallel_ladder(range(189, 196), range(231, 237), 425, 0.66, diag_scale=0.0)

    extra_tertiary_and_polar = [
        # Cleft polar & aromatic network across sheets / loops (|j-i| >= 24 emphasized)
        (87, 167, 0.68, "polar_ladder"),
        (121, 147, 0.72, "polar_ladder"),
        (123, 147, 0.70, "polar_ladder"),
        (119, 140, 0.68, "polar_ladder"),
        (119, 211, 0.66, "polar_ladder"),
        (121, 204, 0.68, "polar_ladder"),
        (123, 204, 0.65, "polar_ladder"),
        (117, 213, 0.66, "polar_ladder"),
        (134, 211, 0.67, "polar_ladder"),
        (134, 232, 0.66, "polar_ladder"),
        (143, 262, 0.65, "polar_ladder"),
        (147, 262, 0.68, "polar_ladder"),
        (87, 259, 0.64, "polar_ladder"),
        (89, 134, 0.73, "polar_ladder"),
        (89, 264, 0.67, "polar_ladder"),
        (160, 265, 0.64, "polar_ladder"),
        (161, 262, 0.66, "polar_ladder"),
        (161, 266, 0.62, "polar_ladder"),
        (199, 228, 0.65, "polar_ladder"),
        (195, 228, 0.63, "polar_ladder"),
        (196, 228, 0.62, "polar_ladder"),
        (204, 232, 0.67, "polar_ladder"),
        (225, 238, 0.62, "polar_ladder"),
        (220, 238, 0.60, "polar_ladder"),
        (170, 248, 0.50, "polar_ladder"),
        (175, 253, 0.50, "polar_ladder"),
        (174, 180, 0.42, "polar_ladder"),
        (170, 177, 0.42, "polar_ladder"),
        (241, 248, 0.42, "polar_ladder"),
        (241, 249, 0.40, "polar_ladder"),
        (255, 262, 0.44, "polar_ladder"),
        (253, 266, 0.42, "polar_ladder"),
        (248, 262, 0.46, "polar_ladder"),
        # Opposite-end flap (242W, 243F, 246L, 252M) & loop anchors (96L, 178I, 182I, 184F)
        (184, 205, 0.72, "core"),
        (182, 205, 0.70, "core"),
        (184, 203, 0.66, "core"),
        (182, 210, 0.66, "core"),
        (184, 190, 0.52, "core"),
        (178, 184, 0.54, "core"),
        (169, 178, 0.56, "core"),
        (178, 258, 0.68, "core"),
        (178, 256, 0.64, "core"),
        (235, 242, 0.58, "core"),
        (235, 243, 0.56, "core"),
        (242, 258, 0.64, "core"),
        (243, 258, 0.64, "core"),
        (243, 256, 0.62, "core"),
        (246, 256, 0.60, "core"),
        (246, 258, 0.58, "core"),
        (242, 256, 0.58, "core"),
        (242, 261, 0.56, "core"),
        (246, 252, 0.44, "core"),
        (252, 258, 0.46, "core"),
        (135, 242, 0.72, "core"),
        (142, 242, 0.70, "core"),
        (142, 243, 0.71, "core"),
        (135, 243, 0.68, "core"),
        (112, 205, 0.72, "core"),
        (108, 184, 0.68, "core"),
        (108, 182, 0.66, "core"),
        (106, 184, 0.67, "core"),
        (96, 106, 0.74, "core"),
        (96, 114, 0.72, "core"),
        (96, 133, 0.68, "core"),
        (96, 146, 0.66, "core"),
        # Intra-sheet second-neighbor core arches across curved beta-sandwich (weak tail)
        (106, 133, 0.56, "core"),
        (102, 131, 0.52, "core"),
        (100, 129, 0.56, "core"),
        (118, 146, 0.58, "core"),
        (122, 148, 0.58, "core"),
        (114, 142, 0.55, "core"),
        (131, 86, 0.58, "core"),
        (133, 85, 0.55, "core"),
        (192, 212, 0.58, "core"),
        (194, 214, 0.58, "core"),
        (190, 210, 0.57, "core"),
        (201, 231, 0.58, "core"),
        (203, 233, 0.58, "core"),
        (205, 235, 0.57, "core"),
        (214, 265, 0.58, "core"),
        (212, 263, 0.58, "core"),
        (210, 261, 0.57, "core"),
        (210, 258, 0.55, "core"),
        (231, 166, 0.56, "core"),
        (233, 168, 0.56, "core"),
        (235, 169, 0.55, "core"),
        # Peripheral N-terminal strap (13-35) anchors onto N-cap (lowest confidence tail)
        (15, 37, 0.36, "core"),
        (15, 39, 0.34, "core"),
        (13, 38, 0.33, "core"),
        (13, 39, 0.32, "core"),
        (22, 39, 0.34, "core"),
        (22, 47, 0.34, "core"),
        (26, 37, 0.35, "core"),
        (26, 47, 0.34, "core"),
        (26, 57, 0.34, "core"),
        (28, 37, 0.35, "core"),
        (28, 47, 0.35, "core"),
        (28, 52, 0.33, "core"),
        (15, 79, 0.36, "core"),
        (26, 79, 0.35, "core"),
        (22, 72, 0.34, "core"),
        (28, 72, 0.34, "core"),
        (15, 85, 0.33, "core"),
        (21, 30, 0.30, "polar_ladder"),
        (20, 30, 0.29, "polar_ladder"),
        (25, 34, 0.29, "polar_ladder"),
        (14, 21, 0.28, "polar_ladder"),
        (21, 45, 0.32, "polar_ladder"),
        (20, 46, 0.31, "polar_ladder"),
        (32, 45, 0.30, "polar_ladder"),
        (34, 41, 0.29, "polar_ladder"),
        (30, 42, 0.29, "polar_ladder"),
    ]
    for i, j, w, mode in extra_tertiary_and_polar:
        add(i, j, w * pair_chem_score(i, j, mode))

    # Fallback broader tertiary background between structured buried/amphipathic residues
    # in case more than 507 candidates are needed for clean tail ranking
    buried_pool = [
        i for i in range(37, L + 1)
        if aa(i) in "FWYLIMVCHRKEDQ" and (face.get(i, 0) >= 0 or i in (47, 52, 57, 58, 64, 71, 72, 79, 96, 162, 178, 222, 226, 227, 242, 243, 246))
    ]
    for idx_a, i in enumerate(buried_pool):
        for j in buried_pool[idx_a + 1:]:
            if j - i < 24 or (i, j) in scores:
                continue
            zi = z_pos.get(i, 3.0)
            zj = z_pos.get(j, 3.0)
            if abs(zi - zj) <= 2.5:
                sc = 0.24 * math.exp(-0.20 * (zi - zj) ** 2) * pair_chem_score(i, j, "core")
                if sc >= 0.16:
                    add(i, j, sc)

    # Greedy degree-regularized selection of top N_PAIRS
    remaining = dict(scores)
    deg = Counter()
    selected = []

    while len(selected) < N_PAIRS and remaining:
        best_pair = None
        best_eff = -1.0
        for (i, j), raw_sc in remaining.items():
            bi, bj = DEG_BUDGET[aa(i)], DEG_BUDGET[aa(j)]
            pen_i = 1.0 / (1.0 + max(0.0, deg[i] - 0.72 * bi) * (0.16 / max(1.0, bi / 3.0)))
            pen_j = 1.0 / (1.0 + max(0.0, deg[j] - 0.72 * bj) * (0.16 / max(1.0, bj / 3.0)))
            eff = raw_sc * pen_i * pen_j
            if eff > best_eff or (eff == best_eff and (best_pair is None or (i, j) < best_pair)):
                best_eff = eff
                best_pair = (i, j)
        selected.append((best_pair[0], best_pair[1], best_eff))
        deg[best_pair[0]] += 1
        deg[best_pair[1]] += 1
        del remaining[best_pair]

    assert len(selected) == N_PAIRS, f"Expected {N_PAIRS} pairs, got {len(selected)}"

    # Rescale heuristic scores smoothly and strictly monotonically into [0.1000, 0.9900]
    max_s = selected[0][2]
    min_s = selected[-1][2]
    out = []
    prev_val = 1.0
    for rank_idx, (i, j, s) in enumerate(selected):
        norm = 0.12 + 0.87 * ((s - min_s) / (max_s - min_s + 1e-12))
        val = min(norm, prev_val - 0.0001)
        prev_val = val
        out.append((i, j, val))

    return out


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = generate_contacts()
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, j, sc in contacts:
            fh.write(f"{i} {j} {sc:.4f}\n")
    print(f"Wrote {len(contacts)} contacts to {out_path}")


if __name__ == "__main__":
    main()
