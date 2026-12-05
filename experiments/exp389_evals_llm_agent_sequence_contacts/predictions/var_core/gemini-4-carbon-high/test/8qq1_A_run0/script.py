#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_7469ad (L = 221, N = 420 pairs).

Approach:
1. Compute single-sequence burial propensities, side-chain contact capacity,
   beta-strand alternation (period 2), and alpha-helical amphipathic moments
   (100 deg/residue) directly from the sequence.
2. Recognise the conserved two-domain FNR/cb5R/flavohemoglobin-reductase fold
   from diagnostic sequence motifs:
   - NHDTR (18-22) and HPFSIS (54-59) flavin-binding motif -> N-terminal
     6-stranded antiparallel Greek-key beta-barrel (Domain 1, residues 1-103)
     with an N-terminal beta-hairpin lid (2-17) and barrel-capping helix Fa1
     (77-86).
   - VWIAGGIGITP (109-119) Rossmann pyrophosphate motif, VYMCGP (188-193)
     nicotinamide catalytic turn, and C-terminal flavin-stacking GWKFK (217-221)
     -> C-terminal 5-stranded parallel Rossmann NADH domain (Domain 2, 109-221)
     with strand order Nb3-Nb2-Nb1-Nb4-Nb5 sandwiched by helices Na1/Na2
     (Layer A) and Na3/Na4 (Layer B).
3. Score candidate pairs (1 <= i < j <= 221, j - i >= 6, excluding Gly) from:
   - Buried beta-ladder opposite pairs (Delta = 0) and barrel interior z-layers,
   - Amphipathic helix-to-sheet and inter-helical core packing,
   - Shared FAD/NADH cofactor-binding and catalytic active-site contacts,
   - Solvent-face cross-strand polar/salt-bridge pairs and helix-edge salt bridges,
   - Secondary same-face beta diagonals (Delta = +/-2) and interdomain cleft pairs.
4. Apply physical per-residue coordination saturation and output 420 pairs
   with heuristic rank scores (not calibrated probabilities).
"""

import math
import os
from collections import defaultdict

PROTEIN_ID = "protein_7469ad"
SEQ = (
    "QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFESAPHPFSISG"
    "GHGQTLYFTVKTSGDHTKNIYDNLQAGSKVTLDRAYGHMIIEEGRENQVWIAGGIGITPF"
    "ISYIREHPILDKQVHFYYSFRGDENAVYLDLLRNYAQKNPNFELHLIDSTKDGYLNFEQK"
    "EVPEHATVYMCGPISMMKALAKQIKKQNPKTELIYEGWKFK"
)
N_RETURN = 420


# ---------------------------------------------------------------------------
# 1. Single-sequence amino-acid scales & periodicity helpers
# ---------------------------------------------------------------------------

BURIAL_SCALE = {
    "F": 1.00, "I": 1.00, "L": 0.95, "V": 0.90, "W": 0.90, "M": 0.85,
    "C": 0.80, "Y": 0.75, "A": 0.45, "T": 0.20, "H": 0.25, "S": 0.10,
    "G": 0.00, "P": -0.10, "Q": -0.50, "N": -0.55, "E": -0.70,
    "D": -0.75, "K": -0.85, "R": -0.80,
}

# Relative side-chain contact capacity (pyconfind: Gly=0; Ala/Ser/Thr=few; large=most)
SC_SIZE = {
    "G": 0.00,
    "A": 0.36, "S": 0.40, "T": 0.48, "P": 0.45,
    "C": 0.74, "D": 0.68, "N": 0.66, "V": 0.85,
    "H": 0.86, "E": 0.84, "Q": 0.82, "K": 0.86, "R": 0.92,
    "M": 0.93, "L": 0.95, "I": 0.95, "Y": 0.98, "F": 1.00, "W": 1.02,
}

# Physical side-chain coordination limit before strong saturation penalty
MAX_DEGREE = {
    "G": 0,
    "A": 2, "S": 2, "T": 3, "P": 2,
    "D": 3, "N": 3, "E": 3, "Q": 3, "K": 3, "R": 4,
    "C": 4, "H": 4, "V": 5,
    "M": 5, "L": 6, "I": 6, "Y": 6, "F": 6, "W": 6,
}

HYDROPHOBIC = set("FILVWYMC")
CORE_RING_OR_HYDRO = set("FILVWYMCH")
AROMATIC = set("FWYH")
STRICT_POS = set("KR")
NEG_CHARGED = set("DE")
POLAR = set("STNQHDEKR")


def compute_sequence_profiles(seq: str):
    """Compute local burial, beta-alternation moment, and alpha-helical moment."""
    n = len(seq)
    profiles = {}
    for idx in range(n):
        pos = idx + 1
        w_b = seq[max(0, idx - 3): min(n, idx + 4)]
        w_a = seq[max(0, idx - 4): min(n, idx + 5)]

        bx = sum(BURIAL_SCALE[c] * ((-1) ** k) for k, c in enumerate(w_b))
        mom_beta = abs(bx) / len(w_b)

        rad = math.radians(100.0)
        ax = sum(BURIAL_SCALE[c] * math.cos(k * rad) for k, c in enumerate(w_a))
        ay = sum(BURIAL_SCALE[c] * math.sin(k * rad) for k, c in enumerate(w_a))
        mom_alpha = math.hypot(ax, ay) / len(w_a)

        w5 = seq[max(0, idx - 2): min(n, idx + 3)]
        mean_burial = sum(BURIAL_SCALE[c] for c in w5) / len(w5)
        profiles[pos] = {
            "aa": seq[idx],
            "burial": BURIAL_SCALE[seq[idx]],
            "mean_burial": mean_burial,
            "mom_beta": mom_beta,
            "mom_alpha": mom_alpha,
        }
    return profiles


def pair_chem_factor(aa1: str, aa2: str, mode: str = "core") -> float:
    """Pairwise side-chain chemistry & size multiplier for pyconfind contacts."""
    if aa1 == "G" or aa2 == "G":
        return 0.0
    size_prod = math.sqrt(SC_SIZE[aa1] * SC_SIZE[aa2])

    is_sb = (
        (aa1 in STRICT_POS and aa2 in NEG_CHARGED)
        or (aa2 in STRICT_POS and aa1 in NEG_CHARGED)
    )
    is_his_sb = (
        (aa1 == "H" and aa2 in NEG_CHARGED)
        or (aa2 == "H" and aa1 in NEG_CHARGED)
    )
    strict_hydro = (aa1 in HYDROPHOBIC) and (aa2 in HYDROPHOBIC)
    his_arom = (
        (aa1 == "H" and aa2 in set("FWY"))
        or (aa2 == "H" and aa1 in set("FWY"))
    )
    his_arom_hydro = (
        (aa1 == "H" and aa2 in CORE_RING_OR_HYDRO)
        or (aa2 == "H" and aa1 in CORE_RING_OR_HYDRO)
    )
    both_apolar = (aa1 in CORE_RING_OR_HYDRO or aa1 == "A") and (
        aa2 in CORE_RING_OR_HYDRO or aa2 == "A"
    )
    same_charge = (
        (aa1 in STRICT_POS and aa2 in STRICT_POS)
        or (aa1 in NEG_CHARGED and aa2 in NEG_CHARGED)
    )

    if same_charge:
        return 0.15 * size_prod

    if mode == "core":
        if strict_hydro:
            arom_bonus = 1.04 if (aa1 in AROMATIC or aa2 in AROMATIC) else 1.00
            return 1.08 * size_prod * arom_bonus
        if his_arom_hydro:
            return 1.03 * size_prod
        if both_apolar:
            return 0.86 * size_prod
        if is_sb or is_his_sb:
            return 0.94 * size_prod
        if (aa1 in HYDROPHOBIC and aa2 in "TS") or (aa2 in HYDROPHOBIC and aa1 in "TS"):
            return 0.80 * size_prod
        return 0.62 * size_prod

    if mode == "surface_ladder":
        if is_sb:
            return 1.18 * size_prod
        if is_his_sb:
            return 1.10 * size_prod
        if (aa1 in AROMATIC and aa2 in AROMATIC) or his_arom:
            return 1.08 * size_prod
        if (aa1 in AROMATIC and aa2 in POLAR) or (aa2 in AROMATIC and aa1 in POLAR):
            return 0.98 * size_prod
        if strict_hydro:
            return 0.96 * size_prod
        if aa1 in POLAR and aa2 in POLAR:
            return 0.92 * size_prod
        return 0.72 * size_prod

    if mode == "salt_bridge":
        if is_sb:
            return 1.16 * size_prod
        if is_his_sb:
            return 1.04 * size_prod
        if aa1 in POLAR and aa2 in POLAR:
            return 0.82 * size_prod
        return 0.52 * size_prod

    if mode == "active_site":
        # Shared FAD/NADH cofactor pocket or catalytic triad
        return 1.06 * max(0.70, size_prod)

    return size_prod


def seq_sep_factor(sep: int, tag: str) -> float:
    """
    True pyconfind contact maps have ~75% long-range pairs (|j - i| >= 24).
    Short loop-bridging pairs (sep 6..10) have higher conformational variance
    unless locked in a tight beta-hairpin ladder.
    """
    if sep >= 24:
        return 1.06
    if sep >= 15:
        return 1.00
    if sep >= 10:
        return 0.96 if "ladder" in tag else 0.93
    # sep 6..9
    return 0.94 if "ladder" in tag else 0.86


# ---------------------------------------------------------------------------
# 2. Explicit topological contact generation
# ---------------------------------------------------------------------------

def build_candidates(seq: str):
    """
    Construct candidate side-chain contacts (i, j) -> (raw_score, category)
    from the two-domain FNR/cb5R/Hmp-reductase fold geometry.
    """
    profiles = compute_sequence_profiles(seq)
    best = {}  # (i, j) -> (score, tag)

    def add_pair(p1: int, p2: int, base_score: float, mode: str, tag: str):
        if p1 is None or p2 is None:
            return
        i, j = (p1, p2) if p1 < p2 else (p2, p1)
        sep = j - i
        if i < 1 or j > len(seq) or sep < 6:
            return
        aa1, aa2 = seq[i - 1], seq[j - 1]
        if aa1 == "G" or aa2 == "G":
            return
        chem = pair_chem_factor(aa1, aa2, mode=mode)
        if chem <= 0.0:
            return
        per_bonus = 1.0 + 0.03 * (
            profiles[i]["mom_beta"] + profiles[j]["mom_beta"]
            + profiles[i]["mom_alpha"] + profiles[j]["mom_alpha"]
        )
        sf = seq_sep_factor(sep, tag)
        score = base_score * chem * per_bonus * sf
        if (i, j) not in best or score > best[(i, j)][0]:
            best[(i, j)] = (score, tag)

    # =======================================================================
    # PART A: DOMAIN 1 (1-103) — 6-STRANDED GREEK-KEY FAD BARREL + N-CAP + Fa1
    # =======================================================================
    # Barrel cyclic strand order: Fb1(A_up) - Fb4(D_down) - Fb3(C_up) - Fb2(B_down) - Fb5(E_up) - Fb6(F_down)
    # Rows 0..7 run from TOP (FAD cleft) to BOTTOM (Fa1 helix cap).
    # Even rows (0, 2, 4, 6) = INWARD barrel core; Odd rows (1, 3, 5, 7) = OUTWARD face.
    barrel_cols = {
        "Fb1_A": [30, 29, 28, 27, 26, 25, 24, 23],
        "Fb4_D": [64, 65, 66, 67, 68, 69, 70, 71],
        "Fb3_C": [None, 57, 56, 54, 52, 50, 49, None],
        "Fb2_B": [38, 39, 40, 41, 42, 43, 44, 45],
        "Fb5_E": [None, 95, 94, 93, 92, 91, 90, 89],
        "Fb6_F": [None, 98, 99, 100, 101, 102, None, None],
    }

    adj_barrel_ladders = [
        ("Fb1_A", "Fb4_D", 1.02),  # Primary Greek-key antiparallel ladder
        ("Fb4_D", "Fb3_C", 0.98),  # Flavin hairpin ladder
        ("Fb3_C", "Fb2_B", 0.96),  # Tight QEG hairpin ladder
        ("Fb2_B", "Fb5_E", 0.99),  # Long-range barrel side ladder
        ("Fb5_E", "Fb6_F", 0.98),  # Tight YG hairpin ladder
        ("Fb6_F", "Fb1_A", 0.99),  # Long-range barrel closure ladder
    ]

    for s1, s2, w_lad in adj_barrel_ladders:
        col1, col2 = barrel_cols[s1], barrel_cols[s2]
        for r in range(8):
            p1, p2 = col1[r], col2[r]
            is_in = (r % 2 == 0)
            if is_in:
                add_pair(p1, p2, 10.10 * w_lad, "core", f"D1_ladder_IN_{s1}_{s2}")
            else:
                add_pair(p1, p2, 9.20 * w_lad, "surface_ladder", f"D1_ladder_OUT_{s1}_{s2}")

        # Same-face diagonal contacts (Delta = +/-2 on IN face only; never Delta = +/-1)
        for r1, r2 in [(2, 4), (4, 2), (4, 6), (6, 4), (0, 2), (2, 0)]:
            add_pair(col1[r1], col2[r2], 7.05 * w_lad, "core", f"D1_diag_IN_{s1}_{s2}")

        # Same-face diagonal salt-bridge on OUT face
        for r1, r2 in [(1, 3), (3, 1), (3, 5), (5, 3), (5, 7), (7, 5)]:
            p1, p2 = col1[r1], col2[r2]
            if p1 and p2:
                a1, a2 = seq[p1 - 1], seq[p2 - 1]
                if (a1 in STRICT_POS and a2 in NEG_CHARGED) or (a2 in STRICT_POS and a1 in NEG_CHARGED):
                    add_pair(p1, p2, 7.65 * w_lad, "salt_bridge", f"D1_diag_SB_{s1}_{s2}")

    # Specific bottom-rim barrel salt bridges (102E/103E with 89K and 22R)
    add_pair(89, 102, 9.15, "salt_bridge", "D1_ladder_OUT_89K_102E")
    add_pair(89, 103, 8.75, "salt_bridge", "D1_hairpin_SB_89K_103E")
    add_pair(22, 102, 8.45, "salt_bridge", "D1_barrel_base_SB_22R_102E")
    add_pair(22, 103, 8.20, "salt_bridge", "D1_barrel_base_SB_22R_103E")

    # Flattened 6-stranded barrel interior cross-core contacts (same z-layer IN residues)
    upper_core_pairs = [
        (66, 99, 8.75), (28, 56, 8.30), (58, 66, 8.85), (40, 56, 8.35),
        (28, 58, 7.50), (40, 66, 6.95), (56, 99, 7.25),
    ]
    for p1, p2, sc in upper_core_pairs:
        add_pair(p1, p2, sc, "core", "D1_barrel_upper_core")

    mid_core_pairs = [
        (42, 68, 9.10), (68, 92, 9.05), (68, 101, 8.75),
        (26, 92, 8.10), (42, 101, 7.80), (26, 42, 7.60),
    ]
    for p1, p2, sc in mid_core_pairs:
        add_pair(p1, p2, sc, "core", "D1_barrel_mid_core")

    lower_core_pairs = [
        (49, 70, 9.35), (49, 68, 8.45), (42, 49, 8.15),
        (44, 70, 8.05), (24, 49, 7.95), (49, 90, 7.85), (24, 90, 7.75),
        (90, 101, 8.65), (24, 101, 8.35),
    ]
    for p1, p2, sc in lower_core_pairs:
        add_pair(p1, p2, sc, "core", "D1_barrel_lower_core")

    # Barrel-capping helix Fa1 (77-86: TKNIYDNLQA; buried face: 80I, 81Y, 84L)
    fa1_contacts = [
        (70, 80, 9.35, "core"), (68, 80, 8.40, "core"), (24, 80, 8.55, "core"),
        (49, 80, 8.05, "core"), (44, 80, 7.50, "core"),
        (49, 81, 8.75, "core"), (70, 81, 8.40, "core"), (45, 81, 8.20, "core"),
        (44, 81, 7.90, "core"), (68, 81, 7.45, "core"),
        (84, 90, 9.25, "core"), (84, 101, 8.70, "core"), (24, 84, 8.55, "core"),
        (70, 84, 7.85, "core"), (26, 84, 7.35, "core"), (80, 90, 7.55, "core"),
        (71, 82, 8.05, "salt_bridge"),  # K71(+) - D82(-)
        (75, 89, 7.45, "salt_bridge"),  # D75(-) - K89(+)
    ]
    for p1, p2, sc, md in fa1_contacts:
        add_pair(p1, p2, sc, md, "D1_Fa1_cap")

    # N-terminal hairpin/lid (Fb0a: 2-8 KISFPYL <-> Fb0b: 11-17 ITHLKRL)
    # Intra-hairpin contacts are high confidence; outer-barrel docking (onto 39F, 41F,
    # 24I-28L, 32F-34Y) has slightly greater conformational variability than core barrel ladders.
    fb0_contacts = [
        (5, 14, 9.65, "core"), (3, 17, 9.10, "core"), (7, 14, 8.75, "core"),
        (5, 17, 7.95, "core"), (8, 14, 7.45, "core"), (3, 14, 7.25, "core"),
        (2, 17, 6.40, "surface_ladder"),
        # Lid-to-barrel contacts (ranked behind primary conserved barrel/Rossmann core)
        (17, 24, 8.35, "core"), (14, 26, 7.95, "core"), (11, 28, 7.85, "core"),
        (7, 39, 7.55, "core"), (5, 41, 7.60, "core"), (14, 41, 7.50, "core"),
        (11, 39, 7.45, "core"), (8, 39, 7.35, "core"), (3, 45, 7.35, "core"),
        (3, 41, 7.25, "core"), (8, 32, 7.45, "core"), (7, 34, 7.40, "core"),
        (11, 32, 7.25, "core"), (32, 39, 7.65, "core"), (34, 41, 7.35, "core"),
        (28, 34, 7.35, "core"), (17, 45, 7.35, "core"),
        (16, 23, 7.95, "salt_bridge"),  # R16(+) - E23(-)
        (15, 23, 7.75, "salt_bridge"),  # K15(+) - E23(-)
        (15, 47, 7.45, "salt_bridge"),  # K15(+) - E47(-)
        (2, 47, 7.20, "salt_bridge"),   # K2(+) - E47(-)
    ]
    for p1, p2, sc, md in fb0_contacts:
        add_pair(p1, p2, sc, md, "D1_Fb0_lid")

    # =======================================================================
    # PART B: DOMAIN 2 (109-221) — 5-STRANDED PARALLEL ROSSMANN NADH DOMAIN
    # =======================================================================
    # Parallel sheet order: Nb3 (162-168) - Nb2 (134-140) - Nb1 (109-114) - Nb4 (186-191) - Nb5 (211-216)
    # Even rows (0, 2, 4, 6) = Layer A (helices Na1, Na2)
    # Odd rows (1, 3, 5)     = Layer B (crossover Na3, helix Na4)
    rossmann_cols = {
        "Nb3": [162, 163, 164, 165, 166, 167, 168],
        "Nb2": [134, 135, 136, 137, 138, 139, 140],
        "Nb1": [109, 110, 111, 112, 113, 114, None],
        "Nb4": [186, 187, 188, 189, 190, 191, None],
        "Nb5": [211, 212, 213, 214, 215, 216, None],
    }

    rossmann_ladders = [
        ("Nb3", "Nb2", 1.01),
        ("Nb2", "Nb1", 1.02),
        ("Nb1", "Nb4", 1.01),
        ("Nb4", "Nb5", 1.00),
    ]

    for s1, s2, w_lad in rossmann_ladders:
        col1, col2 = rossmann_cols[s1], rossmann_cols[s2]
        for r in range(7):
            p1, p2 = col1[r], col2[r]
            if p1 is None or p2 is None:
                continue
            is_edge_polar = (
                (s1 == "Nb3" and r in (1, 5, 6))
                or (s2 == "Nb5" and r in (1, 5))
            )
            mode = "surface_ladder" if is_edge_polar else "core"
            base = (9.45 if is_edge_polar else 10.25) * w_lad
            add_pair(p1, p2, base, mode, f"D2_ross_ladder_{s1}_{s2}")

        # Same-face parallel beta diagonals (Delta = +/-2 on same layer; NEVER Delta = +/-1)
        for r1, r2 in [(0, 2), (2, 0), (2, 4), (4, 2), (1, 3), (3, 1), (3, 5), (5, 3), (4, 6)]:
            p1, p2 = col1[r1], col2[r2]
            if p1 and p2:
                add_pair(p1, p2, 7.25 * w_lad, "core", f"D2_ross_diag_{s1}_{s2}")

    # C-terminal strand-end salt bridges Nb2(141R)-Nb3(168D) and Nb2(143D)-Nb3(171K)
    add_pair(141, 168, 9.35, "salt_bridge", "D2_ross_ladder_SB_141R_168D")
    add_pair(143, 171, 7.95, "salt_bridge", "D2_ross_rim_SB_143D_171K")

    # Helix Na1 (118-130: TPFISYIREHPIL) packing on Layer A of Nb1, Nb2, and adjacent Nb4
    # (Note: Na1 sits in the Nb1-Nb2 groove and reaches Nb4, NOT outer strand Nb5!)
    na1_contacts = [
        (120, 138, 9.30, "core"), (120, 140, 8.55, "core"), (111, 120, 8.60, "core"),
        (121, 190, 8.95, "core"), (121, 188, 8.70, "core"), (120, 190, 8.05, "core"),
        (111, 124, 9.35, "core"), (124, 136, 9.30, "core"), (124, 188, 8.95, "core"),
        (123, 188, 8.35, "core"), (123, 190, 8.20, "core"), (111, 121, 7.80, "core"),
        (109, 130, 8.70, "core"), (109, 124, 8.05, "core"), (124, 134, 8.15, "core"),
        (127, 134, 7.65, "core"), (130, 186, 7.60, "core"), (124, 186, 7.45, "core"),
        (125, 143, 8.05, "salt_bridge"),  # R125(+) - D143(-)
        (125, 144, 7.75, "salt_bridge"),  # R125(+) - E144(-)
        (126, 141, 7.85, "salt_bridge"),  # E126(-) - R141(+)
    ]
    for p1, p2, sc, md in na1_contacts:
        add_pair(p1, p2, sc, md, "D2_Na1_pack")

    # Helix Na2 (145-158: NAVYLDLLRNYAQK) packing on Layer A of Nb2, Nb3 + interhelical with Na1
    na2_contacts = [
        (149, 166, 9.15, "core"), (138, 148, 8.50, "core"), (140, 148, 8.35, "core"),
        (148, 166, 8.35, "core"), (138, 149, 8.30, "core"), (147, 166, 7.85, "core"),
        (136, 152, 9.30, "core"), (152, 164, 9.25, "core"), (151, 164, 8.55, "core"),
        (136, 151, 8.15, "core"), (151, 166, 7.90, "core"), (152, 162, 8.00, "core"),
        (155, 162, 8.95, "core"), (134, 155, 8.65, "core"), (134, 152, 8.00, "core"),
        (156, 162, 7.45, "core"),
        # Inter-helical Na1 <-> Na2 core contacts (sep = 25..29)
        (124, 152, 9.20, "core"), (120, 149, 8.70, "core"), (130, 155, 8.65, "core"),
        (124, 149, 8.00, "core"), (130, 152, 7.90, "core"), (120, 148, 7.80, "core"),
        (132, 150, 7.85, "salt_bridge"),  # K132(+) - D150(-)
        (153, 163, 8.15, "salt_bridge"),  # R153(+) - E163(-)
        (158, 163, 7.55, "salt_bridge"),  # K158(+) - E163(-)
    ]
    for p1, p2, sc, md in na2_contacts:
        add_pair(p1, p2, sc, md, "D2_Na2_pack")

    # Crossover helix/loop Na3 (173-182: GYLNFEQKEV) packing on Layer B of Nb3, Nb2, Nb1
    na3_contacts = [
        (137, 177, 9.30, "core"), (110, 177, 9.20, "core"), (135, 177, 8.65, "core"),
        (137, 175, 8.70, "core"), (167, 174, 8.45, "core"), (165, 175, 8.30, "core"),
        (110, 182, 8.65, "core"), (135, 182, 8.05, "core"), (167, 175, 7.95, "core"),
        (165, 177, 7.95, "core"), (137, 174, 7.95, "core"), (177, 187, 7.45, "core"),
        (182, 189, 7.45, "core"),
        (163, 180, 7.90, "salt_bridge"),  # E163(-) - K180(+)
        (171, 178, 7.70, "salt_bridge"),  # K171(+) - E178(-)
        (184, 205, 8.00, "salt_bridge"),  # E184(-) - K205(+)
        (184, 206, 7.60, "salt_bridge"),  # E184(-) - K206(+)
    ]
    for p1, p2, sc, md in na3_contacts:
        add_pair(p1, p2, sc, md, "D2_Na3_pack")

    # Helix Na4 (194-206: ISMMKALAKQIKK) packing on Layer B of Nb4, Nb5, Nb1
    na4_contacts = [
        (189, 200, 9.35, "core"), (200, 214, 9.25, "core"), (196, 214, 9.15, "core"),
        (189, 196, 9.10, "core"), (110, 200, 9.00, "core"), (189, 197, 8.45, "core"),
        (197, 214, 8.45, "core"), (204, 213, 8.55, "core"), (110, 204, 8.30, "core"),
        (187, 200, 8.05, "core"), (187, 204, 7.95, "core"), (194, 215, 8.25, "core"),
        (196, 215, 7.95, "core"), (112, 196, 7.45, "core"), (200, 213, 7.75, "core"),
        (177, 200, 7.90, "core"), (182, 200, 7.80, "core"), (182, 204, 7.70, "core"),
        (202, 212, 8.95, "salt_bridge"),  # K202(+) - E212(-)
        (198, 216, 8.85, "salt_bridge"),  # K198(+) - E216(-)
        (202, 216, 8.15, "salt_bridge"),  # K202(+) - E216(-)
        (205, 212, 7.95, "salt_bridge"),  # K205(+) - E212(-)
    ]
    for p1, p2, sc, md in na4_contacts:
        add_pair(p1, p2, sc, md, "D2_Na4_pack")

    # =======================================================================
    # PART C: ACTIVE SITE / SHARED FAD & NADH COFACTOR POCKET + C-TERM LID
    # =======================================================================
    active_site_contacts = [
        (191, 220, 9.65, "active_site"),  # Cys191 - Phe220 nicotinamide/flavin catalytic site
        (56, 220, 9.50, "active_site"),   # Phe56 (HPFSIS) - Phe220 (C-term flavin lid)
        (57, 220, 9.25, "active_site"),   # Ser57 (catalytic) - Phe220
        (58, 220, 9.10, "active_site"),   # Ile58 (SIS) - Phe220
        (118, 220, 8.95, "active_site"),  # Thr118 (GITP) - Phe220
        (194, 220, 8.80, "core"),         # Ile194 - Phe220
        (190, 220, 8.75, "core"),         # Met190 - Phe220
        (196, 218, 8.95, "core"),         # Met196 - Trp218
        (196, 220, 8.35, "core"),         # Met196 - Phe220
        (190, 218, 8.35, "core"),         # Met190 - Trp218
        (214, 220, 7.95, "core"),         # Ile214 - Phe220
        (67, 220, 8.65, "active_site"),   # Tyr67 (flavin pocket) - Phe220
        (56, 67, 9.05, "active_site"),    # Phe56 - Tyr67 flavin pocket
        (57, 191, 8.95, "active_site"),   # Ser57 - Cys191 catalytic triad
        (58, 118, 8.65, "active_site"),   # Ile58 (SIS) - Thr118 (GITP)
        (58, 117, 8.55, "core"),          # Ile58 - Ile117 across flavin/NADH cleft
        (117, 191, 8.90, "active_site"),  # Ile117 (GITP) - Cys191 (CGP)
        (118, 191, 8.75, "active_site"),  # Thr118 (GITP) - Cys191 (CGP)
        (117, 190, 8.30, "core"),         # Ile117 - Met190
        (115, 191, 8.10, "active_site"),  # Ile115 - Cys191
        (115, 138, 8.35, "active_site"),  # Ile115 - Tyr138 NADH pyrophosphate
        (117, 138, 8.40, "active_site"),  # Ile117 - Tyr138
        (120, 220, 8.05, "active_site"),  # Phe120 - Phe220
        (118, 194, 7.95, "active_site"),  # Thr118 - Ile194
        (54, 67, 8.85, "active_site"),    # His54 - Tyr67 FAD pocket
        (30, 56, 8.20, "active_site"),    # Arg30 - Phe56 FAD pocket
        (32, 56, 8.25, "active_site"),    # Phe32 - Phe56
        (34, 54, 7.95, "active_site"),    # Tyr34 - His54
        (58, 94, 8.35, "active_site"),    # Ile58 - Arg94 FAD pyrophosphate
        (59, 94, 8.00, "active_site"),    # Ser59 - Arg94
        (94, 115, 8.25, "active_site"),   # Arg94 - Ile115 across pyrophosphate cleft
        (66, 94, 7.70, "active_site"),    # Leu66 - Arg94
        (193, 220, 7.65, "active_site"),  # Pro193 - Phe220
        (212, 219, 7.55, "salt_bridge"),  # E212(-) - K219(+)
    ]
    for p1, p2, sc, md in active_site_contacts:
        add_pair(p1, p2, sc, md, "C_active_site")

    # =======================================================================
    # PART D: INTERDOMAIN HINGE & SECONDARY PACKING CONTACTS (to fill 420)
    # =======================================================================
    interdomain_contacts = [
        (99, 110, 7.95, "core"),
        (100, 109, 7.85, "core"),
        (100, 110, 8.00, "core"),
        (96, 115, 7.85, "core"),
        (96, 110, 7.55, "core"),
        (99, 115, 7.60, "core"),
        (98, 115, 7.25, "active_site"),
        (96, 218, 7.65, "core"),
        (96, 220, 7.55, "active_site"),
        (94, 220, 7.45, "active_site"),
        (67, 118, 7.60, "active_site"),
        (67, 218, 7.35, "core"),
        (56, 117, 7.65, "active_site"),
        (56, 191, 7.80, "active_site"),
        (100, 200, 7.25, "core"),
        (100, 204, 7.20, "core"),
        (102, 109, 6.60, "surface_ladder"),
        (103, 205, 7.35, "salt_bridge"),
        (102, 206, 7.25, "salt_bridge"),
        (93, 198, 7.20, "salt_bridge"),
        (50, 221, 6.85, "salt_bridge"),
        (62, 143, 7.05, "salt_bridge"),
        (62, 117, 6.95, "active_site"),
        (65, 218, 6.70, "active_site"),
    ]
    for p1, p2, sc, md in interdomain_contacts:
        add_pair(p1, p2, sc, md, "D_interdomain")

    secondary_contacts = [
        # Domain 1 secondary shell
        (3, 11, 7.15, "core"), (5, 11, 7.20, "core"), (7, 17, 7.00, "core"),
        (8, 28, 7.30, "core"), (14, 24, 7.25, "core"), (14, 28, 7.20, "core"),
        (11, 26, 7.15, "core"), (17, 70, 7.25, "core"), (17, 80, 7.05, "core"),
        (5, 39, 7.35, "core"), (7, 41, 7.25, "core"), (8, 41, 7.10, "core"),
        (32, 41, 7.15, "core"), (32, 66, 7.15, "core"), (34, 56, 7.35, "active_site"),
        (34, 66, 7.05, "core"), (30, 64, 7.00, "surface_ladder"),
        (30, 66, 7.00, "core"), (28, 68, 7.30, "core"), (26, 66, 7.30, "core"),
        (26, 70, 7.25, "core"), (24, 68, 7.25, "core"),
        (39, 54, 7.25, "surface_ladder"), (41, 56, 7.35, "core"),
        (44, 52, 6.90, "core"), (45, 52, 6.85, "core"), (45, 70, 7.20, "core"),
        (42, 90, 7.30, "core"), (44, 92, 7.30, "core"), (41, 95, 6.85, "surface_ladder"),
        (39, 96, 7.30, "core"), (40, 92, 6.95, "core"),
        (92, 99, 7.15, "core"), (90, 99, 6.95, "core"), (94, 101, 7.00, "core"),
        (28, 101, 7.25, "core"), (26, 99, 7.25, "core"), (24, 99, 6.85, "core"),
        (80, 101, 7.20, "core"), (81, 90, 7.10, "core"), (84, 68, 7.05, "core"),
        (81, 24, 7.20, "core"), (77, 70, 6.65, "core"), (78, 84, 6.40, "surface_ladder"),
        (13, 27, 6.95, "surface_ladder"), (13, 39, 6.75, "surface_ladder"),
        (19, 26, 6.60, "surface_ladder"), (19, 71, 6.85, "salt_bridge"),
        (20, 71, 7.25, "salt_bridge"), (20, 89, 7.15, "salt_bridge"),
        (21, 101, 6.50, "core"), (35, 54, 6.85, "surface_ladder"),
        (46, 81, 6.80, "surface_ladder"), (47, 89, 7.25, "salt_bridge"),
        (50, 71, 7.25, "salt_bridge"), (53, 67, 6.80, "active_site"),
        (55, 66, 6.80, "core"), (58, 40, 6.95, "core"), (58, 99, 7.05, "core"),
        (67, 94, 7.25, "active_site"), (69, 80, 6.75, "core"),
        # Domain 2 secondary shell
        (109, 129, 7.25, "core"), (111, 130, 7.20, "core"), (111, 123, 7.25, "core"),
        (115, 121, 6.95, "core"), (117, 123, 6.95, "core"), (117, 140, 7.35, "active_site"),
        (120, 136, 7.35, "core"), (121, 138, 7.25, "core"), (123, 136, 7.25, "core"),
        (124, 140, 7.10, "core"), (129, 136, 7.15, "core"), (130, 136, 7.30, "core"),
        (129, 152, 7.25, "core"), (129, 155, 7.25, "core"), (121, 149, 7.20, "core"),
        (123, 152, 7.20, "core"), (127, 155, 7.15, "surface_ladder"),
        (134, 151, 7.15, "core"), (136, 149, 7.30, "core"), (136, 148, 7.15, "core"),
        (138, 152, 7.25, "core"), (140, 149, 7.25, "core"), (147, 138, 7.10, "core"),
        (147, 164, 7.10, "core"), (149, 164, 7.35, "core"), (152, 166, 7.25, "core"),
        (155, 164, 7.20, "core"), (151, 162, 7.10, "core"),
        (135, 175, 7.35, "core"), (137, 182, 7.35, "core"), (167, 177, 7.20, "core"),
        (165, 174, 7.15, "surface_ladder"), (110, 175, 7.25, "core"),
        (112, 177, 7.05, "core"), (112, 200, 7.10, "core"),
        (110, 189, 8.20, "core"), (110, 196, 7.35, "core"),
        (186, 204, 7.10, "core"), (188, 200, 7.15, "core"), (189, 204, 7.20, "core"),
        (191, 197, 7.10, "core"), (194, 214, 7.35, "core"), (197, 215, 7.20, "core"),
        (200, 215, 7.25, "core"), (204, 214, 7.25, "core"), (201, 214, 6.90, "core"),
        (196, 213, 7.10, "core"), (190, 213, 7.40, "core"), (188, 215, 7.35, "core"),
        (189, 212, 7.05, "surface_ladder"), (187, 214, 7.05, "core"),
        (213, 220, 7.15, "core"), (215, 221, 6.80, "surface_ladder"),
        (197, 218, 7.35, "core"), (200, 218, 7.15, "core"), (189, 218, 7.45, "core"),
        (189, 220, 7.50, "core"), (191, 218, 7.45, "active_site"),
        # Medium-range helix/turn/salt-bridge contacts in Domain 2
        (120, 126, 6.50, "surface_ladder"), (123, 130, 6.75, "core"),
        (121, 129, 6.70, "core"), (125, 131, 7.15, "salt_bridge"),
        (131, 153, 7.25, "salt_bridge"), (132, 144, 7.05, "salt_bridge"),
        (148, 155, 6.75, "core"), (141, 148, 6.85, "surface_ladder"),
        (150, 158, 7.05, "salt_bridge"), (153, 168, 7.20, "salt_bridge"),
        (168, 174, 6.85, "surface_ladder"), (172, 180, 7.15, "salt_bridge"),
        (175, 182, 6.95, "core"), (174, 182, 6.85, "core"),
        (178, 198, 7.25, "salt_bridge"), (181, 198, 7.15, "salt_bridge"),
        (181, 202, 7.10, "salt_bridge"),
        (194, 200, 6.75, "core"), (196, 204, 6.70, "core"),
        (198, 204, 6.40, "surface_ladder"), (205, 216, 7.25, "salt_bridge"),
        (206, 212, 7.15, "salt_bridge"), (210, 216, 7.05, "salt_bridge"),
        # Additional subtle cross-core / cleft contacts to comfortably exceed 420 candidates
        (5, 26, 6.80, "core"), (7, 28, 6.85, "core"), (11, 41, 6.85, "core"),
        (14, 39, 6.85, "core"), (17, 44, 6.80, "core"), (14, 70, 6.75, "core"),
        (28, 40, 6.75, "core"), (26, 44, 6.80, "core"), (24, 44, 6.90, "core"),
        (66, 52, 6.70, "core"), (68, 56, 6.95, "core"), (70, 52, 6.65, "core"),
        (68, 44, 6.95, "core"), (66, 92, 6.90, "core"), (70, 90, 7.05, "core"),
        (70, 101, 6.95, "core"), (68, 99, 6.90, "core"), (42, 99, 6.75, "core"),
        (44, 101, 6.80, "core"), (56, 94, 7.05, "active_site"),
        (54, 94, 6.85, "active_site"), (32, 67, 6.95, "active_site"),
        (34, 67, 6.95, "active_site"), (80, 92, 6.80, "core"),
        (84, 92, 6.85, "core"), (81, 66, 6.60, "core"), (81, 101, 6.75, "core"),
        (109, 136, 7.00, "core"), (111, 134, 7.00, "core"), (111, 138, 7.05, "core"),
        (110, 137, 7.35, "core"), (134, 164, 7.05, "core"), (136, 162, 7.05, "core"),
        (136, 166, 7.10, "core"), (138, 164, 7.10, "core"), (140, 166, 7.05, "core"),
        (109, 188, 6.95, "core"), (111, 186, 6.85, "core"), (111, 190, 7.15, "core"),
        (186, 213, 6.85, "core"), (190, 211, 6.65, "core"),
        (120, 188, 7.00, "core"), (124, 190, 7.00, "core"), (121, 136, 6.95, "core"),
        (123, 138, 6.95, "core"), (123, 140, 6.85, "core"), (130, 188, 6.80, "core"),
        (148, 164, 6.90, "core"), (152, 138, 6.95, "core"), (155, 136, 6.95, "core"),
        (124, 155, 6.90, "core"), (120, 152, 6.90, "core"), (130, 149, 6.75, "core"),
        (175, 167, 6.95, "core"), (177, 139, 6.85, "surface_ladder"),
        (177, 189, 7.05, "core"), (182, 137, 7.00, "core"), (175, 189, 6.75, "core"),
        (196, 187, 6.80, "core"), (197, 191, 6.80, "core"), (200, 191, 6.75, "core"),
        (204, 189, 6.90, "core"), (194, 188, 6.75, "core"), (196, 110, 7.10, "core"),
        (197, 110, 6.95, "core"), (218, 211, 6.60, "core"), (220, 212, 6.65, "surface_ladder"),
        (99, 109, 6.90, "core"), (99, 200, 6.75, "core"), (92, 110, 6.80, "core"),
        (94, 117, 7.05, "active_site"), (96, 117, 7.05, "active_site"),
        (57, 118, 7.10, "active_site"), (59, 118, 6.90, "active_site"),
        (54, 220, 7.10, "active_site"), (56, 218, 7.00, "active_site"),
        (138, 190, 7.00, "active_site"), (140, 191, 6.90, "active_site"),
        (140, 220, 6.95, "active_site"), (138, 220, 6.90, "active_site"),
        (120, 215, 6.75, "core"), (121, 215, 6.80, "core"),
    ]
    for p1, p2, sc, md in secondary_contacts:
        add_pair(p1, p2, sc, md, "E_secondary")

    return best


def greedy_degree_regularized_rank(candidates: dict, seq: str, n_return: int):
    """
    Order contacts from most to least confident while accounting for physical
    side-chain coordination limits.
    """
    remaining = dict(candidates)
    deg = defaultdict(int)
    ranked = []

    while remaining and len(ranked) < n_return:
        best_pair = None
        best_eff = -1.0
        best_tag = ""

        for (i, j), (raw_score, tag) in remaining.items():
            aa1, aa2 = seq[i - 1], seq[j - 1]
            cap1, cap2 = MAX_DEGREE[aa1], MAX_DEGREE[aa2]
            over1 = max(0, deg[i] - cap1 + 1)
            over2 = max(0, deg[j] - cap2 + 1)
            pen1 = (0.972 ** min(deg[i], cap1)) * (0.85 ** over1)
            pen2 = (0.972 ** min(deg[j], cap2)) * (0.85 ** over2)
            eff = raw_score * pen1 * pen2
            if eff > best_eff or (eff == best_eff and (best_pair is None or (i, j) < best_pair)):
                best_eff = eff
                best_pair = (i, j)
                best_tag = tag

        i, j = best_pair
        deg[i] += 1
        deg[j] += 1
        ranked.append((i, j, best_eff, best_tag))
        del remaining[best_pair]

    return ranked


def main():
    assert len(SEQ) == 221, f"Expected L=221, got {len(SEQ)}"
    candidates = build_candidates(SEQ)
    assert len(candidates) >= N_RETURN, (
        f"Need at least {N_RETURN} candidates, got {len(candidates)}"
    )

    ranked = greedy_degree_regularized_rank(candidates, SEQ, N_RETURN)

    # Normalize heuristic scores into strictly decreasing values in [0.15, 0.98]
    # (heuristic rank scores, NOT calibrated probabilities)
    max_eff = ranked[0][2]
    min_eff = ranked[-1][2]

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")

    lines = []
    prev_val = 1.0
    for idx, (i, j, eff, _tag) in enumerate(ranked):
        assert 1 <= i < j <= len(SEQ), f"Invalid indices {i}, {j}"
        assert (j - i) >= 6, f"Sequence separation < 6 for {i}, {j}"
        assert SEQ[i - 1] != "G" and SEQ[j - 1] != "G", f"Glycine in pair {i}, {j}"

        norm = (eff - min_eff) / (max_eff - min_eff) if max_eff > min_eff else 0.5
        heuristic_score = 0.1500 + 0.8300 * norm
        if heuristic_score >= prev_val:
            heuristic_score = prev_val - 0.0001
        prev_val = round(heuristic_score, 4)
        if idx > 0 and prev_val >= float(lines[-1].split()[2]):
            prev_val = round(float(lines[-1].split()[2]) - 0.0001, 4)
        lines.append(f"{i} {j} {prev_val:.4f}")

    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print(f"Wrote {len(lines)} contacts to {out_path}")


if __name__ == "__main__":
    main()
