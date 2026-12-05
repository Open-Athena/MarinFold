#!/usr/bin/env python3
"""
Side-chain contact predictor for protein_d37529 from sequence alone.

Structural model (no database/alignment/web queries):
- 165 aa, 0 Cys, acidic (26 D/E, 8 K/R/H), Gly/Asn/Phe-rich all-beta domain.
- 10 antiparallel beta-strands alternating between:
    End A (top, tight loops 2-6 aa): L1-2 (5), L3-4 (5), L5-6 (2-3), L7-8 (3), L9-10 (6)
    End B (bottom, long loops 8-24 aa + N/C termini): L2-3 (11), L4-5 (11), L6-7 (8), L8-9 (24)
- Primary topology (J2: 10-strand Greek-key / jelly-roll-like beta-sandwich, 5+5 antiparallel):
    Sheet 1 (x = 0..4): b3(UP, 39-45) - b4(DN, 51-58) - b9(UP, 140-149) - b8(DN, 108-115) - b7(UP, 98-104)
    Sheet 2 (x = 0..4): b2(DN, 21-27) - b1(UP, 2-15)  - b10(DN, 156-162) - b5(UP, 70-76)  - b6(DN, 79-89)
- Consensus boost applied to strand-pair interactions shared with the main alternative
  10-strand jelly-roll (J4: S1=[1,10,3,8,7], S2=[2,9,4,5,6]) and 9-strand Cohesin/CBM3
  jelly-roll (J5), namely: b7-b8, b5-b6, b1-b2, b9-b10, b4-b9, b1-b10, b5-b8, b6-b7, b1-b4.
- Heuristic ranking scores (NOT calibrated probabilities).
"""

import math
import os
from collections import Counter

SEQ = (
    "DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQ"
    "YEALTFLLDEAIDFSGSNKTITMKVYSEVAYQVLFKLETGMNGERANEVE"
    "VSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQYDEISIFLDFA"
    "GFTAGDFYIDDIEQN"
)
L = len(SEQ)
N_OUT = 314  # round(1.9 * 165)

assert L == 165

# Side-chain contact propensity (pyconfind-oriented: Gly=0, small A/S/T low, bulky aromatics/aliphatics/charged high)
SC_SIZE = {
    "W": 1.15, "F": 1.12, "Y": 1.08, "L": 1.05, "I": 1.05, "M": 1.02, "V": 0.96,
    "R": 0.95, "K": 0.92, "H": 0.94, "Q": 0.88, "E": 0.88, "N": 0.80, "D": 0.80,
    "T": 0.68, "P": 0.60, "S": 0.55, "A": 0.52, "G": 0.00, "C": 0.90,
}

HYDRO = set("VILMFYW")
AROM = set("FYW")
POS = set("KRH")
NEG = set("DE")
POLAR = set("STNQDEKRH")

# Explicit 3D coordinate table for the 10-strand beta-sandwich:
# Each strand residue gets (sheet, x, z, face, strand_id)
#   sheet: 0 (Sheet 1) or 1 (Sheet 2)
#   x: 0..4 across the 5 strands of each sheet
#   z: 0..9 along strand axis (End B bottom -> End A top); even z = CORE, odd z = SOLVENT
#   face: 'C' (core, pointing inward) or 'S' (solvent, pointing outward)
#   strand_id: 1..10
RES_INFO = {}

def add_strand(sheet, x, strand_id, mapping):
    """mapping: dict of z -> 1-based residue index (even z = core, odd z = solvent)."""
    for z, idx in mapping.items():
        face = "C" if (z % 2 == 0) else "S"
        RES_INFO[idx] = (sheet, x, z, face, strand_id)

# Sheet 1: b3(x=0), b4(x=1), b9(x=2), b8(x=3), b7(x=4)
# b3 (39-45: TKVGKVT, 1-res Gly bulge at G42 -> T39[4], K40[5], V41[6], K43[7], V44[8], T45[9])
add_strand(0, 0, 3, {4: 39, 5: 40, 6: 41, 7: 43, 8: 44, 9: 45})
# b4 (51-59: YEALTFLLD, z = 60 - i)
add_strand(0, 1, 4, {60 - i: i for i in range(51, 60)})
# b9 (143-150: ISIFLDFA, z = i - 143; plus Y140/D141/E142 at bottom)
add_strand(0, 2, 9, {i - 143: i for i in range(143, 151)})
# b8 (110-116: ELSFNFN, z = 117 - i)
add_strand(0, 3, 8, {117 - i: i for i in range(110, 117)})
# b7 (98-104: EVEVSHS, z = i - 97)
add_strand(0, 4, 7, {i - 97: i for i in range(98, 105)})

# Sheet 2: b2(x=0), b1(x=1), b10(x=2), b5(x=3), b6(x=4)
# b2 (20-27: SVPFEVVT, z = 27 - i)
add_strand(1, 0, 2, {27 - i: i for i in range(20, 28)})
# b1 (8-15: FGADIEYT, z = i - 8; N-term 2-7 FALPIN extends/curves at bottom)
add_strand(1, 1, 1, {i - 8: i for i in range(8, 16)})
# b10 (156-162: DFYIDDI, bulge at D161 -> D156[7], F157[6], Y158[5], I159[4], D160[3], I162[2])
add_strand(1, 2, 10, {7: 156, 6: 157, 5: 158, 4: 159, 3: 160, 2: 162})
# b5 (70-76: TITMKVY, z = i - 67)
add_strand(1, 3, 5, {i - 67: i for i in range(70, 76)})
# b6 (79-88: VAYQVLFKLE, z = 87 - i)
add_strand(1, 4, 6, {87 - i: i for i in range(79, 89)})

# Consensus strand-pair sets (shared across J2, J4 10-strand jelly-roll, and J5 9-strand Cohesin/CBM3)
CONSENSUS_HAIRPINS = {frozenset((7, 8)), frozenset((5, 6)), frozenset((1, 2)), frozenset((9, 10))}
CONSENSUS_LR_LADDER = {frozenset((4, 9)), frozenset((1, 10))}
CONSENSUS_LR_CORE = {frozenset((5, 8)), frozenset((6, 7)), frozenset((1, 4)), frozenset((9, 10))}
PRIMARY_LADDER_ONLY = {frozenset((8, 9)), frozenset((5, 10)), frozenset((3, 4))}

def chem_bonus(a, b, mode):
    """Chemical compatibility multiplier for side-chain contact."""
    sa, sb = SC_SIZE[a], SC_SIZE[b]
    if sa == 0.0 or sb == 0.0:
        return 0.0
    base = (sa * sb) ** 0.5
    if mode == "core":
        if a in HYDRO and b in HYDRO:
            mult = 1.22
            if a in AROM and b in AROM:
                mult = 1.26
        elif (a in HYDRO and b in ("A", "T", "H")) or (b in HYDRO and a in ("A", "T", "H")):
            mult = 0.92
        elif a in ("A", "T", "H") and b in ("A", "T", "H"):
            mult = 0.65
        else:
            mult = 0.45
    elif mode == "solvent_ladder":
        # Polar pairs & salt bridges straight across a beta-ladder on the solvent face
        if (a in POS and b in NEG) or (a in NEG and b in POS):
            mult = 1.32  # salt bridge!
        elif a in HYDRO and b in HYDRO:
            mult = 1.18  # outer hydrophobic pair (e.g. L57-F146)
        elif (a in POLAR and b in POLAR) and not ((a in NEG and b in NEG) or (a in POS and b in POS)):
            mult = 1.12
        elif (a in AROM and b in POLAR) or (b in AROM and a in POLAR):
            mult = 1.10  # Tyr/Phe-polar H-bond or packing on outer face (e.g. E13-Y158, N114-F146)
        elif (a in NEG and b in NEG) or (a in POS and b in POS):
            mult = 0.50  # same-charge repulsion unless metal-bridged
        else:
            mult = 0.72
    else:
        # Loop-to-core / general hydrophobic or polar anchor
        if a in HYDRO and b in HYDRO:
            mult = 1.15
        elif (a in POS and b in NEG) or (a in NEG and b in POS):
            mult = 1.10
        elif (a in HYDRO and b in ("A", "T", "H")) or (b in HYDRO and a in ("A", "T", "H")):
            mult = 0.85
        else:
            mult = 0.55
    return base * mult

# End-of-strand / bulge uncertainty damping (keeps central strand residues on top)
def pos_conf(idx):
    if idx == 162:
        return 0.58  # post-bulge C-terminal tail residue after D160-D161
    if idx in (8, 27, 87, 143):
        return 0.88  # z=0 strand-end residues
    if idx in (39, 40, 41, 43, 44, 45):
        return 0.82  # weak edge strand b3 (G42 bulge)
    return 1.00

candidates = {}

def add_cand(i, j, score, reason):
    if i > j:
        i, j = j, i
    if j - i < 6:
        return
    if SEQ[i - 1] == "G" or SEQ[j - 1] == "G":
        return
    if score <= 0:
        return
    key = (i, j)
    if key not in candidates or score > candidates[key][0]:
        candidates[key] = (score, reason)

# -------------------------------------------------------------------------
# 1. INTRA-SHEET BETA-LADDER CONTACTS (same sheet, |dx| = 1, same face)
# -------------------------------------------------------------------------
strand_res = list(RES_INFO.keys())
for idx1 in range(len(strand_res)):
    for idx2 in range(idx1 + 1, len(strand_res)):
        i, j = strand_res[idx1], strand_res[idx2]
        if i > j:
            i, j = j, i
        if j - i < 6:
            continue
        sh1, x1, z1, f1, st1 = RES_INFO[i]
        sh2, x2, z2, f2, st2 = RES_INFO[j]
        if st1 == st2:
            continue
        spair = frozenset((st1, st2))
        a, b = SEQ[i - 1], SEQ[j - 1]
        pc = (pos_conf(i) * pos_conf(j)) ** 0.5

        # A) Same sheet, adjacent strands (|dx| == 1), same face!
        if sh1 == sh2 and abs(x1 - x2) == 1 and f1 == f2:
            dz = abs(z1 - z2)
            if dz == 0:
                # Direct straight-across beta-ladder!
                if f1 == "C":
                    base = 0.76
                    if spair in CONSENSUS_HAIRPINS:
                        base += 0.16
                    elif spair in CONSENSUS_LR_LADDER:
                        base += 0.15
                    elif spair in PRIMARY_LADDER_ONLY:
                        base += 0.06
                    sc = base * chem_bonus(a, b, "core") * pc
                    add_cand(i, j, sc, f"ladder_core_direct b{st1}-b{st2}")
                else:
                    # Solvent face direct ladder (polar/charged/outer aromatic straight across ladder)
                    base = 0.74
                    if spair in CONSENSUS_HAIRPINS:
                        base += 0.14
                    elif spair in CONSENSUS_LR_LADDER:
                        base += 0.13
                    elif spair in PRIMARY_LADDER_ONLY:
                        base += 0.06
                    sc = base * chem_bonus(a, b, "solvent_ladder") * pc
                    add_cand(i, j, sc, f"ladder_solv_direct b{st1}-b{st2}")
            elif dz == 2:
                # Diagonal beta-ladder (right-handed sheet twist brings one diagonal tight!)
                if f1 == "C":
                    base = 0.53
                    if spair in CONSENSUS_HAIRPINS:
                        base += 0.12
                    elif spair in CONSENSUS_LR_LADDER:
                        base += 0.11
                    elif spair in PRIMARY_LADDER_ONLY:
                        base += 0.03
                    sc = base * chem_bonus(a, b, "core") * pc
                    add_cand(i, j, sc, f"ladder_core_diag b{st1}-b{st2}")
                else:
                    base = 0.34
                    if spair in CONSENSUS_HAIRPINS:
                        base += 0.05
                    elif spair in CONSENSUS_LR_LADDER:
                        base += 0.05
                    sc = base * chem_bonus(a, b, "solvent_ladder") * pc
                    add_cand(i, j, sc, f"ladder_solv_diag b{st1}-b{st2}")

        # B) Opposite sheets (sh1 != sh2), BOTH pointing into the hydrophobic core (f1 == f2 == 'C')!
        elif sh1 != sh2 and f1 == "C" and f2 == "C":
            dx = abs(x1 - x2)
            dz = abs(z1 - z2)
            if dx == 0 and dz == 0:
                # Directly opposite across the beta-sandwich core!
                base = 0.70
                if spair in CONSENSUS_HAIRPINS:
                    base += 0.16  # b9-b10 direct arch!
                elif spair in CONSENSUS_LR_CORE:
                    base += 0.13  # b5-b8, b6-b7, b1-b4!
                sc = base * chem_bonus(a, b, "core") * pc
                add_cand(i, j, sc, f"core_direct b{st1}-b{st2}")
            elif (dx == 0 and dz == 2) or (dx == 1 and dz == 0):
                # Nearest diagonal across the twisted beta-sandwich core!
                base = 0.56 if dx == 0 else 0.55
                if spair in CONSENSUS_HAIRPINS:
                    base += 0.10
                elif spair in CONSENSUS_LR_CORE:
                    base += 0.08
                sc = base * chem_bonus(a, b, "core") * pc
                add_cand(i, j, sc, f"core_diag1 b{st1}-b{st2}")
            elif dx == 1 and dz == 2:
                # Second diagonal across core (30-deg sheet-sheet packing of central bulky core)
                base = 0.44
                if spair in CONSENSUS_LR_CORE or spair in CONSENSUS_HAIRPINS:
                    base += 0.06
                sc = base * chem_bonus(a, b, "core") * pc
                add_cand(i, j, sc, f"core_diag2 b{st1}-b{st2}")

# -------------------------------------------------------------------------
# 2. REGISTER-SHIFT ROBUSTNESS FOR TIGHT HAIRPINS & CORE PAIRS
# -------------------------------------------------------------------------
extra_consensus = [
    # b7-b8 shift-2 / turn-base
    (99, 113, 0.85, "hp_b7b8_both_reg"),
    (101, 111, 0.83, "hp_b7b8_both_reg"),
    (103, 109, 0.56, "hp_b7b8_reg212"),
    (100, 112, 0.46, "hp_b7b8_reg212_solv"),
    (98, 114, 0.58, "hp_b7b8_reg212_solv"),
    # b5-b6 shift-2
    (75, 81, 0.82, "hp_b5b6_both_reg"),
    (73, 83, 0.84, "hp_b5b6_both_reg"),
    (71, 85, 0.83, "hp_b5b6_both_reg"),
    (74, 82, 0.68, "hp_b5b6_reg156_solv"),
    (70, 86, 0.52, "hp_b5b6_reg156_solv"),
    # b4-b9 shift-2 (sum=201)
    (54, 147, 0.82, "lr_b4b9_both_reg"),
    (56, 145, 0.82, "lr_b4b9_both_reg"),
    (58, 143, 0.70, "lr_b4b9_reg201"),
    # b1-b10 parallel/antiparallel diagonal consensus (I12-F157, Y14-I159)
    (12, 157, 0.83, "lr_b1b10_ap_par_consensus"),
    (14, 159, 0.83, "lr_b1b10_ap_par_consensus"),
    # b6-b7 edge shift-2 & K86-E100 salt bridge
    (85, 101, 0.74, "core_b6b7_shift"),
    (87, 99, 0.66, "core_b6b7_shift"),
    (83, 103, 0.66, "core_b6b7_shift"),
    (86, 100, 0.74, "salt_bridge_K86_E100"),
    (86, 98, 0.62, "salt_bridge_K86_E98"),
    # b3-b4 salt bridge K43-E52 & top pair V44-Y51
    (43, 52, 0.76, "salt_bridge_K43_E52"),
    (44, 51, 0.60, "hp_b3b4_top"),
    (44, 54, 0.54, "hp_b3b4_diag"),
    # b1-b2 strong core near turn
    (8, 25, 0.64, "hp_b1b2_core"),
    (10, 23, 0.52, "hp_b1b2_core"),
    (12, 25, 0.68, "hp_b1b2_diag"),
    # b9-b10 aromatic/aliphatic core near arch
    (146, 158, 0.62, "arch_b9b10_arom"),
    (145, 159, 0.74, "arch_b9b10_diag"),
    (147, 157, 0.78, "arch_b9b10_diag"),
    (145, 157, 0.58, "arch_b9b10_core"),
    (143, 162, 0.50, "arch_b9b10_bot"),
    # Alternative jelly-roll J4 hedges (b2-b9, b4-b5) — moderate rank
    (21, 149, 0.56, "altJ4_b2b9"),
    (23, 147, 0.58, "altJ4_b2b9"),
    (25, 145, 0.55, "altJ4_b2b9"),
    (54, 75, 0.56, "altJ4_b4b5"),
    (56, 73, 0.59, "altJ4_b4b5"),
    (58, 71, 0.57, "altJ4_b4b5"),
    (54, 73, 0.53, "altJ4_b4b5"),
    (56, 71, 0.54, "altJ4_b4b5"),
]
for i, j, sc, reason in extra_consensus:
    add_cand(i, j, sc, reason)

# -------------------------------------------------------------------------
# 3. HYDROPHOBIC LOOP ANCHORS & N-TERMINAL STRAP (F152, W108, I62/F64, F2/L4/I6, F122/V123, F134/V135)
# -------------------------------------------------------------------------
loop_contacts = [
    # F152 at center of top arch L9-10 (151-155 GFTAG), tucking into top core
    (146, 152, 0.62, "loop_F152_b9"),
    (145, 152, 0.58, "loop_F152_b9"),
    (152, 158, 0.60, "loop_F152_b10"),
    (152, 159, 0.62, "loop_F152_b10"),
    (14, 152, 0.56, "loop_F152_topcore"),
    (54, 152, 0.57, "loop_F152_topcore"),
    (51, 152, 0.52, "loop_F152_topcore"),
    (73, 152, 0.55, "loop_F152_topcore"),
    (75, 152, 0.52, "loop_F152_topcore"),
    (111, 152, 0.56, "loop_F152_topcore"),

    # W108 at top turn of b7-b8 hairpin (105-109 GNGWE)
    (101, 108, 0.62, "loop_W108_b7"),
    (99, 108, 0.52, "loop_W108_b7"),
    (108, 114, 0.54, "loop_W108_b8"),
    (108, 115, 0.55, "loop_W108_b8"),
    (75, 108, 0.56, "loop_W108_topcore"),
    (76, 108, 0.54, "loop_W108_topcore"),
    (79, 108, 0.55, "loop_W108_topcore"),
    (81, 108, 0.58, "loop_W108_topcore"),
    (73, 108, 0.55, "loop_W108_topcore"),

    # I62, F64 in bottom crossover loop L4-5 (59-69 DEAIDFSGSNK) plugging bottom core
    (56, 62, 0.58, "loop_I62_b4"),
    (56, 64, 0.60, "loop_F64_b4"),
    (58, 64, 0.63, "loop_F64_b4"),
    (62, 71, 0.56, "loop_I62_b5"),
    (64, 71, 0.60, "loop_F64_b5"),
    (64, 73, 0.54, "loop_F64_b5"),
    (62, 145, 0.55, "loop_I62_b9"),
    (64, 145, 0.59, "loop_F64_b9"),
    (64, 143, 0.57, "loop_F64_b9"),
    (62, 143, 0.53, "loop_I62_b9"),
    (64, 115, 0.55, "loop_F64_b8"),
    (64, 162, 0.54, "loop_F64_b10"),
    (62, 162, 0.52, "loop_I62_b10"),
    (8, 64, 0.53, "loop_F64_b1"),
    (8, 62, 0.50, "loop_I62_b1"),

    # N-terminal strap F2, L4, I6, F8 packing at bottom/side of b1/b2/b10/b4/b9
    (6, 159, 0.58, "nterm_b1a_b10"),
    (6, 157, 0.55, "nterm_b1a_b10"),
    (8, 159, 0.60, "nterm_b1a_b10"),
    (8, 157, 0.59, "nterm_b1a_b10"),
    (8, 162, 0.56, "nterm_b1a_b10"),
    (6, 162, 0.54, "nterm_b1a_b10"),
    (4, 159, 0.50, "nterm_b1a_b10"),
    (6, 25, 0.57, "nterm_b1a_b2"),
    (4, 25, 0.53, "nterm_b1a_b2"),
    (4, 23, 0.55, "nterm_b1a_b2"),
    (2, 25, 0.51, "nterm_b1a_b2"),
    (6, 23, 0.56, "nterm_b1a_b2"),
    (8, 58, 0.59, "nterm_b1a_b4"),
    (6, 58, 0.54, "nterm_b1a_b4"),
    (8, 56, 0.56, "nterm_b1a_b4"),
    (8, 145, 0.58, "nterm_b1a_b9"),
    (8, 143, 0.55, "nterm_b1a_b9"),
    (6, 145, 0.53, "nterm_b1a_b9"),
    (6, 143, 0.51, "nterm_b1a_b9"),
    (4, 145, 0.48, "nterm_b1a_b9"),
    (2, 145, 0.47, "nterm_b1a_b9"),
    (4, 58, 0.49, "nterm_b1a_b4"),

    # L8-9 bottom loop hydrophobic anchors (F122-V123 and F134-V135 flanking GDDANNGQ)
    (115, 122, 0.57, "loop_FV_b8"),
    (115, 123, 0.54, "loop_FV_b8"),
    (113, 122, 0.52, "loop_FV_b8"),
    (122, 134, 0.58, "loop_FV_pinch"),
    (122, 135, 0.55, "loop_FV_pinch"),
    (123, 134, 0.55, "loop_FV_pinch"),
    (123, 135, 0.53, "loop_FV_pinch"),
    (134, 140, 0.54, "loop_FV_b9"),
    (134, 143, 0.58, "loop_FV_b9"),
    (135, 143, 0.56, "loop_FV_b9"),
    (134, 145, 0.57, "loop_FV_b9"),
    (135, 145, 0.54, "loop_FV_b9"),
    (115, 134, 0.52, "loop_FV_b8"),
    (115, 140, 0.50, "loop_Y140_b8"),
    (122, 145, 0.51, "loop_FV_b9"),
    (85, 122, 0.47, "loop_FV_b6"),
    (87, 122, 0.48, "loop_FV_b6"),

    # M91 in L6-7 (90-97 GMNGERAN) near bottom of b6/b7/b8
    (85, 91, 0.53, "loop_M91_b6"),
    (91, 99, 0.54, "loop_M91_b7"),
    (91, 115, 0.50, "loop_M91_b8"),

    # Additional surface salt bridges / polar contacts at loop-strand interfaces
    (88, 95, 0.50, "salt_bridge_E88_R95"),
    (95, 100, 0.45, "salt_bridge_R95_E100"),
    (59, 69, 0.49, "salt_bridge_D59_K69"),
    (60, 69, 0.48, "salt_bridge_E60_K69"),
    (69, 148, 0.46, "salt_bridge_K69_D148"),
    (74, 88, 0.46, "salt_bridge_K74_E88"),
    (119, 126, 0.49, "salt_bridge_R119_D126"),
    (119, 127, 0.48, "salt_bridge_R119_D127"),
    (126, 141, 0.44, "ca_loop_D126_D141"),
    (127, 142, 0.43, "ca_loop_D127_E142"),
    (140, 147, 0.50, "b9_Y140_L147"),
    (51, 58, 0.47, "b4_Y51_L58"),
    (26, 34, 0.46, "loop_I34_V26"),
    (25, 34, 0.47, "loop_I34_V25"),
    (34, 41, 0.48, "loop_I34_V41"),
    (34, 58, 0.46, "loop_I34_L58"),
    (27, 34, 0.43, "loop_I34_T27"),
    (76, 83, 0.52, "turn_Y76_V83"),
    (76, 111, 0.51, "turn_Y76_L111"),
    (75, 157, 0.58, "top_V75_F157"),
    (75, 149, 0.57, "top_V75_F149"),
    (79, 103, 0.55, "top_V79_H103"),
    (79, 111, 0.54, "top_V79_L111"),
]
for i, j, sc, reason in loop_contacts:
    add_cand(i, j, sc, reason)

# -------------------------------------------------------------------------
# 4. GENTLE HUB-DEGREE REGULARIZATION SO TOP RANKS STAY PHYSICALLY BALANCED
# -------------------------------------------------------------------------
# Sort raw candidates descending, then apply a mild greedy degree damping when
# a residue already has >= 6 contacts higher up in the list (since real residues
# in beta-sandwiches rarely exceed 6-8 side-chain contacts).
raw_sorted = sorted(candidates.items(), key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]))

# Greedy re-ranking with gentle saturation above degree 5
remaining = {k: v for k, v in raw_sorted}
deg = Counter()
selected = []

while len(selected) < N_OUT and remaining:
    best_k = None
    best_eff = -1e9
    for (i, j), (sc, reason) in remaining.items():
        # Mild penalty only once a residue already has > 5 higher-ranked contacts
        pen_i = 0.045 * max(0, deg[i] - 5)
        pen_j = 0.045 * max(0, deg[j] - 5)
        eff = sc - pen_i - pen_j
        if eff > best_eff or (eff == best_eff and (best_k is None or (i, j) < best_k)):
            best_eff = eff
            best_k = (i, j)
    sc, reason = remaining.pop(best_k)
    i, j = best_k
    deg[i] += 1
    deg[j] += 1
    selected.append((i, j, best_eff, sc, reason))

assert len(selected) == N_OUT, f"Only generated {len(selected)} pairs, need {N_OUT}"

# Normalize heuristic rank scores monotonically into [0.10, 0.96] preserving exact order
out_dir = os.path.dirname(os.path.abspath(__file__))
out_path = os.path.join(out_dir, "protein_d37529_contacts.txt")

# Monotonic rescaling that preserves relative gaps while strictly non-increasing
effs = [x[2] for x in selected]
# Enforce strict non-increasing (greedy selection can occasionally rise slightly if a non-penalized pair surfaces)
mono = []
cur_min = effs[0]
for e in effs:
    v = min(e, cur_min)
    mono.append(v)
    cur_min = v
lo, hi = min(mono), max(mono)

with open(out_path, "w") as f:
    for rank, ((i, j, eff, raw_sc, reason), mv) in enumerate(zip(selected, mono), 1):
        # Map to clean heuristic score in [0.1000, 0.9500]
        norm = 0.10 + 0.85 * (mv - lo) / (hi - lo) if hi > lo else 0.50
        # Slight tie-break decrement of 1e-4 if needed? Not required, keep 4 decimals monotonic
        f.write(f"{i} {j} {norm:.4f}\n")

# Summary diagnostics
def stats(k):
    sub = selected[:k]
    lr = sum(1 for i, j, *_ in sub if j - i >= 24)
    pol = sum(1 for i, j, *_ in sub if (SEQ[i-1] in POLAR or SEQ[j-1] in POLAR))
    both_pol = sum(1 for i, j, *_ in sub if (SEQ[i-1] in POLAR and SEQ[j-1] in POLAR))
    gly = sum(1 for i, j, *_ in sub if (SEQ[i-1] == "G" or SEQ[j-1] == "G"))
    print(f"Top {k:3d}: LR(|i-j|>=24)={lr:3d} ({100*lr/k:4.1f}%) | anyPolar={pol:3d} ({100*pol/k:4.1f}%) | bothPolar={both_pol:2d} ({100*both_pol/k:4.1f}%) | Gly={gly}")

print(f"Wrote {len(selected)} contacts to {out_path}")
for cut in (33, 82, 165, 314):
    stats(cut)

print("\nTop 40 contacts:")
for r, (i, j, eff, raw_sc, reason) in enumerate(selected[:40], 1):
    print(f"{r:3d}: {SEQ[i-1]}{i:3d} - {SEQ[j-1]}{j:3d} (sep={j-i:3d}) eff={eff:.3f} | {reason}")
