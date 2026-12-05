#!/usr/bin/env python3
"""
Predict ranked side-chain residue contacts for protein_fccd57 (L=147)
from its amino-acid sequence alone.

Structural analysis summary:
- Residues 1-6 (GIDPFT) are a standard pET151/D-TOPO TEV-cleaved cloning tag;
  residues 7-17 (SKDTGKVGEKS) form a polar, glycine-rich N-terminal tail.
- Residues 18-147 adopt a Thioredoxin (Trx)-like fold with a 5-stranded
  central beta-sheet (strand order beta5(up)-beta4(down)-beta2(up)-beta3(up)-beta1(up))
  flanked by helices alpha2 and alpha4 on Face A and alpha1, alpha3a, plus a
  ~23-residue central insertion (93-115, hairpin + pre-cisPro segment) on Face B.
- Active-site CXXC motif: C49-P50-S51-C52 at the N-terminus of kinked alpha2
  (proline kink at P57, exact +8 spacing from C49), facing the conserved
  cis-Pro loop T115-P116-T117 at the N-terminus of beta4.
- Scores are heuristic confidence ranks (not calibrated probabilities).
"""

import os

PROTEIN_ID = "protein_fccd57"
SEQ = (
    "GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCP"
    "SCLKELPSLDEFIQNHPNKISVYAINSIDNANVVKVLAEQFDFKNVKVLK"
    "DDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL"
)
N_PAIRS = 279

# Side-chain size / pyconfind contact propensity modifier (heuristic)
# Gly has no side chain and is excluded; Ala/Ser/Thr form fewer contacts;
# bulky hydrophobics/aromatics/branched/long polars form the most.
AA_WEIGHT = {
    "W": 1.06, "F": 1.05, "Y": 1.04, "I": 1.04, "L": 1.04,
    "V": 1.02, "M": 1.02, "C": 1.02, "P": 1.00,
    "R": 1.01, "K": 1.00, "E": 0.99, "Q": 0.99, "H": 1.00,
    "D": 0.98, "N": 0.98, "T": 0.96, "S": 0.93, "A": 0.94,
    "G": 0.00,
}


def add_contact(contacts, i, j, base_score, reason):
    """Register candidate contact (1-based, i < j, j - i >= 6, no Gly)."""
    if i > j:
        i, j = j, i
    if j - i < 6:
        return
    if i < 1 or j > len(SEQ):
        return
    aa_i, aa_j = SEQ[i - 1], SEQ[j - 1]
    if aa_i == "G" or aa_j == "G":
        return

    # Slight heuristic adjustment for side-chain size & complementary polarity
    size_mod = 0.015 * ((AA_WEIGHT[aa_i] + AA_WEIGHT[aa_j]) - 2.0)
    # Small bonus for opposite-charge salt bridge
    pos = {"K", "R", "H"}
    neg = {"D", "E"}
    charge_mod = 0.0
    if (aa_i in pos and aa_j in neg) or (aa_i in neg and aa_j in pos):
        charge_mod = 0.010
    elif (aa_i in pos and aa_j in pos) or (aa_i in neg and aa_j in neg):
        charge_mod = -0.025

    score = min(0.999, max(0.050, base_score + size_mod + charge_mod))
    key = (i, j)
    if key not in contacts or score > contacts[key][0]:
        contacts[key] = (score, reason)


def build_contacts():
    contacts = {}

    # =========================================================================
    # TIER 1: Ultra-high confidence Thioredoxin core (central sheet, active
    # site / cis-Pro, and primary Face A helix-sheet / helix-helix core)
    # =========================================================================

    # 1A. Direct cross-strand beta2 (39/41-46) -- beta4 (117-122) antiparallel
    # Face A: (41V,121I), (43V,119I), (45F,117T)
    # Face B: (42L,120I), (44F,118T)
    for (i, j, s) in [
        (41, 121, 0.985),  # V41-I121 (Face A direct)
        (42, 120, 0.982),  # L42-I120 (Face B direct)
        (43, 119, 0.980),  # V43-I119 (Face A direct)
        (45, 117, 0.955),  # F45-T117 (Face A direct, F45 bulky)
        (44, 118, 0.952),  # F44-T118 (Face B direct, F44 bulky)
    ]:
        add_contact(contacts, i, j, s, "b2-b4_direct")

    # 1B. Direct cross-strand beta2 (39/41-46) -- beta3 (70-76) parallel
    # Face A: (39L,70I), (41V,72V), (43V,74A), (45F,76N)
    # Face B: (40K,71S), (42L,73Y), (44F,75I)
    for (i, j, s) in [
        (44, 75, 0.984),   # F44-I75 (Face B direct)
        (42, 73, 0.978),   # L42-Y73 (Face B direct)
        (41, 72, 0.974),   # V41-V72 (Face A direct)
        (45, 76, 0.948),   # F45-N76 (Face A direct)
        (39, 70, 0.885),   # L39-I70 (Face A N-end direct, edge of b2)
        (43, 74, 0.905),   # V43-A74 (Face A direct, Ala smaller)
        (40, 71, 0.795),   # K40-S71 (Face B edge polar)
    ]:
        add_contact(contacts, i, j, s, "b2-b3_direct")

    # 1C. Universal active-site (C49-P50-S51-C52) & cis-Pro (T115-P116-T117)
    for (i, j, s) in [
        (49, 116, 0.976),  # C49-P116 (nucleophilic Cys to cis-Pro)
        (52, 116, 0.970),  # C52-P116 (resolving Cys to cis-Pro)
        (45, 116, 0.962),  # F45-P116 (conserved aromatic-cisPro)
        (45, 52,  0.960),  # F45-C52  (beta2 Face A under resolving Cys)
        (43, 52,  0.934),  # V43-C52  (behind resolving Cys, D26-C35 equiv)
        (52, 117, 0.885),  # C52-T117 (resolving Cys to cis-Pro+1)
        (49, 117, 0.880),  # C49-T117 (active Cys to cis-Pro+1)
        (49, 115, 0.872),  # C49-T115 (active Cys to cis-Pro-1)
        (45, 115, 0.855),  # F45-T115 (beta2 top to cis-Pro-1)
        (50, 116, 0.825),  # P50-P116 (CXXC to cis-Pro)
        (46, 116, 0.820),  # Q46-P116 (beta2 C-end to cis-Pro)
        (46, 115, 0.805),  # Q46-T115 (beta2 C-end polar to T115)
        (51, 116, 0.720),  # S51-P116 (CXXC to cis-Pro)
        (50, 115, 0.690),  # P50-T115
        (52, 115, 0.715),  # C52-T115
    ]:
        add_contact(contacts, i, j, s, "active_cisPro")

    # 1D. Core Face A: alpha4 (135-147) -- beta4 (117-122) & beta2 (39/41-45)
    # Oriented alpha4: 139F(+10,core), 146L(-10,core), 143L(+50,core+x),
    # 138F(-90,-x to b5/b4), 136W(+70,+x to a2/b2), 147L(+90,+x to a2/b2),
    # 142K(-50,-x to b5 D128)
    for (i, j, s) in [
        (119, 139, 0.968),  # I119-F139 (dead-center core)
        (121, 143, 0.964),  # I121-L143 (dead-center core)
        (121, 139, 0.958),  # I121-F139 (core)
        (43,  139, 0.950),  # V43-F139  (beta2-alpha4 core)
        (41,  143, 0.946),  # V41-L143  (beta2-alpha4 core, L24-L107 equiv)
        (119, 138, 0.922),  # I119-F138 (L79-F102 equiv, F138 leans -x)
        (43,  143, 0.938),  # V43-L143  (L143 leans +x toward b2)
        (45,  139, 0.936),  # F45-F139  (bulky core aromatics)
        (121, 146, 0.915),  # I121-L146 (bottom core)
        (119, 143, 0.910),  # I119-L143 (mid-bottom core)
        (45,  136, 0.902),  # F45-W136  (top Face A aromatics)
        (41,  146, 0.895),  # V41-L146  (bottom beta2-alpha4)
        (117, 139, 0.878),  # T117-F139 (top b4-a4)
        (117, 138, 0.870),  # T117-F138 (top b4-a4)
        (119, 136, 0.862),  # I119-W136 (top-mid b4-a4)
        (117, 136, 0.848),  # T117-W136 (top b4-a4)
        (43,  136, 0.835),  # V43-W136
        (39,  146, 0.820),  # L39-L146  (bottom edge)
        (41,  147, 0.815),  # V41-L147  (bottom +x)
        (39,  147, 0.785),  # L39-L147
        (39,  143, 0.780),  # L39-L143
        (121, 147, 0.740),  # I121-L147
        (45,  138, 0.700),  # F45-F138
        (121, 138, 0.695),  # I121-F138
        (121, 142, 0.680),  # I121-K142 (edge)
    ]:
        add_contact(contacts, i, j, s, "a4-b4_b2")

    # 1E. Core Face A: alpha2 (49-65, kink at P57) -- beta2 (39/41-45) & beta3 (70-76)
    # Oriented alpha2: pre-kink 52C(-x,core), 53L(+x,core), 56L(0,core);
    # post-kink 59L(-x/0,core), 62F(-x,core), 63I(+x,core)
    for (i, j, s) in [
        (43, 56, 0.966),  # V43-L56 (dead-center core)
        (45, 56, 0.962),  # F45-L56 (dead-center core)
        (41, 59, 0.956),  # V41-L59 (L24-L42 equiv)
        (43, 59, 0.952),  # V43-L59 (dead-center core)
        (59, 72, 0.944),  # L59-V72 (dead-center core to b3)
        (63, 70, 0.942),  # I63-I70 (|70-63|=7, +x core to b3)
        (63, 72, 0.936),  # I63-V72 (+x core to b3)
        (41, 62, 0.934),  # V41-F62 (L24-I45 equiv)
        (41, 63, 0.908),  # V41-I63 (bottom b2-a2)
        (45, 53, 0.900),  # F45-L53 (top b2-a2)
        (53, 76, 0.892),  # L53-N76 (+x top a2 to b3)
        (56, 74, 0.885),  # L56-A74 (mid a2 to b3)
        (56, 72, 0.880),  # L56-V72 (mid a2 to b3)
        (43, 53, 0.876),  # V43-L53
        (59, 74, 0.872),  # L59-A74
        (62, 70, 0.868),  # F62-I70 (bottom a2-b3)
        (39, 63, 0.860),  # L39-I63 (bottom b2-a2)
        (62, 72, 0.855),  # F62-V72
        (39, 62, 0.840),  # L39-F62
        (52, 76, 0.832),  # C52-N76 (active-site base to b3 N76)
        (56, 76, 0.825),  # L56-N76
        (41, 56, 0.818),  # V41-L56
        (53, 74, 0.810),  # L53-A74
        (59, 70, 0.790),  # L59-I70
        (43, 62, 0.785),  # V43-F62
        (52, 74, 0.745),  # C52-A74
        (60, 72, 0.700),  # D60-V72 (+x side of a2)
        (60, 70, 0.680),  # D60-I70 (+x side of a2)
        (60, 74, 0.665),  # D60-A74
        (49, 76, 0.650),  # C49-N76
        (39, 59, 0.640),  # L39-L59
    ]:
        add_contact(contacts, i, j, s, "a2-b2_b3")

    # 1F. Core Face A: alpha2 -- alpha4 helix-helix packing
    # alpha2 -x face: 52C, 56L, 59L, 62F; alpha4 +x face: 136W, 139F, 143L, 147L
    for (i, j, s) in [
        (62, 143, 0.940),  # F62-L143 (direct -x to +x, I45-L107 equiv)
        (56, 136, 0.918),  # L56-W136 (direct top a2-a4)
        (59, 139, 0.912),  # L59-F139 (L42-L103 equiv)
        (59, 143, 0.904),  # L59-L143 (L42-L107 equiv)
        (62, 147, 0.896),  # F62-L147 (direct -x to +x bottom)
        (56, 139, 0.888),  # L56-F139 (mid-top a2-a4)
        (52, 136, 0.870),  # C52-W136 (top -x to +x)
        (62, 139, 0.845),  # F62-F139
        (62, 146, 0.830),  # F62-L146
        (63, 143, 0.822),  # I63-L143
        (63, 147, 0.812),  # I63-L147
        (53, 136, 0.800),  # L53-W136
        (59, 136, 0.792),  # L59-W136
        (55, 136, 0.740),  # E55-W136 (polar edge -x to +x)
        (58, 140, 0.660),  # S58-E140 (polar edge -x to +x)
        (54, 140, 0.640),  # K54-E140 (salt bridge across a2-a4 rim)
        (51, 136, 0.630),  # S51-W136
        (63, 146, 0.720),  # I63-L146
        (65, 147, 0.620),  # N65-L147
        (54, 137, 0.590),  # K54-E137 (rim salt bridge)
        (62, 144, 0.610),  # F62-I144
    ]:
        add_contact(contacts, i, j, s, "a2-a4")

    # =========================================================================
    # TIER 2: High confidence diagonal sheet pairs, beta5-alpha4, beta4-beta5
    # hairpin, beta1-beta3, and primary Face B core packing
    # =========================================================================

    # 2A. Diagonal cross-strand pairs on central sheet (b2-b4 and b2-b3)
    for (i, j, s) in [
        (44, 120, 0.930),  # F44-I120 (b2-b4 Face B diagonal, bulky)
        (45, 119, 0.906),  # F45-I119 (b2-b4 Face A diagonal, bulky)
        (43, 121, 0.890),  # V43-I121 (b2-b4 Face A diagonal)
        (41, 119, 0.875),  # V41-I119 (b2-b4 Face A diagonal)
        (42, 118, 0.840),  # L42-T118 (b2-b4 Face B diagonal)
        (43, 117, 0.825),  # V43-T117 (b2-b4 Face A diagonal)
        (42, 75,  0.898),  # L42-I75  (b2-b3 Face B diagonal)
        (44, 73,  0.894),  # F44-Y73  (b2-b3 Face B diagonal)
        (43, 72,  0.882),  # V43-V72  (b2-b3 Face A diagonal)
        (41, 70,  0.874),  # V41-I70  (b2-b3 Face A diagonal)
        (45, 74,  0.835),  # F45-A74  (b2-b3 Face A diagonal)
        (42, 71,  0.765),  # L42-S71  (b2-b3 Face B diagonal)
        (46, 75,  0.760),  # Q46-I75  (b2-b3 Face B C-end)
        (46, 118, 0.755),  # Q46-T118 (b2-b4 Face B C-end polar)
        (40, 120, 0.720),  # K40-I120 (b2-b4 Face B N-end)
        (39, 121, 0.735),  # L39-I121 (b2-b4 Face A N-end)
        (43, 76,  0.740),  # V43-N76  (b2-b3 Face A diagonal)
    ]:
        add_contact(contacts, i, j, s, "sheet_diag")

    # 2B. alpha4 -- beta5 (125-131, Face A: 126I, 128D, 130I; C-end 131L)
    for (i, j, s) in [
        (130, 138, 0.908),  # I130-F138 (direct -x, |j-i|=8)
        (130, 139, 0.896),  # I130-F139 (|j-i|=9)
        (128, 142, 0.888),  # D128-K142 (salt bridge, -x of a4 to b5!)
        (126, 143, 0.882),  # I126-L143 (bottom b5-a4)
        (126, 146, 0.874),  # I126-L146 (bottom b5-a4)
        (131, 138, 0.866),  # L131-F138 (|j-i|=7)
        (126, 139, 0.858),  # I126-F139
        (126, 142, 0.815),  # I126-K142 (edge)
        (130, 136, 0.805),  # I130-W136 (|j-i|=6)
        (131, 139, 0.795),  # L131-F139
        (128, 139, 0.780),  # D128-F139
        (128, 143, 0.770),  # D128-L143
        (128, 138, 0.760),  # D128-F138
        (130, 142, 0.730),  # I130-K142
        (126, 138, 0.710),  # I126-F138
        (130, 143, 0.700),  # I130-L143
    ]:
        add_contact(contacts, i, j, s, "a4-b5")

    # 2C. beta4 (117-122) -- beta5 (125-131) antiparallel hairpin (|j-i|>=6)
    # Note: (121,126) is |j-i|=5 (<6, skipped).
    for (i, j, s) in [
        (119, 126, 0.886),  # I119-I126 (Face A diag, |j-i|=7)
        (119, 130, 0.878),  # I119-I130 (Face A diag, |j-i|=11)
        (117, 130, 0.872),  # T117-I130 (Face A direct, |j-i|=13)
        (118, 129, 0.875),  # T118-R129 (Face B direct polar H-bond)
        (119, 128, 0.848),  # I119-D128 (Face A direct)
        (120, 127, 0.842),  # I120-K127 (Face B direct, |j-i|=7)
        (117, 128, 0.845),  # T117-D128 (Face A diag polar H-bond)
        (116, 131, 0.818),  # P116-L131 (P76-V91 equiv)
        (116, 130, 0.795),  # P116-I130
        (118, 131, 0.785),  # T118-L131 (Face B C-end)
        (120, 129, 0.780),  # I120-R129 (Face B diag)
        (118, 127, 0.765),  # T118-K127 (Face B diag polar)
        (121, 128, 0.750),  # I121-D128 (Face A diag, |j-i|=7)
        (117, 131, 0.715),  # T117-L131
        (115, 131, 0.675),  # T115-L131
    ]:
        add_contact(contacts, i, j, s, "b4-b5")

    # 2D. alpha2 -- beta4 edge (Face A, beta2 lies between them so secondary)
    for (i, j, s) in [
        (56, 119, 0.765),  # L56-I119
        (59, 119, 0.760),  # L59-I119
        (59, 121, 0.735),  # L59-I121
        (52, 119, 0.725),  # C52-I119
        (53, 117, 0.720),  # L53-T117
        (56, 117, 0.715),  # L56-T117
        (62, 121, 0.710),  # F62-I121
    ]:
        add_contact(contacts, i, j, s, "a2-b4")

    # 2E. beta1 (18-23) -- beta3 (70-76) parallel edge strands
    # Face B (buried under alpha1): (18A,71S), (20I,73Y), (22A,75I)
    # Face A (solvent edge): (19E,72V), (21S,74A), (23K,76N)
    for (i, j, s) in [
        (20, 73, 0.892),  # I20-Y73 (Face B direct, both bulky)
        (22, 75, 0.848),  # A22-I75 (Face B direct)
        (20, 75, 0.832),  # I20-I75 (Face B diag)
        (23, 76, 0.840),  # K23-N76 (Face A direct polar)
        (19, 72, 0.775),  # E19-V72 (Face A direct)
        (22, 73, 0.768),  # A22-Y73 (Face B diag)
        (18, 71, 0.745),  # A18-S71 (Face B direct, small)
        (19, 70, 0.735),  # E19-I70 (Face A diag)
        (20, 71, 0.725),  # I20-S71 (Face B diag)
        (18, 73, 0.715),  # A18-Y73 (Face B diag)
        (21, 74, 0.695),  # S21-A74 (Face A direct, small)
        (21, 72, 0.680),  # S21-V72 (Face A diag)
        (23, 74, 0.675),  # K23-A74 (Face A diag)
        (23, 60, 0.610),  # K23-D60 (Face A edge salt bridge b1-a2)
    ]:
        add_contact(contacts, i, j, s, "b1-b3")

    # 2F. alpha1 (25-35, buried 26L, 29A, 30V, 33A; edge 32L) -- Face B sheet
    for (i, j, s) in [
        (26, 75, 0.864),  # L26-I75 (F12-L58 equiv)
        (26, 73, 0.858),  # L26-Y73 (F12-A56 equiv)
        (30, 73, 0.854),  # V30-Y73 (V16-A56 equiv)
        (30, 42, 0.846),  # V30-L42 (V16-V25 equiv)
        (20, 26, 0.840),  # I20-L26 (|26-20|=6, I5-F12 equiv)
        (20, 30, 0.836),  # I20-V30 (I5-V16 equiv)
        (30, 75, 0.828),  # V30-I75 (V16-L58 equiv)
        (26, 44, 0.805),  # L26-F44 (top a1 to b2)
        (30, 44, 0.798),  # V30-F44 (mid a1 to b2)
        (33, 42, 0.790),  # A33-L42 (bottom a1 to b2)
        (33, 73, 0.784),  # A33-Y73 (bottom a1 to b3)
        (20, 33, 0.778),  # I20-A33 (b1 to a1)
        (20, 29, 0.772),  # I20-A29 (b1 to a1)
        (26, 42, 0.766),  # L26-L42
        (30, 71, 0.755),  # V30-S71
        (33, 71, 0.748),  # A33-S71
        (29, 73, 0.742),  # A29-Y73
        (22, 30, 0.736),  # A22-V30 (|30-22|=8)
        (20, 32, 0.730),  # I20-L32 (edge)
        (18, 30, 0.722),  # A18-V30
        (18, 33, 0.718),  # A18-A33
        (32, 73, 0.700),  # L32-Y73
        (32, 42, 0.692),  # L32-L42
        (22, 29, 0.688),  # A22-A29 (|29-22|=7)
        (34, 40, 0.680),  # D34-K40 (|40-34|=6, loop salt bridge!)
        (34, 71, 0.655),  # D34-S71 (polar edge)
        (26, 78, 0.740),  # L26-I78 (F12-I60 equiv)
        (30, 78, 0.695),  # V30-I78
    ]:
        add_contact(contacts, i, j, s, "a1-sheet")

    # 2G. Pre-cisPro (110Y-111A-112V-113F-114A-115T) & I78 -- Face B core
    # Matches 2TRX Y70-I72 and I60 packing behind beta2/beta3/beta4 on Face B
    for (i, j, s) in [
        (44, 113, 0.876),  # F44-F113 (F27-I72/R73 equiv, bulky aromatics)
        (44, 112, 0.870),  # F44-V112 (F27-I72 equiv)
        (113, 120, 0.862), # F113-I120 (|j-i|=7, pre-cisPro to b4 Face B)
        (112, 120, 0.856), # V112-I120 (|j-i|=8, I72-L80 equiv)
        (44, 78,  0.852),  # F44-I78  (F27-I60 conserved anchor)
        (75, 112, 0.844),  # I75-V112 (L58-I72 equiv)
        (75, 113, 0.838),  # I75-F113
        (42, 112, 0.822),  # L42-V112
        (42, 113, 0.816),  # L42-F113
        (44, 110, 0.802),  # F44-Y110
        (75, 110, 0.794),  # I75-Y110
        (112, 118, 0.788), # V112-T118 (|j-i|=6)
        (110, 120, 0.776), # Y110-I120
        (73, 112, 0.768),  # Y73-V112
        (46, 113, 0.762),  # Q46-F113
        (46, 78,  0.754),  # Q46-I78
        (78, 112, 0.746),  # I78-V112
        (78, 113, 0.740),  # I78-F113
        (78, 110, 0.732),  # I78-Y110
        (44, 114, 0.728),  # F44-A114
        (114, 120, 0.722), # A114-I120 (|j-i|=6)
        (46, 112, 0.715),  # Q46-V112
        (73, 113, 0.705),  # Y73-F113
        (42, 110, 0.695),  # L42-Y110
        (46, 110, 0.675),  # Q46-Y110
        (75, 111, 0.670),  # I75-A111
        (44, 111, 0.665),  # F44-A111
    ]:
        add_contact(contacts, i, j, s, "precisPro-core")

    # 2H. alpha3a (81-92, buried 83V, 84V, 87L, 91F; edge 86V, 88A, 90Q)
    # Packing on Face B against beta3, beta2, beta4, pre-cisPro, and alpha1
    for (i, j, s) in [
        (44, 87, 0.868),   # F44-L87  (dead-center a3a onto b2 F44)
        (44, 91, 0.860),   # F44-F91  (core aromatics Face B)
        (75, 83, 0.854),   # I75-V83  (N-half a3a onto b3 I75, |j-i|=8)
        (75, 87, 0.850),   # I75-L87  (mid a3a onto b3 I75)
        (42, 87, 0.844),   # L42-L87  (dead-center a3a onto b2 L42)
        (73, 83, 0.838),   # Y73-V83  (a3a onto b3 Y73)
        (73, 87, 0.834),   # Y73-L87  (a3a onto b3 Y73)
        (75, 84, 0.826),   # I75-V84  (|j-i|=9)
        (44, 84, 0.820),   # F44-V84
        (91, 112, 0.812),  # F91-V112 (C-end a3a to pre-cisPro)
        (91, 113, 0.808),  # F91-F113 (C-end a3a to pre-cisPro)
        (87, 112, 0.800),  # L87-V112 (a3a to pre-cisPro)
        (87, 113, 0.794),  # L87-F113
        (91, 120, 0.788),  # F91-I120 (a3a to b4 Face B)
        (87, 120, 0.782),  # L87-I120 (a3a to b4 Face B)
        (42, 91, 0.776),   # L42-F91
        (42, 84, 0.770),   # L42-V84
        (73, 84, 0.764),   # Y73-V84
        (75, 91, 0.758),   # I75-F91
        (91, 110, 0.752),  # F91-Y110
        (78, 84, 0.746),   # I78-V84  (|j-i|=6)
        (78, 87, 0.740),   # I78-L87  (|j-i|=9)
        (91, 118, 0.732),  # F91-T118
        (87, 118, 0.726),  # L87-T118
        (44, 83, 0.720),   # F44-V83
        (73, 86, 0.714),   # Y73-V86  (+x edge of a3a)
        (75, 86, 0.708),   # I75-V86
        (87, 110, 0.702),  # L87-Y110
        (44, 88, 0.696),   # F44-A88
        (73, 90, 0.690),   # Y73-Q90  (polar +x edge of a3a to Y73)
        (84, 112, 0.684),  # V84-V112
        (84, 113, 0.678),  # V84-F113
        (42, 83, 0.672),   # L42-V83
        (78, 91, 0.666),   # I78-F91
        (26, 83, 0.660),   # L26-V83  (a1-a3a Face B packing)
        (30, 83, 0.654),   # V30-V83  (a1-a3a)
        (30, 87, 0.648),   # V30-L87  (a1-a3a)
        (26, 87, 0.642),   # L26-L87  (a1-a3a)
        (26, 86, 0.636),   # L26-V86  (a1-a3a)
        (30, 86, 0.630),   # V30-V86  (a1-a3a)
        (42, 88, 0.624),   # L42-A88
        (75, 90, 0.618),   # I75-Q90
        (88, 120, 0.612),  # A88-I120
        (88, 112, 0.606),  # A88-V112
        (84, 120, 0.600),  # V84-I120
        (83, 112, 0.594),  # V83-V112
        (73, 91, 0.588),   # Y73-F91
        (26, 90, 0.575),   # L26-Q90
        (30, 91, 0.570),   # V30-F91
    ]:
        add_contact(contacts, i, j, s, "a3a-FaceB")

    # =========================================================================
    # TIER 4: Central insertion (93-109: hairpin 95-99 / 100-102 / 103-107)
    # and peripheral / lower-confidence packing (ranks ~150-279)
    # =========================================================================

    # 4A. Internal contacts of central insertion 93-109 (beta-hairpin model)
    # Note: (98,103) is |j-i|=5 (<6, skipped).
    for (i, j, s) in [
        (96, 105, 0.715),  # V96-I105 (cross-strand hydrophobic, |j-i|=9)
        (93, 105, 0.695),  # F93-I105 (hydrophobic anchor)
        (93, 103, 0.685),  # F93-L103
        (95, 106, 0.665),  # N95-T106 (cross-strand polar, |j-i|=11)
        (96, 103, 0.655),  # V96-L103 (diagonal, |j-i|=7)
        (98, 105, 0.650),  # V98-I105 (diagonal, |j-i|=7)
        (99, 105, 0.635),  # L99-I105 (|j-i|=6)
        (94, 108, 0.640),  # K94-D108 (cross-strand salt bridge)
        (94, 107, 0.615),  # K94-N107 (cross-strand polar)
        (93, 110, 0.645),  # F93-Y110
        (93, 112, 0.660),  # F93-V112
        (93, 113, 0.652),  # F93-F113
        (96, 112, 0.630),  # V96-V112
        (96, 113, 0.622),  # V96-F113
        (96, 110, 0.612),  # V96-Y110
        (98, 112, 0.608),  # V98-V112
        (98, 113, 0.602),  # V98-F113
        (98, 110, 0.598),  # V98-Y110
        (99, 112, 0.592),  # L99-V112
        (99, 110, 0.585),  # L99-Y110
        (103, 112, 0.648), # L103-V112 (|j-i|=9)
        (103, 113, 0.640), # L103-F113
        (103, 110, 0.628), # L103-Y110 (|j-i|=7)
        (105, 112, 0.638), # I105-V112 (|j-i|=7)
        (105, 113, 0.628), # I105-F113 (|j-i|=8)
        (99, 113, 0.580),  # L99-F113
    ]:
        add_contact(contacts, i, j, s, "ins_internal")

    # 4B. Central insertion (93-109) packing against alpha3a (83-91) & Face B sheet
    for (i, j, s) in [
        (87, 93,  0.652),  # L87-F93  (|j-i|=6)
        (87, 96,  0.638),  # L87-V96
        (87, 98,  0.626),  # L87-V98
        (87, 99,  0.618),  # L87-L99
        (87, 103, 0.634),  # L87-L103
        (87, 105, 0.628),  # L87-I105
        (91, 98,  0.624),  # F91-V98  (|j-i|=7)
        (91, 99,  0.616),  # F91-L99  (|j-i|=8)
        (91, 103, 0.642),  # F91-L103
        (91, 105, 0.636),  # F91-I105
        (84, 93,  0.600),  # V84-F93
        (84, 96,  0.592),  # V84-V96
        (84, 105, 0.586),  # V84-I105
        (83, 93,  0.578),  # V83-F93
        (83, 96,  0.572),  # V83-V96
        (83, 105, 0.566),  # V83-I105
        (92, 109, 0.616),  # D92-R109 (salt bridge)
        (89, 97,  0.610),  # E89-K97  (salt bridge)
        (89, 104, 0.496),  # E89-K104 (salt bridge)
        (85, 101, 0.488),  # K85-D101 (salt bridge)
        (85, 102, 0.482),  # K85-D102 (salt bridge)
        (93, 120, 0.524),  # F93-I120 (insertion to b4 Face B)
        (105, 120, 0.518), # I105-I120
        (103, 120, 0.514), # L103-I120
        (96, 120, 0.494),  # V96-I120
        (98, 120, 0.490),  # V98-I120
        (44, 93,  0.530),  # F44-F93  (insertion to b2 Face B)
        (44, 105, 0.504),  # F44-I105
        (44, 103, 0.498),  # F44-L103
        (42, 93,  0.484),  # L42-F93
        (75, 93,  0.502),  # I75-F93
        (75, 105, 0.480),  # I75-I105
        (105, 118, 0.476), # I105-T118
        (103, 118, 0.472), # L103-T118
        (93, 118, 0.468),  # F93-T118
        (99, 120, 0.464),  # L99-I120
        (91, 97,  0.460),  # F91-K97  (|j-i|=6)
        (88, 96,  0.456),  # A88-V96
        (88, 105, 0.452),  # A88-I105
        (88, 103, 0.448),  # A88-L103
        (109, 118, 0.444), # R109-T118 (polar)
        (108, 122, 0.440), # D108-K122 (salt bridge)
        (101, 122, 0.436), # D101-K122 (salt bridge)
        (102, 122, 0.432), # D102-K122 (salt bridge)
        (109, 120, 0.428), # R109-I120
        (110, 118, 0.568), # Y110-T118 (|j-i|=8)
        (110, 116, 0.540), # Y110-P116 (|j-i|=6)
        (110, 122, 0.424), # Y110-K122
        (112, 122, 0.420), # V112-K122
        (113, 119, 0.416), # F113-I119 (|j-i|=6, edge)
    ]:
        add_contact(contacts, i, j, s, "ins-FaceB")

    # 4C. Additional plausible peripheral core & rim contacts to ensure rich
    # ranking through N=279
    for (i, j, s) in [
        (39, 72,  0.580),  # L39-V72  (b2-b3 Face A diag)
        (39, 144, 0.465),  # L39-I144
        (41, 144, 0.460),  # V41-I144
        (40, 73,  0.560),  # K40-Y73  (b2-b3 Face B diag)
        (40, 118, 0.470),  # K40-T118
        (40, 33,  0.545),  # A33-K40  (|j-i|=7)
        (33, 44,  0.550),  # A33-F44
        (32, 71,  0.520),  # L32-S71
        (29, 75,  0.540),  # A29-I75
        (29, 42,  0.535),  # A29-L42
        (25, 75,  0.515),  # T25-I75
        (25, 73,  0.510),  # T25-Y73
        (26, 71,  0.505),  # L26-S71
        (33, 75,  0.500),  # A33-I75
        (39, 66,  0.495),  # L39-H66  (bottom loop)
        (66, 147, 0.485),  # H66-L147 (bottom rim)
        (66, 146, 0.475),  # H66-L146
        (63, 69,  0.525),  # I63-K69  (|j-i|=6, loop base)
        (62, 69,  0.515),  # F62-K69  (|j-i|=7)
        (64, 70,  0.505),  # Q64-I70  (|j-i|=6)
        (65, 72,  0.455),  # N65-V72
        (53, 119, 0.565),  # L53-I119
        (52, 121, 0.450),  # C52-I121
        (56, 121, 0.530),  # L56-I121
        (59, 117, 0.520),  # L59-T117
        (62, 119, 0.510),  # F62-I119
        (63, 121, 0.490),  # I63-I121
        (117, 143, 0.480), # T117-L143
        (119, 146, 0.555), # I119-L146
        (121, 136, 0.445), # I121-W136
        (125, 146, 0.478), # M125-L146 (hairpin base to C-end a4)
        (125, 143, 0.468), # M125-L143
        (125, 139, 0.458), # M125-F139
        (126, 147, 0.472), # I126-L147
        (131, 142, 0.462), # L131-K142
        (131, 143, 0.454), # L131-L143
        (127, 142, 0.410), # K127-K142 (same charge - will be penalized)
        (129, 140, 0.446), # R129-E140 (salt bridge edge)
        (129, 137, 0.442), # R129-E137 (salt bridge edge)
        (128, 136, 0.486), # D128-W136
        (128, 146, 0.466), # D128-L146
        (130, 146, 0.450), # I130-L146
        (115, 136, 0.535), # T115-W136 (cis-Pro loop to top of a4)
        (116, 136, 0.560), # P116-W136 (cis-Pro to top of a4)
        (116, 138, 0.545), # P116-F138
        (116, 139, 0.525), # P116-F139
        (45, 130, 0.438),  # F45-I130 (across b4, distant - low)
        (43, 146, 0.542),  # V43-L146
        (43, 147, 0.528),  # V43-L147
        (45, 143, 0.532),  # F45-L143
        (56, 143, 0.540),  # L56-L143
        (59, 146, 0.536),  # L59-L146
        (59, 147, 0.522),  # L59-L147
        (53, 139, 0.518),  # L53-F139
        (52, 139, 0.512),  # C52-F139
        (49, 136, 0.508),  # C49-W136
        (50, 136, 0.488),  # P50-W136
        (46, 52,  0.595),  # Q46-C52  (|j-i|=6, active-site loop)
        (46, 53,  0.555),  # Q46-L53  (|j-i|=7)
        (47, 53,  0.510),  # N47-L53  (|j-i|=6)
        (47, 116, 0.590),  # N47-P116 (active-site loop to cis-Pro)
        (47, 115, 0.570),  # N47-T115
        (47, 117, 0.545),  # N47-T117
        (46, 117, 0.550),  # Q46-T117
        (46, 119, 0.460),  # Q46-I119
        (47, 76,  0.520),  # N47-N76  (polar rim)
        (47, 113, 0.495),  # N47-F113
        (13, 20,  0.415),  # V13-I20  (|j-i|=7, possible N-term hairpin)
        (13, 22,  0.405),  # V13-A22
        (13, 73,  0.395),  # V13-Y73
        (15, 22,  0.390),  # E15-A22
        (15, 23,  0.400),  # E15-K23  (salt bridge if N-term folds back)
        (12, 19,  0.385),  # K12-E19  (salt bridge if N-term folds back)
        (16, 24,  0.380),  # K16-D24  (salt bridge)
        (19, 25,  0.375),  # E19-T25  (|j-i|=6)
        (22, 33,  0.485),  # A22-A33
        (22, 32,  0.478),  # A22-L32
        (18, 26,  0.482),  # A18-L26
        (18, 29,  0.474),  # A18-A29
        (23, 78,  0.466),  # K23-I78
        (23, 79,  0.492),  # K23-D79  (salt bridge b1 C-end to b3+3 D79)
        (20, 78,  0.470),  # I20-I78
        (22, 78,  0.462),  # A22-I78
        (74, 83,  0.456),  # A74-V83
        (76, 83,  0.452),  # N76-V83  (|j-i|=7)
        (78, 86,  0.476),  # I78-V86  (|j-i|=8)
        (78, 88,  0.450),  # I78-A88
        (79, 85,  0.484),  # D79-K85  (|j-i|=6, salt bridge!)
        (79, 109, 0.435),  # D79-R109 (salt bridge)
        (80, 86,  0.442),  # N80-V86  (|j-i|=6)
        (80, 90,  0.430),  # N80-Q90
        (26, 91,  0.495),  # L26-F91
        (26, 84,  0.500),  # L26-V84
        (30, 84,  0.496),  # V30-V84
        (33, 83,  0.440),  # A33-V83
        (33, 87,  0.438),  # A33-L87
        (32, 83,  0.432),  # L32-V83
        (32, 87,  0.428),  # L32-L87
        (28, 89,  0.422),  # K28-E89  (surface salt bridge a1-a3a)
        (31, 89,  0.418),  # K31-E89  (surface salt bridge a1-a3a)
        (24, 85,  0.414),  # D24-K85  (surface salt bridge)
        (40, 121, 0.425),  # K40-I121
        (42, 122, 0.418),  # L42-K122
        (39, 120, 0.412),  # L39-I120
        (39, 119, 0.408),  # L39-I119
    ]:
        add_contact(contacts, i, j, s, "peripheral")

    return contacts


def main():
    contacts = build_contacts()
    # Sort descending by score, breaking ties deterministically by (-|j-i|, i, j)
    ranked = sorted(
        contacts.items(),
        key=lambda kv: (-round(kv[1][0], 6), -(kv[0][1] - kv[0][0]), kv[0][0], kv[0][1]),
    )

    if len(ranked) < N_PAIRS:
        raise RuntimeError(f"Only generated {len(ranked)} contacts, need {N_PAIRS}")

    selected = ranked[:N_PAIRS]

    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        for (i, j), (score, _reason) in selected:
            f.write(f"{i} {j} {score:.4f}\n")

    print(f"Wrote {len(selected)} contacts to {out_path}")
    print(f"Total candidates built: {len(ranked)}")


if __name__ == "__main__":
    main()
