#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_b7fb7f (100 aa).

IDENTIFICATION (from memory, no database lookup):
  QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE

  This is an immunoglobulin V-set (variable) domain -- antibody/TCR-like.
  Diagnostic motifs:
      ...K V A I S C ...      Cys15  = Kabat Cys23   (canonical intradomain Cys)
      ... W F R Q ...         Trp25  = Kabat Trp35   (core Trp over the disulfide)
      ... E D S G K Y Y C     Glu73/Asp74 = Kabat 81/82,  Tyr78 Tyr79 Cys80 = Kabat 86/87/88
      ... F G ...             Phe90 G91 = Kabat 98/99 (J-segment "FGxG")
  Alignment to a Vkappa framework is essentially gapless over FR3:
      ours  62 KVTLTVKD 69     Vk  70 DFTLTISS 77
      ours  73 EDSGKYYC 80     Vk  81 EDFATYYC 88
  so Kabat = ours + 8 (FR1, FR3, FR4) and ours + 10 (FR2/CDR1 region,
  CDR1 is 2 residues short, CDR2 2 residues long).
  The chain starts at Kabat 9, i.e. strand A proper is absent; the domain
  begins at strand A'.

TOPOLOGY ASSUMED (standard Ig V-set beta sandwich):
  sheet 1 (back) :  D (50-55) - E (62-68) - B (10-18)           [A missing]
  sheet 2 (front):  C' (35-40) - C (22-29) - F (76-82) - G (90-99) - A' (2-7)
  all pairs antiparallel except A'||G (parallel).
  Registers fixed by the conserved anchors:
      B-E   i+j = 78    (C15<->V63, I13<->L65, V11<->V67)
      D-E   i+j = 117   (Y54<->V63)
      C-F   i+j = 105   (W25<->C80, R27<->Y78, F26<->Y79)
      C-C'  i+j = 63    (W25<->V38, R27<->F36)
      F-G   i+j = 170   (C80<->F90, Y78<->K92)
      A'-G  j = i+91    (V5<->Y96)  parallel
  Buried (core-facing) faces follow from these registers and agree with
  the hydrophobic periodicity of every segment:
      B   11,13,15,17   V I C L
      E   63,65,67      V L V
      D   50,52,54      A D Y
      C   23,25,27,29   V W R G
      C'  36,38,40      F V I
      F   76,78,80,82   G Y C M
      G   90,92,94,96,98  F K Q Y V
      A'  3,5,7         T V E

SCORING: heuristic ranks, not probabilities.
  - explicit anchor contacts (disulfide, Trp-core, CDR3 stem) get fixed weights
  - beta-ladder contacts: same sheet, adjacent strands, same face,
    weighted by |height| mismatch along the strands
  - cross-sheet core packing: sheet-1 inner face x sheet-2 inner face,
    weighted by strand-index offset (sheet2 index ~ sheet1 index + 0.5)
    and by height mismatch
  - a manual list of loop / CDR / salt-bridge contacts
  - everything multiplied by a residue-type weight (Gly ~ 0, Ala/Ser/Thr low,
    large residues 1.0) because Gly has no side chain.
"""

import math, os

SEQ = ("QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADK"
       "SSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE")
L = len(SEQ)
assert L == 100, L
N_OUT = 190
OUTDIR = os.path.dirname(os.path.abspath(__file__))

aa = lambda i: SEQ[i - 1]

# ---------------------------------------------------------------- residue weights
W = {'G': 0.10, 'A': 0.45, 'S': 0.45, 'T': 0.55, 'P': 0.60, 'C': 0.90,
     'V': 0.95, 'D': 0.95, 'N': 0.95, 'H': 1.00, 'E': 1.00, 'Q': 1.00,
     'K': 1.00, 'R': 1.00, 'I': 1.00, 'L': 1.00, 'M': 1.00, 'F': 1.00,
     'Y': 1.00, 'W': 1.00}
pw = lambda i, j: math.sqrt(W[aa(i)] * W[aa(j)])

# ---------------------------------------------------------------- strand model
# name -> (sheet, strand index within sheet, residue list,
#          inner-face parity, height function)
STR = {
    'D':  (1, 0, range(50, 56), 0, lambda i: i - 52),
    'E':  (1, 1, range(62, 69), 1, lambda i: 65 - i),
    'B':  (1, 2, range(10, 19), 1, lambda i: i - 13),
    "C'": (2, 1, range(35, 41), 0, lambda i: i - 37),
    'C':  (2, 2, range(22, 30), 1, lambda i: 26 - i),
    'F':  (2, 3, range(76, 83), 0, lambda i: i - 79),
    'G':  (2, 4, range(90, 100), 0, lambda i: 91 - i),
    "A'": (2, 5, range(2, 8),   1, lambda i: -i),
}

info = {}                      # res -> (sheet, si, height, inner?)
for nm, (sh, si, rng, par, hf) in STR.items():
    for i in rng:
        info[i] = (sh, si, hf(i), (i % 2) == par)

# how much we trust each ladder: A' is frayed (the chain starts at Kabat 9,
# strand A proper is absent) and the D strand sits in the irregular
# "SGSG"-like loop region, so both are down-weighted.
LADDER_CONF = {("A'", 'G'): 0.70, ('D', 'E'): 0.85}

scores = {}
def put(i, j, s, tilt=True):
    if j < i:
        i, j = j, i
    if j - i < 6:
        return
    # ~3/4 of true side-chain contacts are |i-j| >= 24, so tilt mildly
    # against the short-range beta-hairpin ladder pairs.
    sep = j - i
    f = (0.85 if sep < 12 else (0.95 if sep < 24 else 1.0)) if tilt else 1.0
    s = s * pw(i, j) * f
    if s > scores.get((i, j), 0.0):
        scores[(i, j)] = s

# ---------------------------------------------------------------- beta ladders
# adjacent strands in the same sheet, residues on the same face
for a in STR:
    for b in STR:
        if a >= b:
            continue
        sa, ia, ra, pa, ha = STR[a]
        sb, ib, rb, pb, hb = STR[b]
        if sa != sb or abs(ia - ib) != 1:
            continue
        conf = LADDER_CONF.get(tuple(sorted((a, b))), 1.0)
        for i in ra:
            for j in rb:
                ini, inj = info[i][3], info[j][3]
                if ini != inj:
                    continue           # opposite faces of the sheet
                dh = abs(info[i][2] - info[j][2])
                base = 3.0 if ini else 1.7      # core face vs solvent face
                put(i, j, conf * base * math.exp(-(dh / 1.45) ** 2))

# ---------------------------------------------------------------- cross-sheet core
for i, (sh_i, si_i, h_i, in_i) in info.items():
    for j, (sh_j, si_j, h_j, in_j) in info.items():
        if sh_i != 1 or sh_j != 2 or not (in_i and in_j):
            continue
        ds = si_j - si_i - 0.5          # sheet-2 strands sit ~half a strand over
        dh = h_i - h_j
        put(i, j, 4.2 * math.exp(-(ds / 0.90) ** 2) * math.exp(-(dh / 2.3) ** 2))

# ---------------------------------------------------------------- explicit anchors
ANCHOR = [
    (15, 80, 12.0),   # Cys23-Cys88 intradomain disulfide
    (25, 80, 7.0),    # Trp35 stacks on the disulfide
    (15, 25, 6.2),    # Trp35 - Cys23
    (25, 78, 4.2),    # Trp35 - Tyr86
    (13, 25, 4.0),    # Ile21 - Trp35 (B over C)
    (26, 88, 3.4),    # Tyr36 - Leu96  (classic V-domain pair)
    (82, 88, 3.2),    # Kabat 90 - 96, CDR3 stem ladder
    (80, 90, 3.3),    # Cys88 - Phe98
    (26, 79, 3.1),    # Tyr36 - Tyr87, outer-face aromatic pair
    (24, 81, 2.2),    # Kabat 34 - 89
    (81, 89, 2.0),    # Kabat 89 - 97, CDR3 stem
    (63, 81, 2.0),    # Kabat 71 - 89 (Vernier 71 under CDR3)
    (23, 81, 1.7),    # Kabat 33 - 89
    (26, 81, 1.7),    # Kabat 36 - 89
    (36, 88, 1.6),    # Kabat 46 - 96
    (23, 88, 1.3),    # Kabat 33 - 96
    (26, 83, 1.3),    # Kabat 36 - 91
    (24, 88, 1.2),    # Kabat 34 - 96
    (17, 25, 1.9),    # CDR1 Leu (Kabat 27) into the core, onto Trp35
    (17, 80, 1.4),
    (17, 63, 1.3),    # CDR1 Leu - Kabat 71
    (23, 63, 2.3),
    (54, 63, 2.6),    # Kabat 62 - 71, D/E inner ladder (aromatic/beta pair)
    (52, 65, 1.5),    # Kabat 33 - 71
    (18, 25, 0.9),
    (18, 23, 0.8),
    (19, 63, 0.8),
    (24, 63, 1.0),
    (70, 11, 1.4),    # Kabat 78 (buried Leu/Phe) onto bottom core
    (70, 50, 1.0),
    (70, 98, 1.0),    # Kabat 78 - 106
    (11, 98, 1.0),    # Kabat 19 - 106
    (11, 96, 0.9),    # Kabat 19 - 104
    (13, 96, 0.6),
    (5, 98, 1.0),     # Kabat 13 - 106
    (3, 96, 0.8),
    (43, 54, 1.1),    # CDR2 Ile onto Tyr62
    (40, 54, 1.6),
    (39, 54, 0.9),    # Kabat 49 - 62
    (37, 54, 0.8),
    (39, 44, 0.6),    # Kabat 49 onto CDR2
    (39, 42, 0.5),
    (46, 36, 0.5),
    (27, 74, 1.0),    # buried Arg37/38 - Asp82 salt bridge
    (27, 73, 0.8),
    (62, 73, 0.9),    # surface salt bridges
    (62, 74, 0.7),
    (52, 58, 0.7),
    (51, 57, 0.6),
    (20, 30, 0.6),
    (21, 31, 0.6),
    (84, 95, 0.6),
    (86, 95, 0.6),
    (4, 99, 0.8),
    (4, 100, 0.6),
    (2, 96, 0.5),
    (45, 53, 0.4),
    (47, 53, 0.4),
    (44, 37, 0.4),
    (33, 21, 0.4),
    (30, 35, 0.0),    # too close, dropped by the |i-j| filter
    (81, 88, 0.7),
    (85, 36, 0.3),
    (87, 26, 0.3),
    (89, 94, 0.5),
    (83, 96, 0.4),
]
# anchors are already hand-ranked: no sequence-separation tilt
for i, j, s in ANCHOR:
    put(i, j, s, tilt=False)

# ---------------------------------------------------------------- rank & write
ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
ranked = [r for r in ranked if r[1] > 0][:N_OUT]
assert len(ranked) == N_OUT, len(ranked)

lo = ranked[-1][1]
hi = ranked[0][1]
with open(os.path.join(OUTDIR, "protein_b7fb7f_contacts.txt"), "w") as fh:
    for (i, j), s in ranked:
        norm = 0.05 + 0.94 * (math.log(s) - math.log(lo)) / (math.log(hi) - math.log(lo))
        fh.write("%d %d %.3f\n" % (i, j, norm))

print("wrote %d pairs" % len(ranked))
for k, ((i, j), s) in enumerate(ranked[:30], 1):
    print("%3d  %3d %-2s %3d %-2s  %.3f" % (k, i, aa(i), j, aa(j), s))
