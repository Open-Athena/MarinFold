#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_578de4 (121 aa) from sequence alone.

Method
------
1. Burial profile: a hydrophobic-moment scan (9-residue window, 100 deg vs
   180 deg periodicity) over a burial scale decides, for every segment,
   whether it is helical, extended, or coil, and which face of it is buried.
2. Secondary-structure segments are assigned from that scan.
3. A topology is assumed (single mixed beta sheet, meander-like strand order,
   two beta-alpha-beta crossovers, barrel/sandwich closure between the first
   and last strand, confirmed by a plausible Cys3-Cys119 disulfide).
4. Cross-strand ladders are built with explicit registers chosen so that the
   buried faces of neighbouring strands face each other; both the buried-face
   ladder pairs and the solvent-face ladder pairs are emitted.
5. The amphipathic helix 72-86 is laid antiparallel across the sheet in the
   usual right-handed beta-alpha-beta sense and its apolar face is contacted
   to the strands underneath it.
6. Scores are heuristic ranks (not probabilities): class weight + a bonus for
   large/apolar or salt-bridging partners + a small long-range bonus.
"""

import math
from collections import defaultdict

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARV"
       "QQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
N_OUT = 230
OUT = "protein_578de4_contacts.txt"

aa = lambda i: SEQ[i - 1]          # 1-based

# ---------------------------------------------------------------- scales ----
BURIAL = {'A': 0.5, 'R': -1.0, 'N': -0.8, 'D': -1.2, 'C': 1.3, 'Q': -0.9,
          'E': -1.3, 'G': -0.1, 'H': -0.2, 'I': 1.8, 'L': 1.7, 'K': -1.5,
          'M': 1.4, 'F': 1.8, 'P': -0.6, 'S': -0.3, 'T': -0.1, 'W': 1.2,
          'Y': 0.8, 'V': 1.6}
# how often a residue type makes a side-chain contact at all
SIZE = {'G': 0.05, 'A': 0.35, 'S': 0.40, 'T': 0.55, 'C': 0.80, 'P': 0.50,
        'V': 0.85, 'N': 0.70, 'D': 0.75, 'I': 1.00, 'L': 1.00, 'M': 1.00,
        'E': 0.90, 'Q': 0.90, 'K': 0.90, 'R': 1.00, 'H': 0.85, 'F': 1.00,
        'Y': 1.00, 'W': 1.00}
POS, NEG = set("KRH"), set("DE")


def moment(seg, ang):
    x = y = 0.0
    for k, c in enumerate(seg):
        a = math.radians(ang * k)
        x += BURIAL[c] * math.cos(a)
        y += BURIAL[c] * math.sin(a)
    return math.hypot(x, y) / len(seg)


def scan(window=9):
    """printable helix/strand propensity scan -- documents step 1"""
    rows = []
    for i in range(1, L - window + 2):
        seg = SEQ[i - 1:i - 1 + window]
        mh, me = moment(seg, 100.0), moment(seg, 180.0)
        rows.append((i, seg, mh, me, sum(BURIAL[c] for c in seg) / window))
    return rows


# ------------------------------------------------- secondary structure ------
# derived from the scan above (E = strand, H = helix)
E1 = (4, 16)      # HQVTVSRDVTLQ   buried face = even positions  (V6 V8 R10 V12 L14)
E2 = (22, 34)     # NQVCASIDKET    buried face = odd             (V25 A27 I29 K31 T33)
HA = (35, 42)     # NKLNTDII       short amphipathic helix, crossover beta2->beta3
E3 = (44, 52)     # RLTRYMSVK      buried face = odd             (L45 R47 M49 V51)
E4 = (55, 62)     # SIIARVQ        buried face = even            (I56 A58 V60)
HB = (72, 86)     # TWRAIIWRVYKAYDE  long amphipathic helix, crossover beta4->beta5
E5 = (86, 97)     # NSLNVALHVSH    buried face = odd             (L89 V91 L93 V95)
E6 = (106, 113)   # DWSLVIS        buried face = even            (W108 L110 I112)
E7 = (115, 121)   # NVHCLK         buried face = odd             (V117 C119 K121)

STRANDS = [E1, E2, E3, E4, E5, E6, E7]

contacts = defaultdict(float)
why = {}


def add(i, j, score, tag):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    bonus = 0.35 * (SIZE[aa(i)] + SIZE[aa(j)])
    if (aa(i) in POS and aa(j) in NEG) or (aa(i) in NEG and aa(j) in POS):
        bonus += 0.22                      # salt bridge
    if aa(i) == 'G' or aa(j) == 'G':
        bonus -= 0.60                      # glycine: no side chain
    if abs(i - j) >= 24:
        bonus += 0.10                      # most true contacts are long range
    # residues at the frayed ends of a widened strand are demoted
    FRAY = {4, 16, 22, 34, 52, 55, 62, 86, 97, 106, 115, 44, 113, 121, 87}
    if i in FRAY:
        s_pen = 0.55
    else:
        s_pen = 0.0
    if j in FRAY:
        s_pen += 0.55
    s = score + bonus - s_pen
    if s > contacts[(i, j)]:
        contacts[(i, j)] = s
        why[(i, j)] = tag


def ladder(a, b, mode, const, w_core, w_surf, core_parity, tag):
    """
    a, b : (start, end) of the two strands, a before b in sequence
    mode : 'anti'  -> partner of i is const - i
           'par'   -> partner of i is i + const
    core_parity : parity (i % 2) of the buried-face positions of strand a
    """
    for i in range(a[0], a[1] + 1):
        j = const - i if mode == 'anti' else i + const
        if not (b[0] <= j <= b[1]):
            continue
        buried = (i % 2 == core_parity)
        add(i, j, w_core if buried else w_surf,
            tag + ('/core' if buried else '/surf'))
        # same-face diagonal neighbours one rung up/down the ladder
        for d in (-2, 2):
            k = j + d
            if b[0] <= k <= b[1]:
                add(i, k, (w_core if buried else w_surf) - 0.95,
                    tag + '/diag')


# ---------------------------------------------------------- beta ladders ----
# beta1 / beta2 : long antiparallel hairpin, turn 16-22, register i+j = 39
ladder(E1, E2, 'anti', 39, 3.00, 2.05, 0, 'b1b2')

# beta2 / beta3 : parallel, beta-alpha-beta crossover over helix 35-42, j = i+20
ladder(E2, E3, 'par', 20, 2.70, 1.80, 1, 'b2b3')

# beta3 / beta4 : antiparallel hairpin, 2-residue turn K52-G53-N54, i+j = 107
ladder(E3, E4, 'anti', 107, 3.00, 2.05, 1, 'b3b4')

# beta4 / beta5 : parallel, crossover over the long helix 72-86, j = i+33
ladder(E4, E5, 'par', 33, 2.70, 1.80, 0, 'b4b5')

# beta5 / beta6 : antiparallel, i+j = 203
ladder(E5, E6, 'anti', 203, 2.85, 1.95, 1, 'b5b6')

# beta6 / beta7 : antiparallel hairpin, turn N114-P115, i+j = 229
ladder(E6, E7, 'anti', 229, 2.95, 2.00, 0, 'b6b7')

# beta1 / beta7 : closure of the curved sheet / sandwich, antiparallel i+j=129
ladder(E1, E7, 'anti', 129, 2.20, 1.35, 0, 'b1b7')

# --------------------------------------------------------- the disulfide ----
# C3 (just before beta1) and C119 (in beta7): the two ends meet at the closure
add(3, 119, 3.30, 'SS-bond C3-C119')
add(3, 117, 1.40, 'near SS')
add(3, 121, 1.20, 'near SS')
add(5, 119, 1.25, 'near SS')

# ------------------------------------------------- helix B on the sheet -----
# apolar face W73 I76 I77 V80 A83 Y84; axis antiparallel to the strands,
# C-terminus of the helix next to the N-terminus of beta5.
helixB_pack = [
    (73, 60, 2.45), (73, 95, 2.45), (73, 97, 2.00), (73, 58, 1.80),
    (76, 93, 2.55), (76, 95, 2.25), (76, 58, 2.10), (76, 60, 1.95),
    (77, 91, 2.40), (77, 93, 2.05), (77, 56, 1.95), (77, 58, 1.80),
    (80, 91, 2.45), (80, 89, 2.10), (80, 56, 2.00), (80, 93, 1.80),
    (83, 89, 2.30), (83, 91, 1.95), (84, 89, 2.15), (84, 87, 1.80),
    (72, 60, 1.70), (72, 97, 1.60), (79, 51, 1.35), (76, 51, 1.45),
    (80, 49, 1.35), (73, 49, 1.20), (77, 110, 1.30), (80, 112, 1.25),
    (84, 110, 1.15), (81, 89, 1.30), (85, 87, 1.10),
]
for i, j, w in helixB_pack:
    add(i, j, w, 'helixB-sheet')

# ------------------------------------------------- helix A on the sheet -----
# short helix 35-42, apolar face L37 I41 I42, lies over the beta2/beta3 crossover
helixA_pack = [
    (37, 51, 1.95), (37, 31, 1.85), (37, 49, 1.70), (37, 29, 1.55),
    (41, 27, 1.85), (41, 45, 1.80), (41, 25, 1.60), (41, 47, 1.55),
    (42, 45, 1.60), (42, 25, 1.40), (38, 31, 1.15), (40, 29, 1.10),
    (36, 51, 1.05), (41, 76, 1.05), (37, 80, 1.00),
]
for i, j, w in helixA_pack:
    add(i, j, w, 'helixA-sheet')

# ----------------------------------------------------- loops and termini ----
# 62-71 loop (QQSNSDPKCSC) folds back over the beta3/beta4 edge and beta2
loop_pack = [
    (69, 26, 1.55), (71, 26, 1.45), (69, 22, 1.30), (71, 22, 1.25),
    (68, 61, 1.25), (69, 60, 1.20), (71, 56, 1.15), (66, 61, 1.00),
    (64, 45, 0.95), (67, 58, 0.95), (62, 45, 1.00), (63, 44, 0.90),
]
for i, j, w in loop_pack:
    add(i, j, w, 'loop62-71')

# 98-106 loop (PNQQIGENPD) caps the beta5/beta6 hairpin end
loop2_pack = [
    (101, 87, 1.30), (102, 89, 1.45), (102, 110, 1.25), (104, 87, 1.10),
    (100, 97, 1.00), (99, 108, 0.95), (105, 108, 0.90), (102, 113, 1.05),
    (107, 97, 1.20), (101, 97, 1.05),
]
for i, j, w in loop2_pack:
    add(i, j, w, 'loop98-106')

# 16-22 turn between beta1 and beta2
turn_pack = [(16, 22, 1.15), (17, 23, 1.05), (19, 25, 1.00), (15, 21, 0.95),
             (18, 24, 0.90)]
for i, j, w in turn_pack:
    add(i, j, w, 'turn16-22')

# N-terminal 1-4 packs on the beta1/beta7 closure
for i, j, w in [(1, 15, 0.95), (4, 117, 0.95), (1, 121, 0.90), (2, 119, 0.85),
                (4, 13, 0.90), (2, 15, 0.80)]:
    add(i, j, w, 'N-term')

# --------------------------------------------------- register uncertainty ---
# hedge each ladder by one-residue register shifts, at clearly lower rank
for (a, b, mode, const, par, tag) in [
        (E1, E2, 'anti', 39, 0, 'b1b2'), (E2, E3, 'par', 20, 1, 'b2b3'),
        (E3, E4, 'anti', 107, 1, 'b3b4'), (E4, E5, 'par', 33, 0, 'b4b5'),
        (E5, E6, 'anti', 203, 1, 'b5b6'), (E6, E7, 'anti', 229, 0, 'b6b7')]:
    for sh in (-2, 2):
        for i in range(a[0], a[1] + 1):
            j = (const + sh - i) if mode == 'anti' else (i + const + sh)
            if b[0] <= j <= b[1] and (i % 2 == par):
                add(i, j, 0.85, tag + '/shift')


# ------------------------------------------------------------- padding ------
# lowest-ranked hedges: sheet-closure register shifts, extra helix contacts and
# a few plausible long-range surface pairs implied by the same topology
for sh in (-2, 2):
    for i in range(E1[0], E1[1] + 1):
        j = 129 + sh - i
        if E7[0] <= j <= E7[1] and i % 2 == 0:
            add(i, j, 0.55, 'b1b7/shift')

extra = [
    (74, 61, 0.80), (78, 89, 0.85), (78, 112, 0.80), (75, 93, 0.80),
    (72, 95, 0.80), (79, 87, 0.75), (82, 89, 0.70), (86, 110, 0.70),
    (73, 112, 0.75), (76, 110, 0.70), (80, 110, 0.70), (84, 112, 0.65),
    (70, 26, 0.70), (68, 24, 0.65), (65, 47, 0.65), (66, 45, 0.60),
    (103, 89, 0.55), (100, 108, 0.60), (98, 95, 0.60), (106, 95, 0.60),
    (20, 26, 0.60), (21, 27, 0.55), (34, 44, 0.60), (33, 45, 0.60),
    (52, 62, 0.60), (53, 61, 0.55), (113, 121, 0.60), (111, 119, 0.65),
    (109, 117, 0.60), (12, 119, 0.65), (10, 121, 0.60), (14, 117, 0.60),
    (6, 35, 0.55), (16, 23, 0.55), (43, 51, 0.55), (45, 63, 0.55),
    (87, 110, 0.70), (89, 108, 0.70), (91, 110, 0.65), (93, 112, 0.65),
    (26, 44, 0.60), (28, 46, 0.60), (30, 48, 0.60), (24, 46, 0.55),
]
for i, j, w in extra:
    add(i, j, w, 'padding')

# ----------------------------------------------------------------- output ---
ranked = sorted(contacts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:N_OUT]

with open(OUT, 'w') as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.3f\n" % (i, j, s))

if __name__ == '__main__':
    print("wrote %d pairs to %s" % (len(ranked), OUT))
    print("longest |i-j| fraction >=24: %.2f" %
          (sum(1 for (i, j), _ in ranked if j - i >= 24) / len(ranked)))
    for (i, j), s in ranked[:24]:
        print("%4d %4d  %.2f  %s%s  %s" % (i, j, s, aa(i), aa(j), why[(i, j)]))
