#!/usr/bin/env python3
"""
De-novo side-chain contact prediction for protein_731470 (186 aa).

Approach
--------
1. Secondary structure from local pattern analysis (hydrophobic moment at
   100 deg / 180 deg, Pro/Gly placement, charge/polar periodicity).
2. Burial assignment: for each predicted strand the alternating faces are
   scored for hydrophobicity; for each helix the i,i+3,i+4 stripes are scored.
3. A topology is assumed (3-layer alpha/beta/beta sandwich, see summary) and
   the beta-ladder registers are written out explicitly.
4. Explicit, hand-reasoned contacts are given tier scores; the remaining
   slots are filled with a generic burial x separation-prior heuristic.

The scores are heuristic ranks, NOT calibrated probabilities.
"""

import math

SEQ = ("GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSK"
       "LFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDI"
       "LTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQKLSALK")
L = len(SEQ)
assert L == 186
N_OUT = 353

def aa(i):               # 1-based
    return SEQ[i - 1]

# ----------------------------------------------------------------------
# 1. secondary structure model
# ----------------------------------------------------------------------
STRANDS = {
    'b1':  (5, 12),     # KASLTFSLS
    'b2':  (20, 28),    # ISRDIYLEY
    'b3':  (33, 42),    # AECLYGTIRL   (G38 bulge)
    'b4':  (53, 59),    # KIVHCVL
    'b5':  (65, 70),    # FCSIVV
    'b6':  (74, 78),    # LFGFM
    'b7':  (84, 90),    # MDFCYFE
    'b8':  (140, 147),  # VVHSRDIL
    'b9':  (151, 157),  # LCQILNC
    'b10': (164, 176),  # LVDFTETQLILVN
}
HELICES = {
    'a1a': (92, 97),    # ILDNVV      ) one long amphipathic helix,
    'a1b': (99, 118),   # VLDSVTFLINEQLYSKLMDL  ) kinked at P98
    'a2':  (121, 134),  # EMQQIQFLHYKYNI
    'a3':  (177, 186),  # DTEQKLSALK
}

# ----------------------------------------------------------------------
# 2. contact container
# ----------------------------------------------------------------------
contacts = {}           # (i,j) -> score

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if aa(i) == 'G' or aa(j) == 'G':      # Gly has no side chain
        return
    if (i, j) not in contacts or contacts[(i, j)] < s:
        contacts[(i, j)] = s

# residue-type propensity to make a side-chain contact at all (defined below
# as SIZE as well; repeated here because the ladders are laid out first)
_SZ = dict(G=0.02, A=0.35, S=0.40, T=0.50, P=0.45, C=0.85, V=0.85, N=0.65,
           D=0.75, Q=0.95, E=0.95, I=1.00, L=1.00, M=1.00, K=0.95, R=1.00,
           H=0.90, F=1.00, Y=1.00, W=1.00)

def ladder(a_rng, b_rng, total, score, skip=()):
    """antiparallel ladder: residue i pairs with residue (total - i).

    Each rung is down-weighted by the contact propensity of the two residue
    types, so that e.g. a Ser/Ser rung does not outrank a Leu/Ile rung."""
    for i in range(a_rng[0], a_rng[1] + 1):
        j = total - i
        if b_rng[0] <= j <= b_rng[1] and (i, j) not in skip:
            w = _SZ[aa(i)] * _SZ[aa(j)]
            add(i, j, score * (0.80 + 0.26 * w))

# ----------------------------------------------------------------------
# 3. TIER 1 - beta ladders of the N-terminal sheets, and the alpha hairpin
# ----------------------------------------------------------------------
# sheet 1 : b1 - b2 - b3 (antiparallel).  core face = 5,7,9,11 / 20,22,24,26,28
#                                                   / 33,35,37,39,41
ladder((5, 12), (20, 28), 33, 8.9)      # b1 x b2
ladder((20, 28), (33, 42), 61, 9.8)     # b2 x b3  (tight GDKK turn 29-32)

# sheet 2 : b4 - b5 - b6 - b7 (antiparallel)
ladder((53, 59), (65, 70), 124, 9.9)    # b4 x b5
ladder((65, 70), (74, 78), 144, 9.7)    # b5 x b6  (tight PSK turn 71-73)
ladder((74, 78), (84, 90), 162, 9.8)    # b6 x b7

# alpha hairpin a1b x a2, turn at P119-Q120  (i + j ~ 239)
helix_hairpin = [
    (118, 122, 9.6), (115, 125, 9.6), (111, 128, 9.6), (107, 132, 9.4),
    (112, 128, 9.3), (114, 125, 9.3), (118, 121, 9.2), (111, 129, 9.2),
    (112, 127, 9.2), (117, 122, 9.0), (115, 124, 8.9), (108, 132, 8.8),
    (116, 123, 8.6), (104, 135, 8.2), (107, 131, 8.6), (119, 123, 8.0),
]
for i, j, s in helix_hairpin:
    add(i, j, s)

# ----------------------------------------------------------------------
# 4. TIER 2 - sandwich packing   sheet1(core face) x sheet2(face B)
#    assumed register: b3 over b4/b5, b2 over b5/b6, b1 over b6/b7
# ----------------------------------------------------------------------
sandwich = [
    (35, 57, 9.1), (37, 55, 9.0), (35, 59, 8.3), (37, 57, 8.3),
    (33, 59, 7.6), (39, 55, 7.5), (41, 55, 7.0),
    (35, 65, 8.8), (37, 67, 7.8), (33, 65, 7.3), (35, 67, 7.6),
    (26, 65, 9.1), (24, 65, 9.0), (26, 67, 8.8), (24, 67, 7.6),
    (22, 69, 7.4), (28, 65, 7.6), (20, 69, 7.0),
    (26, 75, 9.0), (24, 77, 8.9), (28, 75, 7.8), (22, 77, 7.2),
    (26, 77, 7.6), (24, 75, 7.6),
    (9, 75, 9.0), (7, 77, 8.9), (11, 75, 7.8), (9, 77, 7.7),
    (7, 87, 8.7), (9, 89, 8.8), (5, 89, 7.0), (11, 87, 7.4),
    (7, 89, 7.5), (9, 87, 7.6), (11, 89, 7.2),
]
for i, j, s in sandwich:
    add(i, j, s)

# helix a1 lying across face A of sheet 2 (54,56,58 / 66,68,70 / 74,76,78 /
# 84,86,88), running from the b7 end (res 92) to the b4 end (res 115)
helix_sheet = [
    (86, 92, 8.5), (84, 96, 8.8), (88, 96, 8.6), (78, 96, 9.0),
    (74, 99, 9.0), (78, 99, 8.7), (70, 103, 9.0), (68, 103, 8.8),
    (70, 99, 8.0), (66, 103, 7.9), (66, 107, 8.6), (58, 107, 8.7),
    (56, 107, 7.7), (54, 111, 7.6), (56, 111, 7.5), (54, 107, 7.4),
    (84, 92, 7.6), (74, 96, 7.6), (68, 99, 7.5), (58, 103, 7.3),
    (54, 115, 6.8), (86, 96, 7.0), (76, 99, 6.6),
]
for i, j, s in helix_sheet:
    add(i, j, s)

# ----------------------------------------------------------------------
# 5. TIER 3 - C-terminal sheet (b8-b9-b10), its ladders and its packing
# ----------------------------------------------------------------------
ladder((140, 147), (151, 157), 298, 8.7)   # b8 x b9, TSG turn 148-150
ladder((151, 157), (164, 176), 321, 8.0)   # b9 x b10, SPFPQG loop 158-163

cterm = [
    # alternative register for the b8/b9 hairpin (2-residue turn)
    (147, 152, 6.6), (146, 153, 6.4), (145, 154, 6.4), (144, 155, 6.2),
    # a2 packing on the buried face of the C-terminal sheet
    (125, 154, 6.9), (128, 146, 6.8), (127, 167, 6.6), (132, 142, 6.5),
    (125, 167, 6.3), (128, 142, 6.2), (131, 141, 6.0), (124, 154, 6.0),
    (134, 141, 6.4), (137, 141, 6.0), (130, 146, 5.9), (127, 154, 6.2),
    # C-terminal helix a3 against strand b10 / sheet 3
    (172, 182, 7.0), (175, 182, 6.8), (173, 182, 6.6), (174, 185, 6.5),
    (171, 181, 6.0), (175, 185, 6.4), (169, 179, 5.6), (167, 182, 5.8),
    (165, 185, 5.5), (151, 182, 5.2),
    # b10 hydrophobic face against the a1/a2 helices
    (111, 173, 6.0), (115, 173, 5.8), (107, 175, 5.5), (167, 128, 5.6),
    (165, 132, 5.4), (111, 172, 5.4),
]
for i, j, s in cterm:
    add(i, j, s)

# ----------------------------------------------------------------------
# 6. disulfides / Cys pairs (8 Cys: 18 35 49 57 66 87 152 157)
# ----------------------------------------------------------------------
for i, j, s in [(18, 49, 7.2), (35, 87, 7.0), (57, 66, 6.6), (18, 35, 6.4),
                (49, 66, 6.0), (49, 57, 5.8), (66, 87, 5.6), (152, 87, 4.6)]:
    add(i, j, s)

# loops that cap the sheets (C18/C49 loop region packing on sheet 1 edge)
for i, j, s in [(15, 49, 5.6), (14, 45, 5.4), (15, 45, 5.6), (20, 45, 5.2),
                (42, 54, 5.8), (42, 53, 5.4), (45, 54, 5.2), (40, 57, 5.6),
                (63, 75, 5.6), (63, 78, 5.4), (59, 80, 4.8), (80, 92, 4.8),
                (84, 105, 6.2), (86, 103, 5.8), (89, 100, 5.6), (88, 101, 5.4),
                (92, 105, 5.0), (96, 105, 5.0)]:
    add(i, j, s)

# ----------------------------------------------------------------------
# 7. generic filler: burial x separation prior x residue-size propensity
# ----------------------------------------------------------------------
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)
# propensity of a residue type to make side-chain contacts at all
SIZE = dict(G=0.02, A=0.35, S=0.40, T=0.50, P=0.45, C=0.85, V=0.85, N=0.65,
            D=0.75, Q=0.95, E=0.95, I=1.00, L=1.00, M=1.00, K=0.95, R=1.00,
            H=0.90, F=1.00, Y=1.00, W=1.00)

ss = ['C'] * (L + 1)
for a, b in STRANDS.values():
    for k in range(a, b + 1):
        ss[k] = 'E'
for a, b in HELICES.values():
    for k in range(a, b + 1):
        ss[k] = 'H'

# smoothed hydrophobicity -> burial proxy
burial = [0.0] * (L + 1)
for k in range(1, L + 1):
    lo, hi = max(1, k - 3), min(L, k + 3)
    w = sum(KD[aa(m)] for m in range(lo, hi + 1)) / (hi - lo + 1)
    burial[k] = 1.0 / (1.0 + math.exp(-(0.6 * w + 0.35 * KD[aa(k)])))

def sep_prior(d):
    # most true contacts are long range; local (<12) ones are mostly turns
    if d < 9:
        return 0.55
    if d < 14:
        return 0.50
    if d < 24:
        return 0.70
    if d < 60:
        return 1.00
    if d < 110:
        return 0.85
    return 0.60

ss_w = {('E', 'E'): 1.00, ('E', 'H'): 0.85, ('H', 'E'): 0.85,
        ('H', 'H'): 0.80, ('E', 'C'): 0.55, ('C', 'E'): 0.55,
        ('H', 'C'): 0.50, ('C', 'H'): 0.50, ('C', 'C'): 0.35}

filler = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) in contacts:
            continue
        if aa(i) == 'G' or aa(j) == 'G':
            continue
        s = (burial[i] * burial[j]) ** 0.6
        s *= SIZE[aa(i)] * SIZE[aa(j)]
        s *= sep_prior(j - i)
        s *= ss_w[(ss[i], ss[j])]
        # small bonus for potential salt bridges / polar cross-strand pairs
        if aa(i) in 'DE' and aa(j) in 'KR' or aa(i) in 'KR' and aa(j) in 'DE':
            s *= 1.45
        if aa(i) in 'QN' and aa(j) in 'QNDE' or aa(j) in 'QN' and aa(i) in 'QNDE':
            s *= 1.10
        filler.append((s, i, j))

filler.sort(reverse=True)
need = N_OUT - len(contacts)
lo_base, hi_base = 0.3, 4.4          # map filler scores into [0.3, 4.4]
if need > 0:
    top = filler[:need]
    smax = max(x[0] for x in top)
    smin = min(x[0] for x in top)
    for s, i, j in top:
        frac = (s - smin) / (smax - smin) if smax > smin else 0.5
        add(i, j, lo_base + frac * (hi_base - lo_base))

ranked = sorted(contacts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:N_OUT]
assert len(ranked) == N_OUT, len(ranked)

import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   'protein_731470_contacts.txt')
with open(out, 'w') as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.3f\n" % (i, j, s))
print("wrote", out, len(ranked), "pairs")
nlong = sum(1 for (i, j), _ in ranked if j - i >= 24)
print("fraction |i-j|>=24:", round(nlong / len(ranked), 3))
print("top37 long frac:", round(sum(1 for (i, j), _ in ranked[:37] if j - i >= 24) / 37, 3))
