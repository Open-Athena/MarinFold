#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_731470 (186 aa), sequence only.

Method (no databases, no alignments, no structure prediction tools):
  1. Hand assignment of secondary structure from hydropathy periodicity,
     Gly/Pro placement and turn propensity.
  2. beta-hairpin / beta-ladder registers fixed by the length of each
     connecting loop; contacts taken along the register (i+j = const),
     weighted by side-chain size/hydrophobicity.
  3. A sandwich topology hypothesis (two beta sheets in the N-terminal
     half) giving cross-sheet contacts between the two buried faces.
  4. Helix-hairpin packing (alpha1/alpha2) and helix-to-sheet packing.
  5. A weak statistical background term (hydrophobic x hydrophobic,
     long |i-j|) to fill the tail of the list.

All scores are heuristic ranks, NOT calibrated probabilities.
"""

import os
from collections import defaultdict

SEQ = ("GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSK"
       "LFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDI"
       "LTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQKLSALK")
L = len(SEQ)
assert L == 186
NPAIRS = 353
OUT = os.path.dirname(os.path.abspath(__file__))


def aa(i):
    """1-based residue letter."""
    return SEQ[i - 1]


# side-chain "reach x burial-propensity" weight
W = {'F': 1.00, 'L': 1.00, 'I': 1.00, 'M': 0.95, 'Y': 0.95, 'W': 1.00,
     'V': 0.88, 'C': 0.80, 'R': 0.75, 'H': 0.75, 'K': 0.70, 'Q': 0.70,
     'E': 0.65, 'N': 0.50, 'D': 0.50, 'T': 0.45, 'A': 0.40, 'S': 0.35,
     'P': 0.25, 'G': 0.03}


def w(i):
    return W[aa(i)]


def ww(i, j):
    return w(i) * w(j)


# ---------------------------------------------------------------- SS model
# beta strands (name, start, end)
STRANDS = {
    'A': (5, 16),     # KASLTFSLSGIYA   long edge strand, kink at G13
    'B': (22, 28),    # RDIYLEY
    'C': (33, 42),    # AECLYGTIRL      G38 bulge
    'D': (53, 59),    # KIVHCVL
    'E': (65, 70),    # FCSIVV
    'F': (73, 78),    # KLFGFM
    'G': (84, 90),    # MDFCYFE
    'I': (99, 107),   # VLDSVTFLI
    'J': (138, 142),  # ETVVH
    'K': (145, 148),  # DILT
    'M': (151, 157),  # LCQILNC
    'N': (163, 168),  # GLVDFT
    'O': (171, 176),  # QLILVN
}
HELICES = {'h1': (108, 118), 'h2': (121, 134), 'h3': (178, 186)}
# 91-98 (PILDNVVP) treated as the long loop closing the G/I hairpin

# ---------------------------------------------------- beta ladder registers
# (strand1, strand2, i+j constant, confidence)
# the constant is set by the length of the connecting loop
LADDERS = [
    ('A', 'B', 38, 0.60),   # loop 17-21 (PCSIS)    - register ambiguous
    ('A', 'B', 37, 0.45),   # alternative register
    ('B', 'C', 61, 1.00),   # turn 29-32 (GDKK)     - tight hairpin
    ('D', 'E', 124, 0.85),  # loop 60-64 (DDSLP)
    ('E', 'F', 143, 1.00),  # turn 71-72 (PS)       - 2-residue hairpin
    ('F', 'G', 162, 0.90),  # loop 79-83 (PTQPT)
    ('G', 'I', 189, 0.75),  # loop 91-98 (PILDNVVP) - long hairpin
    ('J', 'K', 287, 0.70),  # turn 143-144 (SR)
    ('K', 'M', 299, 0.85),  # turn 149-150 (SG)
    ('M', 'N', 320, 0.70),  # loop 158-162 (SPFPQ)
    ('M', 'N', 319, 0.55),  # alternative register
    ('N', 'O', 339, 1.00),  # turn 169-170 (ET)     - 2-residue hairpin
]

scores = defaultdict(float)


def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if s > scores[(i, j)]:
        scores[(i, j)] = s
    # small bonus for independent support
    scores[(i, j)] += 0.04 * s


# ------------------------------------------------- 1. ladder (register) pairs
ladder_pairs = set()
for s1, s2, const, conf in LADDERS:
    a0, a1 = STRANDS[s1]
    b0, b1 = STRANDS[s2]
    for i in range(a0 - 1, a1 + 2):
        j = const - i
        if not (b0 - 1 <= j <= b1 + 1):
            continue
        if j - i < 6:
            continue
        inside = 1.0 if (a0 <= i <= a1 and b0 <= j <= b1) else 0.55
        add(i, j, 3.00 * conf * inside * ww(i, j))
        ladder_pairs.add((i, j))

# ------------------------------------------- 2. depth / face bookkeeping
# depth = position across the sheet; residues of equal parity of depth on
# one face of the sheet.  Depth is propagated through the ladder registers.
depth = {}


def propagate(seed_strand, seed_res, seed_depth, ladders):
    d = {}
    s0, s1 = STRANDS[seed_strand]
    for r in range(s0, s1 + 1):
        d[r] = seed_depth + (r - seed_res)
    changed = True
    while changed:
        changed = False
        for a, b, const, conf in ladders:
            if conf < 0.6:
                continue
            for (x, y) in ((a, b), (b, a)):
                x0, x1 = STRANDS[x]
                y0, y1 = STRANDS[y]
                if any(r in d for r in range(x0, x1 + 1)) and \
                   not all(r in d for r in range(y0, y1 + 1)):
                    # find an anchor
                    for r in range(x0, x1 + 1):
                        p = const - r
                        if r in d and y0 <= p <= y1:
                            base = d[r]
                            for q in range(y0, y1 + 1):
                                nd = base - (q - p)
                                if q not in d:
                                    d[q] = nd
                                    changed = True
                            break
    return d


# Sheet X = A-B-C  (N-terminal 3-stranded sheet)
dX = propagate('B', 22, 0, [l for l in LADDERS if l[0] in 'ABC' and l[1] in 'ABC'])
# Sheet Y = D-E-F-G-I (5-stranded meander)
dY = propagate('E', 65, 0, [l for l in LADDERS if l[0] in 'DEFGI' and l[1] in 'DEFGI'])
# Sheet Z = J-K-M-N-O (C-terminal 5-stranded meander)
dZ = propagate('M', 151, 0, [l for l in LADDERS if l[0] in 'JKMNO' and l[1] in 'JKMNO'])

SHEET_X = ['A', 'B', 'C']
SHEET_Y = ['D', 'E', 'F', 'G', 'I']
SHEET_Z = ['J', 'K', 'M', 'N', 'O']


def face_sum(sheet, dmap, parity):
    tot = n = 0.0
    for st in sheet:
        s0, s1 = STRANDS[st]
        for r in range(s0, s1 + 1):
            if r in dmap and dmap[r] % 2 == parity:
                tot += W[aa(r)]
                n += 1
    return tot / max(n, 1)


# The buried face of each sheet should be the more hydrophobic parity class,
# but for every sheet here the two faces score almost the same (both faces of
# these strands are hydrophobic).  Rather than commit, both parities are used,
# the more hydrophobic one down-weighted less.  faceW[sheet][parity] = weight.
def face_weights(sheet, dmap):
    f0, f1 = face_sum(sheet, dmap, 0), face_sum(sheet, dmap, 1)
    hi, lo = (0, 1) if f0 >= f1 else (1, 0)
    return {hi: 1.0, lo: 0.72}

faceWX = face_weights(SHEET_X, dX)
faceWY = face_weights(SHEET_Y, dY)
faceWZ = face_weights(SHEET_Z, dZ)
faceX = max(faceWX, key=faceWX.get)
faceY = max(faceWY, key=faceWY.get)
faceZ = max(faceWZ, key=faceWZ.get)

# ------------------------------------- 3. cross-sheet (beta-sandwich X vs Y)
# strand order index within each sheet
idxX = {'A': 0, 'B': 1, 'C': 2}
idxY = {'D': 0, 'E': 1, 'F': 2, 'G': 3, 'I': 4}
# assumed registration of the two sheets of the sandwich:
#   sheet Y is offset by ~+1.5 strands relative to sheet X,
#   the C->D crossover loop (43-52) keeps strand C near strands G/I.
STRAND_OFFSET = 1.5
DEPTH_OFFSET = 0.0

import math
for sx in SHEET_X:
    x0, x1 = STRANDS[sx]
    for i in range(x0, x1 + 1):
        if i not in dX:
            continue
        fwx = faceWX[dX[i] % 2]
        for sy in SHEET_Y:
            y0, y1 = STRANDS[sy]
            dstrand = idxY[sy] - (idxX[sx] + STRAND_OFFSET)
            wstrand = math.exp(-(dstrand ** 2) / 2.0)
            if wstrand < 0.12:
                continue
            for j in range(y0, y1 + 1):
                if j not in dY:
                    continue
                fwy = faceWY[dY[j] % 2]
                dd = dY[j] - dX[i] - DEPTH_OFFSET
                wdepth = math.exp(-(dd ** 2) / 5.0)
                if wdepth < 0.15:
                    continue
                add(i, j, 2.25 * wstrand * wdepth * fwx * fwy * ww(i, j))

# --------------------------- 4. helix hairpin alpha1 (108-118)-alpha2 (121-134)
# 2-residue turn at 119-120 -> antiparallel helix hairpin, i + j ~ 239
for i in range(106, 120):
    for off in (-3, -2, -1, 0, 1, 2, 3):
        j = 239 - i + off
        if not (120 <= j <= 135):
            continue
        wo = {0: 1.0, 1: 0.85, -1: 0.85, 2: 0.6, -2: 0.6, 3: 0.35, -3: 0.35}[off]
        add(i, j, 2.55 * wo * ww(i, j))

# intra-helix i,i+7 (same face, side chains often touch)
for h0, h1 in HELICES.values():
    for i in range(h0, h1 - 6):
        add(i, i + 7, 1.85 * ww(i, i + 7))
    for i in range(h0, h1 - 10):
        add(i, i + 11, 1.05 * ww(i, i + 11))

# --------------------- 5. helices alpha1/alpha2 packing on sheet Z face
# alpha2 immediately precedes the sheet; its buried face contacts strands
# M/N/O, alpha1 sits further out over J/K/M.
helix2_face = [122, 125, 126, 129, 130, 133, 134]
helix1_face = [111, 112, 115, 116, 118]
zface = [(r, faceWZ[dZ[r] % 2])
         for st in SHEET_Z for r in range(STRANDS[st][0], STRANDS[st][1] + 1)
         if r in dZ]
for i in helix2_face:
    for j, fz in zface:
        if j - i < 6:
            continue
        prox = math.exp(-((j - i - 30.0) ** 2) / (2 * 22.0 ** 2))
        add(i, j, 1.55 * prox * fz * ww(i, j))
for i in helix1_face:
    for j, fz in zface:
        if j - i < 6:
            continue
        prox = math.exp(-((j - i - 45.0) ** 2) / (2 * 25.0 ** 2))
        add(i, j, 1.20 * prox * fz * ww(i, j))

# C-terminal helix alpha3 packs back on the opposite face of sheet Z
zface_o = [r for st in SHEET_Z for r in range(STRANDS[st][0], STRANDS[st][1] + 1)
           if r in dZ and dZ[r] % 2 != faceZ]
for i in (178, 181, 182, 185, 186, 184):
    for j in zface_o:
        if abs(i - j) < 6:
            continue
        a, b = min(i, j), max(i, j)
        prox = math.exp(-((b - a - 14.0) ** 2) / (2 * 14.0 ** 2))
        add(a, b, 1.15 * prox * ww(a, b))

# ------------------- 6. domain-domain interface (N-beta-sandwich vs C-domain)
# weak: the exposed face of sheet Y and the exposed face of sheet Z
yface_o = [r for st in SHEET_Y for r in range(STRANDS[st][0], STRANDS[st][1] + 1)
           if r in dY and dY[r] % 2 != faceY]
for i in yface_o:
    for j in zface_o:
        if j - i < 24:
            continue
        add(i, j, 0.55 * ww(i, j) * math.exp(-((j - i - 85.0) ** 2) / (2 * 35.0 ** 2)))

# loops that are clearly hydrophobic and must be buried
for i in (45, 49, 63, 92, 93, 96, 97, 137, 160, 164):
    for j in range(1, L + 1):
        if abs(i - j) < 8:
            continue
        a, b = min(i, j), max(i, j)
        if W[aa(j)] < 0.85:
            continue
        add(a, b, 0.42 * ww(a, b) * math.exp(-((b - a - 45.0) ** 2) / (2 * 40.0 ** 2)))

# --------------------------------------------- 7. weak statistical background
# long-range hydrophobic-hydrophobic pairs between different SS elements
elem = {}
for name, (s0, s1) in list(STRANDS.items()) + list(HELICES.items()):
    for r in range(s0, s1 + 1):
        elem[r] = name
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if W[aa(i)] < 0.80 or W[aa(j)] < 0.80:
            continue
        if elem.get(i, 'x') == elem.get(j, 'y'):
            continue
        sep = j - i
        prior = 0.35 if sep >= 24 else 0.18
        add(i, j, 0.30 * prior * ww(i, j))

# ----------------------------------------------------------------- output
ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = [p for p in ranked if p[1] > 0][:NPAIRS]

path = os.path.join(OUT, 'protein_731470_contacts.txt')
with open(path, 'w') as fh:
    for (i, j), sc in ranked:
        fh.write("%d %d %.4f\n" % (i, j, sc))

print("sheet X buried-face parity", faceX, "Y", faceY, "Z", faceZ)
print("wrote", len(ranked), "pairs to", path)
sep = [j - i for (i, j), _ in ranked]
print("top37 median |i-j|", sorted(sep[:37])[18], " frac>=24 overall",
      round(sum(1 for d in sep if d >= 24) / len(sep), 2))
for (i, j), sc in ranked[:25]:
    print(i, aa(i), j, aa(j), round(sc, 3))
