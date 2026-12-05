#!/usr/bin/env python3
"""
De-novo side-chain contact prediction for protein_731470 (186 aa).

Approach (sequence only, no databases / no structure tools):
  1. Secondary structure from hydrophobic periodicity + turn signals
     (G/P/D/N/S clusters).  -> 13 beta strands in two meander sheets,
        plus one long amphipathic helix (108-132).
  2. For every pair of strands joined by a short loop, the beta-hairpin
     register is fixed by requiring the two hydrophobic faces to line up
     (i + j = const).  Cross-strand aligned pairs are the highest-confidence
     contacts.
  3. Burial: in each strand the residues on one face (fixed by the hairpin
     registers) form the core face.  Sheets are stacked A / B / C with the
     long helix lying on the outer (solvent) face of sheet C.
  4. Inter-sheet and helix-sheet contacts come from a crude 2-D lattice
     model of the sandwich (4.8 A between strands, 3.3 A along a strand,
     ~10 A between layers, ~30 deg sheet crossing angle).
  5. Everything left over is filled with a generic burial * burial
     hydrophobic long-range background term.

The scores written out are heuristic ranks, not probabilities.
"""

import math
import os

SEQ = ("GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSK"
       "LFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDI"
       "LTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQKLSALK")
L = len(SEQ)
NOUT = 353
OUTDIR = os.path.dirname(os.path.abspath(__file__))


def aa(i):
    """1-based residue letter."""
    return SEQ[i - 1]


# ----------------------------------------------------------------------------
# residue-level weights
# ----------------------------------------------------------------------------
# side-chain "contact making" weight (G has none; A/S/T small)
W = {'G': 0.05, 'A': 0.35, 'S': 0.40, 'T': 0.50, 'P': 0.40, 'C': 0.85,
     'V': 0.90, 'I': 1.00, 'L': 1.00, 'M': 1.00, 'F': 1.05, 'Y': 1.05,
     'W': 1.05, 'N': 0.70, 'Q': 0.85, 'D': 0.72, 'E': 0.82, 'K': 0.85,
     'R': 0.92, 'H': 0.90}

HPHOB = set('AVILMFYWC')
POS = set('KR')
NEG = set('DE')
POLAR = set('STNQHY')


def chem(i, j):
    """chemical complementarity multiplier for a putative contact"""
    a, b = aa(i), aa(j)
    s = W[a] * W[b]
    if a in HPHOB and b in HPHOB:
        s *= 1.30
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        s *= 1.30                      # salt bridge
    if (a in POLAR and b in POLAR):
        s *= 1.10                      # cross-ladder polar pair
    if a == 'C' and b == 'C':
        s *= 1.60                      # possible disulfide
    if 'G' in (a, b):
        s *= 0.35
    if 'P' in (a, b):
        s *= 0.55
    return s


# ----------------------------------------------------------------------------
# 1. secondary structure
# ----------------------------------------------------------------------------
# strands  (name, start, end)
STRANDS = [
    ('S1',   5,  12),   # ASLTFSLS      face L7 F9 L11 buried
    ('S2',  19,  28),   # SISRDIYLEY
    ('S3',  33,  42),   # AECLYGTIRL
    ('S4',  53,  59),   # KIVHCVL       both faces hydrophobic -> central
    ('S5',  65,  70),   # FCSIVV
    ('S6',  74,  78),   # LFGFM
    ('S7',  84,  90),   # MDFCYFE
    ('S9',  99, 107),   # VLDSVTFLI
    ('S10', 137, 142),  # METVVH
    ('S11', 145, 149),  # DILTS
    ('S12', 151, 157),  # LCQILNC
    ('S13', 163, 168),  # GLVDFT
    ('S14', 171, 177),  # QLILVND
]
HELIX = (108, 132)      # long kinked amphipathic helix, kink at P119

SSMAP = {}
for nm, a, b in STRANDS:
    for r in range(a, b + 1):
        SSMAP[r] = 'E'
for r in range(HELIX[0], HELIX[1] + 1):
    SSMAP.setdefault(r, 'H')
for r in range(1, L + 1):
    SSMAP.setdefault(r, 'C')

# ----------------------------------------------------------------------------
# 2. beta-hairpin / ladder registers   (i + j = c for aligned cross-strand pairs)
#    weight = confidence in that register
# ----------------------------------------------------------------------------
# (strandA, strandB, c, weight)
LADDERS = [
    ('S1',  'S2',   31, 1.00),   # loop 13-18 GIYAPC ; L7-I24, L11-I20, A5-L26
    ('S1',  'S2',   33, 0.42),   # alternative register
    ('S2',  'S3',   60, 0.92),   # loop GDK 29-31 ; I24-L36, I20-I40
    ('S2',  'S3',   62, 0.48),   # alternative ; L26-L36, Y25-Y37
    ('S4',  'S5',  124, 0.95),   # loop DDSLP 60-64 ; L59-F65, V55-V69, I54-V70
    ('S4',  'S5',  122, 0.40),   # alternative
    ('S5',  'S6',  144, 0.95),   # loop PSK 71-73 ; V69-F75, V70-L74
    ('S5',  'S6',  146, 0.40),
    ('S6',  'S7',  162, 0.85),   # loop PTQPT 79-83 ; M78-M84, L74-Y88
    ('S6',  'S7',  164, 0.55),   # F75-F89, M78-F86
    ('S7',  'S9',  189, 0.85),   # loop PILDNVVP 91-98 ; F89-L100, F86-V103, M84-F105
    ('S10', 'S11', 287, 0.95),   # turn SR 143-144 ; V141-I146, V140-L147, H142-D145
    ('S11', 'S12', 299, 0.90),   # turn SG 149-150 ; L147-C152, I146-Q153
    ('S11', 'S12', 298, 0.45),   # alternative ; L147-L151, I146-C152
    ('S12', 'S13', 322, 0.80),   # loop SPFPQGL 158-164 ; L155-F167, C157-V165
    ('S12', 'S13', 320, 0.45),   # alternative ; L155-V165
    ('S13', 'S14', 339, 0.95),   # turn ET 169-170 ; F167-L172, V165-L174, L164-V175
]
# In a hairpin closed by a 2-residue turn the rungs alternate between
# H-bonded (wide, side chains splayed) and non-H-bonded (narrow, side chains
# pointing straight at each other).  Where the turn position is certain the
# narrow rungs get a small boost.  key: ladder c -> residue index of the first
# NARROW rung on the low-numbered strand.
NARROW = {287: 141, 299: 147, 339: 167, 181: 88}

# a weak extra hypothesis: 84-90 / 92-97 tight hairpin instead of the long loop
LADDERS += [('S7', 'S7b', 181, 0.30)]
STRAND_RANGE = {nm: (a, b) for nm, a, b in STRANDS}
STRAND_RANGE['S7b'] = (92, 97)

scores = {}


def put(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if scores.get((i, j), 0.0) < s:
        scores[(i, j)] = s


for A, B, c, wgt in LADDERS:
    a0, a1 = STRAND_RANGE[A]
    b0, b1 = STRAND_RANGE[B]
    # allow one residue of overhang into the flanking loops
    for i in range(a0 - 1, a1 + 2):
        j = c - i
        if not (b0 - 1 <= j <= b1 + 1):
            continue
        if j - i < 6:
            continue
        # rungs in the middle of the ladder are more reliable than the ends
        edge = 0.0
        if i < a0 or i > a1 or j < b0 or j > b1:
            edge = 0.25
        s = 0.62 + 0.38 * wgt * chem(i, j) / 1.3 - edge
        if c in NARROW:
            s += 0.045 if (i - NARROW[c]) % 2 == 0 else -0.045
        put(i, j, max(s, 0.30))
        # diagonal neighbours of a ladder rung (i+1,j-1) are already rungs;
        # add the weaker (i, j-1)/(i, j+1) "non-aligned" neighbours faintly
        put(i, j - 1, 0.22 * wgt * chem(i, max(1, j - 1)))
        put(i, j + 1, 0.22 * wgt * chem(i, min(L, j + 1)))

# ----------------------------------------------------------------------------
# 3. lattice model of the three-layer sandwich
# ----------------------------------------------------------------------------
# position along strand p(residue) propagated through the chosen registers
POS_ALONG = {}


def set_p(nm, func):
    a, b = STRAND_RANGE[nm]
    for r in range(a, b + 1):
        POS_ALONG[r] = func(r)


# sheet B : S4 S5 S6 S7 S9   (meander, antiparallel)
set_p('S4', lambda r: r - 53)
set_p('S5', lambda r: 71 - r)
set_p('S6', lambda r: r - 73)
set_p('S7', lambda r: 89 - r)
set_p('S9', lambda r: r - 100)
# sheet A : S1 S2 S3
set_p('S2', lambda r: r - 19)
set_p('S1', lambda r: 12 - r)
set_p('S3', lambda r: 41 - r)
# sheet C : S10 S11 S12 S13 S14
set_p('S10', lambda r: r - 137)
set_p('S11', lambda r: 150 - r)
set_p('S12', lambda r: r - 149)
set_p('S13', lambda r: 173 - r)
set_p('S14', lambda r: r - 166)

LATERAL = {'S1': 0, 'S2': 1, 'S3': 2,
           'S4': 0, 'S5': 1, 'S6': 2, 'S7': 3, 'S9': 4,
           'S10': 0, 'S11': 1, 'S12': 2, 'S13': 3, 'S14': 4}
SHEET = {'S1': 'A', 'S2': 'A', 'S3': 'A',
         'S4': 'B', 'S5': 'B', 'S6': 'B', 'S7': 'B', 'S9': 'B',
         'S10': 'C', 'S11': 'C', 'S12': 'C', 'S13': 'C', 'S14': 'C'}
RES_STRAND = {}
for nm, a, b in STRANDS:
    for r in range(a, b + 1):
        RES_STRAND[r] = nm

# face: parity of p.  In sheet B, p even -> faces sheet A (+z),
# p odd -> faces sheet C (-z).  Sheet A buried face = p odd (points -z),
# sheet C core face = p even (points +z), outer face (helix) = p odd.
DX, DY = 4.8, 3.3
CENTER = {'A': (1.0, 3.5), 'B': (2.0, 3.0), 'C': (2.0, 5.0)}
ANGLE = {'A': +30.0, 'B': 0.0, 'C': -30.0}
ZPLANE = {'A': 10.0, 'B': 0.0, 'C': -10.0}


def xyz(r):
    nm = RES_STRAND[r]
    sh = SHEET[nm]
    cx, cy = CENTER[sh]
    x = (LATERAL[nm] - cx) * DX
    y = (POS_ALONG[r] - cy) * DY
    th = math.radians(ANGLE[sh])
    xr = x * math.cos(th) - y * math.sin(th)
    yr = x * math.sin(th) + y * math.cos(th)
    return xr, yr, ZPLANE[sh]


def face_dir(r):
    """+1 if the side chain points toward +z, -1 toward -z"""
    nm = RES_STRAND[r]
    p = POS_ALONG[r]
    if SHEET[nm] == 'B':
        return +1 if p % 2 == 0 else -1
    if SHEET[nm] == 'A':
        return -1 if p % 2 else +1          # buried face (p odd) points -z
    return +1 if p % 2 == 0 else -1         # sheet C core face (p even) -> +z


for r1 in sorted(RES_STRAND):
    for r2 in sorted(RES_STRAND):
        if r2 - r1 < 6:
            continue
        n1, n2 = RES_STRAND[r1], RES_STRAND[r2]
        s1, s2 = SHEET[n1], SHEET[n2]
        if s1 == s2:
            continue
        if {s1, s2} == {'A', 'C'}:
            continue                        # opposite outer layers
        # the two side chains must point at each other across the interface
        if s1 == 'B':
            want = +1 if s2 == 'A' else -1
            if face_dir(r1) != want or face_dir(r2) != (-want):
                continue
        else:
            want = +1 if s1 == 'A' else -1
            if face_dir(r2) != want or face_dir(r1) != (-want):
                continue
        x1, y1, _ = xyz(r1)
        x2, y2, _ = xyz(r2)
        d = math.hypot(x1 - x2, y1 - y2)
        if d > 9.0:
            continue
        g = math.exp(-(d ** 2) / (2 * 4.5 ** 2))
        base = 0.50 if {s1, s2} == {'B', 'C'} else 0.46
        put(r1, r2, base * g * (0.55 + 0.45 * chem(r1, r2) / 1.3))

# ----------------------------------------------------------------------------
# 4. the long amphipathic helix 108-132
# ----------------------------------------------------------------------------
# buried face (i, i+3/i+4 ladder): 111 115 118 122 125 128 132 (+112 116 127 129)
HELIX_CORE = [111, 115, 118, 122, 125, 128, 132]
HELIX_SEC = [112, 116, 126, 127, 129, 130]
# C-terminus of the helix sits next to the start of sheet C (3-residue linker
# 133-135), N-terminus next to the end of strand S9; the helix therefore runs
# diagonally across the OUTER (p-odd) face of sheet C, S10 end -> S14 end.
SHEETC_OUTER = {'S10': [138, 140, 142], 'S11': [145, 147, 149],
                'S12': [152, 154, 156], 'S13': [164, 166, 168],
                'S14': [171, 173, 175]}
ORDER = ['S10', 'S11', 'S12', 'S13', 'S14']
for h in range(HELIX[0], HELIX[1] + 1):
    # map helix residue -> lateral position on sheet C (132 -> S10, 108 -> S14)
    t = (HELIX[1] - h) / float(HELIX[1] - HELIX[0])      # 0 at 132, 1 at 108
    lat = t * 4.0
    for k, nm in enumerate(ORDER):
        dlat = abs(lat - k)
        if dlat > 1.4:
            continue
        for r in SHEETC_OUTER[nm]:
            if abs(r - h) < 6:
                continue
            if h in HELIX_CORE:
                f = 1.0
            elif h in HELIX_SEC:
                f = 0.62
            else:
                f = 0.22
            s = 0.52 * f * math.exp(-(dlat ** 2) / 0.9) * (0.55 + 0.45 * chem(h, r) / 1.3)
            put(h, r, s)

# helix N-terminal turn packs on the end of strand S9 / the 103-107 face
for h in (111, 112, 115, 108, 109):
    for r in (103, 105, 106, 107, 100):
        if abs(r - h) >= 6:
            put(h, r, 0.34 * (0.55 + 0.45 * chem(h, r) / 1.3))
# helix C-terminal turn packs next to the start of sheet C and the 133-137 linker
for h in (128, 129, 130, 131, 132):
    for r in (137, 139, 140, 141, 142):
        if abs(r - h) >= 6:
            put(h, r, 0.33 * (0.55 + 0.45 * chem(h, r) / 1.3))
# Y130/F127/Y112 aromatics against the 158-162 SPFPQ loop (F160)
for pr, s in ((112, 160), (116, 160), (115, 160), (119, 160), (127, 162)):
    put(pr, s, 0.33)

# ----------------------------------------------------------------------------
# 5. explicit extras: possible disulfides and long loops
# ----------------------------------------------------------------------------
EXTRA = [
    ((57, 66), 0.47),    # cross-strand Cys pair in the S4/S5 hairpin
    ((18, 35), 0.40),    # C18 (end of S1-S2 loop) - C35 (S3)
    ((49, 57), 0.36),    # C49 in the 43-52 loop over sheet B
    ((66, 87), 0.34),
    ((35, 49), 0.32),
    ((45, 37), 0.30),    # Y45 of the long loop packing back on Y37
    ((45, 20), 0.28),
    ((49, 55), 0.28),
    ((50, 59), 0.26),
    ((182, 174), 0.30),  # C-terminal tail along the last strand
    ((185, 172), 0.30),
    ((182, 176), 0.26),
    ((185, 175), 0.26),
    ((181, 177), 0.24),
    ((14, 26), 0.30),    # I14/Y15 of the S1-S2 loop on the sheet-A core face
    ((15, 24), 0.30),
    ((14, 11), 0.22),
    ((134, 141), 0.30),  # I134 of the NIN linker against the start of S10
    ((134, 128), 0.28),
    ((137, 132), 0.26),
    ((160, 155), 0.28),  # F160 of the SPFPQ loop back on S12
    ((160, 167), 0.28),
    ((63, 59), 0.24),
    ((63, 70), 0.26),
]
for (i, j), s in EXTRA:
    put(i, j, s)

# ----------------------------------------------------------------------------
# 6. generic background: burial x burial, long-range preferred
# ----------------------------------------------------------------------------
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5,
      'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9,
      'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9,
      'Y': -1.3, 'V': 4.2}

burial = {}
for r in range(1, L + 1):
    a, b = max(1, r - 3), min(L, r + 3)
    env = sum(KD[aa(k)] for k in range(a, b + 1)) / (b - a + 1)
    own = KD[aa(r)]
    v = 0.45 * (own + 4.5) / 9.0 + 0.55 * (env + 4.5) / 9.0
    # residues predicted on a buried face of the model get a bonus
    if r in RES_STRAND:
        nm = RES_STRAND[r]
        if SHEET[nm] == 'B':
            v += 0.20                                   # central sheet
        elif face_dir(r) == (-1 if SHEET[nm] == 'A' else +1):
            v += 0.12
    if r in HELIX_CORE:
        v += 0.15
    # chain termini are floppy
    if r <= 4 or r >= L - 2:
        v -= 0.20
    burial[r] = max(0.02, min(1.0, v))

for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        sep = j - i
        # sequence-separation prior: most true contacts are long range
        if sep < 12:
            pri = 0.45
        elif sep < 24:
            pri = 0.70
        else:
            pri = 1.00
        ss = 1.0
        if SSMAP[i] == 'E' and SSMAP[j] == 'E':
            ss = 1.15
        elif SSMAP[i] == 'C' or SSMAP[j] == 'C':
            ss = 0.75
        v = 0.235 * pri * ss * burial[i] * burial[j] * (chem(i, j) / 1.3) ** 0.7
        put(i, j, v)

# ----------------------------------------------------------------------------
# 7. write ranked list
# ----------------------------------------------------------------------------
ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:NOUT]
out = os.path.join(OUTDIR, 'protein_731470_contacts.txt')
with open(out, 'w') as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))

print("wrote", out, len(ranked), "pairs")
sep = [j - i for (i, j), _ in ranked]
print("median |i-j| =", sorted(sep)[len(sep) // 2],
      " frac >=24:", round(sum(1 for d in sep if d >= 24) / len(sep), 3))
print("top 20:")
for (i, j), s in ranked[:20]:
    print("  %3d %-1s  %3d %-1s   %.3f" % (i, aa(i), j, aa(j), s))
