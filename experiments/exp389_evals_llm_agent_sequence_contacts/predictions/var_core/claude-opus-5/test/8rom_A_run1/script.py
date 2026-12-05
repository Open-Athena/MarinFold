#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_fef4d8 (202 aa).

Approach
--------
1. Recognise the fold:  the motif  ...QLCVG|FNGGKDC|TALLHLFHAA...  is the
   classic "(S/N)GGKDS" P-loop of the PAPS-reductase / FAD-synthetase
   (adenine-nucleotide alpha-hydrolase) superfamily:  beta1 - GGKDS loop -
   alpha1.  That family has a central, all-parallel 5-stranded sheet with
   strand order 3-2-1-4-5, two helices on one face (alpha1, alpha2) and the
   crossover helices (alpha3, alpha4) on the other.
2. Assign secondary structure from hydrophobic periodicity + Pro/Gly breakers.
3. Build a crude but self-consistent 3-D model: strands on a flat sheet
   (4.8 A apart, 3.3 A/residue, side chains alternating above/below), ideal
   helices (1.5 A rise, 100 deg/res) laid on the two faces, each helix phased
   so that its hydrophobic moment points at the sheet.  Loops are interpolated
   along arcs between the elements they connect.
4. Pseudo side-chain centroids (CB extended by a residue-size term) give
   distances; the rank is distance * residue-size weight * an element-class
   confidence factor, with hand boosts for the cross-strand ladder pairs.

Nothing here comes from a database or a structure predictor: the topology is
recalled from the fold family, the registers from this sequence's periodicity.
"""

import math
from itertools import combinations

SEQ = ("GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLF"
       "HAAVQRKLPDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQL"
       "EAVLMGTRRTDPYSCSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTS"
       "LGSRENT")
L = len(SEQ)
assert L == 202
NPAIRS = 384
OUT = "protein_fef4d8_contacts.txt"

aa = lambda i: SEQ[i - 1]          # 1-based

# ----------------------------------------------------------------- residue data
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)
# how far the side-chain centroid sits beyond CB, and how often that residue
# type is seen in a side-chain contact
EXT = dict(G=0.0, A=0.3, S=0.6, C=1.0, T=0.8, V=1.0, P=0.6, I=1.5, L=1.5,
           M=2.0, N=1.2, D=1.1, Q=1.8, E=1.7, K=2.3, R=2.5, H=1.6, F=1.9,
           Y=2.2, W=2.3)
WT = dict(G=0.12, A=0.45, S=0.45, T=0.55, P=0.50, C=0.95, V=0.95, N=0.75,
          D=0.80, Q=1.00, E=1.00, I=1.05, L=1.10, M=1.10, K=0.90, R=1.00,
          H=1.00, F=1.15, Y=1.15, W=1.20)

# ----------------------------------------------------------- secondary structure
# helices: (name, first, last, axis direction, (y,z) of axis, x of first residue)
# strands: (name, first, last, z of strand, h of first residue)
STRANDS = [
    ("b1", 44, 51,   0.0, -1),   # SLTQLCVG  - ends in the GGKD phosphate loop
    ("b2", 80, 87,  -4.8, -1),   # LQILYIRS
    ("b3", 107, 113, -9.6, -2),  # LQMLEAE
    ("b4", 130, 136,  4.8,  0),  # LEAVLMG
    ("b5", 184, 190,  9.6,  0),  # PYCILYD
]
HELICES = [
    ("a0a",  6,  20, +1.0, (-19.0, -6.0),  0.0),   # N-terminal helix hairpin
    ("a0b", 26,  44, -1.0, (-10.5, -6.0), 22.0),
    ("a1",  58,  72, -1.0, (+10.0, -2.4), 20.0),   # after beta1 (face A)
    ("a2",  93, 107, -1.0, (+10.0, -7.4), 19.0),   # after beta2 (face A)
    ("a3", 115, 127, -1.0, (-10.0, +1.0), 16.0),   # crossover beta3->beta4
    ("a4", 166, 183, -1.0, (-10.0, +8.5), 20.0),   # after beta4 (face B)
]
# the 137-163 insertion ("TRRTDPYSCSLCPFSPTDPGWPAFMRIN") is a lid that leaves
# the top edge of the sheet and comes back under it at the start of alpha4
LID_WAY = {137: (22, 1, 5), 140: (27, 3, 2), 143: (28, -2, 6),
           146: (26, -5, 10), 149: (28, -7, 14), 152: (31, -4, 12),
           155: (30, -6, 8), 158: (26, -8, 10), 161: (23, -7, 8),
           164: (20.5, -10, 7.6)}

CA, CBDIR, CLASS = {}, {}, {}

def put(i, ca, cbdir, cls):
    n = math.sqrt(sum(c * c for c in cbdir)) or 1.0
    CA[i] = ca
    CBDIR[i] = tuple(c / n for c in cbdir)
    CLASS[i] = cls

# --- strands -------------------------------------------------------------
for name, a, b, z, h0 in STRANDS:
    for k, r in enumerate(range(a, b + 1)):
        h = h0 + k
        y = 1.0 if h % 2 == 0 else -1.0          # pleat: side chain up / down
        put(r, (3.3 * h, 0.0, z), (0.12 * (1 if k % 2 else -1), y, 0.0), "E")

# --- helices -------------------------------------------------------------
def helix(name, a, b, dx, yz, x0):
    d = (dx, 0.0, 0.0)
    if dx > 0:
        e1, e2 = (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    else:
        e1, e2 = (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)
    y, z = yz
    # phase so that the hydrophobic moment points at the sheet (or, for a0a,
    # at the helix it pairs with)
    n_hat = (0.0, -1.0, 0.0) if y > 0 else (0.0, 1.0, 0.0)
    best, bestth = None, 0.0
    for deg in range(0, 360, 2):
        th0 = math.radians(deg)
        s = 0.0
        for k, r in enumerate(range(a, b + 1)):
            th = th0 + math.radians(100.0) * k
            rad = [math.cos(th) * e1[j] + math.sin(th) * e2[j] for j in range(3)]
            s += KD[aa(r)] * sum(rad[j] * n_hat[j] for j in range(3))
        if best is None or s > best:
            best, bestth = s, th0
    for k, r in enumerate(range(a, b + 1)):
        th = bestth + math.radians(100.0) * k
        rad = [math.cos(th) * e1[j] + math.sin(th) * e2[j] for j in range(3)]
        ax = (x0 + d[0] * 1.5 * k, y, z)
        put(r, tuple(ax[j] + 2.3 * rad[j] for j in range(3)), rad, "H")

for h in HELICES:
    helix(*h)

# --- the 137-163 lid -----------------------------------------------------
keys = sorted(LID_WAY)
for i in range(137, 164):
    lo = max(k for k in keys if k <= i)
    hi = min(k for k in keys if k >= i)
    if lo == hi:
        p = LID_WAY[lo]
    else:
        f = (i - lo) / (hi - lo)
        p = tuple(LID_WAY[lo][j] * (1 - f) + LID_WAY[hi][j] * f for j in range(3))
    # side chains of a surface lid point outwards, away from the sheet centre
    v = (p[0] - 16.0, p[1] - 0.0, p[2] - 4.8)
    put(i, p, v, "L2")

# --- remaining loops: arc between the flanking anchors -------------------
anchors = sorted(CA)
centre = tuple(sum(CA[r][j] for r in anchors) / len(anchors) for j in range(3))

def interp_loop(a, b):
    """residues a..b (inclusive) lie between known anchors a-1 and b+1"""
    pa, pb = CA[a - 1], CA[b + 1]
    n = b - a + 2
    mid = tuple((pa[j] + pb[j]) / 2 for j in range(3))
    out = [mid[j] - centre[j] for j in range(3)]
    nn = math.sqrt(sum(o * o for o in out)) or 1.0
    out = [o / nn for o in out]
    bulge = min(1.3 * (b - a + 1), 11.0)
    for k, r in enumerate(range(a, b + 1), start=1):
        f = k / n
        base = [pa[j] + (pb[j] - pa[j]) * f for j in range(3)]
        s = math.sin(math.pi * f) * bulge
        p = tuple(base[j] + out[j] * s for j in range(3))
        v = [p[j] - centre[j] for j in range(3)]
        put(r, p, v, "L")

gaps = []
present = set(CA)
r = 1
while r <= L:
    if r not in present:
        s = r
        while r <= L and r not in present:
            r += 1
        gaps.append((s, r - 1))
    else:
        r += 1
for a, b in gaps:
    if a == 1:                       # N-terminal tail
        p0 = CA[b + 1]
        for k, rr in enumerate(range(a, b + 1)):
            d = (b + 1 - rr)
            p = (p0[0] - 2.0 * d, p0[1] - 1.5 * d, p0[2] - 2.0 * d)
            put(rr, p, (p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]), "T")
    elif b == L:                     # C-terminal tail
        p0 = CA[a - 1]
        for k, rr in enumerate(range(a, b + 1)):
            d = (rr - (a - 1))
            p = (p0[0] - 1.2 * d, p0[1] - 1.0 * d, p0[2] + 2.0 * d)
            put(rr, p, (p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]), "T")
    else:
        interp_loop(a, b)

# --------------------------------------------------------------- centroids
CEN = {}
for r in range(1, L + 1):
    e = 1.5 + EXT[aa(r)]
    CEN[r] = tuple(CA[r][j] + CBDIR[r][j] * e for j in range(3))

# ------------------------------------------------------------ manual boosts
BOOST = {}
def boost(pairs, f):
    for i, j in pairs:
        if j - i >= 6:
            BOOST[(min(i, j), max(i, j))] = max(BOOST.get((min(i, j), max(i, j)), 1.0), f)

# cross-strand ladder, same face (parallel sheet 3-2-1-4-5)
ladder = []
for i, j in [(45, 81), (47, 83), (49, 85), (44, 80), (46, 82), (48, 84), (50, 86)]:
    ladder.append((i, j))                      # b1 / b2
for i, j in [(45, 130), (47, 132), (49, 134), (51, 136), (46, 131), (48, 133), (50, 135)]:
    ladder.append((i, j))                      # b1 / b4
for i, j in [(108, 80), (109, 81), (110, 82), (111, 83), (112, 84), (113, 85)]:
    ladder.append((min(i, j), max(i, j)))      # b3 / b2
for i, j in [(130, 184), (131, 185), (132, 186), (133, 187), (134, 188),
             (135, 189), (136, 190)]:
    ladder.append((i, j))                      # b4 / b5
boost(ladder, 1.55)

# nucleotide pocket: the loops at the C-terminal edge of the sheet converge
pocket = [(53, 88), (55, 88), (56, 88), (56, 141), (57, 141), (55, 141),
          (52, 190), (53, 190), (56, 91), (55, 91), (88, 114), (87, 114),
          (91, 114), (114, 141), (137, 190), (138, 191), (51, 137), (52, 137),
          (140, 190), (143, 190)]
boost(pocket, 1.25)

# ------------------------------------------------------------------- scoring
CLSW = {("E", "E"): 1.00, ("E", "H"): 0.95, ("H", "H"): 0.90,
        ("E", "L"): 0.62, ("H", "L"): 0.60, ("L", "L"): 0.42,
        ("E", "L2"): 0.50, ("H", "L2"): 0.50, ("L", "L2"): 0.33,
        ("L2", "L2"): 0.30, ("T", "E"): 0.25, ("T", "H"): 0.25,
        ("T", "L"): 0.18, ("T", "L2"): 0.18, ("T", "T"): 0.15}

rows = []
for i, j in combinations(range(1, L + 1), 2):
    if j - i < 6:
        continue
    d = math.dist(CEN[i], CEN[j])
    if d > 11.0:
        continue
    g = math.exp(-((max(d, 4.0) - 4.0) ** 2) / (2 * 2.6 ** 2))     # distance term
    ci, cj = CLASS[i], CLASS[j]
    cw = CLSW.get((ci, cj), CLSW.get((cj, ci), 0.4))
    s = g * WT[aa(i)] * WT[aa(j)] * cw * BOOST.get((i, j), 1.0)
    if j - i < 12:                     # short-range pairs are a minority
        s *= 0.80
    rows.append((s, i, j))

rows.sort(reverse=True)
mx0 = rows[0][0]
rows = [(s / mx0, i, j) for s, i, j in rows]

# ------------------------------------------------- hand-placed packing pairs
# The crude geometric model leaves three regions with almost no side chains
# pointing inwards, although their composition says they must be packed:
#   * the GGKD phosphate loop / nucleotide pocket at the C-terminal edge of
#     the sheet (52-57, 88-91, 114, 137-142, 190),
#   * the 137-163 lid, whose W157/F160/M161/I163 and L147/F150 block has to
#     pack on the N-terminal half of alpha4 and on the top of beta5,
#   * the C-terminal tail after beta5.
# They are inserted at ranks that match their (lower) confidence.
HAND = []
def hand(pairs, s):
    for i, j in pairs:
        if j - i >= 6:
            HAND.append((s, min(i, j), max(i, j)))

hand([(52, 91), (52, 88), (52, 141), (56, 141), (56, 88), (57, 88),
      (55, 88), (91, 114), (56, 91), (49, 91), (47, 91), (53, 141),
      (57, 137), (114, 141), (56, 137)], 0.360)
hand([(147, 157), (150, 157), (150, 160), (147, 160), (157, 163),
      (143, 150), (160, 167), (157, 166), (161, 167), (161, 170),
      (160, 171), (163, 170), (143, 161), (147, 163), (150, 161)], 0.235)
hand([(143, 190), (147, 186), (150, 189), (157, 189), (145, 157),
      (163, 171), (143, 186), (160, 189), (166, 189), (167, 189)], 0.185)
hand([(185, 193), (189, 193), (182, 196), (185, 196), (178, 196),
      (181, 193), (190, 196)], 0.130)

seen = {(i, j): s for s, i, j in rows}
for s, i, j in HAND:
    if seen.get((i, j), 0.0) < s:
        seen[(i, j)] = s
rows = sorted(((s, i, j) for (i, j), s in seen.items()), reverse=True)
rows = rows[:NPAIRS]
mx = 1.0
with open(OUT, "w") as fh:
    for s, i, j in rows:
        fh.write(f"{i} {j} {s / mx:.4f}\n")
print(f"wrote {len(rows)} pairs to {OUT}")
