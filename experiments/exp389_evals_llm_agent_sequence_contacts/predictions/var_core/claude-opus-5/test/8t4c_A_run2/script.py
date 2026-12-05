#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_fccd57 (L = 147).

Approach
--------
The sequence is recognised as a thioredoxin-fold thiol-disulfide
oxidoreductase (TlpA / ResA / CcmG-DsbE-like), with
  * the CXXC redox motif  C49-P50-S51-C52  at the N-terminus of helix a2,
  * the conserved cis-Pro loop  T115-P116  immediately before strand b4,
  * the classic babababba connectivity with a ~25-residue helical
    insertion between b3 and the cis-Pro loop (typical of the
    TlpA/ResA/CcmG branch of the family).

A crude 3-D model of the fold is built by hand (idealised sheet +
idealised helix axes), side-chain centroids are placed, and pairs are
ranked by a distance score multiplied by amino-acid "contact-propensity"
weights (Gly ~ never, Ala/Ser/Thr rarely, large residues often).
A curated list of register-level beta-pairings and active-site contacts
is given an additive bonus so that they occupy the top of the ranking.
"""

import math

SEQ = ("GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEF"
       "IQNHPNKISVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDG"
       "MIKDRILGEKPWEFFESKLISLL")
L = len(SEQ)
assert L == 147, L
NPAIRS = 279
aa = lambda i: SEQ[i - 1]

# ----------------------------------------------------------------------
# 1. secondary structure / topology
# ----------------------------------------------------------------------
# sheet spatial order (x index):  b1 - b3 - b2 - b4 - b5
#   b1,b3,b2 parallel; b4 antiparallel to b2; b5 antiparallel to b4
# registers:  19<->69 (b1/b3, parallel, d=50)
#             39<->70 (b3/b2, parallel, d=31)
#             45<->117 (b2/b4, antiparallel, i+j=162)
#             122<->125 (b4/b5 hairpin, i+j=247)
STRANDS = {           # name: (first, last, x, level(first), step, faceP_parity)
    'b1': (18, 23, 0.0,  18, +1),
    'b3': (69, 75, 4.8,  19, +1),
    'b2': (39, 45, 9.6,  20, +1),
    'b4': (117, 122, 14.4, 26, -1),
    'b5': (125, 130, 19.2, 21, +1),
}
# residues whose side chain points to face P (y > 0, the a2/a4 face)
FACE_P = {18, 20, 22, 70, 72, 74, 39, 41, 43, 45, 117, 119, 121, 126, 130}

# helices: (first, last, face sign, axis start (x,z), axis end (x,z), phase ref)
HELICES = [
    ('a1', 25, 37, -1, (-1.0, 7.5), (9.0, -5.0), 26),
    ('a2a', 48, 56, +1, (12.5, 16.0), (9.0, 4.5), 49),
    ('a2b', 58, 67, +1, (8.5, 3.0), (4.5, -9.0), 59),
    ('a3', 79, 92, -1, (5.0, 12.0), (21.0, 4.0), 87),
    ('a3p', 95, 106, -1, (22.0, -1.0), (12.0, -6.0), 99),
    ('a4', 136, 147, +1, (21.0, 5.0), (9.5, -8.0), 139),
]
HELIX_AXIS_Y = {'a1': -9.5, 'a2a': 9.5, 'a2b': 9.5,
                'a3': -9.5, 'a3p': -12.0, 'a4': 9.5}

# hand-placed loop side-chain centroids (x, y, z)
LOOPS = {
    16: (0.0, 3.0, -20.4), 17: (0.0, -3.0, -17.0), 24: (-1.0, 0.0, 6.0),
    38: (10.0, -4.0, -9.0), 46: (10.5, 5.0, 16.0), 47: (11.5, 7.0, 17.0),
    57: (8.5, 7.0, 4.0), 68: (3.5, 3.0, -13.0),
    76: (4.0, -5.0, 13.0), 77: (3.0, -7.0, 14.0), 78: (4.0, -9.0, 13.5),
    93: (22.0, -11.0, 2.5), 94: (23.0, -12.0, 1.0),
    # loop that climbs the b4/b5 edge and delivers the cis-Pro to the active site
    107: (14.0, -11.0, -2.0), 108: (17.0, -10.0, 1.0), 109: (19.0, -8.0, 4.0),
    110: (19.0, -5.0, 7.0), 111: (18.0, -2.0, 10.0), 112: (18.0, 1.0, 12.0),
    113: (17.0, 3.0, 15.0), 114: (16.0, 5.0, 17.0), 115: (15.0, 6.0, 17.0),
    116: (14.5, 6.5, 15.5),
    123: (15.5, -4.0, -7.0), 124: (18.0, -4.0, -7.0),
    131: (20.0, 6.0, 12.0), 132: (22.0, 7.0, 10.0), 133: (23.0, 8.0, 8.0),
    134: (23.0, 9.0, 6.0), 135: (22.0, 9.0, 5.0),
}

coord = {}
kind = {}

for nm, (a, b, x, lev0, step) in STRANDS.items():
    for i in range(a, b + 1):
        lev = lev0 + step * (i - a)
        y = 3.0 if i in FACE_P else -3.0
        coord[i] = (x, y, 3.4 * (lev - 22))
        kind[i] = 'E'


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


for nm, a, b, sgn, (x0, z0), (x1, z1), ref in HELICES:
    ya = HELIX_AXIS_Y[nm]
    n = b - a
    d = unit((x1 - x0, 0.0, z1 - z0))
    nhat = (0.0, -1.0, 0.0) if sgn > 0 else (0.0, 1.0, 0.0)   # toward the sheet
    that = (d[1] * nhat[2] - d[2] * nhat[1],
            d[2] * nhat[0] - d[0] * nhat[2],
            d[0] * nhat[1] - d[1] * nhat[0])
    for i in range(a, b + 1):
        f = (i - a) / n
        ax = (x0 + f * (x1 - x0), ya, z0 + f * (z1 - z0))
        th = math.radians(100.0 * (i - ref) - 10.0)
        off = [4.0 * (math.cos(th) * nhat[k] + math.sin(th) * that[k]) for k in range(3)]
        coord[i] = (ax[0] + off[0], ax[1] + off[1], ax[2] + off[2])
        kind[i] = 'H'

for i, c in LOOPS.items():
    coord[i] = c
    kind[i] = 'L'

# residues 1-15 are treated as a disordered tag/linker and are left out

# ----------------------------------------------------------------------
# 2. scoring
# ----------------------------------------------------------------------
W = {'G': 0.05, 'A': 0.40, 'S': 0.45, 'T': 0.50, 'P': 0.55, 'C': 0.85,
     'V': 0.90, 'N': 0.70, 'D': 0.80, 'H': 0.90, 'Q': 1.00, 'E': 1.00,
     'I': 1.05, 'L': 1.05, 'K': 1.00, 'M': 1.00, 'F': 1.10, 'R': 1.00,
     'Y': 1.10, 'W': 1.15}

KIND_W = {'E': 1.00, 'H': 0.95, 'L': 0.65}


def dist(i, j):
    a, b = coord[i], coord[j]
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


def geo(d):
    if d <= 5.0:
        return 1.0
    return math.exp(-((d - 5.0) ** 2) / (2 * 3.2 ** 2))


# curated pairs: register-level beta pairings, active site, core packing
TIER1 = [  # beta-ladder register pairs + cis-Pro/active site
    (121, 126), (120, 127), (119, 128), (118, 129), (117, 130), (122, 125),
    (43, 119), (41, 121), (45, 117), (42, 120), (44, 118), (40, 122),
    (49, 116), (52, 116), (49, 117), (45, 116), (52, 115), (116, 119),
    (41, 72), (39, 70), (43, 74), (42, 73), (44, 75), (40, 71),
    (20, 70), (22, 72), (23, 73), (19, 69), (21, 71),
]
TIER2 = [  # helix-sheet core packing
    (59, 72), (62, 70), (63, 70), (63, 72), (56, 74), (59, 74), (66, 72),
    (45, 53), (43, 53), (43, 56), (41, 56), (41, 59), (39, 62),
    (121, 139), (126, 139), (41, 143), (39, 143), (126, 136), (119, 139),
    (121, 136), (70, 146), (70, 147), (39, 146),
    (26, 75), (26, 73), (30, 73), (29, 73), (33, 71), (32, 71), (23, 30),
    (21, 29), (71, 33), (40, 33),
    (44, 83), (86, 120), (87, 120), (90, 127), (91, 127), (86, 118),
    (42, 83), (75, 83), (87, 118), (91, 125), (96, 125), (99, 122),
    (99, 120), (103, 42), (103, 40),
    (63, 146), (62, 146), (66, 147), (59, 143), (62, 143),
    (113, 117), (113, 45), (110, 118), (110, 129), (49, 115),
]
T1 = {(min(p), max(p)) for p in TIER1}
T2 = {(min(p), max(p)) for p in TIER2}

pairs = []
res = sorted(coord)
for a in range(len(res)):
    for b in range(a + 1, len(res)):
        i, j = res[a], res[b]
        if j - i < 6:
            continue
        d = dist(i, j)
        if d > 14.0 and (i, j) not in T1 and (i, j) not in T2:
            continue
        s = (W[aa(i)] * W[aa(j)] * geo(d)
             * KIND_W[kind[i]] * KIND_W[kind[j]])
        if (i, j) in T1:
            s += 1.60
        elif (i, j) in T2:
            s += 0.80
        # long-range contacts are the informative ones; mild boost
        if j - i >= 24:
            s *= 1.08
        pairs.append((s, i, j))

pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
sel = pairs[:NPAIRS]

out = "protein_fccd57/protein_fccd57_contacts.txt"
with open(out, "w") as fh:
    for rank, (s, i, j) in enumerate(sel, 1):
        fh.write("%d %d %.4f\n" % (i, j, s))
print("wrote", len(sel), "pairs")
print("top 30:")
for s, i, j in sel[:30]:
    print(i, aa(i), j, aa(j), round(s, 3))
