#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_2afe93 (172 aa) from sequence alone.

Approach
--------
1. Secondary structure assigned by eye from hydrophobic periodicity
   (alternating i,i+2 pattern -> strand; i,i+3/i+4 pattern -> helix).
2. The pattern beta-alpha-beta-alpha-... with 5 strands / 5 helices plus the
   "RD..P" box-2-like motif at 48-53 is read as a flavodoxin-like / TIR-domain
   fold: 5 parallel strands in sheet order B-A-C-D-E, helices aA,aE on one
   face, aB,aC,aD on the other.
3. An explicit, very crude 3-D pseudo-model (idealised flat sheet + straight
   helix axes + interpolated loops) is built, side-chain pseudo-centroids are
   placed, and pairs are ranked by centroid distance weighted by residue
   side-chain size / contact propensity.
4. A few hand-set boosts encode the register I trust most (the beta ladder),
   and a hedge set for the alternative betaB register (43-48 instead of 36-41).

Everything here is heuristic; the "scores" are ranks, not probabilities.
"""

import math, os

SEQ = ("SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQ"
       "VVLLGSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPK"
       "IIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL")
L = len(SEQ)
assert L == 172
NPAIR = 327
OUT = os.path.dirname(os.path.abspath(__file__))


def aa(i):            # 1-based
    return SEQ[i - 1]


# ----------------------------------------------------------------------------
# side-chain size (Cbeta -> centroid extension, Angstrom) and contact propensity
# ----------------------------------------------------------------------------
SIZE = dict(G=0.0, A=0.4, S=0.7, C=1.2, T=0.9, P=0.9, V=1.0, N=1.3, D=1.2,
            I=1.6, L=1.7, M=2.0, E=1.9, Q=2.0, K=2.5, R=2.6, H=1.7, F=2.0,
            Y=2.4, W=2.5)
# empirical "how often does this residue make a side-chain contact"
PROP = dict(G=0.05, A=0.45, S=0.45, T=0.55, P=0.55, C=0.95, V=0.95, N=0.75,
            D=0.80, I=1.15, L=1.20, M=1.15, E=1.00, Q=1.00, K=1.00, R=1.10,
            H=1.00, F=1.25, Y=1.25, W=1.25)

# ----------------------------------------------------------------------------
# 1. Secondary structure
# ----------------------------------------------------------------------------
SSE = [
    ("bA", 10, 16, "E"),   # TYVAFAS
    ("aA", 18, 31, "H"),   # DIKFYRLMEAWKAN
    ("bB", 34, 41, "E"),   # IDFNFFDA
    ("aB", 54, 66, "H"),   # ETIKRNLRERMKN
    ("bC", 69, 74, "E"),   # QVVLLG
    ("aC", 86, 99, "H"),   # VSFLAHEIDLIVEF
    ("bD", 102, 108, "E"),  # PVVIANL
    ("aD", 112, 120, "H"),  # RTVDKNFIP
    ("bE", 128, 135, "E"),  # HYTVSVSF
    ("aE", 137, 150, "H"),  # PKIIKYALDNYCVN
]

# ----------------------------------------------------------------------------
# 2. Idealised geometry.  Sheet in the z=0 plane, strands run along +y
#    (all parallel), 4.8 A apart in x; rungs 3.4 A apart in y.
#    Sheet order (x): bB(0) bA(4.8) bC(9.6) bD(14.4) bE(19.2)
#    Register (one "rung" per column):
#        r1: 36 11 69 103 130
#        r2: 37 12 70 104 131
#        r3: 38 13 71 105 132
#        r4: 39 14 72 106 133
#        r5: 40 15 73 107 134
#        r6: 41 16 74 108 135
#    even rungs (r2,r4,r6) -> face 1 (packed by aA, aE)
#    odd  rungs (r1,r3,r5) -> face 2 (packed by aB, aC, aD)
# ----------------------------------------------------------------------------
STRAND_X = {"bB": 0.0, "bA": 4.8, "bC": 9.6, "bD": 14.4, "bE": 19.2}
# residue that sits on rung1 (y = 0) for each strand
RUNG1 = {"bB": 36, "bA": 11, "bC": 69, "bD": 103, "bE": 130}

ca = {}      # residue -> (x,y,z) pseudo-CA
sdir = {}    # residue -> side-chain unit direction


def put_strand(name, lo, hi):
    x = STRAND_X[name]
    r1 = RUNG1[name]
    for i in range(lo, hi + 1):
        k = i - r1                      # rung index offset
        y = 3.4 * k
        ca[i] = (x, y, 0.0)
        # face1 when (i - r1) is odd  (r2, r4, r6 ...)
        face = 1.0 if (k % 2 == 1) else -1.0
        sdir[i] = (0.0, 0.0, face)


for nm, lo, hi, t in SSE:
    if t == "E":
        put_strand(nm, lo, hi)

# ---- helices: straight axes, 100 deg/residue, 2.3 A radius -----------------
# (start_res, end_res, P_start, P_end, phase_res, face_sign)
#   face_sign  +1 : helix sits at z>0 (face 1), buried direction = -z
#              -1 : helix sits at z<0 (face 2), buried direction = +z
#   phase_res  : residue whose side chain points straight at the sheet
HELIX = {
    "aA": (18, 31, (6.5, 19.0, 9.5), (0.5, -1.0, 9.5), 21, +1),
    "aB": (54, 66, (-0.5, 17.0, -9.5), (10.0, 0.5, -9.5), 60, -1),
    "aC": (86, 99, (7.5, 18.5, -9.5), (16.0, -0.5, -9.5), 93, -1),
    "aD": (112, 120, (13.5, 14.0, -9.5), (19.5, 2.0, -9.5), 114, -1),
    "aE": (137, 150, (20.5, 15.0, 9.5), (12.0, -4.0, 9.5), 140, +1),
}


def norm(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


for nm, (lo, hi, P0, P1, ph, fs) in HELIX.items():
    axis = norm(tuple(P1[k] - P0[k] for k in range(3)))
    n = hi - lo
    # direction pointing from the helix towards the sheet
    toward = (0.0, 0.0, -1.0) if fs > 0 else (0.0, 0.0, 1.0)
    # make it perpendicular to the axis
    d = sum(toward[k] * axis[k] for k in range(3))
    u = norm(tuple(toward[k] - d * axis[k] for k in range(3)))
    w = norm(cross(axis, u))
    for i in range(lo, hi + 1):
        f = (i - lo) / float(n)
        p = tuple(P0[k] + f * (P1[k] - P0[k]) for k in range(3))
        th = math.radians(100.0 * (i - ph))
        r = tuple(math.cos(th) * u[k] + math.sin(th) * w[k] for k in range(3))
        ca[i] = tuple(p[k] + 2.3 * r[k] for k in range(3))
        sdir[i] = r

# ---- loops / termini: hand-placed control points ---------------------------
LOOP = {
    1: (-9.0, -16.0, 7.0), 2: (-7.5, -14.5, 5.0), 3: (-6.0, -13.0, 3.0),
    4: (-4.0, -12.0, 1.0), 5: (-2.0, -11.5, 0.0), 6: (0.0, -11.0, 0.5),
    7: (1.5, -10.0, 3.0), 8: (3.0, -9.0, 4.0), 9: (4.5, -7.0, 2.5),
    17: (5.5, 19.5, 4.0),
    32: (0.0, -4.0, 8.0), 33: (-0.5, -8.5, 4.5),
    # BB-like loop, over the top edge of bB / bA, folding to the aB N-terminus
    42: (0.0, 20.0, 1.5), 43: (1.5, 22.0, 4.0), 44: (3.5, 22.5, 1.5),
    45: (4.0, 22.5, -2.0), 46: (2.0, 22.5, -5.0), 47: (0.0, 21.5, -8.0),
    48: (-2.0, 22.0, -10.0), 49: (-4.5, 21.0, -12.0), 50: (-6.0, 19.0, -13.0),
    51: (-5.5, 16.5, -14.0), 52: (-4.0, 15.5, -12.5), 53: (-2.0, 16.5, -11.0),
    67: (10.5, -1.5, -6.0), 68: (10.0, -2.5, -2.0),
    75: (10.0, 20.0, 1.0), 76: (11.0, 23.0, 0.0), 77: (12.0, 26.0, -2.0),
    78: (11.0, 28.0, -5.0), 79: (9.0, 29.0, -8.0), 80: (7.0, 28.5, -11.0),
    81: (5.0, 26.0, -13.0), 82: (4.0, 24.0, -13.5), 83: (4.0, 22.0, -12.5),
    84: (5.0, 20.5, -11.5), 85: (6.0, 19.5, -10.5),
    100: (16.5, -2.0, -7.0), 101: (16.0, -4.0, -3.5),
    109: (14.6, 19.0, -1.0), 110: (14.0, 20.5, -4.0), 111: (13.5, 17.5, -7.0),
    121: (20.0, 0.0, -8.0), 122: (21.5, -2.0, -7.0), 123: (22.0, -5.0, -4.5),
    124: (22.0, -8.0, -2.5), 125: (21.0, -11.0, -0.5), 126: (19.0, -12.0, 1.0),
    127: (18.0, -10.0, 0.5),
    136: (20.0, 18.5, 3.5),
    151: (11.0, -6.0, 8.0), 152: (10.0, -8.5, 6.0), 153: (8.0, -10.0, 6.5),
    154: (6.0, -9.5, 8.0), 155: (5.0, -7.0, 9.5), 156: (5.0, -4.5, 11.5),
    157: (6.0, -1.5, 12.5), 158: (6.5, 1.5, 13.0), 159: (7.5, 4.5, 13.0),
    160: (8.0, 6.0, 11.0), 161: (8.5, 9.0, 10.0), 162: (9.0, 12.0, 10.0),
    163: (9.5, 15.0, 11.0), 164: (10.5, 18.0, 12.0), 165: (11.5, 20.0, 10.0),
    166: (10.5, 18.0, 7.0), 167: (10.0, 15.0, 6.8), 168: (9.5, 12.0, 6.8),
    169: (9.0, 9.0, 6.8), 170: (8.5, 6.0, 7.0), 171: (7.5, 3.5, 8.0),
    172: (6.5, 0.5, 9.0),
}
for i, p in LOOP.items():
    ca[i] = p

# side-chain directions for loop residues: local bisector (points outwards)
for i in sorted(LOOP):
    a = ca.get(i - 1, ca[i])
    b = ca.get(i + 1, ca[i])
    mid = tuple((a[k] + b[k]) / 2.0 for k in range(3))
    v = tuple(ca[i][k] - mid[k] for k in range(3))
    if sum(c * c for c in v) < 1e-6:
        v = (0.0, 0.0, 1.0)
    sdir[i] = norm(v)

assert len(ca) == L, (len(ca),)

# pseudo side-chain centroids
cen = {}
for i in range(1, L + 1):
    s = SIZE[aa(i)]
    cen[i] = tuple(ca[i][k] + (1.3 + s) * sdir[i][k] for k in range(3))


def dist(i, j):
    return math.sqrt(sum((cen[i][k] - cen[j][k]) ** 2 for k in range(3)))



# how much the pseudo-model is trusted for each residue: SSEs > short loops
# >> the long, arbitrarily placed loops and the C-terminal tail
REL = {}
for i in range(1, L + 1):
    REL[i] = 0.95
for nm, lo, hi, t in SSE:
    for i in range(lo, hi + 1):
        REL[i] = 1.0
for i in list(range(1, 10)) + list(range(42, 54)) + list(range(75, 86)) \
        + list(range(121, 128)) + list(range(151, 173)):
    REL[i] = 0.55
for i in range(153, 173):
    REL[i] = 0.40

# ----------------------------------------------------------------------------
# 3. Raw geometric score
# ----------------------------------------------------------------------------
score = {}
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(i, j)
        if d > 11.0:
            continue
        g = math.exp(-((max(d, 3.5) - 3.5) ** 2) / (2 * 2.6 ** 2))
        p = PROP[aa(i)] * PROP[aa(j)]
        sep = j - i
        # the model is most trustworthy for long-range, core packing
        lr = 1.0 if sep >= 20 else (0.80 if sep >= 12 else 0.62)
        score[(i, j)] = g * p * lr * REL[i] * REL[j]

# ----------------------------------------------------------------------------
# 4. Hand boosts: the parts of the model I actually believe
# ----------------------------------------------------------------------------
def boost(i, j, f):
    k = (min(i, j), max(i, j))
    if k[1] - k[0] < 6:
        return
    score[k] = score.get(k, 0.0) + f


# --- the parallel beta-ladder (highest confidence) -------------------------
LADDER = []
cols = [("bB", 36), ("bA", 11), ("bC", 69), ("bD", 103), ("bE", 130)]
for a in range(4):
    na, ra = cols[a]
    nb, rb = cols[a + 1]
    for k in range(0, 6):
        i, j = ra + k, rb + k
        LADDER.append((min(i, j), max(i, j)))
for (i, j) in LADDER:
    w = 2.2 * PROP[aa(i)] * PROP[aa(j)]
    boost(i, j, w)

# hedge: alternative register in which betaB is 43-48 rather than 36-41
ALT = [(11, 43), (12, 44), (13, 45), (14, 46), (15, 47), (16, 48)]
for (i, j) in ALT:
    boost(i, j, 1.15 * PROP[aa(i)] * PROP[aa(j)])
# the 43-48 segment packs on the top of the sheet either way
for (i, j) in [(39, 44), (39, 45), (41, 46), (16, 44), (16, 45), (14, 44),
               (21, 45), (19, 45), (19, 46), (21, 46), (46, 56), (45, 56)]:
    boost(i, j, 0.45)

# --- helix -> sheet core packing ------------------------------------------
HS = [
    # aA over bB / bA  (face 1 = rungs 2,4,6)
    (21, 39, .9), (21, 14, .9), (21, 41, .6), (21, 16, .6), (24, 14, .8),
    (24, 12, .8), (24, 37, .6), (25, 12, .8), (25, 37, .7), (28, 37, .8),
    (28, 12, .7), (18, 16, .5), (18, 41, .5), (22, 14, .5), (22, 39, .5),
    (25, 70, .4), (24, 72, .4), (21, 72, .35), (28, 70, .3),
    # aB over bB / bA / bC  (face 2 = rungs 1,3,5)
    (56, 40, .7), (56, 15, .7), (56, 38, .6), (60, 13, .8), (60, 38, .7),
    (60, 11, .6), (60, 71, .5), (64, 11, .7), (64, 69, .7), (64, 71, .6),
    (63, 71, .4), (59, 13, .4), (57, 15, .4), (64, 103, .35),
    # aC over bC / bD (face 2)
    (89, 73, .7), (89, 71, .7), (93, 71, .8), (93, 105, .7), (96, 103, .8),
    (96, 105, .8), (97, 105, .6), (99, 103, .6), (86, 73, .5), (90, 73, .5),
    (93, 107, .4), (92, 107, .4), (100, 103, .35),
    # aD over bD / bE (face 2)
    (114, 107, .7), (114, 134, .7), (118, 132, .7), (118, 105, .6),
    (118, 130, .6), (117, 134, .4), (113, 107, .4), (119, 130, .4),
    (114, 105, .4),
    # aE over bE / bD (face 1)
    (140, 135, .8), (140, 133, .8), (143, 133, .8), (144, 131, .8),
    (144, 133, .7), (147, 131, .8), (147, 129, .7), (148, 129, .6),
    (139, 135, .6), (143, 135, .5), (147, 104, .4), (144, 106, .4),
    (148, 106, .35), (150, 104, .3),
]
for i, j, f in HS:
    boost(i, j, f)

# --- helix-helix and misc packing ------------------------------------------
HH = [
    (25, 147, .35), (28, 147, .3), (21, 144, .25), (28, 144, .25),
    (24, 148, .2),
    (64, 89, .35), (60, 92, .3), (63, 88, .3), (64, 92, .3), (56, 88, .2),
    (95, 114, .35), (99, 114, .3), (96, 114, .3), (92, 118, .25),
    (95, 118, .25),
    (99, 123, .35), (99, 124, .3), (123, 118, .3), (96, 123, .25),
    (124, 130, .25), (123, 130, .2),
    (6, 12, .3), (6, 36, .3), (4, 36, .25), (6, 11, .25), (4, 12, .2),
    (9, 34, .2),
    (88, 162, .2), (95, 166, .2), (99, 167, .15),
    (161, 72, .25), (162, 74, .2), (166, 72, .2), (170, 70, .2),
    (151, 147, .3), (152, 144, .25), (152, 148, .25),
]
for i, j, f in HH:
    boost(i, j, f)

# glycine essentially never makes a side-chain contact
for k in list(score):
    if aa(k[0]) == "G" or aa(k[1]) == "G":
        score[k] *= 0.06

# ----------------------------------------------------------------------------
# 5. Rank and write
# ----------------------------------------------------------------------------
ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIR]
smax = ranked[0][1]
lines = []
for r, ((i, j), s) in enumerate(ranked):
    v = 0.99 - 0.94 * (r / float(NPAIR))        # monotone heuristic rank score
    lines.append("%d %d %.4f" % (i, j, v))

path = os.path.join(OUT, "protein_2afe93_contacts.txt")
with open(path, "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", path, len(lines), "pairs")
print("top 40:")
for t in lines[:40]:
    i, j, _ = t.split()
    print("  ", i, j, aa(int(i)), aa(int(j)), "sep", int(j) - int(i))
