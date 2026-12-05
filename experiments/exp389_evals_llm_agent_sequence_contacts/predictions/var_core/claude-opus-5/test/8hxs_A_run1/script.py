#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_b7fb7f (100 aa).

Reasoning (sequence only + memory of the immunoglobulin V-set fold):

  QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE

Landmarks that identify an Ig V-set (antibody / TCR variable-like) domain:
  * ...K V A I S C...    (11-15)  -> Kabat V19 T20 I21 T22 C23 : strand B + Cys23
  * ...W F R Q...        (25-28)  -> Kabat W35/36 F37 R38 Q39   : strand C start
  * ...P E F L V Y...    (34-39)  -> Kabat ...L46 L47 I48 Y49   : strand C'
  * ...K V T L T V...    (62-67)  -> Kabat D70 F71 T72 L73 T74 I75 : strand E
  * ...E D S G K Y Y C   (73-80)  -> Kabat E81 D82 F83 A84 T85 Y86 Y87 C88 : strand F
  * ...L T F G K...      (88-92)  -> Kabat ...F98 G99 ...        : FG / strand G
  * C15-C80 = the canonical Cys23-Cys88 intradomain disulfide.

Offset to Kabat VL numbering: ours = Kabat-8 in FR1/B and in FR3/F/G,
ours = Kabat-10 across FR2/CDR2/D (CDR1 is 2 residues short, FR3 has a
2-residue insertion in the C''-D / D-E region).  Residue 1 of this construct
corresponds to Kabat 9, i.e. the N-terminal A strand is absent/truncated and
the chain effectively starts at A'.

Topology assumed (Greek-key beta sandwich, two sheets):
  sheet I  (solvent / C-domain face):   B - E - D
  sheet II (former VL/VH interface):    A' - G - F - C - C' - C''
  pairings: B^E, E^D (antiparallel); A'||G (parallel), G^F, F^C, C^C',
            C'^C'' (antiparallel).  B packs over F (disulfide), E over C,
            D over C'.

Method: an idealised two-sheet beta-sandwich is built from these strand
assignments (4.8 A between strands, 3.3 A rise per residue, 10 A between the
Ca planes, +-15 deg sheet crossing angle).  Side-chain pseudo-centroids are
placed 2.3 A off the Ca on the face the residue points to (the in/out
alternation is fixed by the register and checked against the hydrophobicity
pattern of each strand).  Loops are placed on bulging arcs between the
strand ends.  Pairs are scored by (sum of residue radii) - distance, with
class weights (core strand-strand > surface strand-strand > loop) and a few
hand-set bonuses for interactions that are invariant in this fold.

Scores are heuristic ranks, not probabilities.
"""

import math

SEQ = ("QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSS"
       "QKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE")
L = len(SEQ)
assert L == 100
NPAIRS = 190
OUT = "protein_b7fb7f_contacts.txt"

aa = lambda i: SEQ[i - 1]            # 1-based

# ---------------------------------------------------------------- geometry
DX = 4.8          # inter-strand spacing within a sheet
DZ = 3.3          # rise per residue along a strand
YSEP = 5.0        # half the distance between the two Ca sheets
SC = 2.3          # Ca -> side-chain centroid offset
THETA = math.radians(15.0)

# strand: (sheet, x, first, last, z_of_first, dz_sign, parity_of_inward)
# sheet 1 is at y=-YSEP (inward = +y), sheet 2 at y=+YSEP (inward = -y)
STRANDS = {
    # sheet II
    "A'":  (2, -4.8,  2,  5, 6, -1, 1),
    "G":   (2,  0.0, 94, 99, 7, -1, 0),
    "F":   (2,  4.8, 76, 82, 1, +1, 0),
    "C":   (2,  9.6, 23, 28, 7, -1, 1),
    "C'":  (2, 14.4, 35, 39, 2, +1, 0),
    "C''": (2, 19.2, 43, 45, 6, -1, 0),
    # sheet I
    "B":   (1,  4.8, 11, 18, 1, +1, 1),
    "E":   (1,  9.6, 62, 67, 8, -1, 1),
    "D":   (1, 14.4, 51, 56, 2, +1, 0),
}

XC, ZC = 7.2, 4.5 * DZ      # sandwich centre


def place(sheet, x, z, inward):
    """Ca and side-chain centroid for a sheet residue, after sheet rotation."""
    y = -YSEP if sheet == 1 else YSEP
    sgn = +1.0 if sheet == 1 else -1.0           # inward direction in y
    ca = [x - XC, y, z * DZ - ZC]
    sc = [ca[0], ca[1] + sgn * SC * (1 if inward else -1), ca[2]]
    th = THETA if sheet == 1 else -THETA         # crossing angle about y
    out = []
    for p in (ca, sc):
        out.append([p[0] * math.cos(th) + p[2] * math.sin(th),
                    p[1],
                    -p[0] * math.sin(th) + p[2] * math.cos(th)])
    return out[0], out[1]


CA, CB = {}, {}
CLASS = {}          # 'core' (inward strand), 'surf' (outward strand), 'loop'
for name, (sh, x, a, b, z0, dz, par) in STRANDS.items():
    for k, r in enumerate(range(a, b + 1)):
        z = z0 + dz * k
        inward = (r % 2) == par
        CA[r], CB[r] = place(sh, x, z, inward)
        CLASS[r] = "core" if inward else "surf"

# Kabat-78 (our F70) is a buried residue just after strand E; place it by hand
# in the lower core between the bottom of B and the bottom of F.
CA[70] = [1.0, -1.5, -ZC - 1.0]
CB[70] = [1.0, 0.8, -ZC - 0.5]
CLASS[70] = "core"

# -------------------------------------------------------------- loop arcs
LOOPID = {}   # residue -> id of the loop it belongs to (damps invented arcs)
LOOPS = [  # (prev strand last res, next strand first res, bulge dir, extra x)
    (5, 11, -1, 0.0),      # A'-B  (bottom)
    (18, 23, +1, 0.0),     # CDR1  (top)
    (28, 35, -1, 0.0),     # C-C'  (bottom, FR2 elbow)
    (39, 43, +1, 0.0),     # CDR2  (top)
    (45, 51, -1, 0.0),     # C''-D (bottom)
    (56, 62, +1, 0.0),     # D-E   (top)
    (67, 76, -1, 0.0),     # E-F   (bottom)
    (82, 94, +1, 5.0),     # CDR3  (top, leans over the C/C' side)
]
for a, b, bulge, xshift in LOOPS:
    n = b - a - 1
    if n <= 0:
        continue
    pa, pb = CA[a], CA[b]
    h = 1.6 * math.sqrt(n)        # how far the arc bulges out of the domain
    for k, r in enumerate(range(a + 1, b), start=1):
        t = k / (n + 1.0)
        arc = math.sin(math.pi * t)
        p = [pa[j] + (pb[j] - pa[j]) * t for j in range(3)]
        p[2] += bulge * h * arc
        p[0] += xshift * arc
        CA[r] = p
        LOOPID[r] = a
        # loop side chains point away from the sandwich centre
        d = [p[0] - 0.0, p[1], p[2] - 0.0]
        nrm = math.sqrt(sum(q * q for q in d)) or 1.0
        CB[r] = [p[j] + SC * d[j] / nrm for j in range(3)]
        CLASS[r] = "loop"

# N- and C-terminal residues
for r, src in ((1, 2), (100, 99)):
    if r not in CA:
        v = CA[src]
        CA[r] = [v[0], v[1], v[2] + (1.0 if r == 100 else 1.0) * DZ * (-1)]
        CB[r] = [CA[r][0], CA[r][1] + 2.0, CA[r][2]]
        CLASS[r] = "loop"

# --------------------------------------------------------------- radii
R = {"G": 1.4, "A": 2.2, "S": 2.4, "C": 2.9, "T": 2.7, "P": 2.6, "V": 3.0,
     "I": 3.4, "L": 3.4, "M": 3.6, "N": 3.0, "D": 2.9, "Q": 3.4, "E": 3.3,
     "K": 3.9, "R": 4.1, "H": 3.4, "F": 3.7, "Y": 3.9, "W": 4.0}

_ORD = {"core": 0, "surf": 1, "loop": 2}
W = {("core", "core"): 1.00, ("core", "surf"): 0.72, ("surf", "surf"): 0.62,
     ("core", "loop"): 0.55, ("surf", "loop"): 0.48, ("loop", "loop"): 0.42}


def wt(ci, cj):
    a, b = sorted((ci, cj), key=lambda c: _ORD[c])
    return W[(a, b)]

# Interactions that are essentially invariant in this fold (memory-based).
BONUS = {
    (15, 80): 6.0,   # Cys23-Cys88 disulfide
    (25, 80): 3.2,   # Trp35 stacked on the disulfide
    (15, 25): 2.6,   # Trp35 - Cys23
    (23, 63): 2.0,   # Kabat 33 - 71  (CDR-L1 anchor)
    (82, 90): 2.2,   # Kabat 90 - 98  (base of CDR3)
    (13, 67): 1.0, (15, 65): 1.0, (17, 63): 1.0,     # B/E ladder
    (23, 82): 1.2, (27, 78): 1.0,                    # C/F ladder
    (82, 94): 1.2, (80, 96): 1.2, (78, 98): 1.0,     # F/G ladder
    (25, 38): 1.0, (27, 36): 0.9,                    # C/C' ladder
    (54, 65): 0.8, (52, 67): 0.8,                    # D/E ladder
    (11, 70): 1.6, (70, 76): 1.6, (13, 70): 1.0,     # lower core (Kabat 78)
    (26, 90): 1.5, (36, 90): 0.9, (81, 90): 0.9,     # packing under CDR3
    (26, 79): 0.5, (79, 97): 0.5,
}


# ------------------------------------------------------------- scoring
pairs = {}
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if i not in CB or j not in CB:
            continue
        ai, aj = aa(i), aa(j)
        if ai == "G" and aj == "G":
            continue
        d = math.dist(CB[i], CB[j])
        slack = 2.0
        thr = R[ai] + R[aj] + slack
        ov = thr - d
        b = BONUS.get((i, j), BONUS.get((j, i), 0.0))
        if ov <= 0 and b == 0.0:
            continue
        w = wt(CLASS[i], CLASS[j])
        s = max(ov, 0.0) * w + b
        # same loop: the arc geometry is invented, so damp it
        if LOOPID.get(i, -1) == LOOPID.get(j, -2):
            s *= 0.55
        # the A' strand is the least certain assignment (N-terminal truncation)
        if i <= 5 or j <= 5:
            s *= 0.80
        # glycine makes essentially no side-chain contacts
        if ai == "G" or aj == "G":
            s *= 0.25
        # long-range contacts dominate this fold
        if j - i >= 24:
            s *= 1.12
        pairs[(i, j)] = s

ranked = sorted(pairs.items(), key=lambda kv: -kv[1])

# If the geometric model yields fewer than N pairs, top up with the next
# best near-misses (looser threshold, same ordering rule).
if len(ranked) < NPAIRS:
    extra = []
    have = set(pairs)
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            if (i, j) in have or i not in CB or j not in CB:
                continue
            ai, aj = aa(i), aa(j)
            if ai == "G" or aj == "G":
                continue
            d = math.dist(CB[i], CB[j])
            s = (R[ai] + R[aj] + 4.5 - d) * 0.25
            if s > 0:
                extra.append(((i, j), s))
    extra.sort(key=lambda kv: -kv[1])
    ranked += extra[: NPAIRS - len(ranked)]

ranked = ranked[:NPAIRS]

with open(OUT, "w") as fh:
    for rank, ((i, j), s) in enumerate(ranked, start=1):
        # map raw heuristic score onto a decreasing 0-1 confidence rank
        conf = round(1.0 - 0.9 * (rank - 1) / max(1, len(ranked) - 1), 4)
        fh.write(f"{i} {j} {conf:.4f}\n")

print("wrote", OUT, len(ranked), "pairs")
nlong = sum(1 for (i, j), _ in ranked if j - i >= 24)
print("long-range (>=24) fraction:", round(nlong / len(ranked), 3))
print("top 25:", [(i, j) for (i, j), _ in ranked[:25]])
