#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_4c435d (260 aa).

Approach
--------
The sequence is recognised as a HAD-superfamily hydrolase of the
beta-phosphoglucomutase / "C1-cap" type:
    motif I   D27-x-D29        (DxDxT/V, nucleophile + general acid)
    motif II  S153             (Ser/Thr at C-end of beta2)
    motif III K188             (KPAP)
    motif IV  D213             (FED, Mg ligand)
The catalytic core is a Rossmannoid 6-stranded parallel beta-sheet
(strand order 3-2-1-4-5-6), with a four-helix alpha-bundle "cap" domain
inserted between motif I and motif II (residues ~35-134).

An idealised coarse 3D model is built (Calpha + pseudo side-chain centroid):
 * flat parallel sheet, 4.8 A strand spacing, 3.3 A rise, register fixed by
   the catalytic motifs,
 * helices as ideal 3.6-residue helices placed on the two faces of the sheet
   with right-handed beta-alpha-beta crossovers, and as a 4-helix bundle for
   the cap,
 * helix rotational phase set by the sequence's own hydrophobic moment so the
   apolar face points at the burial direction,
 * loops as quadratic Bezier arcs between the flanking anchors.

Contacts are scored from pseudo-side-chain distances, weighted by residue
side-chain size/contact propensity and by how reliable the element placement
is (strand > helix > loop >> tag). A handful of active-site pairs are added
manually with top rank.
"""

import math
import numpy as np

SEQ = ("MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGEKFVPFDPAADY"
       "HTYVDGKKREDGVRSFLSSRAIEIPDGSPDDPGAAETVYGLGNRKNDMLLKLMRDDGAQVFDGSRRYLEAV"
       "TAAGLGVAVVSSSANTRDVLATTGLDRFVQQRVDGVTLREEHIAGKPAPDSFMRAAEMLGVTPDAAAVFED"
       "ALSGVAAGRAGNFAVVVGINRTGRAAQAAQLRRHGADVVVTDLAELL")
L = len(SEQ)
assert L == 260
NPAIRS = 494
OUT = "protein_4c435d_contacts.txt"

aa = lambda i: SEQ[i - 1]          # 1-based

# ---------------------------------------------------------------- residue data
# side-chain "size" (reach beyond CA) and contact propensity weight
SIZE = dict(G=0.0, A=0.35, S=0.45, C=0.75, T=0.60, P=0.50, V=0.80, D=0.90,
            N=0.95, I=1.10, L=1.20, M=1.45, E=1.30, Q=1.30, K=1.70, R=1.90,
            H=1.20, F=1.40, Y=1.60, W=1.75)
PROP = dict(G=0.06, A=0.45, S=0.55, C=0.85, T=0.65, P=0.55, V=0.95, D=0.85,
            N=0.85, I=1.10, L=1.15, M=1.10, E=1.00, Q=1.00, K=1.00, R=1.15,
            H=1.00, F=1.20, Y=1.20, W=1.25)
# hydrophobicity used for helix phasing
HYD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
           H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
           T=-0.7, W=-0.9, Y=-1.3, V=4.2)

# ------------------------------------------------------------ fold definition
# sheet: y of each strand (spatial order beta3-beta2-beta1-beta4-beta5-beta6)
#   strand = (first, last, x_of_residue_r = 3.3*(r - xref), y, parity_ref)
STRANDS = [
    # name   first last  xref   y
    ("b1",  21, 27,  27,  9.6),
    ("b2", 148, 153, 153,  4.8),
    ("b3", 182, 186, 186,  0.0),
    ("b4", 207, 212, 212, 14.4),
    ("b5", 226, 231, 231, 19.2),
    ("b6", 250, 254, 254, 24.0),
]
# faces: +z carries the two helices aF,aG (over b1,b2,b3)
#        -z carries aH,aI,aJ (over the whole sheet)
# a residue with (r-xref) even points to +z, odd to -z

HELICES = [
    # name  first last   axis start (x,y,z)    axis end (x,y,z)      burial dir
    ("aA",  35,  57, ( 4.0, 12.0, -4.0), (37.0, 12.0, -4.0), ( 0.0, -1.0,  0.6)),
    ("aB",  66,  75, (31.0,  2.0, -5.0), (17.5,  2.0, -5.0), ( 0.0,  1.0,  0.6)),
    ("aC",  84,  95, (16.0,  1.0,  6.0), (32.5,  1.0,  6.0), ( 0.0,  1.0, -0.6)),
    ("aD", 105, 127, (36.0, 12.0,  6.0), ( 3.0, 12.0,  6.0), ( 0.0, -1.0, -0.6)),
    ("aF", 135, 146, ( 2.0,  8.5, 10.0), (-14.5, 8.5, 10.0), ( 0.0,  0.0, -1.0)),
    ("aG", 158, 175, ( 5.0, -1.5, 10.5), (-20.5,-1.5, 10.5), ( 0.0,  0.2, -1.0)),
    ("aH", 193, 202, ( 3.0,  2.0,-10.0), ( -7.5,11.0,-10.0), ( 0.0,  0.0,  1.0)),
    ("aI", 214, 222, ( 4.0, 15.0,-10.5), ( -7.0,19.5,-10.5), ( 0.0,  0.0,  1.0)),
    ("aJ", 237, 247, ( 1.0, 22.5,-10.0), (-12.0,25.5,-10.0), ( 0.0,  0.0,  1.0)),
    # truncated C-terminal helix lying on the exposed +z face of b5/b6
    ("aK", 256, 260, ( 3.0, 23.0,  5.5), ( -4.0,20.5,  8.5), ( 0.0,  0.0, -1.0)),
]

LOOPS = [            # first, last, control point of the Bezier arc
    ( 28,  34, ( 9.0,  9.0,  1.0)),
    ( 58,  65, (41.0,  7.0, -8.0)),
    ( 76,  83, ( 8.0,  0.0, -2.0)),
    ( 96, 104, (43.0,  6.0,  9.0)),
    (128, 134, ( 7.0,  8.0,  7.0)),
    (147, 147, (-18.0, 7.0,  6.0)),
    (154, 157, ( 6.0,  2.0,  5.0)),
    (176, 181, (-24.0,-2.0,  4.0)),
    (187, 192, ( 7.0,  0.0, -5.0)),
    (203, 206, (-13.0, 14.0,-6.0)),
    (213, 213, ( 5.0, 14.5, -5.0)),
    (223, 225, (-15.0, 21.0,-7.0)),
    (232, 236, ( 3.0, 21.0, -4.0)),
    (248, 249, (-18.0, 26.0,-6.0)),
    (255, 255, ( 2.0, 24.0,  2.0)),
]
# N-terminal His-tag / linker: modelled as an extended tail, effectively unused
TERM_N = (1, 20)

RELY = {"strand": 1.00, "helix": 0.92, "loop": 0.55, "tail": 0.10}
# the cap four-helix bundle and the truncated C-terminal helix are the least
# certain parts of the model, so their contacts are discounted
HELIX_RELY = {"aA": 0.80, "aB": 0.74, "aC": 0.74, "aD": 0.80, "aK": 0.50}

# ------------------------------------------------------------------ geometry
ca = {}        # residue -> CA coordinate
sc = {}        # residue -> pseudo side-chain centroid
rely = {}      # residue -> placement reliability
elem = {}      # residue -> element name


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# --- strands
for name, r0, r1, xref, y in STRANDS:
    for r in range(r0, r1 + 1):
        x = 3.3 * (r - xref)
        zdir = 1.0 if (r - xref) % 2 == 0 else -1.0
        p = np.array([x, y, 0.0])
        ca[r] = p
        sc[r] = p + np.array([0.0, 0.0, zdir * (1.4 + 1.6 * SIZE[aa(r)])])
        rely[r] = RELY["strand"]
        elem[r] = name

# --- helices
for name, r0, r1, A, B, bdir in HELICES:
    A = np.array(A, float)
    B = np.array(B, float)
    n = r1 - r0 + 1
    u = unit(B - A)
    # orthonormal frame perpendicular to the axis
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, u)) > 0.9:
        tmp = np.array([1.0, 0.0, 0.0])
    e1 = unit(np.cross(u, tmp))
    e2 = np.cross(u, e1)
    # hydrophobic-moment phase: put the apolar face toward the burial direction
    mx = my = 0.0
    for k in range(n):
        th = math.radians(100.0 * k)
        h = HYD[aa(r0 + k)]
        mx += h * math.cos(th)
        my += h * math.sin(th)
    amom = math.atan2(my, mx)
    b = np.array(bdir, float)
    b = b - np.dot(b, u) * u
    ab = math.atan2(np.dot(b, e2), np.dot(b, e1))
    phase = ab - amom
    for k in range(n):
        t = k / max(n - 1, 1)
        axis = A + t * (B - A)
        th = math.radians(100.0 * k) + phase
        rad = math.cos(th) * e1 + math.sin(th) * e2
        ca[r0 + k] = axis + 2.3 * rad
        sc[r0 + k] = axis + (2.3 + 1.2 + 1.6 * SIZE[aa(r0 + k)]) * rad
        rely[r0 + k] = HELIX_RELY.get(name, RELY["helix"])
        elem[r0 + k] = name

# --- N-terminal tag/linker (extended, far from the fold)
p_start = np.array([-55.0, 20.0, -25.0])
p_end = ca[21] + np.array([-4.0, 0.0, 1.0])
for r in range(TERM_N[0], TERM_N[1] + 1):
    t = (r - TERM_N[0]) / (TERM_N[1] - TERM_N[0])
    ca[r] = p_start + t * (p_end - p_start)
    sc[r] = ca[r] + np.array([0.0, 2.0, 0.0])
    rely[r] = RELY["tail"] if r <= 14 else 0.25
    elem[r] = "tail"

# --- loops (quadratic Bezier between flanking anchors)
for r0, r1, C in LOOPS:
    P0 = ca[r0 - 1]
    P1 = ca[r1 + 1]
    C = np.array(C, float)
    n = r1 - r0 + 1
    for k in range(n):
        t = (k + 1) / (n + 1)
        ca[r0 + k] = (1 - t) ** 2 * P0 + 2 * (1 - t) * t * C + t ** 2 * P1
        rely[r0 + k] = RELY["loop"]
        elem[r0 + k] = "loop"

# loop side chains: outward bisector of the local backbone
for r0, r1, C in LOOPS:
    for r in range(r0, r1 + 1):
        a_, b_, c_ = ca.get(r - 1), ca[r], ca.get(r + 1)
        if a_ is None or c_ is None:
            d = unit(b_)
        else:
            d = b_ - 0.5 * (a_ + c_)
            if np.linalg.norm(d) < 1e-3:
                d = np.cross(c_ - a_, [0, 0, 1.0])
            d = unit(d)
        sc[r] = b_ + (1.6 + 1.6 * SIZE[aa(r)]) * d

assert len(ca) == L

# ------------------------------------------------------------------- scoring
def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


pairs = {}
for i in range(1, L + 1):
    if aa(i) == "G":
        continue
    for j in range(i + 6, L + 1):
        if aa(j) == "G":
            continue
        d = float(np.linalg.norm(sc[i] - sc[j]))
        cut = 5.4 + 0.9 * (SIZE[aa(i)] + SIZE[aa(j)])
        if d > cut + 4.5:
            continue
        s = sigmoid((cut - d) / 1.2)
        s *= PROP[aa(i)] * PROP[aa(j)]
        s *= rely[i] * rely[j]
        sep = j - i
        if sep < 12:                 # short-range: model least informative there
            s *= 0.55
        elif sep < 24:
            s *= 0.80
        if s > 1e-4:
            pairs[(i, j)] = s

# ------------------------------------------- manual active-site / fold anchors
# HAD catalytic machinery: all these side chains converge on the Mg2+/phosphoryl
MANUAL = {
    (27, 213): 12.0,   # motif I nucleophile Asp -- motif IV Mg ligand Asp
    (188, 213): 11.0,  # motif III Lys -- motif IV Asp
    (153, 188): 10.0,  # motif II Ser -- motif III Lys
    (27, 153): 9.5,    # motif I -- motif II
    (29, 213): 9.0,    # motif I general acid -- motif IV
    (27, 188): 8.5,
    (29, 153): 7.5,
    (26, 211): 7.0,    # buried core row: F26 / F211 across b1-b4
    (26, 152): 6.5,    # b1-b2 in-register hydrophobic row
    (25, 151): 6.3,
    (185, 152): 0.0,
}
for (i, j), v in MANUAL.items():
    if v <= 0:
        continue
    a, b = min(i, j), max(i, j)
    if b - a >= 6:
        pairs[(a, b)] = pairs.get((a, b), 0.0) + v

# --- in-register pairs of adjacent strands: the most reliable class of all.
# In a parallel sheet, residues at the same position along adjacent strands
# have their side chains on the same face, ~5 A apart.
SHEET_NEIGHBOURS = [("b1", "b2"), ("b2", "b3"), ("b1", "b4"),
                    ("b4", "b5"), ("b5", "b6")]
SDEF = {n: (r0, r1, xref) for n, r0, r1, xref, y in STRANDS}
for na, nb in SHEET_NEIGHBOURS:
    a0, a1, ax = SDEF[na]
    b0, b1, bx = SDEF[nb]
    for ra in range(a0, a1 + 1):
        rb = (ra - ax) + bx
        if not (b0 <= rb <= b1):
            continue
        i, j = min(ra, rb), max(ra, rb)
        if j - i < 6 or aa(i) == "G" or aa(j) == "G":
            continue
        # Ala/Ser/Thr rarely make side-chain contacts even in register
        bonus = 1.2 + 4.0 * PROP[aa(i)] * PROP[aa(j)]
        pairs[(i, j)] = pairs.get((i, j), 0.0) + bonus

ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:NPAIRS]

with open(OUT, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))

# ------------------------------------------------------------------ reporting
seps = [j - i for (i, j), _ in ranked]
print("pairs written:", len(ranked))
print("|i-j|>=24: %.2f   12-23: %.2f   6-11: %.2f" % (
    sum(s >= 24 for s in seps) / len(seps),
    sum(12 <= s < 24 for s in seps) / len(seps),
    sum(s < 12 for s in seps) / len(seps)))
print("top 40:")
for (i, j), s in ranked[:40]:
    print("  %3d %s - %3d %s  %5.2f  (%s/%s, sep %d)" %
          (i, aa(i), j, aa(j), s, elem[i], elem[j], j - i))
