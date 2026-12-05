#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_fccd57 (147 aa).

Recognition (from memory, no database/web use):
  The sequence carries a CXXC motif (C49-P50-S51-C52, "CPSC") preceded by a
  hydrophobic strand (40-KVLVFF-46) and followed by a long helix, and a
  cis-proline loop (T115-P116) immediately preceding a hydrophobic strand
  (117-TTIII-121) that is followed by the classic "K-x-G" hairpin turn
  (K122-D123-G124) and a second strand (125-MIKDRIL-131), ending in a
  C-terminal amphipathic helix.  That is the thioredoxin fold signature.
  The spacing active-site-Cys -> cis-Pro is 67 residues here vs 44 in E. coli
  thioredoxin and ~64 in CcmG/DsbE, i.e. the protein belongs to the
  TlpA / ResA / CcmG (DsbE) branch of thiol-disulfide oxidoreductases, which
  carry a ~22-residue insertion (extra helix + loop) between beta3 and beta4.

Model:
  beta-sheet strand order (left->right in the model plane):  b1 - b3 - b2 - b4 - b5
  b1, b3, b2 parallel (up); b4 antiparallel (down); b5 antiparallel to b4 (up).
  Helices a1 and a3 on the front face of the sheet, a2 (active-site helix) and
  a4 (C-terminal helix) on the back face.

  An explicit, very coarse 3-D model is built from idealised strand/helix
  geometry, pseudo side-chain centroids are placed, and pairs are ranked by
  centroid distance weighted by residue type.  A small hand-curated list of
  contacts that the idealised geometry cannot express (active-site Cys pair,
  cis-Pro contacts, register neighbours) is merged in.
"""

import math, os

SEQ = ("GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNK"
       "ISVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEF"
       "FESKLISLL")
L = len(SEQ)
assert L == 147
NPAIR = 279
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- residue data
# effective side-chain radius (Cbeta -> centroid distance, A)
RAD = dict(G=0.0, A=1.5, S=1.8, C=2.2, T=2.0, P=1.9, V=2.2, I=2.6, L=2.6,
           M=2.9, F=3.0, Y=3.3, W=3.4, D=2.3, N=2.3, E=2.9, Q=2.9, K=3.3,
           R=3.6, H=2.9)
# propensity to make a side-chain contact at all
WT = dict(G=0.05, A=0.45, S=0.50, T=0.60, P=0.65, C=1.05, V=0.95, I=1.10,
          L=1.10, M=1.05, F=1.15, Y=1.10, W=1.10, D=0.85, N=0.80, E=0.90,
          Q=0.90, K=0.90, R=0.95, H=0.90)

def aa(i):            # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- geometry
def v(*a):
    return tuple(float(x) for x in a)
def add(p, q):  return (p[0]+q[0], p[1]+q[1], p[2]+q[2])
def sub(p, q):  return (p[0]-q[0], p[1]-q[1], p[2]-q[2])
def mul(p, s):  return (p[0]*s, p[1]*s, p[2]*s)
def dot(p, q):  return p[0]*q[0]+p[1]*q[1]+p[2]*q[2]
def crs(p, q):  return (p[1]*q[2]-p[2]*q[1], p[2]*q[0]-p[0]*q[2], p[0]*q[1]-p[1]*q[0])
def nrm(p):
    n = math.sqrt(dot(p, p))
    return mul(p, 1.0/n) if n > 1e-9 else (0.0, 0.0, 0.0)
def dist(p, q):
    d = sub(p, q)
    return math.sqrt(dot(d, d))

CA   = {}   # residue -> Calpha-ish backbone point
SDIR = {}   # residue -> unit side-chain direction
BURIED = {} # residue -> 1 if pointing into the core (used only for reporting)

# ---- beta sheet ------------------------------------------------------------
# x position of each strand, residues spaced 3.3 A along +y
STRAND_X = {'b1': -9.6, 'b3': -4.8, 'b2': 0.0, 'b4': 4.8, 'b5': 9.6}

# registers (y = 3.3 * k):
#   b2 : y(i) = (i-40)*3.3                      40..47  (up)
#   b3 : parallel to b2, j = i-28               69..76  (up)
#   b1 : parallel to b3, j = i+50               19..25  (up)
#   b4 : antiparallel to b2, i+j = 164         117..122 (down)
#   b5 : antiparallel to b4, i+j = 247         125..131 (up)
STRANDS = {
    'b2': (range(40, 48), lambda i: (i - 40) * 3.3, lambda i: 1 if i % 2 == 0 else -1),
    'b3': (range(69, 77), lambda i: (i - 68) * 3.3, lambda i: 1 if i % 2 == 0 else -1),
    'b1': (range(19, 26), lambda i: (i - 18) * 3.3, lambda i: 1 if i % 2 == 0 else -1),
    'b4': (range(117, 123), lambda i: (124 - i) * 3.3, lambda i: 1 if i % 2 == 0 else -1),
    'b5': (range(125, 132), lambda i: (i - 123) * 3.3, lambda i: 1 if i % 2 == 1 else -1),
}
# sign convention: +1 = front face (covered by a1 / a3), -1 = back face (a2 / a4)
for name, (rng, yf, pf) in STRANDS.items():
    x = STRAND_X[name]
    for i in rng:
        CA[i] = v(x, yf(i), 0.0)
        s = pf(i)
        SDIR[i] = (0.0, 0.0, float(s))
        BURIED[i] = 1

# ---- helices ---------------------------------------------------------------
# (start, end, axis A, axis B, side of sheet, phase reference residue)
HELICES = [
    # a1: over b1(top) -> b2(bottom), FRONT face
    ('a1', 27, 37, v(-10.0, 22.0, 9.0), v(-1.0, 8.0, 9.0), +1, 30.0, 20.0),
    # a2: active-site helix, from top of b2 -> bottom of b3, BACK face
    ('a2', 51, 67, v(1.5, 25.5, -10.0), v(-5.0, 2.5, -10.0), -1, 59.0, 0.0),
    # a3: from top of b3 across b2/b4, FRONT face  (precedes the long insertion)
    ('a3', 79, 92, v(-4.0, 26.0, 9.0), v(8.0, 11.0, 9.0), +1, 87.0, 0.0),
    # a4: C-terminal helix, from top of b5 down over b4/b2, BACK face
    ('a4', 136, 147, v(10.0, 24.0, -10.0), v(2.0, 10.0, -10.5), -1, 139.0, 0.0),
]
for name, k0, k1, A, B, side, kref, ph in HELICES:
    u = nrm(sub(B, A))
    toward = (0.0, 0.0, -1.0) if side > 0 else (0.0, 0.0, 1.0)   # toward sheet
    n = nrm(sub(toward, mul(u, dot(toward, u))))
    w = crs(u, n)
    for k in range(k0, k1 + 1):
        t = (k - k0) / float(k1 - k0)
        P = add(A, mul(sub(B, A), t))
        th = math.radians(100.0 * (k - kref) + ph)
        d = nrm(add(mul(n, math.cos(th)), mul(w, math.sin(th))))
        CA[k] = add(P, mul(d, 2.3))
        SDIR[k] = d
        BURIED[k] = 1 if math.cos(th) > 0.3 else 0

# ---- loops -----------------------------------------------------------------
# control points; intermediate residues linearly interpolated
LOOPS = [
    # N-terminal tag + linker (1-18) trails away from the domain
    [(1, v(-34.0, -12.0, 22.0)), (6, v(-28.0, -8.0, 18.0)), (10, v(-24.0, -4.0, 14.0)),
     (14, v(-19.0, 0.0, 10.0)), (18, v(-13.0, 2.0, 4.0)), (19, CA[19])],
    [(25, CA[25]), (26, v(-10.5, 24.0, 4.5)), (27, CA[27])],
    [(37, CA[37]), (38, v(-0.9, 5.4, 6.0)), (39, v(-0.4, 2.6, 3.0)), (40, CA[40])],
    # b2 -> active site -> a2
    [(47, CA[47]), (48, v(0.4, 25.5, -2.0)), (49, v(2.6, 26.5, -4.2)),
     (50, v(2.2, 27.5, -7.6)), (51, CA[51])],
    [(67, CA[67]), (68, v(-5.6, 0.5, -5.0)), (69, CA[69])],
    [(76, CA[76]), (77, v(-5.2, 28.0, 3.5)), (78, v(-4.6, 28.5, 7.0)), (79, CA[79])],
    # the TlpA/ResA/CcmG insertion: a3 -> loops around the top -> cis-Pro -> b4
    [(92, CA[92]), (95, v(13.0, 7.0, 13.0)), (98, v(18.0, 12.0, 12.0)),
     (101, v(19.0, 19.0, 11.0)), (104, v(16.5, 25.0, 9.0)),
     (107, v(13.0, 30.0, 5.0)), (110, v(9.0, 31.5, 1.0)),
     (113, v(5.0, 29.5, -3.0)), (115, v(3.0, 27.0, -3.5)),
     (116, v(3.6, 25.2, -3.2)), (117, CA[117])],
    [(122, CA[122]), (123, v(6.2, 4.0, 1.5)), (124, v(8.2, 3.0, 1.5)), (125, CA[125])],
    [(131, CA[131]), (132, v(10.5, 28.0, -2.0)), (133, v(11.5, 28.0, -5.5)),
     (134, v(11.0, 26.5, -8.5)), (135, v(10.5, 25.0, -10.0)), (136, CA[136])],
]
CEN_GUESS = v(0.0, 14.0, 0.0)
for seg in LOOPS:
    for a in range(len(seg) - 1):
        ka, pa = seg[a]
        kb, pb = seg[a + 1]
        for k in range(ka, kb + 1):
            if k in CA and (k in SDIR):
                continue
            t = (k - ka) / float(kb - ka)
            CA[k] = add(pa, mul(sub(pb, pa), t))
for k in range(1, L + 1):
    if k not in SDIR:
        SDIR[k] = nrm(sub(CA[k], CEN_GUESS))
        BURIED[k] = 0

# ---------------------------------------------------------------- centroids
CEN = {}
for k in range(1, L + 1):
    r = RAD[aa(k)]
    CEN[k] = add(CA[k], mul(SDIR[k], 0.9 + 0.55 * r))

# ---------------------------------------------------------------- scoring
pairs = {}

def put(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6:
        return
    if s > pairs.get((i, j), 0.0):
        pairs[(i, j)] = s

HELIX_RES = set()
for _n, _k0, _k1, _A, _B, _sd, _kr, _ph in HELICES:
    HELIX_RES |= set(range(_k0, _k1 + 1))
def in_helix(k):
    return k in HELIX_RES

DISORDER = set(range(1, 19))          # tag GIDPFT + polar linker
CUT = 8.0
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(CEN[i], CEN[j])
        if d > CUT:
            continue
        s = (CUT - d) / CUT
        s *= WT[aa(i)] * WT[aa(j)]
        sep = j - i
        if sep < 12:
            s *= 0.70                 # most real contacts are long-range
        elif sep < 24:
            s *= 0.88
        if i in DISORDER or j in DISORDER:
            s *= 0.12
        if in_helix(i) and in_helix(j):
            s *= 0.80          # helix-helix packing is the least constrained
        if (88 <= i <= 92 or 88 <= j <= 92) and (125 <= i <= 131 or 125 <= j <= 131):
            s *= 0.70          # C-terminal end of a3 over b5: uncertain reach
        put(i, j, s)

# ------------------------------------------------- hand-curated additions
# (pairs the idealised geometry cannot express, or that family memory makes
#  near-certain).  Scores are on the same heuristic 0-1 scale.
MANUAL = [
    # active site CXXC + cis-Pro loop (hallmark of the thioredoxin fold)
    (49, 116, 0.95), (52, 116, 0.86), (49, 115, 0.72), (52, 113, 0.62),
    (49, 117, 0.64), (52, 117, 0.58), (50, 116, 0.50), (49, 113, 0.48),
    (53, 116, 0.46), (46, 116, 0.42), (47, 116, 0.44),
    # central sheet ladders (highest confidence of all)
    (45, 119, 0.97), (43, 121, 0.96), (47, 117, 0.92), (44, 120, 0.93),
    (42, 122, 0.84), (46, 118, 0.86),
    (41, 69, 0.80), (42, 70, 0.90), (43, 71, 0.82), (44, 72, 0.91),
    (45, 73, 0.92), (46, 74, 0.80), (47, 75, 0.84),
    (117, 130, 0.88), (119, 128, 0.86), (118, 129, 0.80), (120, 127, 0.82),
    (116, 131, 0.70),
    (20, 70, 0.55), (22, 72, 0.52), (24, 74, 0.45), (21, 71, 0.40),
    (23, 73, 0.46), (25, 75, 0.42), (19, 69, 0.30),
    # register-neighbour (diagonal) sheet pairs
    (43, 119, 0.60), (45, 121, 0.62), (45, 117, 0.58), (47, 119, 0.52),
    (42, 120, 0.56), (44, 122, 0.50), (44, 118, 0.54), (46, 120, 0.52),
    (41, 121, 0.44), (42, 118, 0.40),
    (43, 69, 0.52), (45, 71, 0.56), (47, 73, 0.52), (41, 71, 0.44),
    (42, 72, 0.58), (44, 74, 0.54), (46, 76, 0.42), (40, 70, 0.42),
    (117, 128, 0.56), (119, 130, 0.58), (119, 126, 0.52), (121, 128, 0.50),
    (118, 127, 0.50), (120, 129, 0.48), (115, 130, 0.38),
    # a2 (active-site helix) against the back face of b2/b3
    (56, 45, 0.70), (59, 43, 0.68), (56, 73, 0.66), (59, 71, 0.62),
    (62, 71, 0.62), (63, 69, 0.58), (62, 69, 0.56), (52, 47, 0.50),
    (56, 75, 0.56), (53, 47, 0.48), (63, 41, 0.50), (59, 73, 0.54),
    (66, 69, 0.36), (55, 75, 0.38), (60, 43, 0.36), (63, 71, 0.46),
    # a4 (C-terminal helix) against the back face of b4/b5/b2
    (139, 119, 0.70), (136, 130, 0.68), (143, 119, 0.64), (139, 128, 0.62),
    (136, 128, 0.58), (143, 121, 0.62), (146, 121, 0.56), (147, 43, 0.44),
    (139, 117, 0.52), (136, 117, 0.46), (143, 43, 0.46), (146, 43, 0.44),
    (144, 126, 0.42), (140, 126, 0.36), (147, 121, 0.42), (143, 45, 0.40),
    # a4 against a2
    (143, 59, 0.38), (146, 63, 0.34), (139, 56, 0.30), (147, 63, 0.30),
    # a3 against the front face of b2/b3/b4
    (83, 74, 0.56), (83, 46, 0.52), (86, 44, 0.58), (87, 44, 0.54),
    (87, 120, 0.52), (91, 120, 0.48), (91, 122, 0.44), (86, 46, 0.50),
    (84, 76, 0.40), (90, 122, 0.36), (91, 125, 0.40), (87, 42, 0.44),
    (83, 76, 0.44), (80, 76, 0.34),
    # a1 against the front face of b1/b3/b2
    (30, 72, 0.52), (32, 70, 0.46), (29, 74, 0.44), (33, 42, 0.42),
    (36, 40, 0.38), (30, 74, 0.40), (26, 74, 0.36), (33, 70, 0.38),
    (29, 76, 0.32), (37, 40, 0.34), (32, 42, 0.34), (26, 76, 0.30),
    # cis-Pro approach segment (Y110-V112-F113-A114-T115) packing near the
    # active site / top of the sheet
    (112, 117, 0.46), (113, 119, 0.42), (110, 49, 0.38), (112, 47, 0.38),
    (113, 45, 0.34), (110, 136, 0.34), (113, 136, 0.32), (110, 53, 0.30),
    (112, 53, 0.28), (107, 136, 0.26),
    # inserted sub-domain (93-109) : local hairpin-like register + packing
    (98, 105, 0.34), (96, 107, 0.30), (97, 106, 0.28), (95, 108, 0.24),
    (99, 110, 0.26), (96, 103, 0.24), (93, 99, 0.22), (103, 110, 0.26),
    (91, 96, 0.26), (87, 96, 0.22), (99, 103, 0.0),
    # surface salt bridges / cross-strand polar pairs
    (122, 101, 0.26), (128, 109, 0.24), (127, 133, 0.22), (85, 89, 0.0),
    (100, 108, 0.20), (104, 108, 0.0), (129, 137, 0.22), (123, 127, 0.0),
    (55, 69, 0.24), (60, 64, 0.0), (34, 40, 0.20), (31, 35, 0.0),
    (79, 83, 0.0), (92, 97, 0.18), (108, 112, 0.0), (102, 106, 0.0),
]
for i, j, s in MANUAL:
    if s > 0:
        put(i, j, s)

# glycines essentially never make side-chain contacts
for key in list(pairs):
    i, j = key
    if aa(i) == 'G' or aa(j) == 'G':
        pairs[key] *= 0.05

ranked = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:NPAIR]

path = os.path.join(OUT, "protein_fccd57_contacts.txt")
with open(path, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))

print("wrote", path, len(ranked), "pairs")
print("top 30:")
for (i, j), s in ranked[:30]:
    print("  %3d %s   %3d %s   %.3f" % (i, aa(i), j, aa(j), s))
