#!/usr/bin/env python3
"""
Contact prediction for protein_fef4d8 (202 aa).

Recognition (from memory, no database/web use):
  The sequence is a clear member of the PAPS reductase / APS reductase family
  (Pfam PF01507, "adenine nucleotide alpha hydrolase" / N-type ATP
  pyrophosphatase fold, CysH-like).  Diagnostic landmarks, aligned by eye
  against E. coli CysH (my recollection of its sequence):

      Ec  48 YVLSSSFGIQAAVSLHLVNQIRPDIPVILTDTGYLFPET ...
      Us  45 LTQLCVGFNGGKDCTALLHLFHAAVQRKLPDVPNPLQILYIRSISPFPEL ...
      Ec 151 TWFAGLRREQSGSRANLPVLAIQRGVFKVLPIIDWDNRTIYQYLQKHGLKYHPLWDEGYLSVG
      Us 132 AVLMGTRRTDPYSCSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLG

  i.e. the GGKDS/GGKDC phosphate loop, the "LHL" of helix a1, the "PD(I/V)P"
  turn, the conserved "RR" loop, the "NPL..W" motif and the C-terminal
  "(W/Y)D(E/R)GY.S.G" motif all line up.  Our protein is ~20 residues shorter
  in the middle (a deleted sub-domain) and lacks the C-terminal catalytic
  Cys tail of CysH.

Model: SCOP topology for this fold is a 3-layer a/b/a sandwich with a central
parallel beta sheet, strand order 3-2-1-4-5 (Rossmann-like), plus one extra
parallel edge strand 6 here.  Crossover helices alternate faces
(a1,a3 on face A; a2 and the 137-158 excursion on face B; a4 on face A).
The N-terminal ~42 residues form an antiparallel helix hairpin packing on
face B over strands 1/4.

A coarse all-residue pseudo-Cbeta model is built from that topology, helix
phases are set from each segment's OWN hydrophobic periodicity (computed from
this sequence alone), and pairs are ranked by a distance x residue-type score.
Scores are heuristic ranks, not probabilities.
"""

import math, os

SEQ = ("GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQ"
       "RKLPDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRT"
       "DPYSCSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT")
L = len(SEQ)
assert L == 202
N_OUT = 384
OUTDIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- hydrophobicity
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2,
          I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9,
          Y=-1.3, V=4.2)
# "effective burial propensity" used for helix-phase fitting (W,Y,F count as greasy)
BUR = dict(KD)
for a, v in dict(W=2.5, Y=1.5, F=3.5, M=2.5, C=2.5, H=0.0).items():
    BUR[a] = v

def aa(i):            # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- topology
# strands: (first, last, sheet position index)   all parallel, N->C along +x,
# C-terminal ends aligned at x = 0 (that edge carries the active site).
STRANDS = [
    ("b3", 108, 113, -2),
    ("b2",  79,  85, -1),
    ("b1",  45,  50,  0),
    ("b4", 130, 136,  1),
    ("b5", 159, 164,  2),
    ("b6", 185, 190,  3),
]
DY = 4.8          # inter-strand spacing
DX = 3.3          # rise per residue in a strand

# helices: (name, first, last, axis start, axis end, inward normal)
HELICES = [
    ("H1",   8,  20, (-20.0, -4.5, -16.5), ( -1.0, -3.5, -16.5), (0, 0,  1)),
    ("H2",  28,  42, (  2.0,  1.0,  -9.5), (-19.0,  0.0,  -9.5), (0, 0,  1)),
    ("a1",  59,  72, (  3.0, -2.0,   9.0), (-18.0, -3.5,   9.0), (0, 0, -1)),
    ("a2",  93, 106, (  4.0, -6.5,  -9.0), (-17.0, -8.5,  -9.0), (0, 0,  1)),
    ("a3", 116, 127, (  2.0, -8.0,   9.0), (-14.0,  0.0,   9.0), (0, 0, -1)),
    ("a4", 170, 183, (  3.0, 11.0,   9.0), (-17.0, 13.0,   9.0), (0, 0, -1)),
]

# loops / tails: (first, last, list of waypoints incl. both anchor ends)
LOOPS = [
    (1,   7,  [(-34.0, -8.0, -20.0), (-28.0, -6.0, -18.0), (-21.5, -4.6, -16.5)]),
    (21, 27,  [( -1.0, -3.5, -16.5), (  4.0, -4.0, -16.0), (  7.0, -2.0, -13.0),
               (  5.0,  0.5, -10.5), (  2.0,  1.0,  -9.5)]),
    (43, 44,  [(-19.0,  0.0,  -9.5), (-19.5,  0.0,  -4.5), (-16.5,  0.0,   0.0)]),
    (51, 58,  [(  0.0,  0.0,   0.0), (  3.5,  1.5,   0.5), (  6.5,  1.0,   3.0),
               (  7.5, -1.0,   6.0), (  5.5, -2.5,   8.0), (  3.0, -2.0,   9.0)]),
    (73, 78,  [(-18.0, -3.5,   9.0), (-23.0, -4.0,   6.5), (-24.0, -5.0,   2.5),
               (-19.8, -4.8,   0.0)]),
    (86, 92,  [(  0.0, -4.8,   0.0), (  4.0, -4.0,  -1.0), (  7.0, -5.0,  -4.0),
               (  7.0, -7.0,  -7.0), (  4.0, -6.5,  -9.0)]),
    (107,107, [(-17.0, -8.5,  -9.0), (-18.5, -9.5,  -4.0), (-16.5, -9.6,   0.0)]),
    (114,115, [(  0.0, -9.6,   0.0), (  3.5, -9.5,   3.5), (  2.0, -8.0,   9.0)]),
    (128,129, [(-14.0,  0.0,   9.0), (-19.0,  2.0,   5.0), (-19.8,  4.8,   0.0)]),
    # long face-B excursion between b4 and b5 (contains the 142-158 insert lobe)
    (137,158, [(  0.0,  4.8,   0.0), (  3.5,  5.2,  -1.5), (  6.5,  6.5,  -3.5),
               (  8.0,  9.0,  -5.5), (  6.5, 11.5,  -7.0), (  3.0, 12.0,  -7.5),
               ( -1.0, 11.5,  -7.5), ( -5.0, 11.0,  -7.5), ( -9.0, 11.0,  -7.0),
               (-13.0, 11.0,  -6.5), (-17.0, 10.5,  -6.0), (-19.5,  8.0,  -5.0),
               (-18.5,  6.0,  -2.5), (-16.5,  9.6,   0.0)]),
    (165,169, [(  0.0,  9.6,   0.0), (  3.5, 10.0,   0.5), (  5.5, 11.0,   3.5),
               (  4.5, 11.5,   6.5), (  3.0, 11.0,   9.0)]),
    (184,184, [(-17.0, 13.0,   9.0), (-18.5, 14.0,   4.5), (-16.5, 14.4,   0.0)]),
    # C-terminal tail runs along the active-site edge back towards the P-loop
    (191,202, [(  0.0, 14.4,   0.0), (  3.0, 13.5,  -1.5), (  5.5, 11.5,  -2.5),
               (  7.0,  9.0,  -3.0), (  7.5,  6.5,  -2.5), (  7.5,  4.0,  -1.5),
               (  6.5,  1.5,   0.0), (  7.0, -1.0,   1.5), (  8.5, -3.5,   3.0),
               ( 11.0, -5.5,   4.0), ( 14.0, -7.0,   4.5), ( 17.0, -8.0,   5.0)]),
]

# ---------------------------------------------------------------- geometry helpers
def norm(v):
    m = math.sqrt(sum(c * c for c in v))
    return tuple(c / m for c in v)

def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def add(a, b): return tuple(x + y for x, y in zip(a, b))
def mul(a, s): return tuple(x * s for x in a)
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dist(a, b): return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))

CB = {}            # resnum -> pseudo-Cbeta coordinate
ELEM = {}          # resnum -> element name
BURIED = {}        # resnum -> 0/1 heuristic (points into the core)

# ---- strands -----------------------------------------------------------------
for name, a, b, ypos in STRANDS:
    n = b - a + 1
    for k, r in enumerate(range(a, b + 1)):
        x = -DX * (b - r)
        y = ypos * DY
        par = (b - r) % 2
        z = 1.35 if par == 0 else -1.35
        CB[r] = (x, y, z)
        ELEM[r] = name
        BURIED[r] = 1          # both faces of the sheet are covered here

# ---- helices -----------------------------------------------------------------
for name, a, b, p0, p1, inward in HELICES:
    n = b - a + 1
    axis = norm(sub(p1, p0))
    inw = norm(sub(inward, mul(axis, dot(inward, axis))))   # orthogonalise
    perp2 = cross(axis, inw)
    span = dist(p0, p1)
    # choose the helical phase that puts this segment's own greasy face inward
    best, bestph = None, 0.0
    for deg in range(0, 360, 5):
        ph = math.radians(deg)
        s = 0.0
        for k, r in enumerate(range(a, b + 1)):
            ang = ph + math.radians(100.0) * k
            radial = add(mul(inw, math.cos(ang)), mul(perp2, math.sin(ang)))
            s += BUR[aa(r)] * dot(radial, inw)
        if best is None or s > best:
            best, bestph = s, ph
    for k, r in enumerate(range(a, b + 1)):
        t = span * k / max(n - 1, 1)
        ang = bestph + math.radians(100.0) * k
        radial = add(mul(inw, math.cos(ang)), mul(perp2, math.sin(ang)))
        CB[r] = add(add(p0, mul(axis, t)), mul(radial, 3.6))
        ELEM[r] = name
        BURIED[r] = 1 if dot(radial, inw) > 0.25 else 0

# ---- loops -------------------------------------------------------------------
def path_points(way, n):
    seg = [dist(way[i], way[i + 1]) for i in range(len(way) - 1)]
    tot = sum(seg)
    out = []
    for k in range(n):
        t = tot * (k + 0.5) / n if n > 1 else tot * 0.5
        acc = 0.0
        for i, sl in enumerate(seg):
            if acc + sl >= t or i == len(seg) - 1:
                f = (t - acc) / sl if sl > 0 else 0.0
                f = min(max(f, 0.0), 1.0)
                out.append(add(way[i], mul(sub(way[i + 1], way[i]), f)))
                break
            acc += sl
    return out

for a, b, way in LOOPS:
    n = b - a + 1
    pts = path_points(way, n)
    for k, r in enumerate(range(a, b + 1)):
        CB[r] = pts[k]
        ELEM[r] = "loop"
        BURIED[r] = 0

assert len(CB) == L, (len(CB), sorted(set(range(1, L + 1)) - set(CB)))

# ---------------------------------------------------------------- scoring
SIZE = dict(G=0.05, A=0.35, S=0.40, T=0.50, P=0.35, C=0.80, V=0.80, D=0.75,
            N=0.80, I=1.00, L=1.00, M=1.00, E=1.00, Q=1.00, K=1.00, R=1.05,
            H=0.95, F=1.05, Y=1.10, W=1.10)
HPHOB = set("AVLIMFWCY")
POS, NEG = set("KR"), set("DE")
POLAR = set("NQSTHYWKRDE")

def pair_score(i, j, d):
    ai, aj = aa(i), aa(j)
    # distance term: generous, the model is coarse
    if d <= 6.0:
        f = 1.0
    elif d >= 12.5:
        return 0.0
    else:
        f = math.exp(-((d - 6.0) / 3.1) ** 2)
    s = f * SIZE[ai] * SIZE[aj]
    # chemistry
    if ai in HPHOB and aj in HPHOB:
        s *= 1.35
    if (ai in POS and aj in NEG) or (ai in NEG and aj in POS):
        s *= 1.30
    if (ai in POS and aj in POS) or (ai in NEG and aj in NEG):
        s *= 0.70
    if ai in HPHOB and aj in POLAR or aj in HPHOB and ai in POLAR:
        s *= 0.92
    # burial
    s *= (1.0 + 0.22 * BURIED[i]) * (1.0 + 0.22 * BURIED[j])
    # the fold's statistics: long range contacts dominate
    sep = j - i
    if sep < 10:
        s *= 0.80
    elif sep < 16:
        s *= 0.92
    # terminal tails are disordered in such constructs
    if i <= 6 or j >= 200:
        s *= 0.25
    if i <= 7 or j >= 199:
        s *= 0.55
    return s

# knowledge-based boosts: active-site / motif clusters of this family
BOOST = {}
def boost(pairs, factor):
    for i, j in pairs:
        if j - i >= 6:
            BOOST[(min(i, j), max(i, j))] = max(BOOST.get((min(i, j), max(i, j)), 1.0), factor)

# P-loop (GFNGGKDC) against the b2 catalytic loop and the RR loop
boost([(56, 86), (56, 87), (57, 86), (57, 138), (57, 139), (58, 86), (58, 139),
       (52, 84), (52, 85), (52, 65), (52, 69), (49, 84), (50, 85), (50, 136)], 1.5)
# conserved RR loop packs on the C-edge with the C-terminal GY..G motif
boost([(138, 193), (139, 193), (138, 192), (139, 190), (137, 190),
       (136, 164), (135, 163)], 1.4)
# "NPL..W" motif: W169 is a core anchor under helix a4
boost([(169, 173), (169, 174), (169, 177), (166, 174), (167, 171), (163, 187),
       (161, 187), (160, 186), (162, 188)], 1.4)
# a4 packs on strands b5/b6
boost([(174, 188), (175, 188), (177, 187), (178, 189), (181, 185), (171, 190)], 1.3)
# N-terminal helix hairpin register (i + j ~ 48)
boost([(8, 40), (11, 37), (12, 36), (15, 33), (16, 32), (18, 30), (19, 29),
       (15, 36), (16, 36), (18, 33), (11, 40), (12, 33)], 1.3)

pairs = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(CB[i], CB[j])
        s = pair_score(i, j, d)
        if s <= 0:
            continue
        s *= BOOST.get((i, j), 1.0)
        pairs.append((s, i, j, d))

pairs.sort(key=lambda t: -t[0])

# Greedy selection with a per-residue crowding penalty.  Real side-chain contact
# maps carry ~1 contact per residue and are spread out; without this the list
# piles up on a handful of core positions and wastes ranks.
import collections
deg = collections.Counter()
cand = pairs[:4000]
top = []
used = set()
while len(top) < N_OUT and cand:
    bi, bs = None, -1.0
    for idx, (s0, i, j, d) in enumerate(cand):
        if (i, j) in used:
            continue
        eff = s0 * (0.86 ** deg[i]) * (0.86 ** deg[j])
        if eff > bs:
            bs, bi = eff, idx
    if bi is None:
        break
    s0, i, j, d = cand[bi]
    used.add((i, j))
    deg[i] += 1
    deg[j] += 1
    top.append((bs, i, j, d))
    cand.pop(bi)

out = os.path.join(OUTDIR, "protein_fef4d8_contacts.txt")
with open(out, "w") as fh:
    for rank, (s, i, j, d) in enumerate(top):
        # report a monotonically decreasing heuristic confidence
        conf = round(s / top[0][0], 4)
        fh.write(f"{i} {j} {conf:.4f}\n")

print("wrote", out, len(top), "pairs")
seps = [j - i for s, i, j, d in top]
print("median |i-j| =", sorted(seps)[len(seps)//2],
      " frac >=24:", round(sum(1 for x in seps if x >= 24) / len(seps), 3))
