#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_a1a09b (283 aa) from sequence alone.

Recognition / reasoning
-----------------------
The sequence is a class-III periplasmic binding protein (PBP) / "cluster A"
substrate-binding lipoprotein of the FhuD / FeuA / TroA / IsdE family
(Pfam PF01497, "Peripla_BP_2", iron-siderophore / metal binding SBP).
Diagnostic: "...IPKQ-PKRVVSLASTYTG..." at 24-40 matches the family's
beta1 motif  "..KGKPKRVVVLEW.." of FeuA/FhuD-type lipoproteins, the overall
length (~283), the long "backbone" helix in the middle of the chain
(133-155, KKWLKDWKTKTAAYEKEVKAVTG) and a C-terminal helix.

The fold is bilobal: two alpha/beta (3-layer sandwich) lobes whose central
beta-sheets each have a Rossmann-like 2-1-3-4 parallel strand order, rigidly
connected by one long backbone helix that lies across the back of both lobes.
The ligand cleft is at the C-terminal ends of the N-lobe strands and the
corresponding end of the C-lobe.

Method: assign SSEs from hydrophobic periodicity, lay out an explicit
coarse 3D model (sheet planes + helix axes + interpolated loops), place one
pseudo-CB per residue (strand pleat parity from the sheet register; helix
rotamer phase chosen so the hydrophobic face points at the lobe centre),
then rank all |i-j|>=6 pairs by a distance score modulated by side-chain
contact propensity and by how reliable the element placement is.
Scores are heuristic ranks, NOT probabilities.
"""

import math

OUT_DIR = "."
SEQ = ("SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPILAKTVKKAKQ"
       "VAATDLEAITTLKPDLIVVGSTEENIKQLAEIAPVISIEARKRDYLQVLSDFGRIFNKEGKAKKWLKDWK"
       "TKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRGGEIIHQAFHYDAPEKVKTEVFKQGYLSLSQ"
       "EVLPDYIGDYVVIAAEDDKTGSALYESKLWQSIPAVKKHHVIKVNANVFYFTDPLSLEYQLETLREAILSSEN")
L = len(SEQ)
NPAIR = 538

# ----------------------------------------------------------------------------
# 1. Secondary structure
# ----------------------------------------------------------------------------
# strands: (name, first, last, x, y(first), direction along y, lobe)
#   N-lobe sheet order (x increasing):  b0 - b2 - b1 - b3 - b4   (b0 antiparallel edge)
#   C-lobe sheet order (x decreasing):  b6 - b5 - b7 - b8 - b9 - b10
STRANDS = [
    ('b0',  16,  21, -12.0,   8.0, -1, 'N'),
    ('b2',  48,  53,  -7.2,  -8.5, +1, 'N'),
    ('b1',  29,  34,  -2.4,  -8.5, +1, 'N'),
    ('b3',  85,  89,   2.4,  -5.2, +1, 'N'),
    ('b4', 104, 109,   7.2,  -8.5, +1, 'N'),
    ('b6', 169, 173,   9.6,  15.0, +1, 'C'),
    ('b5', 158, 163,   4.8,  31.5, -1, 'C'),
    ('b7', 204, 209,   0.0,  31.5, -1, 'C'),
    ('b8', 220, 224,  -4.8,  28.2, -1, 'C'),
    ('b9', 250, 255,  -9.6,  31.5, -1, 'C'),
    ('b10',258, 262, -14.4,  15.0, +1, 'C'),
]

# helices: (name, first, last, axis start, axis end, lobe)
HELICES = [
    ('a1',   39,  47, (-7.0,   6.0,   9.0), (-7.0,  -8.0,   7.0), 'N'),
    ('a2a',  60,  74, (-11.0, 11.0, -10.5), ( 1.0,  -8.0, -10.5), 'N'),
    ('a2b',  76,  82, (  4.0,-13.0, -10.0), ( 3.0,  -9.0,  -2.0), 'N'),
    ('a3',   93, 103, (  2.5, 11.0, -10.5), ( 8.0,  -4.0,  -5.0), 'N'),
    ('a4',  113, 128, ( 10.0,  8.0,  10.5), ( 3.0, -13.0,  10.5), 'N'),
    ('a5',  133, 155, (  1.0, -4.0,  13.0), ( 3.0,  29.0,   6.0), 'M'),
    ('a6',  181, 191, ( 10.5, 27.0, -10.0), ( 7.0,  13.0, -10.0), 'C'),
    ('a7',  193, 203, (  3.0, 12.0, -10.5), ( 1.0,  26.0,  -8.5), 'C'),
    ('a8',  231, 243, ( -6.0, 14.0, -10.0), (-10.0, 31.0, -10.0), 'C'),
    ('a9',  265, 281, (-18.0, 33.0,   8.0), ( -8.0, 13.0,  12.0), 'C'),
]

# loops: (first, last, polyline waypoints incl. anchor points of flanking SSEs)
LOOPS = [
    (13,  15, [(-16.0, 15.0,  4.0), (-12.0, 11.3,  3.0)]),
    (22,  28, [(-12.0,-11.8, -3.0), (-8.0,-16.0,  0.0), (-2.4,-11.8, -3.0)]),
    (35,  38, [( -2.4, 11.3,  3.0), (-5.0, 10.5,  6.0), (-7.0,  7.5,  9.0)]),
    (54,  59, [( -7.2, 11.3,  3.0), (-11.5,15.0, -2.0), (-11.0,12.5,-10.5)]),
    (75,  75, [(  1.0, -8.0,-10.5), ( 4.0,-13.0,-10.0)]),
    (83,  84, [(  3.0, -9.0, -2.0), ( 2.4, -8.5, -3.0)]),
    (90,  92, [(  2.4, 11.3,  3.0), ( 1.0, 14.0, -2.0), ( 2.5, 12.5,-10.5)]),
    (110,112, [(  7.2, 11.3,  3.0), ( 9.0, 10.5,  7.0), (10.0,  9.5, 10.5)]),
    (129,132, [(  3.0,-13.0, 10.5), ( 1.0, -9.0, 12.0)]),
    (156,157, [(  3.0, 29.0,  6.0), ( 4.8, 31.5,  0.0)]),
    (164,168, [(  4.8, 11.7,  3.0), ( 6.0,  7.0,  2.0), ( 9.6, 11.7,  3.0)]),
    (174,180, [(  9.6, 31.5,  3.0), (13.0, 33.0, -3.0), (10.5, 29.0,-10.0)]),
    (192,192, [(  7.0, 13.0,-10.0), ( 3.0, 12.0,-10.5)]),
    (210,219, [(  0.0, 11.7,  3.0), (-1.0, 10.0, -4.0), (-4.0, 15.0,-10.0),
               ( -6.0, 24.0, -9.0), (-4.8, 27.0,  2.0)]),
    (225,230, [( -4.8, 11.7,  3.0), (-7.5, 10.0, -3.0), (-6.0, 13.0,-10.0)]),
    (244,249, [(-10.0, 31.0,-10.0), (-14.5,36.0, -6.0), (-9.6, 33.0, -3.0)]),
    (256,257, [( -9.6, 11.7,  3.0), (-12.0, 10.0, 3.0), (-14.4,11.7,  3.0)]),
    (263,264, [(-14.4, 31.5,  3.0), (-18.0,33.0,  8.0)]),
    (282,283, [( -8.0, 13.0, 12.0), (-5.0, 10.0, 15.0)]),
]

LOBE_CENTRE = {'N': (0.0, 0.0, 0.0), 'C': (-2.0, 23.0, 0.0), 'M': (1.0, 14.0, 0.0)}

# ----------------------------------------------------------------------------
# 2. Build pseudo-CB coordinates
# ----------------------------------------------------------------------------
def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def mul(a, s): return (a[0]*s, a[1]*s, a[2]*s)
def dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def norm(a): return math.sqrt(dot(a, a))
def unit(a):
    n = norm(a)
    return (a[0]/n, a[1]/n, a[2]/n) if n > 1e-9 else (1.0, 0.0, 0.0)
def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

CB = {}
ELEM = {}          # residue -> ('S'|'H'|'L', element name)
SHEET_OF = {}      # residue -> ('N'|'C', strand name, x, y, face)

# -- strands ---------------------------------------------------------------
for name, i0, i1, x, y0, d, lobe in STRANDS:
    for i in range(i0, i1+1):
        y = y0 + d*3.3*(i-i0)
        lvl = int(round(y/3.3))
        if lobe == 'N':
            z = -3.0 if (lvl % 2) else 3.0
        else:
            z = 3.0 if (lvl % 2) else -3.0
        CB[i] = (x, y, z)
        ELEM[i] = ('S', name)
        SHEET_OF[i] = (lobe, name, x, y, 1 if z > 0 else -1)

# -- helices ---------------------------------------------------------------
KD = {'A': 1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C': 2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
      'H':-3.2,'I': 4.5,'L': 3.8,'K':-3.9,'M': 1.9,'F': 2.8,'P':-1.6,'S':-0.8,
      'T':-0.7,'W':-0.9,'Y':-1.3,'V': 4.2}
# burial-propensity weight used for choosing the helix face
BUR = {'A':0.6,'R':-0.5,'N':-0.7,'D':-1.0,'C':1.0,'Q':-0.6,'E':-1.0,'G':0.0,
       'H':0.0,'I':1.8,'L':1.8,'K':-1.1,'M':1.5,'F':1.9,'P':-0.3,'S':-0.3,
       'T':-0.1,'W':1.4,'Y':0.8,'V':1.6}

RADIUS = 3.8
for name, i0, i1, p0, p1, lobe in HELICES:
    n = i1 - i0 + 1
    ax = unit(sub(p1, p0))
    tot = norm(sub(p1, p0))
    ref = (0.0, 0.0, 1.0)
    if abs(dot(ax, ref)) > 0.9:
        ref = (1.0, 0.0, 0.0)
    u = unit(sub(ref, mul(ax, dot(ref, ax))))
    v = cross(ax, u)
    centre = LOBE_CENTRE[lobe]
    axis_pts = [add(p0, mul(ax, tot*k/max(1, n-1))) for k in range(n)]
    # choose the rotational phase that points hydrophobics at the lobe centre
    best, best_phase = -1e9, 0.0
    for ph_deg in range(0, 360, 5):
        ph = math.radians(ph_deg)
        s = 0.0
        for k in range(n):
            th = ph + math.radians(100.0*k)
            dirv = add(mul(u, math.cos(th)), mul(v, math.sin(th)))
            tgt = sub(centre, axis_pts[k])
            tgt = unit(sub(tgt, mul(ax, dot(tgt, ax))))
            s += BUR[SEQ[i0-1+k]] * dot(dirv, tgt)
        if s > best:
            best, best_phase = s, ph
    for k in range(n):
        th = best_phase + math.radians(100.0*k)
        dirv = add(mul(u, math.cos(th)), mul(v, math.sin(th)))
        CB[i0+k] = add(axis_pts[k], mul(dirv, RADIUS))
        ELEM[i0+k] = ('H', name)

# -- loops -----------------------------------------------------------------
def polyline_point(pts, f):
    segs = [norm(sub(pts[i+1], pts[i])) for i in range(len(pts)-1)]
    tot = sum(segs)
    if tot < 1e-6:
        return pts[0]
    target = f*tot
    acc = 0.0
    for i, sl in enumerate(segs):
        if acc + sl >= target or i == len(segs)-1:
            t = (target-acc)/sl if sl > 1e-6 else 0.0
            return add(pts[i], mul(sub(pts[i+1], pts[i]), min(1.0, max(0.0, t))))
        acc += sl
    return pts[-1]

for i0, i1, pts in LOOPS:
    n = i1-i0+1
    for k in range(n):
        f = (k+1.0)/(n+1.0)
        p = polyline_point(pts, f)
        lobe = 'C' if p[1] > 12.0 else 'N'
        out = unit(sub(p, LOBE_CENTRE[lobe]))
        CB[i0+k] = add(p, mul(out, 1.6))
        ELEM[i0+k] = ('L', 'loop%d' % i0)

# -- disordered N-terminal lipoprotein linker (1-12): park it far away ------
for i in range(1, 13):
    CB[i] = (-25.0 - 3.0*(13-i), 18.0 + 1.5*(13-i), 10.0 + 1.5*(13-i))
    ELEM[i] = ('X', 'nterm')

assert len(CB) == L, (len(CB), L)

# ----------------------------------------------------------------------------
# 3. Score every pair
# ----------------------------------------------------------------------------
# side-chain contact propensity (Gly has no side chain; A/S/T/P form few)
PROP = {'G':0.07,'A':0.45,'S':0.45,'T':0.55,'P':0.38,'C':0.85,'D':0.78,'N':0.78,
        'H':0.95,'V':0.95,'I':1.05,'L':1.05,'M':1.02,'F':1.10,'Y':1.10,'W':1.15,
        'K':0.95,'R':1.05,'E':0.95,'Q':0.95}
POS, NEG = set('KR'), set('DE')

def reliability(i, j):
    ti, tj = ELEM[i][0], ELEM[j][0]
    if 'X' in (ti, tj):
        return 0.25
    if ti == 'L' and tj == 'L':
        return 0.50
    if ti == 'L' or tj == 'L':
        return 0.70
    if ti == 'S' and tj == 'S':
        # cross-strand pairs: the best-determined part of the model
        return 1.35 if ELEM[i][1] != ELEM[j][1] else 1.0
    if ti == 'H' and tj == 'H':
        return 1.00
    return 1.12

pairs = []
for i in range(1, L+1):
    for j in range(i+6, L+1):
        d = norm(sub(CB[i], CB[j]))
        if d > 11.5:
            continue
        if d <= 5.0:
            base = 1.0
        else:
            base = math.exp(-((d-5.0)/2.6)**2)
        ai, aj = SEQ[i-1], SEQ[j-1]
        s = base * PROP[ai] * PROP[aj] * reliability(i, j)
        # electrostatics
        if (ai in POS and aj in NEG) or (ai in NEG and aj in POS):
            s *= 1.25
        elif (ai in POS and aj in POS) or (ai in NEG and aj in NEG):
            s *= 0.80
        # aromatic / large-hydrophobic cluster bonus
        if ai in 'FWYLIMV' and aj in 'FWYLIMV':
            s *= 1.10
        # sequence-separation prior: ~3/4 of real side-chain contacts have
        # |i-j| >= 24, and short-separation pairs are over-produced by any
        # coarse model, so damp them slightly.
        sep = j - i
        s *= 0.72 if sep < 12 else (0.86 if sep < 24 else 1.0)
        pairs.append((s, i, j, d))

pairs.sort(key=lambda t: (-t[0], t[3], t[1], t[2]))
sel = pairs[:NPAIR]

with open("%s/protein_a1a09b_contacts.txt" % OUT_DIR, "w") as fh:
    for rank, (s, i, j, d) in enumerate(sel):
        # rescale to a tidy descending 1.000 -> 0.050 heuristic confidence
        conf = 1.0 - 0.95*rank/(len(sel)-1)
        fh.write("%d %d %.3f\n" % (i, j, conf))

# ---- diagnostics ----------------------------------------------------------
if __name__ == "__main__":
    import collections
    print("pairs available:", len(pairs), " written:", len(sel))
    seps = collections.Counter()
    for s, i, j, d in sel:
        k = j-i
        seps['6-11' if k < 12 else ('12-23' if k < 24 else '>=24')] += 1
    print("sep distribution:", dict(seps))
    print("top 40:")
    for s, i, j, d in sel[:40]:
        print("  %3d %s - %3d %s  d=%.1f  %s/%s" %
              (i, SEQ[i-1], j, SEQ[j-1], d, ELEM[i][1], ELEM[j][1]))
