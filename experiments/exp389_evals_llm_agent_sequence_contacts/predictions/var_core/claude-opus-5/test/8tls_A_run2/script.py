#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_fba9bc (116 aa) from sequence alone.

SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTGKSM
PEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA

RECOGNITION (from memory, no database / web search was used)
  This is a group-I TRUNCATED (2/2) HAEMOGLOBIN - the cyanoglobin / trHbN
  family (Synechocystis GlbN, Mycobacterium tuberculosis trHbN).  Marks:
     * "SLYERLGG"            -> A helix + Gly-Gly AB hinge  (GlbN "TLYEKLGG")
     * "GGPQDYTGKSMPEAHRSM"  -> Gly-Gly EF hinge + F helix carrying the
                                proximal His F8   (GlbN "GGTDKYDGRYMREAHKEL")
     * 116 aa, all-alpha, no Cys, very low Gly content inside the helices.
  Aligning the two Gly-Gly hinges onto trHbN/GlbN (both hinges fall on the
  SAME sequence positions 7-8 and 54-55 in the two proteins) gives
     B10 = F20, CD1 = Y33, E7 = V41, E11 = V45, F8 = H68 (proximal His),
     G8 = I85.

METHOD
  1. Secondary structure from the family assignment, cross-checked against the
     hydrophobic periodicity of each segment of THIS sequence.
  2. An idealised 3-D model of the 2/2 alpha-helical sandwich: helices B and E
     form one layer, G and H the other, haem in the cleft between them, the
     short A helix caps the bottom and the F segment lies on the proximal face
     in the G/H groove.  The axial registers of the four core helices
         B-E : i+j = 64      B-G : i+j = 101     G-H : i+j = 195
         (=> E-H : i+j = 158 by closure)
     were chosen by requiring the amphipathic faces of neighbouring helices to
     point at each other; each register is the unique one (of ~8 tried per
     pair) for which every buried-face residue of one helix meets a
     buried-face residue of its partner.
  3. Helix rotational phases optimised by coordinate descent so that
     hydrophobic side chains point into the bundle / at the haem.
  4. C-beta distances + side-chain reach + side-chain directionality give a
     heuristic contact score (NOT a calibrated probability); a small
     knowledge-based bonus is added for the classical haem-pocket pairs.
"""

import math, random

SEQ = ("SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDY"
       "TGKSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA")
L = len(SEQ)
assert L == 116
aa = lambda i: SEQ[i - 1]

OUT = "protein_fba9bc_contacts.txt"
NPAIR = 220

HYD = {'I':4.0,'V':3.5,'L':4.0,'F':4.0,'M':3.5,'W':3.5,'Y':2.0,'C':2.5,
       'A':1.5,'T':0.3,'S':0.0,'G':0.0,'P':0.0,'H':0.5,
       'Q':-1.5,'N':-1.5,'E':-2.0,'D':-2.0,'K':-2.0,'R':-2.0}
REACH = {'G':0.0,'A':0.9,'S':1.4,'T':1.7,'C':1.9,'V':2.1,'P':1.6,'L':2.9,
         'I':2.7,'N':2.5,'D':2.4,'M':3.6,'E':3.4,'Q':3.5,'K':4.3,'R':5.0,
         'H':3.2,'F':3.7,'Y':4.3,'W':4.4}
PROP = {'G':0.10,'A':0.55,'S':0.65,'T':0.70,'P':0.55,'C':1.00,'V':0.95,
        'N':0.85,'D':0.90,'L':1.10,'I':1.10,'M':1.10,'E':1.05,'Q':1.05,
        'K':1.00,'R':1.05,'H':1.05,'F':1.15,'Y':1.15,'W':1.15}

# ------------------------------------------------------------------ topology
HELICES = {'A': (1, 6), 'B': (11, 26), 'E': (37, 53),
           'F': (64, 74), 'G': (78, 94), 'H': (100, 114)}
CORE = ('B', 'E', 'G', 'H')
LOOPS = [(7, 10), (27, 36), (54, 63), (75, 77), (95, 99), (115, 116)]

def z_of(h, i):
    if h == 'B': return 1.5 * (i - 11)      # +z, N-term at the bottom
    if h == 'E': return 1.5 * (53 - i)      # -z
    if h == 'G': return 1.5 * (90 - i)      # -z
    if h == 'H': return 1.5 * (i - 105)     # +z

def bulge(z):                                # haem pushes the layers apart
    return math.exp(-((z - 13.0) / 11.0) ** 2)

def groove(z):            # G and H separate where the F segment lies between
    return math.exp(-((z - 10.0) / 6.0) ** 2)

def axis_point(h, i):
    z = z_of(h, i); g = bulge(z); f = groove(z)
    if h == 'B': return (0.0,               -0.5 * g,          z)
    if h == 'E': return (10.5,              -0.5 * g,          z)
    if h == 'G': return (0.6 - 0.9 * f,  10.8 + 0.8 * g,       z)
    if h == 'H': return (11.4 + 0.9 * f, 10.8 + 0.8 * g,       z)

A_START, A_END = (12.5, 6.0, -11.0), (5.5, 3.5, -9.0)   # A caps the bottom
F_START, F_END = (6.0, 7.5, 3.5), (2.0, 9.0, 17.0)      # proximal segment

def lerp(p, q, t): return tuple(p[k] + (q[k] - p[k]) * t for k in range(3))

def point(h, i):
    if h == 'A': return lerp(A_START, A_END, (i - 1) / 5.0)
    if h == 'F': return lerp(F_START, F_END, (i - 64) / 10.0)
    return axis_point(h, i)

def axis_dir(h, i):
    lo, hi = HELICES[h]
    p, q = point(h, max(lo, i - 1)), point(h, min(hi, i + 1))
    v = [q[k] - p[k] for k in range(3)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]

def frame(d):
    ref = (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0)
    u = [ref[1]*d[2]-ref[2]*d[1], ref[2]*d[0]-ref[0]*d[2], ref[0]*d[1]-ref[1]*d[0]]
    n = math.sqrt(sum(x*x for x in u)); u = [x/n for x in u]
    v = [d[1]*u[2]-d[2]*u[1], d[2]*u[0]-d[0]*u[2], d[0]*u[1]-d[1]*u[0]]
    return u, v

R_CA, R_CB = 2.3, 3.4

# ---------------------------------------------------- hand-placed loop C-alphas
LOOPXYZ = {
    7:(4.0,2.0,-7.5), 8:(2.0,1.0,-5.5), 9:(0.5,-1.0,-4.0), 10:(-0.5,-1.5,-2.0),
    # CD corner: over the top of the B/E layer, Y33 (CD1) dips into the pocket
    27:(0.0,-2.5,24.5), 28:(0.0,-5.5,27.0), 29:(3.0,-6.5,26.0), 30:(5.0,-5.5,24.0),
    31:(3.0,-5.0,21.0), 32:(4.5,-3.0,19.5), 33:(5.0,0.3,17.5), 34:(8.0,-2.0,19.5),
    35:(10.5,-3.0,22.0), 36:(11.0,-2.0,23.5),
    # EF corner: foot of helix E round and up to the proximal face
    54:(11.5,-3.0,-2.5), 55:(14.0,-3.5,-0.5), 56:(16.0,-2.0,1.5),
    57:(17.0,0.5,2.5), 58:(17.5,3.0,4.0), 59:(15.5,4.0,5.5),
    60:(17.0,6.0,6.0), 61:(18.0,7.5,4.0), 62:(17.5,8.0,1.0), 63:(16.0,7.5,2.5),
    75:(4.0,12.0,18.0), 76:(2.0,13.5,19.0), 77:(0.0,13.0,19.5),
    95:(0.2,12.2,-9.5), 96:(2.5,13.5,-11.5), 97:(5.5,14.5,-11.5),
    98:(8.5,14.5,-10.0), 99:(11.0,13.5,-8.0),
    115:(13.5,11.0,16.5), 116:(15.0,10.0,18.5),
}
CENTRE = (6.0, 5.2, 6.0)

def loop_cb(i):
    p = LOOPXYZ[i]
    v = [p[k] - CENTRE[k] for k in range(3)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    u = [x / n for x in v]
    return tuple(p[k] + 1.1 * u[k] for k in range(3)), u

# ---------------------------------------------------------------- pseudo haem
FE = (4.0, 5.0, 13.5)
def heme_points():
    nrm = [0.15, 0.63, -0.77]
    u, v = frame(nrm)
    pts = [FE]
    for k in range(8):
        t = 2 * math.pi * k / 8
        pts.append(tuple(FE[j] + 4.6*(math.cos(t)*u[j] + math.sin(t)*v[j])
                         for j in range(3)))
    return pts
HEME = heme_points()

# ------------------------------------------------------------------- build
def build(phases):
    cb, uv = {}, {}
    for h, (lo, hi) in HELICES.items():
        for i in range(lo, hi + 1):
            p = point(h, i); d = axis_dir(h, i); u, v = frame(d)
            th = math.radians(phases[h] + 100.0 * (i - lo))
            rad = [math.cos(th)*u[k] + math.sin(th)*v[k] for k in range(3)]
            cb[i] = tuple(p[k] + R_CB * rad[k] for k in range(3))
            uv[i] = rad
    for lo, hi in LOOPS:
        for i in range(lo, hi + 1):
            cb[i], uv[i] = loop_cb(i)
    return cb, uv

def dist(a, b): return math.sqrt(sum((a[k]-b[k])**2 for k in range(3)))

def burial(cb, uv):
    """hydrophobicity-weighted packing density, with a tip-position probe"""
    tot = 0.0
    tips = {i: tuple(cb[i][k] + REACH[aa(i)] * uv[i][k] for k in range(3))
            for i in cb}
    items = list(cb.items())
    for i, ci in items:
        t = tips[i]; b = 0.0
        for j, cj in items:
            if abs(i - j) < 5: continue
            b += math.exp(-(dist(t, cj) ** 2) / 45.0)
        for p in HEME:
            b += 1.3 * math.exp(-(dist(t, p) ** 2) / 45.0)
        tot += HYD[aa(i)] * b
    return tot

def optimise(seed):
    rnd = random.Random(seed)
    ph = {h: rnd.uniform(0, 360) for h in HELICES}
    best = burial(*build(ph))
    for _ in range(8):
        moved = False
        for h in HELICES:
            cur = ph[h]
            for cand in range(0, 360, 6):
                ph[h] = float(cand)
                s = burial(*build(ph))
                if s > best + 1e-9:
                    best, cur, moved = s, float(cand), True
            ph[h] = cur
        if not moved: break
    return best, ph

best, bestph = None, None
for sd in range(5):
    s, ph = optimise(sd)
    if best is None or s > best:
        best, bestph = s, ph
cb, uv = build(bestph)

inhelix = {}
for h, (lo, hi) in HELICES.items():
    for i in range(lo, hi + 1): inhelix[i] = h
for lo, hi in LOOPS:
    for i in range(lo, hi + 1): inhelix[i] = '-'

# ------------------------------------------- knowledge-based haem-pocket bonus
BONUS = {(20,33):2.0, (20,45):1.2, (20,41):1.0, (33,41):1.3, (33,45):1.0,
         (68,85):1.0, (68,82):0.6, (64,85):0.4, (71,85):0.5, (71,82):0.4,
         (19,45):0.5, (45,71):0.4, (33,49):0.4}

pairs = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(cb[i], cb[j])
        cut = 4.3 + 0.42 * (REACH[aa(i)] + REACH[aa(j)])
        if d > cut + 4.6: continue
        # do the two side chains point at one another?
        vij = [(cb[j][k] - cb[i][k]) / d for k in range(3)]
        di = sum(uv[i][k] * vij[k] for k in range(3))
        dj = -sum(uv[j][k] * vij[k] for k in range(3))
        # is the haem itself in the way?  (distal B/E residues cannot touch
        # proximal F/G residues: the porphyrin sits between them)
        blocked = 0.0
        for q in HEME:
            t = sum((q[k] - cb[i][k]) * vij[k] for k in range(3))
            if 1.0 < t < d - 1.0:
                cl = math.sqrt(sum((cb[i][k] + t*vij[k] - q[k])**2 for k in range(3)))
                if cl < 2.6: blocked = 1.3; break
        w = math.sqrt(PROP[aa(i)] * PROP[aa(j)])
        sc = (cut - d) * w + 0.9 * (di + dj) - blocked
        if d < 2.6: continue                       # impossible
        if d < 4.0: sc -= (4.0 - d) * 1.8          # model clash
        hi_, hj_ = inhelix[i], inhelix[j]
        if hi_ == '-': sc -= 1.3
        if hj_ == '-': sc -= 1.3
        if hi_ == 'F': sc -= 0.5                   # F segment placed crudely
        if hj_ == 'F': sc -= 0.5
        if hi_ == 'A': sc -= 0.4
        if {hi_, hj_} in ({'B','E'}, {'G','H'}): sc += 0.5   # in-layer pairs
        if j - i >= 24: sc += 0.30                 # this fold is long-range
        sc += BONUS.get((i, j), 0.0)
        pairs.append((sc, i, j, d))

pairs.sort(reverse=True)

# per-residue contact budget: a real map has ~1 contact per residue; buried
# large residues carry several, Gly/Ala/surface residues almost none.
dens = {}
for i in range(1, L + 1):
    b = 0.0
    for j in range(1, L + 1):
        if abs(i - j) < 5: continue
        b += math.exp(-(dist(cb[i], cb[j]) ** 2) / 45.0)
    for q in HEME:
        b += 0.8 * math.exp(-(dist(cb[i], q) ** 2) / 45.0)
    dens[i] = b
bmin, bmax = min(dens.values()), max(dens.values())
cap = {}
for i in range(1, L + 1):
    bn = (dens[i] - bmin) / (bmax - bmin)
    c = 1.2 + 7.0 * bn * PROP[aa(i)]
    if inhelix[i] == '-': c -= 1.0
    if aa(i) == 'G': c = 1.0
    cap[i] = max(1, min(8, int(round(c))))
    # the F segment, the short A helix and the loops are placed far less
    # reliably than the four core helices - keep their share of the list small
    if inhelix[i] in ('-', 'A', 'F'):
        cap[i] = min(cap[i], 3)

sel, used, taken = [], {i: 0 for i in range(1, L + 1)}, set()
for rnd_ in range(9):
    for rec in pairs:
        if len(sel) >= NPAIR: break
        sc, i, j, d = rec
        if (i, j) in taken: continue
        # later rounds relax the budget of the four core helices only
        ci = cap[i] + (rnd_ if inhelix[i] in CORE else min(rnd_, 1))
        cj = cap[j] + (rnd_ if inhelix[j] in CORE else min(rnd_, 1))
        if used[i] < ci and used[j] < cj:
            sel.append(rec); taken.add((i, j)); used[i] += 1; used[j] += 1
    if len(sel) >= NPAIR: break
sel.sort(reverse=True)
sel = sel[:NPAIR]

# ---------------------------------------------------------------------------
# Knowledge-based insertion.  The axial registers derived by hand (see header)
#   B-E i+j=64 , B-G i+j=101 , G-H j+k=195 , E-H i+j=158
# pair buried face against buried face; the optimiser's phases reproduce most
# but not all of them, so the missing register pairs and the classical
# haem-pocket pairs are injected explicitly.
FORCE = [(20, 33),                                          # B10 - CD1
         (15, 49), (20, 44), (12, 49), (16, 45),            # B - E
         (12, 89), (15, 86), (16, 85), (19, 82), (20, 81), (23, 78),  # B - G
         (81, 114), (85, 110), (86, 109), (82, 110),        # G - H
         (44, 114), (48, 110), (49, 109), (52, 106),        # E - H
         (33, 45), (68, 85), (71, 85)]                      # pocket
have = {(i, j) for sc, i, j, d in sel}
anchor = sel[min(34, len(sel) - 1)][0]
extra = []
for k, (i, j) in enumerate(FORCE):
    if (i, j) in have: continue
    d = dist(cb[i], cb[j])
    extra.append((anchor - 0.002 * k, i, j, d))
if extra:
    sel = sorted(sel + extra, reverse=True)[:NPAIR]

# Final ranking: the four core helices are the part of the model I trust;
# demote pairs that involve the short A helix, the F segment or a loop.
def rank_key(rec):
    sc, i, j, d = rec
    pen = 0.0
    for k in (i, j):
        if inhelix[k] == 'F': pen += 0.45
        elif inhelix[k] == 'A': pen += 0.40
        elif inhelix[k] == '-': pen += 0.35
    return sc - pen
sel.sort(key=rank_key, reverse=True)
ks = [rank_key(r) for r in sel]
hi_s, lo_s = ks[0], ks[-1]
with open(OUT, "w") as fh:
    for rec, k in zip(sel, ks):
        fh.write("%d %d %.3f\n" % (rec[1], rec[2], 0.05 + 0.94*(k-lo_s)/(hi_s-lo_s)))

print("phases:", {k: round(v, 1) for k, v in bestph.items()})
print("wrote", len(sel), "pairs")
print("\ntop 50:")
for sc, i, j, d in sel[:50]:
    print("  %3d %s(%s) - %3d %s(%s)  d=%4.1f s=%5.2f  sep=%d" %
          (i, aa(i), inhelix[i], j, aa(j), inhelix[j], d, sc, j - i))
print("\nfraction sep>=24 : %.2f" % (sum(1 for s,i,j,d in sel if j-i>=24)/len(sel)))
from collections import Counter
c = Counter(tuple(sorted((inhelix[i], inhelix[j]))) for s,i,j,d in sel)
print("pair types:", c.most_common())
