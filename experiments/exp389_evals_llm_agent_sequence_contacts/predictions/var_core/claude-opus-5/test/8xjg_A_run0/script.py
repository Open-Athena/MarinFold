#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_21209f (153 aa) from sequence alone.

APPROACH
--------
1. Secondary structure from helix breakers (G/P, N/D caps) and from the
   3.6-residue amphipathic periodicity of each segment.  The chain is almost
   entirely helical: 7 helices.
2. Burial: for each helix the hydrophobic moment gives the buried face.
3. Topology: an up-down alpha-helical bundle (odd helices "up", even "down"),
   with the short C-terminal Gly-rich hairpin H6-H7 packed on the outside.
   Two alternative packings are built explicitly in 3D and their contact
   scores averaged, so that pairs predicted by both rank highest:
     model A : closed ring  H1-H2-H3-H4-H5-H1, H6/H7 outside the H5/H1 edge
     model B : square bundle H1-H2-H3-H4, H5 in the H4/H1 groove,
               H6/H7 outside near H5/H1
4. Each helix is a rigid cylinder; residue i sits at axis height
   1.5*(i-start) with its side chain pointing radially at 100 deg/residue.
   The rotational phase of each helix is set so its hydrophobic moment points
   at the (distance-weighted) centroid of its packing neighbours.
   Side-chain pseudo-centroids are placed at a residue-type-dependent radius.
5. Contacts are scored from the distance between side-chain pseudo-centroids,
   weighted by side-chain contact propensity.  Glycine is excluded.

The scores in the output file are heuristic confidence ranks, not calibrated
probabilities.
"""

import math

SEQ = ("GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRDS"
       "VTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGR"
       "ADMGKVSGLVRAKLA")
L = len(SEQ)
NPAIRS = 291
OUT = "protein_21209f_contacts.txt"

def aa(i):                      # 1-based
    return SEQ[i - 1]

# ----------------------------------------------------------------- scales
# hydrophobic / burial scale : used only to orient each helix
HPHOB = dict(I=1.00, L=1.00, F=1.00, V=0.92, M=0.95, W=0.90, C=0.80, Y=0.60,
             A=0.45, T=0.30, G=0.10, S=0.15, P=0.10, H=0.25, K=0.12, R=0.12,
             Q=0.12, E=0.06, D=0.06, N=0.10)
# side-chain contact propensity (long/charged side chains make many contacts)
CPROP = dict(W=1.00, F=1.00, Y=1.00, L=1.00, I=1.00, M=1.00, R=0.95, K=0.88,
             E=0.88, Q=0.90, V=0.85, H=0.90, C=0.80, D=0.66, N=0.66, T=0.52,
             S=0.42, P=0.40, A=0.42, G=0.00)
# radial distance of the side-chain pseudo-centroid from the helix axis (A)
RSC = dict(G=2.3, A=3.5, S=3.6, C=4.1, T=3.9, P=3.6, V=4.3, I=4.9, L=5.0,
           N=4.4, D=4.3, M=5.4, Q=5.2, E=5.1, K=5.7, R=6.0, H=5.1, F=5.5,
           Y=6.0, W=6.1)

# --------------------------------------------------------------- helices
HELICES = {
    1: (6, 29),     # (M)ALIDQLKEEQKLAMKAKDKLRL   breaks at P6 / G30-T31
    2: (32, 50),    # IRLALAAIKQREVDEQITL        break at N51-D54
    3: (55, 76),    # ILAVLTKMVKQRRDSVTQYEAA     break at G77
    4: (80, 96),    # DLADVEQAEITVLEEFM          break at P97-P99
    5: (100, 116),  # LTEEEVAALIEKAIAES          break at G117-G120
    6: (121, 132),  # MQDMGKVMGVLK               break at P133-G137
    7: (138, 152),  # RADMGKVSGLVRAKL
}
DIR = {1: +1, 2: -1, 3: +1, 4: -1, 5: +1, 6: -1, 7: +1}   # up / down
# axial height of the first residue of each helix (A), chosen so the
# connecting loops (2,4,3,3,4,5 residues) can actually span the gap
ZSTART = {1: 0.0, 2: 34.5, 3: 5.0, 4: 35.0, 5: 11.0, 6: 33.5, 7: 17.0}

RISE = 1.5          # A per residue along the axis
TWIST = 100.0       # deg per residue
RAXIS = 2.3         # Calpha radius (used implicitly through RSC)

HRES = {}
for h, (a, b) in HELICES.items():
    for i in range(a, b + 1):
        HRES[i] = h

# --------------------------------------------------- two packing layouts
# (x, y) of each helix axis in the bundle cross-section, in Angstrom
LAYOUTS = {
    'A': {1: (0.0, 8.5), 2: (8.08, 2.63), 3: (5.0, -6.88),
          4: (-5.0, -6.88), 5: (-8.08, 2.63),
          6: (-9.5, 13.5), 7: (-1.5, 17.5)},
    'B': {1: (-5.0, 5.0), 2: (5.0, 5.0), 3: (5.0, -5.0),
          4: (-5.0, -5.0), 5: (-14.5, 0.0),
          6: (-13.0, 10.0), 7: (-5.0, 15.0)},
}
NEIGH_CUT = 13.0    # axis-axis distance that counts as "packing neighbour"


def build(layout):
    """return {residue: (x,y,z) side-chain pseudo-centroid}"""
    pos = {}
    # rotational phase: hydrophobic moment -> centroid of packing neighbours
    phase = {}
    for h, (ax, ay) in layout.items():
        tx = ty = tw = 0.0
        for g, (bx, by) in layout.items():
            if g == h:
                continue
            d = math.hypot(bx - ax, by - ay)
            if d < NEIGH_CUT:
                w = 1.0 / d
                tx += w * (bx - ax); ty += w * (by - ay); tw += w
        if tw == 0:
            tx, ty = -ax, -ay
        target = math.atan2(ty, tx)              # lab-frame direction wanted
        # local frame: u = DIR*z, v = xhat, w = u x v
        #   DIR=+1 -> w = +yhat ;  DIR=-1 -> w = -yhat
        sgn = DIR[h]
        a, b = HELICES[h]
        mx = my = 0.0
        for i in range(a, b + 1):
            ang = math.radians(TWIST * (i - a))
            hw = HPHOB[aa(i)]
            mx += hw * math.cos(ang); my += hw * math.sin(ang)
        mom = math.atan2(my, mx)                 # moment in local (v,w) frame
        # lab direction of a local angle t is (cos t, sgn*sin t)
        # we need phase p with  local angle (mom + p) mapping to `target`
        # lab angle of local angle t  =  atan2(sgn*sin t, cos t) = sgn*t
        phase[h] = sgn * target - mom
    for h, (ax, ay) in layout.items():
        a, b = HELICES[h]
        sgn = DIR[h]
        for i in range(a, b + 1):
            t = math.radians(TWIST * (i - a)) + phase[h]
            r = RSC[aa(i)]
            x = ax + r * math.cos(t)
            y = ay + r * sgn * math.sin(t)
            z = ZSTART[h] + sgn * RISE * (i - a)
            pos[i] = (x, y, z)
    # loops: linear interpolation between flanking helix termini, pushed out
    for i in range(1, L + 1):
        if i in pos:
            continue
        prev = max([k for k in pos if k < i], default=None)
        nxt = min([k for k in pos if k > i], default=None)
        if prev is None:
            prev = nxt
        if nxt is None:
            nxt = prev
        f = 0.5 if nxt == prev else (i - prev) / float(nxt - prev)
        p, q = pos[prev], pos[nxt]
        x = p[0] + f * (q[0] - p[0])
        y = p[1] + f * (q[1] - p[1])
        z = p[2] + f * (q[2] - p[2])
        n = math.hypot(x, y) or 1.0
        pos[i] = (x + 2.5 * x / n, y + 2.5 * y / n, z)
    return pos


# confidence in each helix-helix packing assumption
PAIRCONF = {}
for _a in range(1, 8):
    for _b in range(_a + 1, 8):
        if _b - _a == 1:
            c = 1.00                       # loop-connected: most reliable
        elif (_a, _b) == (1, 5):
            c = 0.85                       # bundle closure
        elif _b <= 5:
            c = 0.72                       # core-core, non-adjacent
        else:
            c = 0.50                       # involves the C-terminal hairpin
        PAIRCONF[(_a, _b)] = c


def contacts(pos):
    s = {}
    for i in range(3, L + 1):
        if aa(i) == 'G':
            continue
        for j in range(i + 6, L + 1):
            if aa(j) == 'G':
                continue
            d = math.dist(pos[i], pos[j])
            if d > 13.0:
                continue
            base = math.exp(-(d - 4.2) ** 2 / (2 * 2.8 ** 2))
            hi, hj = HRES.get(i), HRES.get(j)
            if hi is None or hj is None:
                seg = 0.40                    # loop involved
            elif hi == hj:
                seg = 0.28                    # same helix (i,i+7 etc.)
            else:
                seg = PAIRCONF[(min(hi, hj), max(hi, hj))]
            # two thirds of real contacts involve a bulky/hydrophobic partner
            hmix = 0.55 + 0.45 * math.sqrt(HPHOB[aa(i)] * HPHOB[aa(j)])
            # ~3/4 of true side-chain contacts are >=24 apart in sequence:
            # mild prior favouring long-range pairs over near-loop ones
            sepw = 0.60 + 0.55 / (1.0 + math.exp(-((j - i) - 20.0) / 7.0))
            v = base * seg * hmix * sepw * math.sqrt(CPROP[aa(i)] * CPROP[aa(j)])
            if v > 1e-4:
                s[(i, j)] = v
    return s


sA = contacts(build(LAYOUTS['A']))
sB = contacts(build(LAYOUTS['B']))
allk = set(sA) | set(sB)
comb = {}
for k in allk:
    a, b = sA.get(k, 0.0), sB.get(k, 0.0)
    # mean of the two models, with a bonus when both agree
    comb[k] = 0.5 * (a + b) * (1.0 + 0.35 * min(a, b) / (max(a, b) + 1e-9))

ranked = sorted(comb.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
top = ranked[0][1]
with open(OUT, "w") as fh:
    for (i, j), v in ranked:
        fh.write("%d %d %.4f\n" % (i, j, v / top))

print("wrote %d pairs" % len(ranked))
seps = [j - i for (i, j), _ in ranked]
print("fraction |i-j|>=24 : %.2f" % (sum(1 for s in seps if s >= 24) / len(seps)))
res = set()
for (i, j), _ in ranked:
    res.add(i); res.add(j)
print("residues involved  : %d" % len(res))
