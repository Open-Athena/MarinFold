#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_025123 (300 aa).

Approach
--------
1.  Secondary structure is assigned by eye + hydrophobic-periodicity analysis
    of this single sequence (no databases, no alignments, no structure tools).
    The pattern is an unambiguous (beta/alpha)8 TIM-barrel: eight short, very
    hydrophobic, beta-branched segments spaced ~25-40 residues apart, each
    followed by an amphipathic helix, plus a large helical insertion between
    beta7 and beta8.
2.  An *idealised* TIM barrel is built in 3D from standard barrel geometry
    (n = 8 strands, shear S = 8  ->  radius 7.0 A, tilt 36.9 deg).  Helices are
    placed on the outer ring between consecutive strands; their rotational
    phase is chosen so that each helix points its own hydrophobic face at the
    barrel axis.  Loops are traced as smooth paths between the elements.
3.  A pseudo side-chain centroid is placed for every residue and contacts are
    scored from centroid-centroid distance, modulated by residue size /
    contact propensity and by how trustworthy the placement of the two
    elements is.  Scores are heuristic ranks, not probabilities.
"""

import math
import os

SEQ = ("MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDRPIPMKPKMDVLDFWTIIRPEL"
       "PGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGVPRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQGR"
       "FEFKCERGATYGMTQLLYSDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRLAGL"
       "EPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG")
L = len(SEQ)
assert L == 300
NPAIRS = 570
OUT = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------- residues
# distance CB -> side-chain centroid, and a size / contact-propensity weight
REACH = dict(G=0.0, A=0.0, S=0.4, C=0.8, T=0.6, V=0.7, P=0.6, I=1.2, L=1.3,
             N=1.0, D=1.0, M=1.9, E=1.7, Q=1.7, K=2.3, R=2.7, H=1.5, F=1.9,
             Y=2.4, W=2.2)
WT = dict(G=0.00, A=0.55, S=0.60, T=0.70, C=0.95, P=0.65, V=0.95, I=1.05,
          L=1.05, M=1.10, F=1.15, Y=1.15, W=1.20, N=0.90, D=0.95, Q=1.00,
          E=1.05, K=1.00, R=1.10, H=1.05)
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)

# --------------------------------------------------------- secondary struct.
# (start, end, type, barrel-index)  1-based inclusive
STRANDS = [(4, 10, 1), (45, 50, 2), (70, 77, 3), (90, 96, 4),
           (115, 120, 5), (150, 155, 6), (200, 206, 7), (270, 275, 8)]
# helices: (start, end, angular slot, radius, direction(+1 = N-term at top))
HELICES = [(23, 39, 1, 14.5, -1),     # alpha1  between b1 and b2
           (81, 88, 3, 14.0, -1),     # short helix before b4 (slot of a3)
           (97, 110, 4, 14.5, -1),    # alpha4
           (133, 146, 5, 14.5, -1),   # alpha5
           (174, 194, 6, 14.8, -1),   # alpha6
           (211, 223, 7, 14.5, -1),   # alpha7a
           (231, 244, 7, 21.0, +1),   # alpha7b  (outer lid helix, up)
           (248, 264, 7, 22.5, -1),   # alpha7c  (outer lid helix, down)
           (282, 297, 8, 14.5, -1)]   # alpha8

R_BARREL = 7.0
DZ = 3.3 * math.cos(math.radians(36.9))        # rise per residue along z
DPHI = math.degrees(3.3 * math.sin(math.radians(36.9)) / R_BARREL)  # deg/res
Z_TOP = 7.0                                     # catalytic (C-terminal) face

coord = {}      # resnum -> (x,y,z) backbone-ish point
sc = {}         # resnum -> side-chain centroid
elem = {}       # resnum -> element label


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


# ------------------------------------------------------------ build strands
for (s, e, idx) in STRANDS:
    th0 = (idx - 1) * 45.0
    n = e - s + 1
    seg = SEQ[s - 1:e]
    # decide which alternation points into the barrel lumen:
    # positions >=2 from the C-terminal face should be hydrophobic inside
    sc_in = [0.0, 0.0]
    for k in range(n):                       # k counted from C-terminal end
        kk = n - 1 - k                       # 0 at C-end
        if kk >= 2:
            sc_in[kk % 2] += KD[seg[k]]
    inward_parity = 0 if sc_in[0] >= sc_in[1] else 1
    for k in range(n):
        r = s + k
        kk = n - 1 - k                       # 0 at the catalytic face
        phi = math.radians(th0 - DPHI * kk)
        z = Z_TOP - DZ * kk
        p = (R_BARREL * math.cos(phi), R_BARREL * math.sin(phi), z)
        coord[r] = p
        ur = (math.cos(phi), math.sin(phi), 0.0)
        sgn = -1.0 if (kk % 2) == inward_parity else 1.0   # -1 = into lumen
        reach = 1.5 + REACH[SEQ[r - 1]]
        sc[r] = tuple(p[i] + sgn * reach * ur[i] for i in range(3))
        elem[r] = 'E%d' % idx

# ----------------------------------------------------------- build helices
for (s, e, slot, rad, direction) in HELICES:
    th0 = (slot - 1) * 45.0 - 18.0           # outer position between bi, bi+1
    phi0 = math.radians(th0)
    ur = (math.cos(phi0), math.sin(phi0), 0.0)
    ut = (-math.sin(phi0), math.cos(phi0), 0.0)
    n = e - s + 1
    zspan = 1.5 * (n - 1)
    zc = 0.5
    zstart = zc + direction * zspan / 2.0
    # choose rotational phase so the hydrophobic face points inwards (-ur)
    best, bestph = None, 0.0
    for ph_deg in range(0, 360, 5):
        ph = math.radians(ph_deg)
        tot = 0.0
        for m in range(n):
            ang = math.radians(100.0 * m) + ph
            tot += KD[SEQ[s + m - 1]] * (-math.cos(ang))
        if best is None or tot > best:
            best, bestph = tot, ph
    for m in range(n):
        r = s + m
        z = zstart - direction * 1.5 * m
        axis = (rad * ur[0], rad * ur[1], z)
        ang = math.radians(100.0 * m) + bestph
        d = tuple(math.cos(ang) * ur[i] + math.sin(ang) * ut[i] for i in range(3))
        coord[r] = tuple(axis[i] + 2.3 * d[i] for i in range(3))
        reach = 2.3 + 1.5 + REACH[SEQ[r - 1]]
        sc[r] = tuple(axis[i] + reach * d[i] for i in range(3))
        elem[r] = 'H%d_%d' % (slot, s)

# ------------------------------------------------------- loops / insertions
# Explicit way-points for the connections that are not already placed.
def pol(r, th_deg, z):
    th = math.radians(th_deg)
    return (r * math.cos(th), r * math.sin(th), z)


WAYPOINTS = {
    (11, 22): [pol(9, 10, 10.0), pol(13, 25, 12.5), pol(16, 20, 9.0)],   # b1->a1
    (40, 44): [pol(14, 10, -11.0), pol(10, 25, -10.0)],                  # a1->b2
    (51, 69): [pol(10, 60, 10.5), pol(16, 55, 11.0), pol(19, 45, 3.0),
               pol(17, 50, -5.0), pol(12, 62, -9.0)],                    # b2->b3
    (78, 80): [pol(10, 105, 9.0)],                                       # b3->a3
    (89, 89): [pol(10, 110, -10.0)],                                     # a3->b4
    (111, 114): [pol(12, 150, -10.5)],                                   # a4->b5
    (121, 132): [pol(9, 195, 9.5), pol(14, 205, 13.0), pol(18, 195, 10.0),
                 pol(16, 185, 7.0)],                                     # b5->a5
    (147, 149): [pol(12, 190, -10.5)],                                   # a5->b6
    (156, 173): [pol(9, 245, 9.5), pol(13, 258, 13.5), pol(16, 268, 16.0),
                 pol(14, 250, 15.0), pol(11, 235, 12.0), pol(10, 215, 9.5)],
    (195, 199): [pol(11, 225, -10.5), pol(10, 255, -10.0)],              # a6->b7
    (207, 210): [pol(10, 290, 9.5), pol(14, 262, 9.0)],                  # b7->a7a
    (224, 230): [pol(16, 250, -10.5), pol(20, 256, -11.5)],              # a7a->a7b
    (245, 247): [pol(22, 268, 12.5)],                                    # a7b->a7c
    (265, 269): [pol(18, 300, -10.0), pol(12, 312, -10.5)],              # a7c->b8
    (276, 281): [pol(9, 330, 9.5), pol(13, 345, 12.0), pol(16, 340, 9.5)],
    (298, 300): [pol(16, 320, -14.0)],
}


def interp(p, q, t):
    return tuple(p[i] + (q[i] - p[i]) * t for i in range(3))


for (a, b), wps in WAYPOINTS.items():
    prev = coord.get(a - 1)
    nxt = coord.get(b + 1)
    path = []
    if prev is not None:
        path.append(prev)
    path += wps
    if nxt is not None:
        path.append(nxt)
    n = b - a + 1
    # arc-length parameterisation of the poly-line, residues spread evenly
    segs = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
    lens = [math.dist(p, q) for p, q in segs]
    tot = sum(lens)
    for k in range(n):
        f = (k + 1) / (n + 1.0)
        target = f * tot
        acc = 0.0
        for (p, q), ln in zip(segs, lens):
            if acc + ln >= target or (p, q) == segs[-1]:
                t = (target - acc) / ln if ln > 0 else 0.0
                t = min(max(t, 0.0), 1.0)
                pt = interp(p, q, t)
                break
            acc += ln
        r = a + k
        coord[r] = pt
        # side chain points away from the barrel axis for loops
        rad = math.hypot(pt[0], pt[1]) or 1.0
        d = (pt[0] / rad, pt[1] / rad, 0.25)
        d = unit(d)
        reach = 1.5 + REACH[SEQ[r - 1]]
        sc[r] = tuple(pt[i] + reach * d[i] for i in range(3))
        elem[r] = 'L%d' % a

for r in range(1, 4):                       # N-terminal tail before beta1
    if r not in coord:
        p = coord[4]
        coord[r] = (p[0] - 1.0 * (4 - r), p[1], p[2] - 2.7 * (4 - r))
        sc[r] = coord[r]
        elem[r] = 'Lnt'

missing = [r for r in range(1, L + 1) if r not in coord]
assert not missing, missing

# ------------------------------------------------------------- confidences
def conf(i, j):
    ei, ej = elem[i], elem[j]
    si, sj = ei[0], ej[0]
    c = 1.0
    # pairs built from the regular barrel are the most reliable
    if si == 'E' and sj == 'E':
        a, b = int(ei[1]), int(ej[1])
        d = min(abs(a - b), 8 - abs(a - b))
        c = 1.00 if d == 1 else (0.80 if d == 2 else 0.55)
    elif si == 'E' and sj == 'H' or si == 'H' and sj == 'E':
        c = 0.86
    elif si == 'H' and sj == 'H':
        c = 0.70
    else:
        c = 0.46                                   # anything involving a loop
    # the three lid helices after beta7 are placed by guesswork
    spec = ('H7_231', 'H7_248')
    if ei in spec or ej in spec:
        c *= 0.62
    if ei.startswith('L156') or ej.startswith('L156'):
        c *= 0.85
    if ei.startswith('L51') or ej.startswith('L51'):
        c *= 0.85
    return c


# ------------------------------------------------------------------- score
pairs = []
CHG_POS, CHG_NEG = set('KR'), set('DE')
AROM = set('FWY')
for i in range(1, L + 1):
    ai = SEQ[i - 1]
    if ai == 'G':
        continue
    for j in range(i + 6, L + 1):
        aj = SEQ[j - 1]
        if aj == 'G':
            continue
        d = math.dist(sc[i], sc[j])
        if d > 9.0:
            continue
        base = 1.0 / (1.0 + math.exp((d - 6.0) / 1.1))
        s = base * WT[ai] * WT[aj] * conf(i, j)
        # chemistry bonuses
        if (ai in CHG_POS and aj in CHG_NEG) or (ai in CHG_NEG and aj in CHG_POS):
            s *= 1.22
        elif (ai in CHG_POS and aj in CHG_POS) or (ai in CHG_NEG and aj in CHG_NEG):
            s *= 0.80
        if ai in AROM and aj in AROM:
            s *= 1.15
        if ai in 'ILVFMWY' and aj in 'ILVFMWY':
            s *= 1.10
        # very long range contacts are the informative ones but also the ones
        # an idealised model gets right only if the fold is right: mild boost
        sep = j - i
        if sep >= 24:
            s *= 1.06
        elif sep < 10:
            s *= 0.93
        pairs.append((s, i, j))

pairs.sort(reverse=True)
sel = pairs[:NPAIRS]

with open(os.path.join(OUT, 'protein_025123_contacts.txt'), 'w') as fh:
    for rank, (s, i, j) in enumerate(sel):
        score = round(s / sel[0][0], 4)
        fh.write("%d %d %.4f\n" % (i, j, score))

# ------------------------------------------------------------- diagnostics
if __name__ == '__main__':
    import collections
    print("pairs written:", len(sel))
    seps = [j - i for _, i, j in sel]
    print("median |i-j| =", sorted(seps)[len(seps) // 2])
    print("frac |i-j|>=24:", round(sum(1 for x in seps if x >= 24) / len(seps), 3))
    cnt = collections.Counter()
    for _, i, j in sel:
        cnt[i] += 1
        cnt[j] += 1
    print("residues covered:", len(cnt))
    print("top 25:")
    for s, i, j in sel[:25]:
        print("  %3d %s - %3d %s  %s/%s" % (i, SEQ[i-1], j, SEQ[j-1], elem[i], elem[j]))
