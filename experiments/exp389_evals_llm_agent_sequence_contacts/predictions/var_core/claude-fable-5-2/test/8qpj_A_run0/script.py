#!/usr/bin/env python3
"""Contact prediction for protein_025123 from sequence only.

Assumed fold: (beta/alpha)8 TIM barrel (MTHFR / MetF-like), recalled from memory of
the family; no database or prediction tool is used.  A coarse ideal barrel
(n=8 strands, shear 8) plus an outer ring of helices is built, strand registers
and helix phases are treated as uncertain (small weighted ensemble), and
pairs are ranked by an ensemble-averaged, size-weighted proximity score.
Scores are heuristic ranks, not probabilities.
"""
import math, itertools, os
from collections import defaultdict

SEQ = ("MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDRPIPMKPKMDVLDFWTIIRPELPGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGVPRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQGRFEFKCERGATYGMTQLLYSDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRLAGLEPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG")
L = len(SEQ)
NPAIRS = 570
aa = lambda i: SEQ[i - 1]

# side-chain reach (CA -> centroid, A) and propensity to form side-chain contacts
REACH = dict(G=0.0, A=1.5, S=1.9, C=2.1, T=1.9, V=2.0, P=1.9, D=2.5, N=2.5, I=2.6, L=2.6,
             E=3.1, Q=3.1, M=3.0, H=3.1, F=3.4, Y=3.8, W=3.9, K=3.5, R=4.1)
SIZEW = dict(G=0.0, A=0.5, S=0.55, T=0.7, C=0.8, P=0.6, V=0.9, D=0.7, N=0.7, I=1, L=1, M=1,
             F=1, Y=1, W=1, K=0.9, R=1, E=0.95, Q=1, H=1)
HYD = dict(I=1, L=1, F=1, V=0.9, M=0.8, W=0.8, C=0.7, A=0.4, Y=0.4, G=0.1, T=0.0, S=-0.1,
           P=-0.2, H=-0.2, N=-0.6, Q=-0.6, D=-0.9, E=-0.8, K=-1.0, R=-0.8)

# ---------------- barrel geometry ----------------
A_RISE, B_SEP = 3.3, 4.8
ALPHA = math.atan(A_RISE / B_SEP)          # strand tilt for n = S = 8
W = B_SEP / math.cos(ALPHA)                # strand spacing along circumference
R = 8 * W / (2 * math.pi)                  # barrel radius (CA)
RH = 16.5                                  # radius of helix axes
DZ = A_RISE * math.cos(ALPHA)

# strands: k, (first,last) residue considered, {level-0 residue: weight}
# side chain points into the barrel when (level + k) is even.
STRANDS = [
    (0, (3, 13),    {9: 0.6, 7: 0.2, 11: 0.2}),
    (1, (43, 52),   {48: 0.6, 46: 0.2, 50: 0.2}),
    (2, (83, 93),   {88: 0.55, 90: 0.2, 86: 0.1, 87: 0.05, 89: 0.1}),
    (3, (112, 121), {117: 0.6, 115: 0.15, 119: 0.25}),
    (4, (147, 156), {152: 0.3, 153: 0.3, 150: 0.08, 154: 0.12, 151: 0.1, 155: 0.1}),
    (5, (171, 181), {176: 0.45, 178: 0.35, 174: 0.2}),
    (6, (199, 210), {206: 0.45, 204: 0.35, 208: 0.2}),
    (7, (268, 279), {274: 0.5, 272: 0.2, 276: 0.3}),
]
# helices: index j (packs outside between strand j and j+1), (first,last), z of last residue
HELICES = [
    (0, (22, 40), -12.0),
    (1, (66, 79), -12.0),
    (2, (97, 110), -12.0),
    (3, (135, 146), -12.0),
    (4, (159, 169), -12.0),
    (5, (182, 195), -12.0),
    (6, (246, 266), -12.0),
    (7, (282, 296), -10.0),
]
PHI_VARS = [(-25, 0.25), (0, 0.5), (25, 0.25)]
Z_VARS = [(-2.5, 0.25), (0.0, 0.5), (2.5, 0.25)]


def strand_coords(k, rng, t):
    """return {res: (cb, centroid, weight)} for strand k with level-0 residue t"""
    out = {}
    for r in range(rng[0], rng[1] + 1):
        lev = r - t
        u = k * W + lev * A_RISE * math.sin(ALPHA)
        th = u / R
        z = lev * DZ
        inward = ((lev + k) % 2 == 0)
        sgn = -1.0 if inward else 1.0
        rcb = R + sgn * 1.4
        rcen = R + sgn * max(REACH[aa(r)], 0.5)
        if inward:
            rcen = max(rcen, 3.3)
        cb = (rcb * math.cos(th), rcb * math.sin(th), z)
        cen = (rcen * math.cos(th), rcen * math.sin(th), z)
        w = 1.0
        if lev < -4:
            w = 0.5 ** (-4 - lev)
        if lev > 3:
            w = 0.5 ** (lev - 3)
        out[r] = (cb, cen, w)
    return out


def helix_phase(rng):
    sx = sy = 0.0
    for r in range(rng[0], rng[1] + 1):
        a = math.radians(100.0 * (r - rng[1]))
        sx += HYD[aa(r)] * math.cos(a)
        sy += HYD[aa(r)] * math.sin(a)
    return -math.atan2(sy, sx)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def helix_coords(j, rng, zend, dphi, dzs):
    phi0 = helix_phase(rng) + math.radians(dphi)
    out = {}
    n = rng[1] - rng[0] + 1
    for r in range(rng[0], rng[1] + 1):
        z = zend + dzs + (rng[1] - r) * 1.5 * math.cos(ALPHA)
        th = ((j + 0.37) * W / R) + z * math.tan(ALPHA) / RH
        er = (math.cos(th), math.sin(th), 0.0)
        et = (-math.sin(th), math.cos(th), 0.0)
        d = (-(math.sin(ALPHA) * et[0]), -(math.sin(ALPHA) * et[1]), -math.cos(ALPHA))
        xh = (-er[0], -er[1], -er[2])
        yh = cross(d, xh)
        phi = phi0 + math.radians(100.0 * (r - rng[1]))
        rad = tuple(math.cos(phi) * xh[i] + math.sin(phi) * yh[i] for i in range(3))
        ax = (RH * er[0], RH * er[1], z)
        cb = tuple(ax[i] + 3.2 * rad[i] for i in range(3))
        cen = tuple(ax[i] + (2.3 + REACH[aa(r)]) * rad[i] for i in range(3))
        pos = r - rng[0]
        w = 1.0 if 0 < pos < n - 1 else 0.7
        out[r] = (cb, cen, w)
    return out


def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def pcontact(x, y):
    dcb = dist(x[0], y[0])
    dcen = dist(x[1], y[1])
    deff = 0.5 * (dcb + dcen)
    if dcb > 9.5:
        return 0.0
    return x[2] * y[2] / (1.0 + math.exp((deff - 6.3) / 0.9))


# enumerate element variants
elements = []   # (name, kind, idx, [(prob, coords)])
for k, rng, tdict in STRANDS:
    elements.append(("S%d" % k, "S", k, [(p, strand_coords(k, rng, t)) for t, p in tdict.items()]))
for j, rng, zend in HELICES:
    var = []
    for (dphi, p1), (dzs, p2) in itertools.product(PHI_VARS, Z_VARS):
        var.append((p1 * p2, helix_coords(j, rng, zend, dphi, dzs)))
    elements.append(("H%d" % j, "H", j, var))

CAT_W = {"SS": 1.0, "SH": 0.8, "HH": 0.55}
scores = defaultdict(float)
for (n1, k1, i1, v1), (n2, k2, i2, v2) in itertools.combinations(elements, 2):
    cat = "".join(sorted(k1 + k2, reverse=True))
    cat = {"SS": "SS", "SH": "SH", "HS": "SH", "HH": "HH"}[cat]
    # skip element pairs that cannot be close: ring separation > 2 (except strands: whole barrel)
    dk = min((i1 - i2) % 8, (i2 - i1) % 8)
    if cat != "SS" and dk > 2:
        continue
    for p1, c1 in v1:
        for p2, c2 in v2:
            for r1, x in c1.items():
                for r2, y in c2.items():
                    if abs(r1 - r2) < 6:
                        continue
                    pc = pcontact(x, y)
                    if pc < 1e-4:
                        continue
                    a, b = min(r1, r2), max(r1, r2)
                    scores[(a, b)] += p1 * p2 * pc * CAT_W[cat]

# residue-type weighting
for (a, b) in list(scores):
    scores[(a, b)] *= math.sqrt(SIZEW[aa(a)] * SIZEW[aa(b)])

# ---------------- extras outside the barrel model (low confidence) ----------------
def add(i, j, s):
    if j - i >= 6 and SIZEW[aa(i)] > 0 and SIZEW[aa(j)] > 0:
        scores[(i, j)] = max(scores[(i, j)], s * math.sqrt(SIZEW[aa(i)] * SIZEW[aa(j)]))

# inserted helical hairpin after strand 7: a7a (211-223) / a7b (228-242) / a7c (246-266)
for i, j, s in [(222, 230, .20), (221, 230, .16), (218, 233, .14), (218, 237, .20), (221, 237, .16),
                (217, 237, .14), (215, 237, .14), (215, 240, .18), (214, 241, .12), (211, 240, .14),
                (218, 234, .12), (222, 233, .12), (211, 243, .12), (215, 241, .14), (220, 230, .12),
                # a7b - a7c
                (240, 251, .18), (237, 252, .16), (237, 255, .18), (236, 255, .18), (240, 252, .14),
                (233, 258, .14), (236, 259, .14), (233, 256, .12), (230, 259, .12), (243, 251, .14),
                (229, 260, .10), (236, 252, .12), (240, 255, .14),
                # a7a against a7c / a6 (very speculative)
                (217, 256, .10), (221, 256, .10), (220, 260, .10), (217, 260, .09), (213, 263, .08),
                (187, 217, .08), (191, 221, .08), (188, 220, .08),
                # barrel-top active-site residues from neighbouring strand ends / loops
                (9, 120, .10), (47, 90, .12), (9, 177, .12), (47, 177, .10), (90, 177, .10),
                (120, 177, .10), (177, 273, .12), (9, 90, .12), (47, 273, .10), (12, 51, .12),
                (51, 92, .10), (155, 180, .10), (180, 209, .12), (209, 278, .10), (12, 278, .10)]:
    add(i, j, s)

ranked = sorted(scores.items(), key=lambda kv: -kv[1])
ranked = [(p, s) for p, s in ranked if s > 0]
# pad if necessary with generic strand(i)/helix pairs (should not be needed)
assert len(ranked) >= NPAIRS, len(ranked)
ranked = ranked[:NPAIRS]
top = ranked[0][1]
outdir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(outdir, "protein_025123_contacts.txt"), "w") as f:
    for (a, b), s in ranked:
        f.write("%d %d %.4f\n" % (a, b, min(0.99, s / top * 0.95)))
print("wrote", len(ranked), "pairs")
