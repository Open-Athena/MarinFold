#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_542cc3 (62 aa), sequence only.

    NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK

Approach
--------
1.  Secondary structure from periodicity / turn signals (Gly, Pro, Asn-Gly):
        beta A  1-5    (N V S G V)
        turn    6-7    (Q G)
        beta B  8-12   (F L F H T)
        loop    13-17  (D G K E S)
        beta C  18-24  (Y G Y R A F I)
        turn    25-26  (N G)
        beta D  27-37  (V E I G I K D I E T V)   long, bulge at G30
        turn    38-39  (Q G)
        beta E  40-44  (F Q Q I I)
        turn    45-46  (P S)
        beta F  47-51  (I N I S H)
        alpha   53-62  (D V E A I R K A M K)
2.  Burial: inside/outside faces are fixed by the hairpin registers; the
    assignment that buries F8 F10 Y18 Y20 A22 I24 V27 I29 I31 V37 F40 I44
    I47 I49 is the one adopted.
3.  Topology: up-and-down 6-stranded antiparallel beta meander closing into
    a small barrel (A-B-C-D-E-F-A), C-terminal amphipathic helix capping the
    open (low) end of the barrel with V54/I57/A60/M61 against the core.
4.  An idealised coordinate model (cylindrical barrel, shear ~4, plus a helix
    laid across the bottom) is built and pseudo side-chain centroids are
    placed; pairs are ranked by a distance score weighted by per-residue
    side-chain contact propensity.  Scores are heuristic ranks, not
    probabilities.
"""

import math

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ)
NPAIRS = 118
OUT = "protein_542cc3_contacts.txt"

# ---------------------------------------------------------------- propensity
# heuristic per-residue side-chain contact propensity (large/charged high,
# Gly ~ none, Ala/Ser/Thr low)
PROP = dict(G=0.05, A=0.40, S=0.35, T=0.45, P=0.40, C=0.85, N=0.55, D=0.60,
            Q=0.85, E=0.85, H=0.85, K=0.80, R=0.90, M=1.00, I=1.05, L=1.00,
            V=0.90, F=1.10, Y=1.10, W=1.20)
# side-chain reach (A) used for the pseudo-centroid offset
REACH = dict(G=0.0, A=0.8, S=1.1, T=1.3, P=1.2, C=1.5, N=1.9, D=1.8, Q=2.6,
             E=2.5, H=2.6, K=3.2, R=3.6, M=2.9, I=2.1, L=2.3, V=1.6, F=2.9,
             Y=3.3, W=3.5)

def aa(i):
    return SEQ[i - 1]

# ------------------------------------------------------------------ topology
# strand: (first, last, barrel index k, ladder-level function, inside parity)
# ladder level l(res) comes from the hairpin registers:
#   A-B   i+j = 13     B-C  i+j = 30     C-D  i+j = 51
#   D-E   i+j = 77     E-F  i+j = 91     F-A  i+j = 52 (shear 4)
STRANDS = [
    ("A", 1, 5,  0, lambda r: r - 0.0,      1),   # inside = odd
    ("B", 8, 12, 1, lambda r: 13 - r,       0),   # inside = even
    ("C", 18, 24, 2, lambda r: r - 17.0,    0),
    ("D", 27, 37, 3, lambda r: 34 - r,      1),
    ("E", 40, 44, 4, lambda r: r - 43.0,    0),
    ("F", 47, 51, 5, lambda r: 48 - r,      1),
]
HELIX = (53, 62)

R_BARREL = 5.0          # barrel radius (A)
DZ_LADDER = 2.95        # rise per ladder level along the barrel axis
DZ_STRAND = 2.36        # axial shift per strand going round (shear)
DTHETA = 2 * math.pi / 6

def vadd(a, b):  return tuple(x + y for x, y in zip(a, b))
def vsub(a, b):  return tuple(x - y for x, y in zip(a, b))
def vmul(a, s):  return tuple(x * s for x in a)
def vnorm(a):
    n = math.sqrt(sum(x * x for x in a)) or 1.0
    return vmul(a, 1.0 / n)
def vcross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

CA = {}     # backbone position
SC = {}     # pseudo side-chain centroid
FACE = {}   # 'in' / 'out' / 'helix' / 'loop'

# ---- strands on the barrel surface
for name, i0, i1, k, lev, inpar in STRANDS:
    th = k * DTHETA
    for r in range(i0, i1 + 1):
        l = lev(r)
        z = DZ_LADDER * l + DZ_STRAND * k
        CA[r] = (R_BARREL * math.cos(th), R_BARREL * math.sin(th), z)
        inside = (r % 2) == inpar
        FACE[r] = "in" if inside else "out"
        rad = R_BARREL - REACH[aa(r)] if inside else R_BARREL + REACH[aa(r)]
        SC[r] = (rad * math.cos(th), rad * math.sin(th), z)

# ---- helix: laid across the low (open) end of the barrel, running from
#      under strand F/A towards under strand D/E, hydrophobic face up/in.
P0 = (4.5, -4.5, 0.5)
P1 = (-7.5, 1.5, -7.0)
axis = vnorm(vsub(P1, P0))
core_dir = vnorm(vsub((0.0, 0.0, 6.0), (0.5 * (P0[0] + P1[0]),
                                        0.5 * (P0[1] + P1[1]),
                                        0.5 * (P0[2] + P1[2]))))
core_dir = vnorm(vsub(core_dir, vmul(axis, sum(a*b for a, b in zip(core_dir, axis)))))
side_dir = vnorm(vcross(axis, core_dir))
h0, h1 = HELIX
for r in range(h0, h1 + 1):
    t = (r - h0) / float(h1 - h0)
    base = vadd(P0, vmul(vsub(P1, P0), t))
    phi = math.radians(100.0 * (r - 54))     # V54 points at the core
    u = vadd(vmul(core_dir, math.cos(phi)), vmul(side_dir, math.sin(phi)))
    CA[r] = vadd(base, vmul(u, 2.3))
    SC[r] = vadd(base, vmul(u, 2.3 + REACH[aa(r)]))
    FACE[r] = "helix"

# ---- loops / turns: interpolate between flanking anchors, pushed outward
anchors = sorted(CA)
for r in range(1, L + 1):
    if r in CA:
        continue
    lo = max(a for a in anchors if a < r) if any(a < r for a in anchors) else None
    hi = min(a for a in anchors if a > r) if any(a > r for a in anchors) else None
    if lo is None:
        CA[r] = CA[hi]
    elif hi is None:
        CA[r] = CA[lo]
    else:
        t = (r - lo) / float(hi - lo)
        p = vadd(CA[lo], vmul(vsub(CA[hi], CA[lo]), t))
        # turns bulge away from the barrel axis
        out = vnorm((p[0], p[1], 0.0))
        bulge = 3.0 * math.sin(math.pi * t)
        CA[r] = vadd(p, vmul(out, bulge))
    o = vnorm((CA[r][0], CA[r][1], 0.0))
    SC[r] = vadd(CA[r], vmul(o, REACH[aa(r)]))
    FACE[r] = "loop"

# -------------------------------------------------------------- scoring
def pair_score(i, j):
    d = dist(SC[i], SC[j])
    dcb = dist(CA[i], CA[j])
    p = math.sqrt(PROP[aa(i)] * PROP[aa(j)])
    if PROP[aa(i)] < 0.1 or PROP[aa(j)] < 0.1:      # glycine
        return 0.0
    # distance term
    s = 1.0 / (1.0 + math.exp((d - 6.5) / 1.3))
    s *= 1.0 / (1.0 + math.exp((dcb - 10.0) / 1.6))
    s *= p ** 1.4
    fi, fj = FACE[i], FACE[j]
    # cross-strand ladder partners (same register sum) are the safest bets
    for S in (13, 30, 51, 77, 91, 52):
        if i + j == S and fi in ("in", "out") and fj in ("in", "out"):
            s *= 1.9 if fi == "in" == fj else 1.35
    if fi == "in" and fj == "in":
        s *= 1.25
    if "loop" in (fi, fj):
        s *= 0.55
    if fi == "helix" or fj == "helix":
        s *= 1.1
    # most real side-chain contacts in a domain this size are |i-j| >= 24,
    # so sequence-distant pairs are up-weighted
    sep = abs(i - j)
    if sep >= 24:
        s *= 1.55
    elif sep >= 15:
        s *= 1.15
    return s

cands = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        s = pair_score(i, j)
        if s > 0:
            cands.append((s, i, j))
cands.sort(reverse=True)

# manual confidence boosts for pairs the analysis singles out as the core
BOOST = {(10, 20): 1.35, (8, 22): 1.3, (20, 31): 1.3, (22, 29): 1.25,
         (42, 49): 1.2, (40, 51): 1.2, (33, 44): 1.1, (34, 43): 1.25,
         (5, 47): 1.3, (3, 49): 1.1, (1, 51): 1.05, (40, 57): 1.2,
         (43, 57): 1.2, (37, 61): 1.1, (18, 47): 1.15, (12, 44): 1.1,
         (5, 29): 1.15, (49, 57): 1.1, (44, 54): 1.25, (2, 11): 1.1,
         (3, 10): 1.0, (34, 61): 1.2, (36, 61): 1.05, (23, 54): 0.9,
         (8, 47): 1.3, (10, 49): 1.3, (43, 54): 1.2, (47, 54): 1.2,
         (5, 31): 1.2, (3, 33): 1.1, (34, 57): 1.15, (31, 44): 1.15,
         (20, 44): 1.1, (18, 42): 1.05, (12, 18): 0.85, (3, 49): 0.9,
         (1, 51): 0.9}
cands = [(s * BOOST.get((i, j), 1.0), i, j) for s, i, j in cands]
cands.sort(reverse=True)

# A few pairs the idealised geometry cannot place but the burial analysis
# demands: the outward-facing hydrophobics of strands D/E (I34, I43, I44) and
# the start of strand F can only be buried by the C-terminal helix; plus two
# surface salt bridges.  Scores are hand-set so they land mid-list.
INJECT = {(43, 57): 0.300, (44, 54): 0.225, (47, 54): 0.215, (43, 54): 0.200,
          (34, 61): 0.190, (34, 57): 0.160, (5, 29): 0.150, (3, 31): 0.130,
          (21, 28): 0.120, (43, 61): 0.110, (13, 21): 0.070}
smax0 = cands[0][0]
cands = [(max(sc, INJECT[(i, j)] * smax0), i, j) if (i, j) in INJECT
         else (sc, i, j) for sc, i, j in cands]
for (i, j), v in INJECT.items():
    if not any(a == i and b == j for _, a, b in cands):
        cands.append((v * smax0, i, j))
cands.sort(reverse=True)

sel = cands[:NPAIRS]
smax = sel[0][0]
with open(OUT, "w") as fh:
    for s, i, j in sel:
        fh.write("%d %d %.3f\n" % (i, j, round(s / smax, 3)))

print("wrote %d pairs to %s" % (len(sel), OUT))
for s, i, j in sel[:25]:
    print("%3d %3d  %s%s  %.3f  |i-j|=%d" % (i, j, aa(i), aa(j), s / smax, j - i))
