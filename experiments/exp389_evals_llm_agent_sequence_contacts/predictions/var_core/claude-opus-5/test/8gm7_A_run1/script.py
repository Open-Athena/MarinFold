#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_bc2093 (170 aa) from sequence alone.

Strategy
--------
1. Assign secondary structure by hand from hydrophobicity periodicity,
   beta-turn signatures (DG, NG, GKG, DEPG, PP) and helix signatures
   (charged i,i+3/i+4 amphipathic stretches).
2. The sequence contains an internal structural repeat: two 4-5 stranded
   antiparallel beta meanders, each followed by an amphipathic helix.
   Model = pseudo-two-fold beta sandwich, sheet A (N-repeat) stacked on
   sheet B (C-repeat), helices on the two outer faces.
3. Build an explicit, crude 3-D model (idealised strands / helices /
   interpolated loops), place one pseudo side-chain centroid per residue,
   and score every |i-j|>=6 pair by centroid distance, modulated by
   residue-type contact propensity, secondary-structure confidence,
   explicit beta-ladder bonuses and charge complementarity.
4. Scores are heuristic ranks, NOT probabilities.
"""

import math

SEQ = ("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKY"
       "PENCVVKELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVK"
       "LKRNEPCLTREEFLKKVEECRK")
L = len(SEQ)
assert L == 170
NPAIR = 323


def aa(i):            # 1-based
    return SEQ[i - 1]


# ----------------------------------------------------------------- residue data
SIZE = dict(G=0.0, A=1.3, S=1.6, C=2.0, T=1.8, P=1.4, V=2.0, D=2.1, N=2.2,
            I=2.5, L=2.5, M=2.9, E=2.9, Q=2.9, K=3.4, R=3.7, H=2.8, F=3.0,
            Y=3.3, W=3.6)
# how readily the side chain makes a side-chain contact at all
PROP = dict(G=0.10, A=0.45, S=0.50, T=0.60, P=0.50, C=0.95, V=0.90, D=0.80,
            N=0.80, E=1.00, Q=1.00, H=1.00, I=1.05, L=1.05, K=0.95, M=1.05,
            F=1.15, R=1.05, W=1.20, Y=1.15)
HYD = dict(A=0.6, C=0.8, D=-1.0, E=-1.0, F=1.3, G=0.0, H=0.1, I=1.3, K=-1.0,
           L=1.3, M=1.0, N=-0.6, P=-0.2, Q=-0.7, R=-1.0, S=-0.2, T=0.1,
           V=1.1, W=1.2, Y=0.8)
POS = set("KR")
NEG = set("DE")

# ------------------------------------------------------- secondary structure
# strands of sheet A (N-terminal repeat), sheet B (C-terminal repeat)
# (name, first, last)
STRANDS_A = [("sA1", 11, 16), ("sA2", 20, 26), ("sA3", 29, 35), ("sA4", 37, 43)]
STRAND_E = ("sE", 77, 83)          # edge strand contributed by the linker
STRANDS_B = [("sB1", 99, 105), ("sB2", 109, 116), ("sB3", 120, 127),
             ("sB4", 132, 137), ("sB5", 141, 149)]
HELICES = [("H1", 49, 60), ("H2", 63, 73), ("H3", 156, 169)]

SSE = {}
for n, a_, b_ in STRANDS_A + [STRAND_E] + STRANDS_B:
    for i in range(a_, b_ + 1):
        SSE[i] = ("E", n)
for n, a_, b_ in HELICES:
    for i in range(a_, b_ + 1):
        SSE[i] = ("H", n)

# ----------------------------------------------------------------- geometry
RISE = 3.3        # per residue along a strand
DSTR = 4.8        # inter-strand spacing
ZA, ZB = 5.0, -5.0

coord = {}        # CA
normal = {}       # unit vector along which the side chain points

def put_strand(name, lo, hi, xfun, y, z, face_up_pred):
    """place an idealised strand in a sheet plane (strand axis = x)."""
    for i in range(lo, hi + 1):
        coord[i] = (xfun(i), y, z)
        normal[i] = (0.0, 0.0, 1.0) if face_up_pred(i) else (0.0, 0.0, -1.0)


# ---- sheet A : plane z=+5.  face X (-z) is the sandwich core face,
#                             face Y (+z) carries helices H1/H2.
put_strand("sA1", 11, 16, lambda i: RISE * (i - 11), 0.0, ZA, lambda i: i % 2 == 0)
put_strand("sA2", 20, 26, lambda i: RISE * (24 - i), DSTR, ZA, lambda i: i % 2 == 1)
put_strand("sA3", 29, 35, lambda i: RISE * (i - 31), 2 * DSTR, ZA, lambda i: i % 2 == 0)
put_strand("sA4", 37, 43, lambda i: RISE * (40 - i), 3 * DSTR, ZA, lambda i: i % 2 == 1)
# linker edge strand, parallel to sA1, on the far edge of sheet A
put_strand("sE", 77, 83, lambda i: RISE * (i - 79), -DSTR, ZA, lambda i: i % 2 == 0)

# ---- sheet B : plane z=-5, translated (-5,-1) relative to sheet A.
#                face P (+z) is the sandwich core face, face Q (-z) carries H3.
DX, DY = -5.0, -1.0
put_strand("sB1", 99, 105, lambda i: RISE * (i - 99) + DX, 0.0 + DY, ZB, lambda i: i % 2 == 1)
put_strand("sB2", 109, 116, lambda i: RISE * (115 - i) + DX, DSTR + DY, ZB, lambda i: i % 2 == 1)
put_strand("sB3", 120, 127, lambda i: RISE * (i - 121) + DX, 2 * DSTR + DY, ZB, lambda i: i % 2 == 1)
put_strand("sB4", 132, 137, lambda i: RISE * (138 - i) + DX, 3 * DSTR + DY, ZB, lambda i: i % 2 == 0)
put_strand("sB5", 141, 149, lambda i: RISE * (i - 140) + DX, 4 * DSTR + DY, ZB, lambda i: i % 2 == 0)
# note: for sheet B, "face_up_pred True" => +z => core face P


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def norm(a):
    return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)


def unit(a):
    n = norm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def put_helix(lo, hi, p0, p1, inward):
    """ideal alpha helix; phase chosen so hydrophobics point 'inward'."""
    axis = unit(sub(p1, p0))
    e1 = sub(inward, mul(axis, dot(inward, axis)))
    e1 = unit(e1)
    e2 = cross(axis, e1)
    n = hi - lo
    best, bphi = None, 0.0
    for k in range(72):
        phi0 = k * 5.0 * math.pi / 180.0
        s = 0.0
        for i in range(lo, hi + 1):
            phi = phi0 + math.radians(100.0) * (i - lo)
            s += HYD[aa(i)] * math.cos(phi)
        if best is None or s > best:
            best, bphi = s, phi0
    for i in range(lo, hi + 1):
        t = (i - lo) / float(n)
        c = add(p0, mul(sub(p1, p0), t))
        phi = bphi + math.radians(100.0) * (i - lo)
        rad = add(mul(e1, math.cos(phi)), mul(e2, math.sin(phi)))
        coord[i] = add(c, mul(rad, 2.3))
        normal[i] = rad


put_helix(49, 60, (-7.0, 13.0, 12.5), (9.0, 9.0, 12.5), (0, 0, -1))
put_helix(63, 73, (10.0, 3.0, 12.8), (-5.0, 0.5, 12.8), (0, 0, -1))
put_helix(156, 169, (24.0, 16.0, -12.5), (6.0, 6.0, -12.5), (0, 0, 1))

# ---- loops: piecewise-linear interpolation, pushed slightly outward
LOOP_PATHS = {
    (1, 10): [(-24.0, -12.0, 9.0), (-14.0, -4.0, 7.0), (-4.0, 0.0, 6.0)],        # N-tail -> 11
    (17, 19): [(17.0, 2.4, 6.0)],
    (27, 28): [(-9.0, 7.2, 6.0)],
    (35, 36): [(15.0, 12.0, 6.0)],                            # 35 is in sA3
    (44, 48): [(-14.0, 16.0, 10.0)],
    (61, 62): [(11.5, 6.0, 12.7)],
    (74, 76): [(-9.0, -2.0, 10.0)],
    (84, 98): [(17.0, -10.0, 1.0), (10.0, -12.0, -7.0), (0.0, -8.0, -8.0)],
    (106, 108): [(18.0, 1.4, -6.5)],
    (117, 119): [(-9.5, 6.9, -6.5)],
    (128, 131): [(17.0, 11.9, -6.5)],
    (138, 140): [(-4.0, 16.8, -6.5)],
    (150, 155): [(29.0, 21.0, -10.5)],
    (170, 170): [(3.0, 3.0, -15.0)],
}


def place_loops():
    for (lo, hi), ctrl in LOOP_PATHS.items():
        pre = coord.get(lo - 1)
        post = coord.get(hi + 1)
        pts = []
        if pre is not None:
            pts.append(pre)
        pts += [tuple(c) for c in ctrl]
        if post is not None:
            pts.append(post)
        nres = hi - lo + 1
        # arc-length parameterisation
        segs = [norm(sub(pts[k + 1], pts[k])) for k in range(len(pts) - 1)]
        tot = sum(segs)
        for idx, i in enumerate(range(lo, hi + 1)):
            if i in coord:
                continue
            f = (idx + 1) / float(nres + 1)
            d = f * tot
            k = 0
            while k < len(segs) - 1 and d > segs[k]:
                d -= segs[k]
                k += 1
            t = d / segs[k] if segs[k] > 1e-6 else 0.0
            coord[i] = add(pts[k], mul(sub(pts[k + 1], pts[k]), t))
            # outward normal: away from the protein centroid
            normal[i] = None  # fixed later


place_loops()
cen_all = [coord[i] for i in range(1, L + 1)]
ctr = (sum(p[0] for p in cen_all) / L, sum(p[1] for p in cen_all) / L,
       sum(p[2] for p in cen_all) / L)
for i in range(1, L + 1):
    if normal.get(i) is None:
        v = sub(coord[i], ctr)
        normal[i] = unit(v) if norm(v) > 1e-6 else (0.0, 0.0, 1.0)

# pseudo side-chain centroid
sc = {}
for i in range(1, L + 1):
    sc[i] = add(coord[i], mul(normal[i], SIZE[aa(i)]))

# ------------------------------------------------- explicit beta ladder pairs
LADDERS = []


def ladder(lo1, hi1, lo2, hi2, s):
    """antiparallel ladder: i + j = s"""
    out = []
    for i in range(lo1, hi1 + 1):
        j = s - i
        if lo2 <= j <= hi2:
            out.append((min(i, j), max(i, j)))
    return out


LADDERS += ladder(11, 16, 20, 26, 35)     # sA1/sA2
LADDERS += ladder(20, 26, 29, 35, 55)     # sA2/sA3
LADDERS += ladder(29, 35, 37, 43, 71)     # sA3/sA4
LADDERS += ladder(99, 105, 109, 116, 214)  # sB1/sB2
LADDERS += ladder(109, 116, 120, 127, 236)  # sB2/sB3
LADDERS += ladder(120, 127, 132, 137, 259)  # sB3/sB4
LADDERS += ladder(132, 137, 141, 149, 278)  # sB4/sB5
LADDERS += [(11, 79), (12, 80), (13, 81), (14, 82), (15, 83)]  # sA1/sE parallel
LADDER = {p for p in LADDERS if p[1] - p[0] >= 6}

# pseudo-symmetric core pairs across the sandwich (sheet A face X / sheet B face P)
CORE = {(11, 99), (13, 101), (13, 103), (20, 109), (22, 111), (24, 113),
        (22, 113), (31, 123), (33, 125), (31, 125), (38, 134), (40, 136),
        (24, 115), (29, 121), (42, 136), (15, 103)}

# --------------------------------------------------------------- scoring
rows = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = norm(sub(sc[i], sc[j]))
        if d > 11.0:
            continue
        s = 1.0 / (1.0 + math.exp((d - 6.2) / 1.1))
        s *= PROP[aa(i)] * PROP[aa(j)]
        ssi = SSE.get(i, ("L",))[0]
        ssj = SSE.get(j, ("L",))[0]
        nl = (ssi == "L") + (ssj == "L")
        s *= (1.0, 0.55, 0.30)[nl]
        p = (i, j)
        if p in LADDER:
            s *= 1.70
        if p in CORE:
            s *= 1.55
        ci, cj = aa(i), aa(j)
        if (ci in POS and cj in NEG) or (ci in NEG and cj in POS):
            s *= 1.22
        elif (ci in POS and cj in POS) or (ci in NEG and cj in NEG):
            s *= 0.82
        # long-range contacts are the majority of true contacts
        sep = j - i
        if sep >= 24:
            s *= 1.20
        elif sep < 10:
            s *= 0.92
        rows.append((s, i, j, d))

rows.sort(key=lambda r: -r[0])
out = rows[:NPAIR]

import os
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "protein_bc2093_contacts.txt"), "w") as fh:
    for k, (s, i, j, d) in enumerate(out):
        fh.write("%d %d %.4f\n" % (i, j, s))

# ---- report
sep24 = sum(1 for s, i, j, d in out if j - i >= 24)
print("pairs written:", len(out))
print("fraction |i-j|>=24:", round(sep24 / float(len(out)), 3))
print("top 30:")
for s, i, j, d in out[:30]:
    print("  %3d %-1s %3d %-1s  score %.3f  d %.1f" % (i, aa(i), j, aa(j), s, d))
