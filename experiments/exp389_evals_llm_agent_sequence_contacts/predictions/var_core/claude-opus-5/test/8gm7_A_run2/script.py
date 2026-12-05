#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_bc2093 (170 aa) from sequence alone.

Strategy
--------
1. Secondary structure assigned by hand from the sequence: periodicity of the
   Kyte-Doolittle profile (period-2 "beta moment" vs period-3.6 "helix moment"),
   position of Pro / Gly / Asn-Gly turn signals, and charge density.
2. A crude but internally consistent 3-D cartoon is built:
      - two antiparallel beta-meanders (one per half of the chain) stacked into
        a beta-sandwich,
      - the two N-terminal-half helices packed on the outer face of sheet I,
      - the C-terminal helix packed on the outer face of sheet II.
   Loops are interpolated between the anchored elements.
3. Each residue gets a pseudo side-chain centroid (CA + reach * side-chain
   direction).  Pairs with |i-j| >= 6 whose centroids are close are emitted,
   ranked by a heuristic score (closeness + side-chain size/propensity +
   bonuses for cross-strand ladder pairs, penalties for loop residues).
The scores are heuristic ranks, NOT calibrated probabilities.
"""

import math
import os

SEQ = ("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKY"
       "PENCVVKELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVK"
       "LKRNEPCLTREEFLKKVEECRK")
L = len(SEQ)
assert L == 170
NPAIRS = 323
OUTDIR = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------
# residue properties
# --------------------------------------------------------------------------
# approximate CA -> side-chain-centroid distance (A)
REACH = dict(G=0.0, A=1.5, S=1.9, C=2.1, T=1.9, V=2.0, P=1.9, L=2.6, I=2.3,
             N=2.5, D=2.5, Q=3.1, E=3.1, M=3.0, K=3.5, R=4.0, H=3.2, F=3.4,
             Y=3.8, W=4.1)
# relative propensity to be seen in a side-chain contact
PROP = dict(G=0.05, A=0.45, S=0.55, T=0.60, P=0.50, C=0.90, V=0.95, N=0.80,
            D=0.85, Q=0.95, E=1.00, M=1.10, L=1.15, I=1.10, K=1.05, R=1.10,
            H=1.00, F=1.15, Y=1.15, W=1.20)
HYD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
           H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
           T=-0.7, W=-0.9, Y=-1.3, V=4.2)

aa = lambda i: SEQ[i - 1]


def v(*c):
    return tuple(float(x) for x in c)


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def norm(a):
    n = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
    return (a[0] / n, a[1] / n, a[2] / n)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def dist(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


# --------------------------------------------------------------------------
# 1. secondary structure (1-based, inclusive)
# --------------------------------------------------------------------------
# sheet I  (N-terminal half): b1 b2 b3 b4 meander + edge strand b5
# sheet II (C-terminal half): b1' b2' b3' b4' b5' meander
# helices: a1 50-59, a2 64-72 (on outer face of sheet I); a3 155-169 (sheet II)
#
# ladder registers (sum of paired residue numbers) chosen from the turn motifs:
#   b2/b3 turn D27-G28      -> 26<->29   sum 55
#   b3/b4 turn D35-G36      -> 34<->37   sum 71
#   b1/b2 loop K15-R19      -> 14<->20   sum 34
#   b1'/b2' loop G105..D108 -> 104<->109 sum 213
#   b2'/b3' turn N117-G118  -> 116<->119 sum 235
#   b3'/b4' loop E129..K132 -> 128<->133 sum 261
#   b4'/b5' turn G138-K-G140-> 137<->141 sum 278

RISE = 3.3          # per residue along a strand
SPACING = 4.85      # between strands in a sheet
ZSEP = 9.6          # between the two sheet planes
CB_OUT = 1.55       # CA -> side-chain direction offset from sheet plane

# (name, first, last, rung-of-first, rung-step, strand index in its sheet, sheet)
STRANDS = [
    ("b1",  11,  14,  3, +1, 1, 1),
    ("b2",  20,  26,  6, -1, 2, 1),
    ("b3",  29,  34,  0, +1, 3, 1),
    ("b4",  37,  43,  5, -1, 4, 1),
    ("b5",  78,  83,  1, +1, 0, 1),   # edge strand, parallel to b1
    ("b1p", 99, 105,  5, -1, 1, 2),
    ("b2p", 109, 116, 0, +1, 2, 2),
    ("b3p", 119, 128, 7, -1, 3, 2),
    ("b4p", 133, 137, -2, +1, 4, 2),
    ("b5p", 141, 149, 2, -1, 5, 2),
]

HELICES = [
    # name, first, last, axis start, axis end, "towards sheet" unit vector,
    # phase (deg) so that the chosen residues face the sheet
    ("a1", 50, 59, v(0.0, 14.0, -9.6), v(13.0, 10.0, -9.6), v(0, 0, 1), 90.0),
    ("a2", 64, 72, v(14.5, 3.0, -9.6), v(1.0, 0.5, -9.6), v(0, 0, 1), 240.0),
]

CA = {}
SCDIR = {}
IS_STRAND = set()
IS_HELIX = set()
SHEET_OF = {}
RUNG = {}
STRANDIDX = {}

# --- build the two sheets -------------------------------------------------
rungs1 = []
rungs2 = []
for name, a1, a2, r0, st, idx, sh in STRANDS:
    for k, i in enumerate(range(a1, a2 + 1)):
        r = r0 + st * k
        (rungs1 if sh == 1 else rungs2).append(r)
c1 = sum(rungs1) / len(rungs1)
c2 = sum(rungs2) / len(rungs2)
ROFF = c1 - c2                       # align the two sheets along the strands

# y centres: sheet I strands 0..4 -> idx*SPACING ; sheet II 1..5
y1 = [idx for _, _, _, _, _, idx, sh in STRANDS if sh == 1]
y2 = [idx for _, _, _, _, _, idx, sh in STRANDS if sh == 2]
YOFF = (sum(y1) / len(y1) - sum(y2) / len(y2)) * SPACING

TWIST = math.radians(-22.0)          # sheet II rotated w.r.t. sheet I


def place_sheet2(p):
    """rotate sheet-II coordinates about the sandwich centre (z axis)"""
    cx, cy = 10.0, 7.0 * SPACING / 2 + 0.0
    x, y, z = p
    x -= cx
    y -= cy
    xr = x * math.cos(TWIST) - y * math.sin(TWIST)
    yr = x * math.sin(TWIST) + y * math.cos(TWIST)
    return (xr + cx, yr + cy, z)


for name, a1, a2, r0, st, idx, sh in STRANDS:
    for k, i in enumerate(range(a1, a2 + 1)):
        r = r0 + st * k
        if sh == 1:
            x = RISE * r
            y = idx * SPACING
            z = 0.0
            face = 1 if ((r0 + st * k) % 2 == 0) else -1
        else:
            x = RISE * (r + ROFF)
            y = idx * SPACING + YOFF
            z = ZSEP
            face = 1 if (r % 2 == 0) else -1
        # orient faces: sheet I core face must point +z, sheet II core face -z
        pos = (x, y, z)
        if sh == 2:
            pos = place_sheet2(pos)
        CA[i] = pos
        d = (0.0, 0.0, float(face)) if sh == 1 else (0.0, 0.0, float(-face))
        SCDIR[i] = d
        IS_STRAND.add(i)
        SHEET_OF[i] = sh
        RUNG[i] = r + (0 if sh == 1 else ROFF)
        STRANDIDX[i] = (sh, idx)

# fix the face parity of each sheet so that the most hydrophobic face of each
# sheet points into the sandwich
for sh in (1, 2):
    members = [i for i in IS_STRAND if SHEET_OF[i] == sh]
    inward = sum(HYD[aa(i)] for i in members if SCDIR[i][2] * (1 if sh == 1 else -1) > 0)
    outward = sum(HYD[aa(i)] for i in members if SCDIR[i][2] * (1 if sh == 1 else -1) < 0)
    if outward > inward:                       # flip
        for i in members:
            SCDIR[i] = mul(SCDIR[i], -1.0)

# --- C-terminal helix on the outer face of sheet II -----------------------
h3_start = place_sheet2((RISE * (-5 + ROFF), 4 * SPACING + YOFF, ZSEP + 9.5))
h3_end = place_sheet2((RISE * (2 + ROFF), 2 * SPACING + YOFF, ZSEP + 9.5))
HELICES.append(("a3", 155, 169, h3_start, h3_end, v(0, 0, -1), 90.0))


def build_helix(first, last, A, B, towards, phase_deg):
    n = last - first + 1
    u = norm(sub(B, A))
    rise = dist(A, B) / max(n - 1, 1)
    vv = sub(towards, mul(u, sum(towards[k] * u[k] for k in range(3))))
    vv = norm(vv)
    w = cross(u, vv)
    for k, i in enumerate(range(first, last + 1)):
        th = math.radians(phase_deg + 100.0 * k)
        radial = add(mul(vv, math.cos(th)), mul(w, math.sin(th)))
        CA[i] = add(add(A, mul(u, rise * k)), mul(radial, 2.3))
        SCDIR[i] = radial
        IS_HELIX.add(i)


for name, f, l, A, B, t, ph in HELICES:
    build_helix(f, l, A, B, t, ph)

# --- loops / tails: interpolate between anchored neighbours ---------------
anchored = sorted(CA)
for i in range(1, L + 1):
    if i in CA:
        continue
    lo = max([j for j in anchored if j < i], default=None)
    hi = min([j for j in anchored if j > i], default=None)
    if lo is None:
        lo, hi = anchored[0], anchored[1]
        f = (i - lo) / float(hi - lo)
        CA[i] = add(CA[lo], mul(sub(CA[lo], CA[hi]), -f * 0.0 + (lo - i) * 0.35))
        SCDIR[i] = norm(sub(CA[i], CA[hi]))
        continue
    if hi is None:
        CA[i] = add(CA[lo], mul(norm(sub(CA[lo], CA[lo - 1])), 2.5 * (i - lo)))
        SCDIR[i] = norm(sub(CA[i], CA[lo]))
        continue
    f = (i - lo) / float(hi - lo)
    base = add(mul(CA[lo], 1 - f), mul(CA[hi], f))
    # push loops outward from the molecular centre so they do not sit in the core
    centre = (10.0, 2.0 * SPACING, ZSEP / 2.0)
    out = sub(base, centre)
    nl = math.sqrt(sum(x * x for x in out)) or 1.0
    bulge = 3.0 * math.sin(math.pi * f) * (hi - lo) / 6.0
    CA[i] = add(base, mul(out, bulge / nl))
    SCDIR[i] = norm(out)

# side-chain pseudo centroids
SC = {i: add(CA[i], mul(SCDIR[i], REACH[aa(i)] if REACH[aa(i)] > 0 else 0.1))
      for i in range(1, L + 1)}

# --------------------------------------------------------------------------
# 2. ladder (cross-strand) pairs - the most reliable predictions
# --------------------------------------------------------------------------
LADDERS = [   # (strandA range, strandB range, register sum, confidence)
    ((20, 26), (29, 34), 55, 1.00),    # b2/b3 hairpin, D-G turn
    ((29, 34), (37, 43), 71, 1.00),    # b3/b4 hairpin, D-G turn
    ((11, 14), (20, 26), 34, 0.80),    # b1/b2
    ((99, 105), (109, 116), 213, 0.90),  # b1'/b2'
    ((109, 116), (119, 128), 235, 1.00),  # b2'/b3' hairpin, N-G turn
    ((119, 128), (133, 137), 261, 0.85),  # b3'/b4'
    ((133, 137), (141, 149), 278, 0.95),  # b4'/b5' hairpin, G-K-G turn
]

ladder_pairs = {}
for (a1, a2), (b1, b2), s, conf in LADDERS:
    for i in range(a1, a2 + 1):
        j = s - i
        if b1 <= j <= b2:
            p = (min(i, j), max(i, j))
            if p[1] - p[0] >= 6:
                w = conf * PROP[aa(p[0])] * PROP[aa(p[1])]
                ladder_pairs[p] = max(ladder_pairs.get(p, 0), w)
        # the i,j+-2 diagonal neighbours on the same face (weaker)
        for d in (-2, 2):
            j2 = s - i + d
            if b1 <= j2 <= b2:
                p = (min(i, j2), max(i, j2))
                if p[1] - p[0] >= 6:
                    w = 0.35 * conf * PROP[aa(p[0])] * PROP[aa(p[1])]
                    if p not in ladder_pairs:
                        ladder_pairs[p] = w

# --------------------------------------------------------------------------
# 3. geometric scoring
# --------------------------------------------------------------------------
cands = {}
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(SC[i], SC[j])
        if d > 11.0:
            continue
        pr = PROP[aa(i)] * PROP[aa(j)]
        if pr < 0.05:
            continue
        # closeness term
        s = max(0.0, (9.0 - d) / 9.0)
        s *= pr
        # same-sheet cross-strand ladder bonus
        if i in IS_STRAND and j in IS_STRAND and SHEET_OF[i] == SHEET_OF[j]:
            si, sj = STRANDIDX[i][1], STRANDIDX[j][1]
            if abs(si - sj) == 1:
                s *= 1.35
            elif abs(si - sj) >= 2:
                s *= 0.55
        # sandwich core pairs: reward mutual hydrophobicity
        if i in IS_STRAND and j in IS_STRAND and SHEET_OF[i] != SHEET_OF[j]:
            s *= 1.0 + 0.045 * max(0.0, min(HYD[aa(i)], HYD[aa(j)]))
        # helix-sheet / helix-helix packing: the helices must pack somewhere,
        # so give their buried faces a real chance of being picked
        if (i in IS_HELIX) != (j in IS_HELIX):
            s *= 1.25 + 0.05 * max(0.0, min(HYD[aa(i)], HYD[aa(j)]))
        if i in IS_HELIX and j in IS_HELIX:
            s *= 1.15
        # loops are badly modelled
        loopi = i not in IS_STRAND and i not in IS_HELIX
        loopj = j not in IS_STRAND and j not in IS_HELIX
        if loopi:
            s *= 0.55
        if loopj:
            s *= 0.55
        # long-range contacts dominate the true contact set
        sep = j - i
        if sep >= 24:
            s *= 1.20
        elif sep < 10:
            s *= 0.90
        if s > 0:
            cands[(i, j)] = s

# merge the ladder pairs in with a strong boost
for p, w in ladder_pairs.items():
    cands[p] = cands.get(p, 0.0) * 0.5 + 1.6 * w

# --------------------------------------------------------------------------
# 4. extra chemistry-driven candidates (salt bridges, C-C pairs)
# --------------------------------------------------------------------------
POS = set("KR")
NEG = set("DE")
for (i, j), s in list(cands.items()):
    ci, cj = aa(i), aa(j)
    if (ci in POS and cj in NEG) or (ci in NEG and cj in POS):
        cands[(i, j)] = s * 1.18
    if ci == "C" and cj == "C":
        cands[(i, j)] = s * 1.30
    if ci in "FYWML" and cj in "FYWML":
        cands[(i, j)] = s * 1.10

# --------------------------------------------------------------------------
# 5. greedy, degree-capped selection
# --------------------------------------------------------------------------
# A real side-chain contact map has ~1 contact per residue (mean degree ~2).
# Taking the raw top-N would pile every prediction onto a handful of core
# residues, so the list is built greedily with a degree cap that is loosened
# as we go down the ranking.
order = sorted(cands.items(), key=lambda kv: -kv[1])
ranked = []
deg = {}
caps = [(34, 3), (85, 4), (170, 6), (NPAIRS, 10)]
used = set()
for limit, cap in caps:
    for (i, j), sc in order:
        if len(ranked) >= limit:
            break
        if (i, j) in used:
            continue
        if deg.get(i, 0) >= cap or deg.get(j, 0) >= cap:
            continue
        ranked.append(((i, j), sc))
        used.add((i, j))
        deg[i] = deg.get(i, 0) + 1
        deg[j] = deg.get(j, 0) + 1
    # if the cap starved the list, relax it for this block
    if len(ranked) < limit:
        for (i, j), sc in order:
            if len(ranked) >= limit:
                break
            if (i, j) in used:
                continue
            ranked.append(((i, j), sc))
            used.add((i, j))
            deg[i] = deg.get(i, 0) + 1
            deg[j] = deg.get(j, 0) + 1
ranked = ranked[:NPAIRS]

# heuristic confidence: a monotone function of the final rank.
# These are heuristic ranks, NOT calibrated probabilities.
lines = []
n = len(ranked)
for rank, ((i, j), s) in enumerate(ranked, 1):
    score = round(0.01 + 0.98 * (1.0 - (rank - 1) / float(n)) ** 1.4, 4)
    lines.append("%d %d %.4f" % (i, j, score))

with open(os.path.join(OUTDIR, "protein_bc2093_contacts.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

print("wrote %d pairs" % len(lines))
print("first 20:")
for ln in lines[:20]:
    print("  ", ln)
seps = [j - i for (i, j), _ in ranked]
print("median |i-j| = %d ; frac >=24 : %.2f" %
      (sorted(seps)[len(seps) // 2], sum(1 for x in seps if x >= 24) / len(seps)))
