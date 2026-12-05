#!/usr/bin/env python3
"""
Contact prediction for protein_417273 (Nudix hydrolase / MutT-like fold).

Approach
--------
1. Recognise the Nudix (MutT) signature  G-x5-E-x7-R-E-U-x-E-E-x-G-U
   around residues 31-55 ("...PKGG LDVQDGGDWETCVRREAREEGGF...").
2. Assign secondary structure from hydrophobic periodicity + the canonical
   Nudix architecture (beta-meander, Nudix loop-helix-loop, second
   beta-meander, C-terminal helix).
3. Build a crude 3-D model of the alpha/beta/alpha sandwich: an 8-stranded
   mixed (mostly antiparallel) sheet in the z=0 plane with the Nudix helix
   on the +z face and the C-terminal helix on the -z face.
4. Pseudo side-chain tips are placed from CA positions; pairs are ranked by
   a distance kernel multiplied by residue-type side-chain-contact
   propensities and a charge-complementarity factor.

Scores are heuristic ranks, not probabilities.
"""

import math, os

SEQ = ("GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTF"
       "GDIVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS")
L = len(SEQ)
NPAIRS = 239
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- residue data
# side-chain contact propensity (heuristic)
W = dict(G=0.05, A=0.40, S=0.50, T=0.60, C=0.85, P=0.40, V=0.90, I=1.00,
         L=1.00, M=1.00, F=1.10, Y=1.10, W=1.20, K=1.00, R=1.10, E=0.95,
         Q=0.95, D=0.80, N=0.80, H=0.95)
# CB -> side-chain-tip length (A)
SL = dict(G=0.0, A=0.5, S=0.8, C=1.0, T=1.0, V=1.2, P=1.0, I=1.8, L=1.8,
          N=1.6, D=1.6, M=2.5, E=2.4, Q=2.4, K=3.0, R=3.5, H=2.2, F=2.4,
          Y=3.0, W=2.8)
# hydrophobicity (for helix face orientation)
HP = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)
POS = set("KR")
NEG = set("DE")

aa = lambda i: SEQ[i - 1]

# ------------------------------------------------------- secondary structure
# strands: (name, first, last, y, direction, k of first residue)  x = 3.3*k
STRANDS = [
    ("b1",   4,  10,   9.6, +1, -3),
    ("b2",  15,  20,   4.8, -1,  3),
    ("b3",  26,  30,   0.0, +1, -2),
    ("b4",  55,  63,  14.4, -1,  4),
    ("b5",  66,  73,  19.2, +1, -4),
    ("b6",  75,  80,  24.0, -1,  3),
    ("b7",  93,  99,  -4.8, -1,  3),
    ("b8", 104, 108,  -9.6, +1, -2),
]
# helices: (name, first, last, axis start, axis end)
HELICES = [
    ("a1(Nudix)", 40, 52, (14.0, -4.0, 8.0), (12.0, 14.0, 8.0)),
    ("a2",       111, 124, (8.0, -12.0, -8.0), (-1.0, 6.0, -8.0)),
]

ca = {}      # residue -> CA coordinate
tip = {}     # residue -> pseudo side-chain tip
kind = {}    # residue -> 'E','H','L'

# --- strands -----------------------------------------------------------------
for name, a, b, y, d, k0 in STRANDS:
    for n, r in enumerate(range(a, b + 1)):
        k = k0 + d * n
        x = 3.3 * k
        zs = 1.0 if k % 2 == 0 else -1.0          # pleat: same x -> same face
        ca[r] = (x, y, 0.0)
        tip[r] = (x, y, zs * (1.5 + 0.9 * SL[aa(r)]))
        kind[r] = "E"

# --- helices -----------------------------------------------------------------
def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)

for name, a, b, A, B in HELICES:
    ax = unit(tuple(B[i] - A[i] for i in range(3)))
    # two perpendicular vectors
    tmp = (0.0, 0.0, 1.0) if abs(ax[2]) < 0.9 else (1.0, 0.0, 0.0)
    u = unit((ax[1] * tmp[2] - ax[2] * tmp[1],
              ax[2] * tmp[0] - ax[0] * tmp[2],
              ax[0] * tmp[1] - ax[1] * tmp[0]))
    v = (ax[1] * u[2] - ax[2] * u[1],
         ax[2] * u[0] - ax[0] * u[2],
         ax[0] * u[1] - ax[1] * u[0])
    # choose rotational phase so that hydrophobic residues face the sheet
    want = -1.0 if A[2] > 0 else 1.0           # desired z of hydrophobic faces
    best, bestph = None, 0.0
    for ph in range(0, 360, 5):
        s = 0.0
        for n, r in enumerate(range(a, b + 1)):
            ang = math.radians(ph + 100.0 * n)
            rad = tuple(math.cos(ang) * u[i] + math.sin(ang) * v[i] for i in range(3))
            s += HP[aa(r)] * want * rad[2]
        if best is None or s > best:
            best, bestph = s, float(ph)
    for n, r in enumerate(range(a, b + 1)):
        ang = math.radians(bestph + 100.0 * n)
        rad = tuple(math.cos(ang) * u[i] + math.sin(ang) * v[i] for i in range(3))
        P = tuple(A[i] + ax[i] * 1.5 * n for i in range(3))
        ca[r] = tuple(P[i] + 2.3 * rad[i] for i in range(3))
        tip[r] = tuple(P[i] + (3.5 + 0.9 * SL[aa(r)]) * rad[i] for i in range(3))
        kind[r] = "H"

# --- loops: interpolate between flanking anchors, bulge outwards --------------
anchored = sorted(ca)
cx = sum(ca[r][0] for r in anchored) / len(anchored)
cy = sum(ca[r][1] for r in anchored) / len(anchored)
cz = sum(ca[r][2] for r in anchored) / len(anchored)
CEN = (cx, cy, cz)

def place_loop(lo, hi, P, Q):
    """residues lo..hi between anchor coords P and Q"""
    m = hi - lo + 2
    for n, r in enumerate(range(lo, hi + 1), start=1):
        t = n / float(m)
        base = tuple(P[i] + (Q[i] - P[i]) * t for i in range(3))
        out = unit(tuple(base[i] - CEN[i] + 1e-6 for i in range(3)))
        bulge = 4.5 * math.sin(math.pi * t)
        p = tuple(base[i] + out[i] * bulge for i in range(3))
        ca[r] = p
        tip[r] = tuple(p[i] + out[i] * (1.0 + 0.8 * SL[aa(r)]) for i in range(3))
        kind[r] = "L"

segs = sorted([(a, b) for _, a, b, *_ in STRANDS] +
              [(a, b) for _, a, b, *_ in HELICES])
# N-terminal tail
first = segs[0][0]
P0 = tuple(ca[first][i] - (CEN[i] - ca[first][i]) * 0.0 + (3.0 if i == 0 else 0.0)
           for i in range(3))
place_loop(1, first - 1, (ca[first][0] - 12.0, ca[first][1] - 6.0, 4.0), ca[first])
for (a1, b1), (a2, b2) in zip(segs, segs[1:]):
    if a2 > b1 + 1:
        place_loop(b1 + 1, a2 - 1, ca[b1], ca[a2])
last = segs[-1][1]
if last < L:
    e = ca[last]
    place_loop(last + 1, L, e, (e[0] - 10.0, e[1] - 8.0, e[2] - 4.0))

assert len(ca) == L

# ------------------------------------------------------------------- scoring
def dist(p, q):
    return math.sqrt(sum((p[i] - q[i]) ** 2 for i in range(3)))

pairs = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(tip[i], tip[j])
        if d > 13.0:
            continue
        ai, aj = aa(i), aa(j)
        s = math.exp(-((d - 4.3) / 3.2) ** 2)
        s *= W[ai] * W[aj]
        # charge complementarity / repulsion
        if (ai in POS and aj in NEG) or (ai in NEG and aj in POS):
            s *= 1.30
        elif (ai in POS and aj in POS) or (ai in NEG and aj in NEG):
            s *= 0.75
        # structural-element confidence
        ki, kj = kind[i], kind[j]
        if ki == "L":
            s *= 0.55
        if kj == "L":
            s *= 0.55
        if ki == "E" and kj == "E":
            s *= 1.25
        # long-range contacts are the majority of true side-chain contacts
        if j - i >= 24:
            s *= 1.15
        elif j - i < 10:
            s *= 0.85
        pairs.append((s, i, j))

pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

# manual hedges inserted at fixed ranks ---------------------------------------
HEDGE = [(5, 44, 110),      # possible C5-C44 disulfide / proximity
         (30, 48, 130),     # Gly-rich loop lysine to Nudix-box glutamate
         (35, 52, 150),
         (26, 96, 160)]
sel = [(i, j) for _, i, j in pairs[:NPAIRS + 10]]
selset = set(sel)
for i, j, rank in HEDGE:
    if (i, j) not in selset and j - i >= 6:
        sel.insert(min(rank, len(sel)), (i, j))
        selset.add((i, j))
sel = sel[:NPAIRS]

smax = pairs[0][0]
score_of = {(i, j): s for s, i, j in pairs}
lines = []
for rank, (i, j) in enumerate(sel, start=1):
    s = score_of.get((i, j), 0.05 * smax)
    # report a monotonically decreasing heuristic confidence
    conf = round(max(0.01, (s / smax) * (1.0 - 0.45 * rank / len(sel))), 4)
    lines.append(f"{i} {j} {conf:.4f}")

# enforce strict monotonic decrease of the printed score
vals = [float(x.split()[2]) for x in lines]
cur = vals[0]
for n in range(len(vals)):
    cur = min(cur, vals[n]) if n else vals[0]
    vals[n] = cur
    cur = max(0.0001, cur - 1e-4)
lines = [f"{sel[n][0]} {sel[n][1]} {vals[n]:.4f}" for n in range(len(sel))]

with open(os.path.join(OUT, "protein_417273_contacts.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

print(f"wrote {len(lines)} pairs; L={L}")
print("top 20:")
for x in lines[:20]:
    print("  ", x)
