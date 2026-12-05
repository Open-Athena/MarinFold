#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_21209f (153 aa) from sequence alone.

Approach
--------
1. Secondary structure from sequence: helix-breakers (G/P, D-rich caps) and
   3.6-residue amphipathic periodicity  ->  7 alpha helices, no beta.
2. Each helix is an ideal alpha helix; helix axes are placed on a
   two-layer (4+3) antiparallel helical sandwich.  Axial (z) offsets are
   fixed by the chain connectivity: every loop forces the two helix ends it
   joins to the same end of the bundle, so the registers are not free
   parameters once the helix boundaries are chosen.
3. Each helix is rotated about its own axis so that its hydrophobic moment
   points into the protein (numerically optimised burial score).
4. Pseudo-CB coordinates -> pair list, scored with an effective distance
   that accounts for side-chain reach, residue size, Gly/Ala/Ser/Thr
   penalties and a salt-bridge bonus.
"""

import math, itertools

SEQ = ("GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRD"
       "SVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQ"
       "GRADMGKVSGLVRAKLA")
L = len(SEQ)
assert L == 153
NPAIRS = 291

def aa(i):              # 1-based
    return SEQ[i-1]

# ---------------------------------------------------------------- helices
# (name, first, last, direction(+1 = "up"), x, y, z of first residue)
# Layer A (y=-5): H1 H2 H3 H4 ; Layer B (y=+5.5): H5 H6 H7 (running back)
HELICES = [
    ("H1",   6,  28, +1, -12.0, -5.0,  0.0),
    ("H2",  32,  50, -1,  -2.0, -5.0, 33.0),
    ("H3",  55,  76, +1,   8.0, -5.0,  4.0),
    ("H4",  81,  96, -1,  17.0, -2.0, 36.0),
    ("H5", 101, 116, +1,  10.0,  5.5, 12.5),
    ("H6", 121, 132, -1,   0.0,  5.5, 35.0),
    ("H7", 138, 152, +1, -10.0,  5.5, 16.5),
]

RISE   = 1.5      # A per residue along the axis
TWIST  = 100.0    # degrees per residue
R_CB   = 3.8      # radius of the pseudo-CB shell

# side-chain "reach" beyond CB (A)
REACH = dict(G=0.0, A=0.4, S=0.8, C=1.0, T=0.9, P=0.7, V=1.1, I=1.6, L=1.7,
             N=1.3, D=1.2, Q=2.0, E=1.9, M=2.2, K=2.6, R=2.8, H=1.8,
             F=2.1, Y=2.5, W=2.7)
# hydrophobicity used only to orient the helices
HYD = dict(A=0.35, R=-1.1, N=-0.7, D=-1.1, C=0.8, Q=-0.7, E=-1.1, G=0.0,
           H=0.1, I=1.4, L=1.4, K=-1.3, M=1.2, F=1.5, P=-0.3, S=-0.35,
           T=-0.1, W=1.3, Y=0.6, V=1.2)
BIG = set("LIVFMWYKRQE")

# ------------------------------------------------------- helix geometry
def helix_cb(h, phase):
    """pseudo-CB coordinates for every residue of helix h at rotation phase"""
    name, a, b, d, x, y, z0 = h
    out = {}
    for k, i in enumerate(range(a, b + 1)):
        ang = math.radians(phase + TWIST * k * d)
        out[i] = (x + R_CB * math.cos(ang),
                  y + R_CB * math.sin(ang),
                  z0 + RISE * k * d)
    return out

def axis_points(h):
    name, a, b, d, x, y, z0 = h
    return [(x, y, z0 + RISE * k * d) for k in range(b - a + 1)]

def dist(p, q):
    return math.sqrt(sum((p[t] - q[t]) ** 2 for t in range(3)))

def burial(p, skip):
    """how enclosed a point is, from the other helix axes"""
    s = 0.0
    for h in HELICES:
        if h[0] == skip:
            continue
        dmin = min(dist(p, q) for q in axis_points(h))
        if dmin < 8.5:
            s += 1.0
        elif dmin < 14.0:
            s += (14.0 - dmin) / 5.5
    return s

# optimise the rotation of each helix: hydrophobics inwards
PHASE = {}
for h in HELICES:
    best, bestphase = -1e9, 0.0
    for ph in range(0, 360, 4):
        cb = helix_cb(h, ph)
        sc = sum(HYD[aa(i)] * burial(p, h[0]) for i, p in cb.items())
        if sc > best:
            best, bestphase = sc, ph
    PHASE[h[0]] = bestphase

COORD, HOF = {}, {}
for h in HELICES:
    for i, p in helix_cb(h, PHASE[h[0]]).items():
        COORD[i] = p
        HOF[i] = h[0]

# loops: straight interpolation between the flanking helix ends, pushed out
centre = (2.0, 0.0, 20.0)
helix_res = sorted(COORD)
for i in range(1, L + 1):
    if i in COORD:
        continue
    prev = max([j for j in helix_res if j < i], default=None)
    nxt = min([j for j in helix_res if j > i], default=None)
    if prev is None:
        prev, nxt = nxt, min(j for j in helix_res if j > nxt)
        p, q = COORD[prev], COORD[nxt]
        t = (prev - i) / 4.0
        base = tuple(p[k] + (p[k] - q[k]) * t for k in range(3))
    elif nxt is None:
        nxt, prev = prev, max(j for j in helix_res if j < prev)
        p, q = COORD[nxt], COORD[prev]
        t = (i - nxt) / 4.0
        base = tuple(p[k] + (p[k] - q[k]) * t for k in range(3))
    else:
        f = (i - prev) / (nxt - prev)
        base = tuple(COORD[prev][k] * (1 - f) + COORD[nxt][k] * f
                     for k in range(3))
    v = [base[k] - centre[k] for k in range(3)]
    n = math.sqrt(sum(t * t for t in v)) or 1.0
    COORD[i] = tuple(base[k] + 2.5 * v[k] / n for k in range(3))
    HOF[i] = "loop"

# ------------------------------------------------------------- pair list
BUR = {i: burial(COORD[i], HOF[i]) for i in COORD}
HPHOB = set("LIVFMWYC")

pairs = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if HOF[i] != "loop" and HOF[i] == HOF[j]:
            continue                     # intra-helix: never a side-chain contact here
        d = dist(COORD[i], COORD[j])
        if d > 13.5:
            continue
        ai, aj = aa(i), aa(j)
        # effective distance: side-chain reach brings distant CBs into contact
        deff = d - 0.35 * (min(REACH[ai], 1.8) + min(REACH[aj], 1.8))
        # buried pairs are far more reliable than surface pairs
        deff -= 0.30 * min(BUR[i], BUR[j])
        # residue-type corrections (heuristic ranks, not probabilities)
        nh = (ai in HPHOB) + (aj in HPHOB)
        deff -= 0.45 * nh
        if ai == 'G' or aj == 'G':
            deff += 2.4
        for x in (ai, aj):
            if x in 'ASTP':
                deff += 0.70
        salt = (ai in 'KR' and aj in 'DE') or (aj in 'KR' and ai in 'DE')
        if salt:
            deff -= 0.40
        if (ai in 'KR' and aj in 'KR') or (ai in 'DE' and aj in 'DE'):
            deff += 0.90
        if HOF[i] == "loop":
            deff += 1.0
        if HOF[j] == "loop":
            deff += 1.0
        # confidence by helix pair: adjacency of consecutive helices is forced
        # by the short loops; cross-layer pairs depend on the assumed topology
        hi, hj = HOF[i], HOF[j]
        if hi.startswith('H') and hj.startswith('H'):
            sep = abs(int(hi[1]) - int(hj[1]))
            if sep == 1:
                deff -= 0.50
            elif (hi, hj) == ('H1', 'H7'):
                deff += 0.20
            else:
                deff += 0.40
        if j - i < 12:                   # short range: fewer true contacts
            deff += 0.8
        elif j - i < 18:
            deff += 0.3
        pairs.append((deff, i, j))

pairs.sort()
sel = pairs[:NPAIRS]

out = []
n = len(sel)
for r, (deff, i, j) in enumerate(sel):
    score = round(0.99 - 0.90 * r / max(1, n - 1), 4)
    out.append(f"{i} {j} {score:.4f}")

import os
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "protein_21209f_contacts.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")

# ------------------------------------------------------------ diagnostics
if __name__ == "__main__":
    print("phases:", PHASE)
    seps = [j - i for _, i, j in sel]
    print("pairs:", len(sel),
          "| frac |i-j|>=24:", round(sum(s >= 24 for s in seps) / len(seps), 2),
          "| median sep:", sorted(seps)[len(seps)//2])
    from collections import Counter
    c = Counter(tuple(sorted((HOF[i], HOF[j]))) for _, i, j in sel)
    for k, v in c.most_common():
        print("   ", k, v)
    print("top 30:")
    for deff, i, j in sel[:30]:
        print(f"   {i:3d} {aa(i)}  {j:3d} {aa(j)}   {deff:.2f}  {HOF[i]}-{HOF[j]}")
