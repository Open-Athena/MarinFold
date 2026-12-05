#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_2afe93 (172 aa) from sequence alone.

Approach
--------
1. Sequence analysis (hydrophobic periodicity / moment) -> secondary structure
   segments.
2. Recognition: the segment pattern is a classical flavodoxin-like 5-stranded
   parallel beta-sheet alpha/beta sandwich with the hallmarks of a TIR domain
   (box-1 hydrophobic betaA, "RD" box-2 at the start of the BB loop, long CC
   loop, acidic alphaC, 5 x ~30-residue beta-alpha repeats spanning res ~10-150)
   plus an N-terminal tail and a ~22-residue C-terminal extension.
3. A crude 3-D model is built by hand: strands laid out in a twisted parallel
   sheet with the strand order betaB-betaA-betaC-betaD-betaE (flavodoxin 2-1-3-4-5),
   helices placed as right-handed beta-alpha-beta crossovers on the correct face,
   with each helix rotated so that its hydrophobic moment points at the sheet,
   loops interpolated with an outward bulge.
4. Pseudo side-chain centroids (CA + residue-dependent offset along the
   side-chain direction) are compared; pairs are ranked by a heuristic score
   combining modelled distance, residue contact propensity, secondary-structure
   context and sequence separation.

The scores written out are heuristic ranks, NOT calibrated probabilities.
"""

import os
import math
import numpy as np

SEQ = ("SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQ"
       "VVLLGSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPK"
       "IIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL")
L = len(SEQ)
assert L == 172, L
NPAIRS = 327
OUT = os.path.dirname(os.path.abspath(__file__))

aa = lambda i: SEQ[i - 1]          # 1-based

# ----------------------------------------------------------------------------
# residue property tables
# ----------------------------------------------------------------------------
# Eisenberg consensus hydrophobicity (used for helix phasing)
HYD = dict(A=0.62, R=-2.53, N=-0.78, D=-0.90, C=0.29, Q=-0.85, E=-0.74,
           G=0.48, H=-0.40, I=1.38, L=1.06, K=-1.50, M=0.64, F=1.19,
           P=0.12, S=-0.18, T=-0.05, W=0.81, Y=0.26, V=1.08)

# distance from CA to side-chain centroid (approx, Angstrom)
DCB = dict(G=0.0, A=1.5, S=1.7, T=1.9, C=2.0, P=1.9, V=2.1, D=2.4, N=2.4,
           I=2.6, L=2.6, E=3.0, Q=3.0, M=3.0, H=3.0, F=3.3, R=4.0, K=3.5,
           Y=3.6, W=3.6)

# propensity of a residue to make a side-chain contact at all
WT = dict(G=0.05, A=0.40, S=0.45, P=0.50, T=0.55, C=0.80, D=0.80, N=0.80,
          V=0.90, H=0.90, E=0.90, K=0.95, Q=0.95, I=1.00, L=1.00, M=1.00,
          R=1.00, F=1.10, Y=1.10, W=1.20)

CHARGE_POS = set("KR")
CHARGE_NEG = set("DE")
AROM = set("FYWH")

# ----------------------------------------------------------------------------
# 1. simple self-analysis of the sequence: hydrophobic moments
# ----------------------------------------------------------------------------
def moments(window=9):
    """helix (100 deg) and strand (180 deg) hydrophobic moments per residue"""
    out = {}
    for c in range(1, L + 1):
        lo, hi = max(1, c - window // 2), min(L, c + window // 2)
        res = range(lo, hi + 1)
        for name, ang in (("helix", 100.0), ("strand", 180.0)):
            x = sum(HYD[aa(i)] * math.cos(math.radians(ang * i)) for i in res)
            y = sum(HYD[aa(i)] * math.sin(math.radians(ang * i)) for i in res)
            out.setdefault(name, {})[c] = math.hypot(x, y) / len(list(res))
        out.setdefault("h", {})[c] = sum(HYD[aa(i)] for i in res) / len(list(res))
    return out

MOM = moments()

# ----------------------------------------------------------------------------
# 2. secondary structure assignment (manual, guided by the above)
#    TIR-like flavodoxin fold:
#       betaA 10-16   alphaA 18-33   betaB 41-48  (RD box 48-49)
#       alphaB 52-65  betaC 67-73    (long CC loop 74-85)  alphaC 86-99
#       betaD 101-107 alphaD 111-120 betaE 128-135 alphaE 138-150
#       C-terminal extension: betaF 163-170 on the betaB edge of the sheet
# ----------------------------------------------------------------------------
# name, first, last, x position in sheet, k(res) register fn, parallel dir
STRANDS = [
    # name  lo   hi    x      k(res)              index for twist
    ("bB",  41,  48,   0.0,  lambda r: 47 - r,   0),
    ("bA",  10,  16,   4.8,  lambda r: 15 - r,   1),
    ("bC",  67,  73,   9.6,  lambda r: 73 - r,   2),
    ("bD", 101, 107,  14.4,  lambda r: 106 - r,  3),
    ("bE", 128, 135,  19.2,  lambda r: 134 - r,  4),
    ("bF", 163, 170,  -4.8,  lambda r: 168 - r, -1),
]

HELICES = [
    # name  lo   hi   face(+1 = same side as alphaB/C/D)  anchor1  anchor2
    ("aA",  18,  33, -1, 16,  41),
    ("aB",  52,  65, +1, 48,  67),
    ("aC",  86,  99, +1, 73, 101),
    ("aD", 111, 120, +1, 107, 128),
    ("aE", 138, 150, -1, 135, 67),
]

RISE = 3.3          # per residue along a beta strand
SEP = 4.8           # inter-strand separation
TWIST = math.radians(-12.0)   # per strand, about the x axis
HELIX_R = 2.3
HELIX_RISE = 1.5
HELIX_OFF = 10.0    # helix axis distance from the sheet plane

CA = {}        # residue -> np.array
SCDIR = {}     # residue -> unit vector for the side chain
SSE = {}       # residue -> label

ZC = -8.0           # z of the sheet centre: the twist axis passes through it

def rot_x(p, ang, about=True):
    c, s = math.cos(ang), math.sin(ang)
    z0 = ZC if about else 0.0
    y, z = p[1], p[2] - z0
    return np.array([p[0], c * y - s * z, s * y + c * z + z0])

# --- strands ---------------------------------------------------------------
for name, lo, hi, x, kf, idx in STRANDS:
    phi = (idx - 2) * TWIST
    for r in range(lo, hi + 1):
        k = kf(r)
        z = -RISE * k
        face = 1.0 if (k % 2 == 0) else -1.0          # +y face == alphaB/C/D side
        if name == "bF":
            face = -face if False else face
        p = np.array([x, 0.35 * face, z])             # slight pleat
        d = np.array([0.0, face, 0.0])
        # apply sheet twist about the x axis (through the sheet centre)
        CA[r] = rot_x(p, phi)
        SCDIR[r] = rot_x(d, phi, about=False)
        SSE[r] = name

SHEET_CENTRE = np.mean([CA[r] for r in CA], axis=0)

# --- helices ---------------------------------------------------------------
def place_helix(name, lo, hi, face, a1, a2):
    n = hi - lo + 1
    nrm = np.array([0.0, float(face), 0.0])
    P1 = CA[a1] + HELIX_OFF * nrm
    P2 = CA[a2] + HELIX_OFF * nrm
    mid = 0.5 * (P1 + P2)
    v = P2 - P1
    if np.linalg.norm(v) < 1e-6:
        v = np.array([0.0, 0.0, -1.0])
    u = v / np.linalg.norm(v)
    half = 0.5 * HELIX_RISE * (n - 1)
    A = mid - half * u
    # orthonormal frame
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, u)) > 0.9:
        tmp = np.array([1.0, 0.0, 0.0])
    p = np.cross(u, tmp); p /= np.linalg.norm(p)
    q = np.cross(u, p)
    # phase: put the hydrophobic moment towards the sheet
    ax = sum(HYD[aa(lo + i)] * math.cos(math.radians(100.0 * i)) for i in range(n))
    ay = sum(HYD[aa(lo + i)] * math.sin(math.radians(100.0 * i)) for i in range(n))
    alpha = math.atan2(ay, ax)
    want = -nrm                                   # from helix axis toward sheet
    want = want - np.dot(want, u) * u
    want /= np.linalg.norm(want)
    beta = math.atan2(np.dot(want, q), np.dot(want, p))
    th0 = beta - alpha
    pts, rads = [], []
    for i in range(n):
        th = th0 + math.radians(100.0 * i)
        rad = math.cos(th) * p + math.sin(th) * q
        pts.append(A + u * (HELIX_RISE * i) + HELIX_R * rad)
        rads.append(rad)
    # relieve clashes with the sheet: push the whole helix out along the normal
    sheetCA = [CA[r] for r in CA if SSE.get(r, '') in ('bA', 'bB', 'bC', 'bD', 'bE', 'bF')]
    for _ in range(40):
        dmin = min(np.linalg.norm(pt - c) for pt in pts for c in sheetCA)
        if dmin >= 8.0:
            break
        pts = [pt + 0.4 * nrm for pt in pts]
    for i in range(n):
        CA[lo + i] = pts[i]
        SCDIR[lo + i] = rads[i]
        SSE[lo + i] = name

for h in HELICES:
    place_helix(*h)

# --- loops / termini --------------------------------------------------------
known = sorted(CA)
CENTRE = np.mean([CA[r] for r in known], axis=0)

def fill_loop(lo, hi):
    """residues lo..hi have no coordinates; interpolate with an outward bulge"""
    a, b = lo - 1, hi + 1
    n = hi - lo + 1
    if a in CA and b in CA:
        P, Q = CA[a], CA[b]
        chord = np.linalg.norm(Q - P)
        mid = 0.5 * (P + Q)
        out = mid - CENTRE
        if np.linalg.norm(out) < 1e-3:
            out = np.array([0.0, 0.0, 1.0])
        out /= np.linalg.norm(out)
        bulge = min(11.0, max(0.0, (2.9 * (n + 1) - chord) / 2.0))
        for j, r in enumerate(range(lo, hi + 1), start=1):
            t = j / (n + 1.0)
            pos = (1 - t) * P + t * Q + bulge * math.sin(math.pi * t) * out
            CA[r] = pos
            d = pos - CENTRE
            d = d / (np.linalg.norm(d) + 1e-9)
            # hydrophobic loop residues are assumed to point back into the core
            if aa(r) in "FILVMWYC":
                d = -d
            SCDIR[r] = d
            SSE[r] = "loop"
    else:                       # terminus
        anchor = a if a in CA else b
        base = CA[anchor]
        out = base - CENTRE
        out /= (np.linalg.norm(out) + 1e-9)
        order = range(lo, hi + 1) if anchor == a else range(hi, lo - 1, -1)
        for j, r in enumerate(order, start=1):
            pos = base + out * (3.2 * j) + np.array([0.0, 0.0, 1.6 * j * (1 if anchor == a else -1)])
            CA[r] = pos
            SCDIR[r] = out
            SSE[r] = "term"

gaps = []
cur = None
for r in range(1, L + 1):
    if r not in CA:
        if cur is None:
            cur = [r, r]
        else:
            cur[1] = r
    else:
        if cur:
            gaps.append(tuple(cur)); cur = None
if cur:
    gaps.append(tuple(cur))
for g in gaps:
    fill_loop(*g)

assert len(CA) == L

# pseudo side-chain centroids
SC = {r: CA[r] + DCB[aa(r)] * SCDIR[r] for r in range(1, L + 1)}

# ----------------------------------------------------------------------------
# 3. scoring
# ----------------------------------------------------------------------------
STRAND_NAMES = {s[0] for s in STRANDS}
SHEET_NEIGHBOURS = {frozenset(("bB", "bA")), frozenset(("bA", "bC")),
                    frozenset(("bC", "bD")), frozenset(("bD", "bE")),
                    frozenset(("bB", "bF"))}
CORE_PAIRS = {frozenset(("bB", "bA")), frozenset(("bA", "bC")),
              frozenset(("bC", "bD")), frozenset(("bD", "bE"))}

def seqsep_weight(d):
    if d < 10:
        return 0.55
    if d < 17:
        return 0.80
    if d < 24:
        return 0.92
    return 1.0

rows = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = float(np.linalg.norm(SC[i] - SC[j]))
        # soft distance score
        if d <= 5.0:
            ds = 1.0
        else:
            ds = math.exp(-((d - 5.0) / 3.6) ** 2)
        if ds < 1e-3:
            continue
        ai, aj = aa(i), aa(j)
        s = ds * WT[ai] * WT[aj] * seqsep_weight(j - i)

        si, sj = SSE[i], SSE[j]
        pair = frozenset((si, sj))
        # cross-strand pairs in the sheet: geometry is the most reliable part
        if si in STRAND_NAMES and sj in STRAND_NAMES and si != sj:
            if pair in CORE_PAIRS:
                s *= 2.0
            elif pair in SHEET_NEIGHBOURS:
                s *= 1.15
            else:
                s *= 0.55
        # helix-on-sheet packing: reliable core
        elif (si in STRAND_NAMES) != (sj in STRAND_NAMES):
            if "loop" not in (si, sj) and "term" not in (si, sj):
                s *= 1.35
        elif si.startswith("a") and sj.startswith("a") and si != sj:
            s *= 1.0
        if si in ("loop", "term") or sj in ("loop", "term"):
            s *= 0.75
        if si == "term" or sj == "term":
            s *= 0.5
        # the Gly/Ser-rich CC loop (74-85) and the Ser-rich 151-161 loop are
        # expected to be flexible / solvent exposed
        for r in (i, j):
            if 74 <= r <= 85 or 151 <= r <= 161:
                s *= 0.65
            if r >= 162:
                s *= 0.80
        # chemistry bonuses
        if (ai in CHARGE_POS and aj in CHARGE_NEG) or (ai in CHARGE_NEG and aj in CHARGE_POS):
            s *= 1.20
        if ai in AROM and aj in AROM:
            s *= 1.12
        if ai in CHARGE_POS and aj in CHARGE_POS:
            s *= 0.80
        if ai in CHARGE_NEG and aj in CHARGE_NEG:
            s *= 0.80
        rows.append((s, i, j, d))

rows.sort(key=lambda t: -t[0])
sel = rows[:NPAIRS]

top = sel[0][0]
lines = []
for rank, (s, i, j, d) in enumerate(sel, start=1):
    score = s / top
    lines.append(f"{i} {j} {score:.4f}")

with open(os.path.join(OUT, "protein_2afe93_contacts.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

print(f"wrote {len(lines)} pairs")
print("secondary structure:")
for name, lo, hi, *_ in STRANDS:
    print(f"  {name}: {lo}-{hi}  {SEQ[lo-1:hi]}")
for name, lo, hi, *_ in HELICES:
    print(f"  {name}: {lo}-{hi}  {SEQ[lo-1:hi]}")
print("top 40:")
for s, i, j, d in sel[:40]:
    print(f"   {i:4d} {aa(i)}  {j:4d} {aa(j)}   d={d:5.2f}  {SSE[i]:5s} {SSE[j]:5s}  {s/top:.3f}")
