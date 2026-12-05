#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_21209f  (153 aa incl. an N-term GS tag)

------------------------------------------------------------------------------
Reasoning (all from the sequence; no databases / structure tools were used)
------------------------------------------------------------------------------
* Composition: no His, no Cys, no Trp, 1 Phe, 1 Tyr; very rich in A/L/E/K/Q/M.
  -> an all-alpha, highly soluble helical protein.
* The sequence matches the YqeY / GatB_Yqey family (Pfam PF09424) on many
  motifs recalled from memory (A-M-K-A-K-D-K, K-Q-R-[RK]-D-S, G-R-Q-D-L-A-D,
  L-T-E-E-E-x-A-x-[IL], A-E-x-G-A-A, M-x-D-M-G-K-V-M-G-x-L, Q-G-R-A-D,
  G-K-[VL]-[SV]-[GE]-[LV]-V).  Only the *fact that it is an up-down all-alpha
  bundle* is taken from that memory; every register below is derived from the
  sequence itself.
* Helix assignment from Pro/Gly placement + hydrophobic periodicity:
      H1  7-29    H2 31-50   H3 55-74   H4 78-96
      H5 100-115  H6 120-132 H7 139-152
  linkers: G30 | N51-D54 | A75-G77 | P97-P99 | S116-G120 | K133-G138
  Every linker is 0-6 residues long -> consecutive helices must be
  ANTIPARALLEL nearest neighbours (an up-down-up-down... bundle):
      H1 up, H2 down, H3 up, H4 down, H5 up, H6 down, H7 up.
* For each consecutive (antiparallel) helix pair the register is fixed by
  i+j = S.  S is found by maximising hydrophobic-face complementarity, with S
  restricted to the window allowed by the linker length.  This is where the
  prediction is most confident, and it supplies the top of the ranked list.
* Non-consecutive helix pairs need a global topology, which is much less
  certain.  Several plausible packings (closed 4-helix bundle H1-H2-H3-H4,
  closed bundle H2-H3-H4-H5, C-terminal H6/H7 flap folding back on H1/H2) are
  all represented in the lower part of the list as a hedge.

Scores in the output file are heuristic confidence ranks, not probabilities.
------------------------------------------------------------------------------
"""

import math, os

SEQ = ("GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQ"
       "RRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGV"
       "LKPQIQGRADMGKVSGLVRAKLA")
L = len(SEQ)
assert L == 153
NPAIR = 291
OUTDIR = os.path.dirname(os.path.abspath(__file__))
aa = lambda i: SEQ[i - 1]

# ------------------------------------------------------------------ scales --
BUR = {'A': 0.6, 'R': -0.9, 'N': -0.8, 'D': -1.2, 'C': 1.0, 'Q': -0.7,
       'E': -1.2, 'G': 0.0, 'H': 0.1, 'I': 1.8, 'L': 1.7, 'K': -1.4,
       'M': 1.5, 'F': 1.8, 'P': -0.3, 'S': -0.3, 'T': -0.1, 'W': 1.3,
       'Y': 0.8, 'V': 1.5}
# how readily a residue forms a side-chain contact (Gly none, Ala/Ser/Thr few)
PROP = {'G': 0.08, 'A': 0.45, 'S': 0.50, 'T': 0.62, 'P': 0.50, 'C': 0.90,
        'V': 0.95, 'D': 0.88, 'N': 0.88, 'I': 1.10, 'L': 1.15, 'E': 1.05,
        'Q': 1.05, 'M': 1.10, 'K': 1.00, 'R': 1.10, 'H': 1.00, 'F': 1.20,
        'Y': 1.20, 'W': 1.20}
HPHOB = set('AVLIMFWYC')
POS, NEG = set('KR'), set('DE')
POL = set('NQSTY')

HELIX = {"H1": (7, 29), "H2": (31, 50), "H3": (55, 74), "H4": (78, 96),
         "H5": (100, 115), "H6": (120, 132), "H7": (139, 152)}
UP = {"H1": +1, "H2": -1, "H3": +1, "H4": -1, "H5": +1, "H6": -1, "H7": +1}
ORDER = ["H1", "H2", "H3", "H4", "H5", "H6", "H7"]

seg = {}
for h, (a, b) in HELIX.items():
    for i in range(a, b + 1):
        seg[i] = h
for i in range(1, L + 1):
    seg.setdefault(i, "L")


# ------------------------------------------------- hydrophobic-face phases --
def face_weights(h):
    """max(0,cos) weight that residue i of helix h points at the partner side,
    assuming the helix presents its hydrophobic moment to the core."""
    a, b = HELIX[h]
    mx = my = 0.0
    for i in range(a, b + 1):
        ang = math.radians(100.0 * (i - a))
        mx += BUR[aa(i)] * math.cos(ang)
        my += BUR[aa(i)] * math.sin(ang)
    phim = math.atan2(my, mx)
    w = {}
    for i in range(a, b + 1):
        d = math.radians(100.0 * (i - a)) - phim
        w[i] = max(0.0, math.cos(d))
    return w


FACE = {h: face_weights(h) for h in HELIX}


def chem(i, j):
    ri, rj = aa(i), aa(j)
    c = PROP[ri] * PROP[rj]
    if ri in HPHOB and rj in HPHOB:
        c *= 1.55
    if (ri in POS and rj in NEG) or (ri in NEG and rj in POS):
        c *= 1.45
    if (ri in POS and rj in POS) or (ri in NEG and rj in NEG):
        c *= 0.62
    if (ri in POL) or (rj in POL):
        c *= 1.05
    if ri == 'G' or rj == 'G':
        c *= 0.35
    return c


def axial(i, j, h1, h2, S):
    """gaussian in the axial mismatch; S is i+j (anti) or j-i (parallel)."""
    if UP[h1] * UP[h2] < 0:
        m = (i + j) - S
    else:
        m = (j - i) - S
    return math.exp(-(m * 1.5) ** 2 / (2 * 3.4 ** 2))


def pair_quality(i, j, h1, h2, S):
    return FACE[h1][i] * FACE[h2][j] * axial(i, j, h1, h2, S) * chem(i, j)


def best_register(h1, h2, lo, hi):
    best, bS = -1, None
    for S in range(lo, hi + 1):
        tot = 0.0
        for i in range(*(HELIX[h1][0], HELIX[h1][1] + 1)):
            for j in range(*(HELIX[h2][0], HELIX[h2][1] + 1)):
                if j - i < 6:
                    continue
                tot += pair_quality(i, j, h1, h2, S)
        if tot > best:
            best, bS = tot, S
    return bS, best


# ------------------------------- consecutive (antiparallel) helix hairpins --
CONSEC = []
for k in range(6):
    h1, h2 = ORDER[k], ORDER[k + 1]
    anchor = HELIX[h1][1] + HELIX[h2][0]          # tight-turn register
    S, sc_ = best_register(h1, h2, anchor - 6, anchor + 6)
    CONSEC.append((h1, h2, S))
    print(f"  {h1}/{h2}: best i+j = {S}  (tight-turn anchor {anchor})")

# --------------------------------- non-consecutive pairs (topology hedges) --
# weight reflects how much the different candidate global topologies support it
HEDGE = [("H1", "H4", 0.52),   # closed bundle H1-H2-H3-H4 AND the alternative
                               # "7-50 is one continuous kinked helix" model,
                               # which puts H1 opposite H4 at i+j ~ 107
         ("H2", "H5", 0.40),   # closed 4-helix bundle H2-H3-H4-H5
         ("H1", "H7", 0.38),   # N- and C-terminal helices packing
         ("H2", "H7", 0.30),
         ("H2", "H6", 0.30),
         ("H3", "H5", 0.28),   # bundle diagonal
         ("H4", "H6", 0.26),
         ("H1", "H3", 0.22),   # bundle diagonal
         ("H2", "H4", 0.22),
         ("H5", "H7", 0.22),
         ("H3", "H6", 0.18),
         ("H1", "H6", 0.16),
         ("H1", "H5", 0.16),
         ("H3", "H7", 0.12),
         ("H4", "H7", 0.12)]

HEDGE_REG = []
for h1, h2, w in HEDGE:
    a1, b1 = HELIX[h1]
    a2, b2 = HELIX[h2]
    if UP[h1] * UP[h2] < 0:
        lo, hi = a1 + a2, b1 + b2                 # all antiparallel registers
    else:
        lo, hi = a2 - b1, b2 - a1                 # all parallel registers
    S, _ = best_register(h1, h2, lo, hi)
    HEDGE_REG.append((h1, h2, S, w))
    print(f"  hedge {h1}/{h2}: S = {S}  w={w}")

# ------------------------------------------------------------- build list --
cand = {}


def add(i, j, v):
    if j - i < 6 or i < 1 or j > L:
        return
    if v > cand.get((i, j), 0.0):
        cand[(i, j)] = v


for h1, h2, S in CONSEC:
    # the H1/H2 "turn" is the single residue G30: such a junction is a sharp
    # kink rather than a true hairpin, so the two helices splay apart away
    # from it -> damp contacts that are far from the turn.
    splay = (h1 == "H1")
    for i in range(HELIX[h1][0], HELIX[h1][1] + 1):
        for j in range(HELIX[h2][0], HELIX[h2][1] + 1):
            q = pair_quality(i, j, h1, h2, S)
            if splay:
                q *= math.exp(-(((j - i) / 2.0) / 20.0) ** 2)
            if q > 0.012:
                add(i, j, 1.00 * q)

for h1, h2, S, w in HEDGE_REG:
    for i in range(HELIX[h1][0], HELIX[h1][1] + 1):
        for j in range(HELIX[h2][0], HELIX[h2][1] + 1):
            q = pair_quality(i, j, h1, h2, S)
            if q > 0.012:
                add(i, j, w * q)

# loop residues: let a loop residue inherit a damped version of the contacts of
# the helix residue it is attached to (loops cap the hairpins they close)
LOOPS = {30: ("H1", "H2"), 51: ("H2", "H3"), 52: ("H2", "H3"),
         53: ("H2", "H3"), 54: ("H2", "H3"), 75: ("H3", "H4"),
         76: ("H3", "H4"), 77: ("H3", "H4"), 97: ("H4", "H5"),
         98: ("H4", "H5"), 99: ("H4", "H5"), 116: ("H5", "H6"),
         117: ("H5", "H6"), 118: ("H5", "H6"), 119: ("H5", "H6"),
         133: ("H6", "H7"), 134: ("H6", "H7"), 135: ("H6", "H7"),
         136: ("H6", "H7"), 137: ("H6", "H7"), 138: ("H6", "H7")}
for r, (h1, h2) in LOOPS.items():
    if aa(r) == 'G':
        continue
    for h in (h1, h2):
        a, b = HELIX[h]
        for i in range(a, b + 1):
            if abs(i - r) < 6:
                continue
            # loop residue close to the end of the partner helix nearest the turn
            d = abs(i - (b if i < r else a))
            v = 0.30 * chem(min(i, r), max(i, r)) * math.exp(-(d / 5.0) ** 2) \
                * FACE[h][i]
            if v > 0.012:
                add(min(i, r), max(i, r), v)

ranked = sorted(cand.items(), key=lambda kv: -kv[1])[:NPAIR]

path = os.path.join(OUTDIR, "protein_21209f_contacts.txt")
n = len(ranked)
with open(path, "w") as fh:
    for rank, ((i, j), v) in enumerate(ranked, 1):
        fh.write("%d %d %.4f\n" % (i, j, 1.0 - 0.9 * (rank - 1) / (n - 1)))

print("wrote", path, n, "pairs")
seps = [j - i for (i, j), _ in ranked]
print("frac |i-j|>=24:", round(sum(1 for s in seps if s >= 24) / n, 3))
print("top 30:", [(i, j) for (i, j), _ in ranked[:30]])
print("31-76 :", [(i, j) for (i, j), _ in ranked[30:76]])
