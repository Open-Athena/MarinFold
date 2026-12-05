#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_578de4 (sequence only).

Model: mostly-beta, disulfide-tethered protein.
  A 3-9, B 12-16 (hairpin), C 22-29, D 44-51, E 55-62 (hairpin, GN turn),
  F 72-84 (strand or amphipathic helix), G 89-96 (hairpin with F),
  H 108-113, I 117-121 (hairpin, NPN turn).
Each structural hypothesis (register / pairing) carries a weight; a pair's
score is the noisy-OR of all hypotheses that predict it, plus a weak generic
term for buried-face hydrophobic pairs between elements.
Scores are heuristic ranks, NOT calibrated probabilities.
"""
import math, os

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSC"
       "TWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
NPAIRS = 230
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.0, A=0.45, S=0.45, T=0.6, P=0.5, C=0.6, N=0.65, D=0.65, V=0.9)
def size(i): return SIZE.get(aa(i), 1.0)
HYD = dict(I=1.0, L=1.0, W=1.0, F=1.0, V=0.9, M=0.9, Y=0.8, A=0.35, C=0.3,
           H=0.25, K=0.1, R=0.1, E=0.1, Q=0.1, T=0.1)
def hyd(i): return HYD.get(aa(i), 0.0)

contrib = {}
def add(i, j, p):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L or p <= 0: return
    contrib.setdefault((i, j), []).append(min(p, 0.97))

def ladder(total, lo, hi, w, diag=0.0):
    """antiparallel pairing i+j=total for i in [lo,hi]; w = hypothesis weight"""
    for i in range(lo, hi + 1):
        j = total - i
        if not (1 <= j <= L): continue
        add(i, j, w * 0.8 * math.sqrt(size(i) * size(j)))
        if diag:
            for d in (-2, 2):
                jj = j + d
                if 1 <= jj <= L:
                    add(i, jj, w * diag * math.sqrt(size(i) * size(jj)))

# ---- disulfides ---------------------------------------------------------
add(3, 119, 0.80)                       # N-/C-terminal strands
add(22, 71, 0.42); add(26, 69, 0.42)    # nested CxxxC / CxC pairing
add(22, 69, 0.36); add(26, 71, 0.36)    # knot-like (parallel) pairing
for i, j, p in [(22, 73, .13), (26, 73, .13), (25, 69, .10), (25, 71, .10),
                (24, 70, .08), (23, 71, .08), (27, 69, .08), (24, 69, .07),
                (24, 71, .07), (21, 71, .05), (27, 71, .05)]:
    add(i, j, p)

# ---- hairpin D-E (V-K-G-N-S, type II' GN turn) ---------------------------
ladder(107, 44, 50, 0.62, diag=0.10)
ladder(105, 44, 49, 0.18)
ladder(106, 45, 50, 0.12)
add(44, 63, -1)

# ---- F-G (hairpin 173 / alt registers / helix-on-strand) -----------------
ladder(173, 76, 83, 0.36, diag=0.07)
ladder(172, 76, 83, 0.14)
ladder(174, 79, 84, 0.08)
for i, j, p in [(81, 91, .16), (80, 93, .17), (77, 93, .15), (76, 95, .13),
                (84, 91, .13), (77, 95, .10), (73, 95, .08), (80, 91, .08),
                (73, 80, .05), (77, 84, .05)]:
    add(i, j, p)                        # helix alternative for 72-84

# ---- hairpin H-I (N-P-N turn) -------------------------------------------
ladder(230, 108, 112, 0.42, diag=0.06)
ladder(229, 108, 111, 0.18)
ladder(231, 109, 112, 0.14)
ladder(232, 110, 113, 0.14)

# ---- hairpin A-B (S-R-D turn) -------------------------------------------
ladder(20, 3, 7, 0.40, diag=0.06)
ladder(22, 5, 8, 0.20)
ladder(21, 3, 7, 0.16)

# ---- A-I pairing next to the 3-119 disulfide -----------------------------
ladder(122, 1, 6, 0.36)
for i, j in [(5, 121), (1, 117), (4, 120), (2, 118)]:
    add(i, j, 0.12)                     # parallel alternative
add(4, 118, 0.10)                       # His/His pair (possible shared site)

# ---- B-C, E-F, G-H, C-D (sequence neighbours, longer loops) --------------
ladder(39, 11, 16, 0.26); ladder(37, 11, 15, 0.08); ladder(41, 12, 16, 0.08)
ladder(134, 56, 62, 0.14); ladder(132, 56, 62, 0.11); ladder(136, 56, 62, 0.11)
for i, j, p in [(60, 73, .13), (60, 76, .12), (56, 77, .10), (56, 80, .12),
                (58, 76, .10), (58, 77, .10), (56, 76, .08), (57, 77, .07)]:
    add(i, j, p)                        # helix packing back on strand E
ladder(203, 91, 96, 0.18); ladder(205, 92, 97, 0.14); ladder(201, 89, 93, 0.08)
ladder(74, 25, 29, 0.10); ladder(76, 25, 29, 0.08); ladder(72, 23, 27, 0.06)

# ---- loop hydrophobics ---------------------------------------------------
for i, j, p in [(29, 41, .12), (29, 42, .12), (29, 37, .10), (42, 48, .10),
                (41, 48, .07), (25, 41, .07), (25, 42, .07), (102, 108, .12),
                (93, 102, .09), (95, 102, .10), (37, 45, .08), (42, 62, .07),
                (102, 110, .07), (37, 48, .06), (41, 57, .06), (42, 57, .06)]:
    add(i, j, p)

# ---- generic buried-face term -------------------------------------------
ELEM = dict(A=range(3, 10), B=range(12, 17), C=range(22, 30), D=range(44, 52),
            E=range(55, 63), F=range(72, 85), G=range(89, 97),
            H=range(108, 114), I=range(117, 122))
INWARD = {4, 6, 8, 12, 14, 16, 23, 25, 27, 29, 45, 47, 49, 51, 56, 58, 60, 62,
          74, 76, 78, 80, 82, 84, 89, 91, 93, 95, 108, 110, 112, 118, 120}
SEMI = {73, 77, 81, 48, 57, 111, 117}          # second face, partly covered
elem_of = {i: e for e, r in ELEM.items() for i in r}
SHEET1, SHEET2 = set("HIABC"), set("DEFG")
BOOST = {frozenset("AE"): 1.5, frozenset("AF"): 1.5, frozenset("GH"): 1.3,
         frozenset("CD"): 1.2, frozenset("BE"): 1.15, frozenset("IF"): 1.15,
         frozenset("BF"): 1.1, frozenset("IG"): 1.1, frozenset("CG"): 1.1,
         frozenset("HD"): 1.0}
def face(i): return 1.0 if i in INWARD else (0.7 if i in SEMI else 0.35)
for i in range(1, L + 1):
    for j in range(i + 12, L + 1):
        ei, ej = elem_of.get(i), elem_of.get(j)
        if not ei or not ej or ei == ej: continue
        h = hyd(i) * hyd(j)
        if h < 0.2: continue
        cross = (ei in SHEET1) != (ej in SHEET1)
        w = 0.105 if cross else 0.045
        add(i, j, w * h * face(i) * face(j) * BOOST.get(frozenset(ei + ej), 1.0))

# ---- combine (noisy-OR) and write ---------------------------------------
score = {}
for k, ps in contrib.items():
    q = 1.0
    for p in ps: q *= (1 - p)
    score[k] = 1 - q
# strand-end / loop pairs are less certain than mid-ladder pairs
END_DECAY = {(44, 63): 0.45, (45, 62): 0.8, (76, 97): 0.5, (3, 17): 0.6,
             (6, 116): 0.5, (1, 121): 0.7, (44, 61): 0.6, (5, 17): 0.6,
             (77, 96): 0.8, (96, 107): 0.5, (97, 108): 0.5, (96, 109): 0.6}
for k, f in END_DECAY.items():
    if k in score: score[k] *= f
ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0][1] - kv[0][0], kv[0]))
assert len(ranked) >= NPAIRS, len(ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_578de4_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked[:NPAIRS]:
        assert i < j and j - i >= 6
        fh.write(f"{i} {j} {s:.4f}\n")
print(L, len(ranked), "candidates ->", NPAIRS, "written")
