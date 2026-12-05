#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_578de4 (sequence only).

Model (hand-built from sequence patterns, no external tools/databases):
  b1 4-15 | helix 21-30 (CxxxC) | b2 41-51 / b3 55-62 hairpin | b4 69-84 (CxC) /
  b5 88-96 hairpin | b6 107-113 / b7 117-120 hairpin.
  Disulfides assumed: C3-C119, C22-C69, C26-C71 (cysteine-stabilised a/b motif).
Each structural hypothesis adds weight to the pairs it implies; scores are
heuristic ranks, not probabilities.
"""
import os, math
from collections import defaultdict

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWR"
       "AIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
NPAIRS = 230
SIZE = dict(G=0.0, A=0.5, S=0.5, T=0.65, P=0.55, C=0.85, D=0.7, N=0.75, V=0.9,
            I=1.0, L=1.0, M=1.0, F=1.0, W=1.0, Y=1.0, K=0.9, R=0.95, E=0.9,
            Q=0.9, H=0.9)
HYD = set("VILMFWYC")
S = defaultdict(float)

def add(i, j, w, sized=True):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    f = math.sqrt(SIZE[SEQ[i-1]] * SIZE[SEQ[j-1]]) if sized else 1.0
    a, b = SEQ[i-1], SEQ[j-1]
    if sized and a in HYD and b in HYD: f *= 1.1
    S[(i, j)] += w * f

def anti(lo, hi, total, w, diag=0.33):
    """antiparallel ladder: residue i (lo..hi) pairs with total-i."""
    for i in range(lo, hi + 1):
        add(i, total - i, w)
        add(i, total - i - 2, w * diag)
        add(i, total - i + 2, w * diag)

def par(lo, hi, off, w, diag=0.3):
    for i in range(lo, hi + 1):
        add(i, i + off, w)
        add(i, i + off + 2, w * diag); add(i, i + off - 2, w * diag)

# --- disulfides (CS-alpha/beta pattern + termini link) ---
for i, j, w in [(3,119,0.62),(22,69,0.62),(26,71,0.62),(22,71,0.30),(26,69,0.30)]:
    add(i, j, w, sized=False)

# --- b2/b3 hairpin (turn G53-N54) ---
anti(43, 50, 107, 0.62)
anti(44, 50, 106, 0.22, diag=0.0)
# --- b4/b5 hairpin (turn D85-N87), two registers ---
anti(75, 83, 173, 0.46)
anti(75, 83, 172, 0.42)
# --- helix (21-30) on the cystine face of b4 / b3 ---
for i, j, w in [(29,73,0.30),(29,71,0.25),(25,71,0.24),(25,69,0.22),(26,73,0.20),
                (30,73,0.16),(22,62,0.10),(25,60,0.14),(29,58,0.12),(26,60,0.12),
                (29,60,0.12),(25,62,0.10),(29,56,0.08),(33,73,0.10),(33,75,0.10),
                (25,45,0.07),(29,45,0.06),(29,49,0.06),(25,49,0.06),(37,77,0.06),
                (29,75,0.10),(22,60,0.08),(21,69,0.08),(19,69,0.06)]:
    add(i, j, w)
# --- b3/b4 hairpin (loop 63-68), meander continuation ---
anti(55, 62, 131, 0.22, diag=0.25)
anti(56, 62, 133, 0.13, diag=0.0)
anti(55, 61, 129, 0.11, diag=0.0)
# --- b6/b7 hairpin (turn N114-N116) ---
anti(108, 112, 229, 0.28, diag=0.25)
anti(109, 113, 230, 0.22, diag=0.0)
anti(110, 113, 231, 0.12, diag=0.0)
# --- b5/b6 antiparallel (loop 97-106) ---
anti(89, 96, 203, 0.14, diag=0.25)
anti(89, 95, 201, 0.08, diag=0.0)
anti(91, 97, 205, 0.08, diag=0.0)
# --- b1 with b7 (C3-C119 neighbourhood) and b1 with b2 edge ---
anti(2, 8, 122, 0.13, diag=0.25)
par(2, 6, 116, 0.09, diag=0.0)
anti(6, 14, 59, 0.08, diag=0.25)
anti(6, 14, 57, 0.05, diag=0.0)
anti(8, 14, 61, 0.05, diag=0.0)
# --- generic second-layer core packing ---
core_b1 = [6, 8, 12, 14]
core_b6 = [108, 110, 112, 117, 120]
core_45 = [76, 78, 80, 84, 89, 91, 93, 95]
faceA = [45, 49, 51, 56, 58, 60, 73, 77, 81]
for a in core_b6:
    for b in core_45: add(b, a, 0.075)
    for b in core_b1: add(b, a, 0.05)
for a in core_b1:
    for b in core_45: add(a, b, 0.045)
    for b in faceA: add(a, b, 0.03)
for a in [102]:
    for b in [78, 93, 95, 108, 110]: add(b, a, 0.04)

# taper pairs at the frayed far ends of the two main hairpins / loop residues
for (i, j), f in {(43,64):0.4,(44,63):0.6,(44,62):0.6,(45,62):0.85,(76,97):0.5,(75,97):0.4,
                  (75,98):0.3,(76,96):0.7,(77,96):0.85,(76,95):0.8,(75,96):0.5,
                  (75,95):0.6,(77,97):0.5,(78,97):0.5,(76,99):0.3,(77,98):0.4}.items():
    if (i, j) in S: S[(i, j)] *= f
ranked = sorted(S.items(), key=lambda kv: -kv[1])
# filler (should not be needed): hydrophobic pairs at long range
if len(ranked) < NPAIRS:
    have = set(S)
    extra = [((i, j), 0.001) for i in range(1, L+1) for j in range(i+24, L+1)
             if SEQ[i-1] in HYD and SEQ[j-1] in HYD and (i, j) not in have]
    ranked += extra
ranked = ranked[:NPAIRS]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_578de4_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {min(0.99, s/top*0.9):.4f}\n")
print(L, len(S), len(ranked))
