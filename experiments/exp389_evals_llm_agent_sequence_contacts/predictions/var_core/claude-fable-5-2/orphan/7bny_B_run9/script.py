#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_36765b (sequence only).
Scores are heuristic ranks, NOT calibrated probabilities.

Assumed secondary structure (from hydrophobic periodicity):
  b1 12-19, a1 24-45 (amphipathic, possible kink at G32), b2 49-55,
  loop 56-73, b3 72-80, b4 85-94, a2 101-112, b5 113-123, b6 126-137
Assumed topology: two beta-alpha-beta crossovers (b1-a1-b2, b4-a2-b5) and two
hairpins (b3-b4, b5-b6) in one mixed sheet, helices on one face.
Several strand pairings / registers are superposed with prior weights.
"""
import os
from collections import defaultdict

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPW"
       "KSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ)
N = 266
aa = lambda i: SEQ[i - 1]

# propensity of a residue type to make side-chain contacts
SIZE = dict(G=0.05, A=0.5, S=0.5, T=0.65, P=0.5, D=0.7, N=0.7, C=0.85, H=0.9)
size = lambda r: SIZE.get(r, 1.0)
HYD = dict(F=1, W=1, I=1, L=1, M=1, V=1, Y=0.9, C=0.8, H=0.5, A=0.4, T=0.3,
           K=0.25, R=0.3, E=0.2, Q=0.25, P=0.2, S=0.15, D=0.1, N=0.1, G=0.0)
POS, NEG = set("KR"), set("DE")

def pairfac(i, j):
    a, b = aa(i), aa(j)
    f = size(a) * size(b)
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.15
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.55
    if HYD[a] >= 0.9 and HYD[b] >= 0.9:
        f *= 1.15
    return f

score = defaultdict(float)

def add(i, j, p, typed=True):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    score[(i, j)] += p * (pairfac(i, j) if typed else 1.0)

def anti(A, B, regs, P, direct=0.6, diag=0.2):
    """antiparallel pairing of strands A,B; regs = {i+j: weight}"""
    for s, w in regs.items():
        for i in range(A[0], A[1] + 1):
            j = s - i
            if B[0] <= j <= B[1]:
                add(i, j, P * w * direct)
                for jj in (j - 2, j + 2):
                    if B[0] <= jj <= B[1]:
                        add(i, jj, P * w * diag)

def par(A, B, offs, P, direct=0.5, diag=0.2):
    """parallel pairing; offs = {j-i: weight}"""
    for d, w in offs.items():
        for i in range(A[0], A[1] + 1):
            j = i + d
            if B[0] <= j <= B[1]:
                add(i, j, P * w * direct)
                for jj in (j - 2, j + 2):
                    if B[0] <= jj <= B[1]:
                        add(i, jj, P * w * diag)

b1, b2, b3, b4, b5, b6 = (12, 19), (49, 55), (72, 80), (85, 94), (113, 123), (126, 137)

# --- hairpins (most confident) ---
anti(b3, b4, {165: 0.55, 167: 0.25, 166: 0.10, 163: 0.10}, 0.85)
anti(b5, b6, {249: 0.40, 251: 0.30, 253: 0.15, 252: 0.10, 250: 0.05}, 0.80)

# --- beta-alpha-beta crossovers (parallel strands) ---
par(b1, b2, {38: 0.5, 36: 0.3, 40: 0.2}, 0.45)
par(b4, b5, {29: 0.4, 31: 0.35, 27: 0.25}, 0.35)

# --- alternative sheet neighbours of the central strand b1 etc. ---
anti(b1, b5, {134: 0.4, 132: 0.3, 136: 0.3}, 0.25)
par(b1, b5, {102: 0.4, 100: 0.3, 104: 0.3}, 0.10)
par(b1, b4, {73: 0.4, 71: 0.3, 75: 0.3}, 0.20)
anti(b1, b4, {103: 0.4, 105: 0.3, 101: 0.3}, 0.10)
anti(b2, b3, {128: 0.35, 130: 0.35, 126: 0.3}, 0.18)
anti(b1, b3, {92: 0.4, 94: 0.3, 90: 0.3}, 0.10)
anti(b1, b6, {147: 0.4, 149: 0.3, 145: 0.3}, 0.10)
anti(b2, b6, {183: 0.4, 185: 0.3, 181: 0.3}, 0.08)
par(b2, b5, {64: 0.4, 66: 0.3, 62: 0.3}, 0.08)
par(b2, b4, {35: 0.4, 37: 0.3, 33: 0.3}, 0.08)

# --- helix packing (manual, from amphipathic faces + crossover geometry) ---
helix = [
    # a1 (hydrophobic face L24 I28 F29 W35 A36 H39 V42 V43) on b1
    (17, 28, .35), (19, 28, .30), (17, 24, .25), (15, 28, .15), (19, 29, .20),
    (17, 29, .15), (15, 35, .30), (17, 35, .20), (13, 35, .15), (15, 36, .15),
    (13, 39, .20), (13, 42, .25), (15, 39, .15), (13, 36, .12), (13, 43, .12),
    (15, 42, .12),
    # a1 C-term on b2
    (42, 51, .30), (43, 51, .25), (43, 53, .15), (39, 51, .20), (35, 53, .25),
    (39, 53, .20), (42, 53, .15), (28, 53, .12), (35, 51, .10), (36, 53, .10),
    (29, 53, .12), (40, 51, .10), (44, 51, .12), (28, 55, .08),
    # a2 (L102 V103 E106 W107 C110) on b5
    (107, 115, .30), (110, 117, .25), (107, 117, .20), (103, 117, .12),
    (106, 115, .10), (103, 121, .15), (102, 121, .15), (107, 119, .12),
    (103, 119, .10), (107, 114, .15), (107, 118, .10), (103, 120, .10),
    (110, 118, .10),
    # a2 on b4 and the 93-100 linker
    (90, 102, .20), (90, 103, .20), (88, 107, .20), (88, 103, .15),
    (86, 110, .15), (86, 107, .15), (90, 107, .12), (88, 110, .12),
    (92, 102, .12), (95, 102, .15), (98, 107, .10), (95, 103, .10),
    # helix-helix and a1 over other strands (weak)
    (35, 107, .08), (29, 107, .06), (28, 103, .06), (24, 102, .05),
    (35, 86, .07), (35, 88, .07), (35, 90, .07), (35, 79, .07), (35, 75, .06),
    (35, 115, .07), (35, 117, .07), (28, 117, .06), (29, 117, .06),
    # loops covering the far face of the sheet (weak)
    (91, 98, .12), (71, 78, .12), (16, 98, .05), (16, 71, .05), (54, 71, .06),
    (59, 71, .06), (62, 71, .06), (6, 16, .06), (4, 16, .05), (10, 16, .05),
    (68, 78, .06), (95, 118, .05), (98, 118, .06), (98, 120, .06),
]
for i, j, p in helix:
    add(i, j, p)

# --- generic low-level filler: buried-residue pairs, favouring long range ---
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        h = HYD[aa(i)] * HYD[aa(j)]
        if h > 0.25:
            score[(i, j)] += 0.02 * h * (1.0 if j - i >= 24 else 0.6)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
top = ranked[0][1]
outdir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(outdir, "protein_36765b_contacts.txt"), "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / top:.4f}\n")
print(len(ranked), "pairs written")
for (i, j), s in ranked[:40]:
    print(i, j, aa(i), aa(j), round(s / top, 3))
