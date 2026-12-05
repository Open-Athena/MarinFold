#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_36765b from sequence only.
Scores are heuristic ranks, not calibrated probabilities.
Model: N-terminal antiparallel meander A(12-20) B(24-31) C(33-45) D(49-55),
helix 71-82, hairpin E(85-92)/F(95-102), helical turn/strand 102-112,
strand G(114-121), strand/helix H(125-137).  Each hairpin is entered with
several possible registers (i+j = S) weighted by turn geometry and by
matching of the hydrophobic faces; long-range sheet/helix packing is a
low-score filler.
"""
import os, math
SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAV"
       "LRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ); N = 266
aa = lambda i: SEQ[i-1]
SIZE = dict(G=0.1, A=0.55, S=0.55, T=0.75, P=0.55, D=0.7, N=0.75, C=0.9, V=1.0, I=1.1,
            L=1.1, M=1.1, F=1.15, Y=1.1, W=1.15, K=0.95, R=1.0, E=0.95, Q=0.95, H=0.95)
HYD = set("VILMFYWC"); POS = set("KR"); NEG = set("DE")

def pairfac(a, b):
    f = math.sqrt(SIZE[a]*SIZE[b])
    if a in HYD and b in HYD: f *= 1.12
    if (a in POS and b in NEG) or (a in NEG and b in POS): f *= 1.10
    if (a in POS and b in POS) or (a in NEG and b in NEG): f *= 0.65
    return f

scores = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    scores[(i, j)] = max(scores.get((i, j), 0.0), s)

def ladder(irange, jrange, registers):
    """antiparallel pairing; registers = {i+j: weight}"""
    for S, w in registers.items():
        for i in range(irange[0], irange[1]+1):
            j = S - i
            if jrange[0] <= j <= jrange[1]:
                add(i, j, w*pairfac(aa(i), aa(j)))

# --- hairpins (local, most confident) ---
ladder((12, 20), (24, 32), {43: 0.40, 45: 0.37, 44: 0.20})          # A-B, turn N20-G23
ladder((24, 30), (33, 41), {62: 0.38, 64: 0.29, 63: 0.26})          # B-C, turn H31-G32
ladder((39, 45), (49, 55), {95: 0.40, 93: 0.31, 94: 0.17})          # C-D, turn S46-T48
ladder((85, 91), (95, 102), {186: 0.38, 188: 0.30, 187: 0.14, 185: 0.11})  # E-F
ladder((114, 121), (125, 133), {246: 0.24, 247: 0.19, 245: 0.11})   # G-H
ladder((102, 108), (114, 120), {222: 0.14, 221: 0.07, 223: 0.07})   # 102-108 / G
# --- long range: A pairs with G to close the sandwich (PH-like guess) ---
ladder((12, 20), (114, 121), {134: 0.085, 132: 0.05, 136: 0.05})
# N-terminal strand 4-10 on the free edge of D
ladder((4, 10), (49, 55), {59: 0.03})

# --- packing filler: buried faces against each other ---
def pack(set1, set2, w):
    for i in set1:
        for j in set2:
            add(i, j, w*pairfac(aa(i), aa(j)))
face1_CD = [34, 40, 42, 44, 51, 53]
face1_AB = [13, 15, 17, 19, 24, 26, 28]
helix1 = [68, 71, 75, 78, 79]
helixC = [129, 132, 133, 134, 137]
sheet2 = [86, 88, 90, 98, 100, 115, 117, 121]
pack(face1_CD, helix1, 0.060)
pack(face1_AB, helixC, 0.050)
pack([15, 17, 28, 36, 42, 44, 51, 53], sheet2, 0.038)
pack(helix1, [86, 88, 90, 98, 100], 0.030)
pack([103, 107, 110], [115, 117, 121, 88, 98], 0.028)

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N, len(scores)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(len(scores), "candidates;", len(ranked), "written")
