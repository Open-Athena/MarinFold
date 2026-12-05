#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_91ecfe (sequence only).
Model: PH-like 7-strand antiparallel sandwich/barrel (b1..b7) + C-terminal helix.
Scores are heuristic ranks, not probabilities."""
import math, os
from collections import defaultdict

SEQ = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(SEQ); N = 215
aa = lambda i: SEQ[i-1]
SIZE = dict(G=0.05,A=0.45,S=0.45,T=0.6,P=0.5,D=0.6,N=0.65,H=0.8,C=0.8,V=0.9,I=1.0,L=1.0,
            M=1.0,F=1.1,Y=1.1,W=1.15,K=0.85,R=0.95,E=0.85,Q=0.85)
POS, NEG = set("KR"), set("DE")
def pf(i, j):
    a, b = aa(i), aa(j); f = SIZE[a]*SIZE[b]
    if (a in POS and b in POS) or (a in NEG and b in NEG): f *= 0.6
    if (a in POS and b in NEG) or (a in NEG and b in POS): f *= 1.15
    return f

S = defaultdict(float)
def add(i, j, v):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L: S[(i, j)] += v

# secondary structure (assumed)
STR = {1:(5,12), 2:(16,22), 3:(48,55), 4:(60,67), 5:(72,76), 6:(79,85), 7:(88,97)}
HELIX = (99, 111)
inr = lambda r, s, pad=0: STR[s][0]-pad <= r <= STR[s][1]+pad

# antiparallel ladders: (strandA, strandB, confidence, {i+j register: weight})
LADDERS = [
 (1, 2, 0.85, {27:0.65, 28:0.25, 26:0.10}),          # hairpin, turn SGS
 (3, 4, 0.90, {116:0.36, 115:0.32, 114:0.32}),       # hairpin, turn NSSG
 (6, 7, 0.90, {174:0.55, 173:0.45}),                 # hairpin, turn SRK
 (5, 6, 0.55, {155:0.40, 154:0.35, 156:0.25}),       # turn NPH
 (1, 7, 0.50, {101:0.40, 103:0.30, 99:0.30}),        # closes the sandwich corner
 (2, 3, 0.50, {71:0.30, 69:0.25, 70:0.25, 72:0.10, 68:0.10}),
]
for a, b, conf, regs in LADDERS:
    for sm, w in regs.items():
        for i in range(STR[a][0]-1, STR[a][1]+2):
            j = sm - i
            if not inr(j, b, 1): continue
            edge = 1.0 if (inr(i, a) and inr(j, b)) else 0.5
            add(i, j, conf*w*edge*pf(i, j))
            for d in (-2, 2):                      # diagonal same-face neighbours
                if inr(j+d, b, 1):
                    add(i, j+d, 0.28*conf*w*edge*pf(i, j+d))

# approximate height (z, in residues) along the barrel axis; top = b1/b2, b3/b4, b6/b7 loops
def z(r):
    if inr(r,1,1): return r-8.5
    if inr(r,2,1): return 18.5-r
    if inr(r,3,1): return r-51.5
    if inr(r,4,1): return 63.5-r
    if inr(r,5,1): return 73.5-r
    if inr(r,6,1): return r-81.2
    if inr(r,7,1): return 92.5-r
    return None
def strand(r):
    for s in STR:
        if inr(r, s): return s
    return None
# probability that a residue points into the core (parity per strand)
PINT = {1:(0,0.8), 2:(1,0.8), 3:(0,0.5), 4:(0,0.5), 5:(0,0.5), 6:(1,0.85), 7:(1,0.55)}
def pint(r):
    s = strand(r); par, p = PINT[s]
    return p if r % 2 == par else 1-p
HYD = dict(I=1,L=1,V=0.9,F=1.1,Y=0.9,W=1.0,M=1,A=0.4,T=0.35,C=0.8,K=0.3,R=0.3,E=0.2,Q=0.25,
           H=0.35,S=0.15,N=0.15,D=0.1,P=0.2,G=0.0)
# core contacts between non-adjacent strands (across the sandwich)
for i in range(1, L+1):
    for j in range(i+6, L+1):
        si, sj = strand(i), strand(j)
        if si is None or sj is None or si == sj: continue
        d = min(abs(si-sj), 7-abs(si-sj))
        if d < 2: continue
        fac = 1.0 if d == 3 else 0.45
        dz = z(i)-z(j)
        add(i, j, 0.30*fac*pint(i)*pint(j)*HYD[aa(i)]*HYD[aa(j)]*math.exp(-dz*dz/(2*1.6**2)))

# C-terminal helix caps the bottom of the sandwich (helix face 100,103,104,107,108,111 + F97)
HFACE = {97:0.7, 100:0.35, 103:0.75, 104:1.0, 107:1.0, 108:0.55, 111:0.4, 101:0.2, 110:0.2}
for h, hw in HFACE.items():
    for r in range(1, L+1):
        s = strand(r)
        if s is None or r == h: continue
        zz = z(r)
        p = max(pint(r), 0.6 if zz < -2.5 else 0)
        # helix N-term near b1/b7 corner, C-term toward b3/b4/b5
        side = 1.0
        if h <= 104 and s in (3, 4): side = 0.7
        if h >= 107 and s in (7,): side = 0.7
        add(r, h, 0.33*hw*side*p*HYD[aa(r)]*math.exp(-(zz+2.5)**2/(2*2.0**2)))
# strand b7 end -> helix start
for i, j, v in [(97,104,0.16),(97,103,0.12),(93,104,0.05),(95,103,0.05),(96,102,0.06),(100,107,0.05),(104,111,0.04)]:
    add(i, j, v)

# long b2-b3 loop (23-47): weak guesses, packs on the outer hydrophobic patch
for lr, lw in {25:1.0, 36:0.8, 40:0.6, 24:0.5}.items():
    for r in (7, 20, 90, 94, 51, 49, 18, 92):
        add(lr, r, 0.045*lw*HYD[aa(r)])
# extra salt-bridge candidates
for i, j in [(5,96),(16,55),(16,53),(11,88),(9,82),(53,82),(61,80),(52,79)]:
    add(i, j, 0.04)

# weak generic background so the list can always be filled
for i in range(1, L+1):
    for j in range(i+6, L+1):
        if strand(i) and strand(j):
            add(i, j, 0.002*HYD[aa(i)]*HYD[aa(j)])

ranked = sorted(S.items(), key=lambda kv: -kv[1])[:N]
mx = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_91ecfe_contacts.txt")
with open(out, "w") as f:
    for (i, j), v in ranked:
        f.write(f"{i} {j} {v/mx:.4f}\n")
print(len(ranked), "pairs written to", out)
