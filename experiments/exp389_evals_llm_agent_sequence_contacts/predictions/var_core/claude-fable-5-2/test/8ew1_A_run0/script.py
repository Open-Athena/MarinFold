#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_4da4f5 (sequence only).
Model: GH16-like (concanavalin-A-like) beta-sandwich recalled from memory.
Two antiparallel sheets are laid out on a grid (x = strand slot, y = position
along the strand, in residue units); registers come from motif alignment to the
GH16 family and from hairpin geometry.  Scores are heuristic ranks only."""
import math
seq = ("MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPNNPKWKGRQPT"
       "FFAKENTTFEDGCCVMRTYKPEAGSLPEGYTHTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNER"
       "NWWTLIDICENCPGNPANRHDLNSNVHVFKAPADKGDIKKHINFPAKYYIPFELQKDFHVWGLDWSKEYI"
       "RLYIDGVLYREIENKYWHQPLRINLNNESNKWFGALPDDNNMDSEYLIDYVRVWYKK")
L = len(seq); N = 507
aa = lambda i: seq[i-1]
w = dict(G=0.05, A=0.5, S=0.5, T=0.6, P=0.5, C=0.8, D=0.65, N=0.65, E=0.8, Q=0.8,
         K=0.8, R=0.9, H=0.85, V=0.9, I=1.0, L=1.0, M=1.0, F=1.1, Y=1.1, W=1.1)
pos, neg = set("KR"), set("DE")
def tf(i, j):
    a, b = aa(i), aa(j); f = w[a]*w[b]
    if (a in pos and b in neg) or (a in neg and b in pos): f *= 1.25
    if (a in pos and b in pos) or (a in neg and b in neg): f *= 0.6
    return f

def yI(i):  # catalytic-like strand with the GH16 beta-bulge (I148/C149)
    return {148: 2.0, 149: 2.6, 150: 3.0, 151: 4.0, 152: 5.0}.get(i, i-146)
coreI = {142, 144, 146, 148, 149, 151}
# name: (sheet, x-slot, residues, y(i), core-facing test)
S = {
 # concave sheet (cleft side): B? - C - F - O - H - I - J - K
 'B': ('c', -1, range(54, 59),  lambda i: 61-i,  lambda i: i % 2 == 1),
 'C': ('c', 0, range(67, 75),   lambda i: i-66,  lambda i: i % 2 == 0),
 'F': ('c', 1, range(100, 110), lambda i: 107-i, lambda i: i % 2 == 1),
 'O': ('c', 2, range(231, 240), lambda i: i-235, lambda i: i % 2 == 1),
 'H': ('c', 3, range(127, 137), lambda i: 133-i, lambda i: i % 2 == 1),
 'I': ('c', 4, range(141, 153), yI,              lambda i: i in coreI),
 'J': ('c', 5, range(162, 172), lambda i: 168-i, lambda i: i % 2 == 0),
 'K': ('c', 6, range(177, 186), lambda i: i-180, lambda i: i % 2 == 0),
 # convex sheet: D - (E above A) - P - G - L - M - N
 'D': ('v', 0, range(75, 81),   lambda i: 85-i,  lambda i: i % 2 == 1),
 'E': ('v', 1, range(83, 91),   lambda i: i-78,  lambda i: i % 2 == 0),
 'A': ('v', 1, range(37, 48),   lambda i: i-43,  lambda i: i % 2 == 1),
 'P': ('v', 2, range(251, 268), lambda i: 262-i, lambda i: i % 2 == 0),
 'G': ('v', 3, range(111, 125), lambda i: i-118, lambda i: i % 2 == 0),
 'L': ('v', 4, range(197, 207), lambda i: 203-i, lambda i: i % 2 == 1),
 'M': ('v', 5, range(208, 216), lambda i: i-212, lambda i: i % 2 == 0),
 'N': ('v', 6, range(217, 226), lambda i: 220-i, lambda i: i % 2 == 0),
}
adj = [('I','J',0.95), ('J','K',0.90), ('L','M',0.95), ('M','N',0.90), ('D','E',0.85),
       ('H','I',0.80), ('A','P',0.72), ('P','G',0.58), ('G','L',0.58), ('O','H',0.50),
       ('F','O',0.47), ('C','F',0.45), ('E','P',0.50), ('B','C',0.18)]
sc = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or s <= 0: return
    sc[(i, j)] = max(sc.get((i, j), 0), s)

# 1) lateral neighbours inside a sheet: directly cross-strand + diagonal (same face)
for a, b, base in adj:
    _, _, ra, ya, ca = S[a]; _, _, rb, yb, cb = S[b]
    for i in ra:
        for j in rb:
            d = abs(ya(i) - yb(j))
            g = math.exp(-(d/0.7)**2) + 0.40*math.exp(-((d-2)/0.7)**2)
            if ca(i) != cb(j): g *= 0.3          # opposite faces cannot touch
            add(i, j, base*g*tf(i, j))

# 2) packing across the sandwich core (core-facing residues of the two sheets)
XOFF, YOFF, SIG = -0.5, 0.5, 4.8
for a, (sa, xa, ra, ya, ca) in S.items():
    if sa != 'c': continue
    for b, (sb, xb, rb, yb, cb) in S.items():
        if sb != 'v': continue
        for i in ra:
            if not ca(i): continue
            for j in rb:
                if not cb(j): continue
                dx = 4.8*(xa - (xb + XOFF)); dy = 3.3*(ya(i) - (yb(j) + YOFF))
                add(i, j, 0.33*math.exp(-(dx*dx+dy*dy)/(2*SIG*SIG))*tf(i, j))

# 3) a few motif-based extras (putative site D147/H167/H181/E150; loop Trp in cleft)
for i, j, s in [(147,181,0.45),(150,167,0.40),(145,179,0.35),(150,183,0.30),(160,147,0.25),
                (242,134,0.22),(242,145,0.20),(242,236,0.20),(143,169,0.30),(45,262,0.45),
                (119,262,0.25),(57,71,0.15),(64,106,0.12)]:
    add(i, j, s)

# 4) generic filler (only reached far down the list): hydrophobic pairs by separation
ranked = sorted(sc.items(), key=lambda kv: -kv[1])
if len(ranked) < N:
    hyd = [i for i in range(37, L+1) if aa(i) in "FWYLIMV"]
    extra = [((i, j), 0.001*w[aa(i)]*w[aa(j)]/(1+abs(j-i)/100)) for i in hyd for j in hyd
             if j-i >= 6 and (i, j) not in sc]
    ranked += sorted(extra, key=lambda kv: -kv[1])
ranked = ranked[:N]
top = ranked[0][1]
with open("protein_4da4f5_contacts.txt", "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {min(1.0, s/top):.4f}\n")
print(len(sc), "candidates;", len(ranked), "written")
