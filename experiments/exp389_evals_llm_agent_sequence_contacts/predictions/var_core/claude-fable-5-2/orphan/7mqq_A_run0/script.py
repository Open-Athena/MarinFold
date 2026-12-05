#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_91ecfe (sequence only).

Model: six-stranded antiparallel meander (A 6-12, B 15-27, C 48-56, D 61-67,
E 72-76, F 79-86) + long C-terminal amphipathic helix (88-110).  Alternative
(PH-like) reading: 89-97 is a 7th strand hairpinned to F, helix 99-110.
Each strand pairing is a weighted mixture of registers (i + j = const);
scores are heuristic ranks, not probabilities.
"""
import math, os
from collections import defaultdict

SEQ = ("GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQP"
       "IIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR")
L = len(SEQ); N = 215
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.08, A=0.55, S=0.5, T=0.65, P=0.5, N=0.7, D=0.7, H=0.8, C=0.8,
            K=0.85, R=0.85, E=0.85, Q=0.85, V=0.95, I=1, L=1, M=1, F=1, Y=1, W=1)
HYD = set("VILMFYWC"); POS = set("KR"); NEG = set("DE")

def pf(i, j):
    a, b = aa(i), aa(j)
    f = SIZE[a] * SIZE[b]
    if a in HYD and b in HYD: f *= 1.12
    if (a in POS and b in NEG) or (a in NEG and b in POS): f *= 1.12
    if (a in POS and b in POS) or (a in NEG and b in NEG): f *= 0.55
    return f

S = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L: S[(i, j)] += s

def ladder(r1, r2, registers, w, diag=0.3):
    """antiparallel pairing of ranges r1, r2; registers = {i+j sum: weight}"""
    for ssum, wr in registers.items():
        for i in range(r1[0], r1[1] + 1):
            j = ssum - i
            if r2[0] <= j <= r2[1]:
                add(i, j, w * wr * pf(i, j))
                for d in (-2, 2):                      # same-face diagonal neighbours
                    if r2[0] <= j + d <= r2[1]:
                        add(i, j + d, w * wr * diag * pf(i, j + d))

A, B, C, D, E, F, G7 = (6, 12), (15, 27), (48, 56), (61, 68), (72, 76), (79, 86), (88, 97)

# --- hairpins (tight turns: S13-G14, S58-G59, P77-H78) -------------------
ladder(A, B, {27: 0.45, 29: 0.27, 28: 0.14, 26: 0.14}, 1.0)
ladder(C, D, {117: 0.45, 116: 0.35, 118: 0.10, 119: 0.10}, 1.0)
ladder(E, F, {155: 0.47, 156: 0.43, 157: 0.10}, 1.0)
# --- B-C (long loop 28-47, register poorly determined) -------------------
ladder(B, C, {69: 0.07, 70: 0.10, 71: 0.18, 72: 0.15, 73: 0.20, 74: 0.17, 75: 0.13}, 0.75)
# --- D-E (HPQQP connection) ----------------------------------------------
ladder(D, E, {138: 0.15, 139: 0.30, 140: 0.30, 141: 0.25}, 0.55)
# --- A-F closure (barrel) -------------------------------------------------
ladder(A, F, {91: 0.25, 93: 0.35, 95: 0.2, 92: 0.1, 94: 0.1}, 0.30)
# --- alternative: 89-97 is strand 7 hairpinned to F, pairing with A ------
ladder(F, G7, {174: 0.5, 175: 0.3, 173: 0.2}, 0.38)
ladder(A, G7, {101: 0.3, 103: 0.4, 105: 0.3}, 0.12)

# --- core cross-sheet contacts between inward faces ----------------------
inner = {8: 1, 10: .8, 12: 1, 17: 1, 19: 1, 25: .5, 81: 1, 83: 1, 85: 1, 73: .5, 74: .6, 75: .6,
         50: .5, 54: .5, 63: .5, 65: .5, 49: .5, 51: .5, 62: .5, 64: .5}
strand_of = {}
for k, r in enumerate((A, B, C, D, E, F)):
    for i in range(r[0], r[1] + 1): strand_of[i] = k
for i in inner:
    for j in inner:
        if i < j and abs(strand_of[i] - strand_of[j]) >= 2:
            add(i, j, 0.07 * inner[i] * inner[j] * pf(i, j))

# --- helix packing --------------------------------------------------------
hface = {89: .8, 90: 1, 91: .5, 93: 1, 94: 1, 97: 1, 100: .3, 101: .4, 103: .5, 104: 1, 107: 1, 108: .7}
# N-terminal turns fold back onto strand F / E
for h in (89, 90, 91, 93, 94, 97):
    for s, w in ((85, 1), (83, 1), (81, .8), (73, .5), (74, .6), (75, .5), (72, .3)):
        d = abs((h - 88) - (86 - s if s > 78 else 6))
        add(s, h, 0.13 * hface[h] * w * math.exp(-d * d / 30.0) * pf(s, h))
# middle of helix over C/D, C-terminal turns over A/B (and vice versa, weaker)
mid, cterm = (93, 94, 97, 100, 101), (101, 103, 104, 107, 108)
cd = (49, 50, 51, 52, 54, 62, 63, 64, 65, 66); ab = (7, 8, 10, 12, 17, 18, 19, 20, 25)
for h in mid:
    for s in cd: add(s, h, 0.075 * hface[h] * pf(s, h))
    for s in ab: add(s, h, 0.035 * hface[h] * pf(s, h))
for h in cterm:
    for s in ab: add(s, h, 0.085 * hface[h] * pf(s, h))
    for s in cd: add(s, h, 0.04 * hface[h] * pf(s, h))
# loop 28-47 hydrophobics (F36, M40) tucking against the sheet: very weak
for h in (36, 40):
    for s in (17, 19, 25, 49, 50, 51, 54, 63, 65):
        add(h, s, 0.03 * pf(h, s))

ranked = sorted(S.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_91ecfe_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / top:.4f}\n")
print(L, len(S), "pairs scored; wrote", out)
