#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_91ecfe (sequence only).

Assumed fold: PH-domain-like 7-strand antiparallel meander sandwich + C-terminal helix.
  b1 5-12, b2 16-22, (long loop 23-48), b3 49-55, b4 61-67, b5 71-76, b6 79-85,
  b7 88-96, helix 98-112.
Scores are heuristic ranks (register-weighted ladder scores + a crude 2-layer
orthogonal lattice for sheet-sheet and helix packing), NOT probabilities.
"""
import math, os
from collections import defaultdict

seq = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(seq); N = 215
aa = lambda i: seq[i-1]
size = dict(G=0.03, A=0.45, S=0.45, T=0.65, P=0.5, D=0.6, N=0.6, C=0.8, H=0.9)
w = lambda i: size.get(aa(i), 1.0)
CORE = set()
for a, b in [(6, 12), (16, 22), (49, 55), (61, 67), (72, 76), (80, 85), (88, 95)]:
    CORE |= set(range(a, b+1))
fray = lambda i: 1.0 if i in CORE else 0.55          # strand ends / loops are less certain
HYD = set("FWYLIMV")
def pf(i, j):
    v = math.sqrt(w(i)*w(j))*fray(i)*fray(j)
    if aa(i) in HYD and aa(j) in HYD: v *= 1.15       # buried-face pairs slightly preferred
    if (aa(i) in "KR" and aa(j) in "DE") or (aa(i) in "DE" and aa(j) in "KR"): v *= 1.08
    if (aa(i) in "DE" and aa(j) in "DE") or (aa(i) in "KR" and aa(j) in "KR"): v *= 0.7
    return v
S = defaultdict(float)
def add(i, j, v):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L: S[(i, j)] += v

# ---- 1. antiparallel ladders with register ensembles (register = i + j) ----
ladders = [
    # (strandA range, strandB range, {sum: weight}, scale)
    ((4, 13), (15, 24), {29: .45, 27: .30, 28: .15, 30: .05, 26: .05}, 1.0),   # b1-b2 hairpin
    ((48, 56), (60, 69), {115: .20, 116: .25, 117: .25, 118: .10, 119: .20}, 1.0),  # b3-b4
    ((70, 77), (78, 86), {156: .35, 154: .30, 155: .25, 153: .05, 157: .05}, 1.0),  # b5-b6
    ((79, 86), (87, 97), {174: .40, 173: .25, 175: .15, 172: .10, 176: .10}, 1.0),  # b6-b7
    ((15, 25), (47, 56), {71: .40, 73: .20, 69: .15, 70: .12, 72: .13}, 0.95),  # b2-b3
    ((3, 12), (89, 97), {101: .2, 103: .2, 99: .1, 102: .1, 100: .1}, 0.6),     # b1-b7 (uncertain)
]
for (a0, a1), (b0, b1), regs, sc in ladders:
    for s, wt in regs.items():
        for i in range(a0, a1+1):
            j = s - i
            if b0 <= j <= b1:
                add(i, j, sc*wt*pf(i, j))
            for d in (-2, 2):
                jj = j + d
                if b0 <= jj <= b1:
                    add(i, jj, sc*wt*0.28*pf(i, jj))

# ---- 2. crude orthogonal two-layer lattice for sheet/sheet packing ----
RISE, GAP = 3.3, 4.8
inner = defaultdict(float)
for r, p in {6: .8, 8: .85, 10: .85, 12: .85, 7: .2, 9: .1, 11: .1,
             17: .85, 19: .85, 21: .85, 18: .15, 20: .25,
             50: .6, 52: .5, 54: .6, 49: .4, 51: .4, 53: .3, 55: .2,
             62: .6, 64: .6, 66: .6, 61: .25, 63: .4, 65: .4, 67: .3,
             71: .5, 73: .65, 75: .65, 72: .3, 74: .35,
             79: .6, 81: .9, 83: .9, 85: .9, 80: .1, 82: .1, 84: .1,
             89: .6, 91: .6, 93: .6, 95: .6, 97: .6, 90: .4, 92: .4, 94: .4, 96: .2}.items():
    inner[r] = p
A = {}  # sheet A: vertical strands, (x, y)
for i in range(4, 13): A[i] = (0.0, 19 - RISE*(12 - i))                    # b1 up
for j in range(15, 25): A[j] = (GAP, A[12][1] - RISE*(j - 17))              # b2 down (reg 29)
for i in range(48, 57): A[i] = (2*GAP, A[17][1] - RISE*(54 - i))            # b3 up (reg 71)
for j in range(60, 69): A[j] = (3*GAP, A[54][1] - RISE*(j - 62.6))          # b4 down (mean reg 116.6)
B = {}  # sheet B: horizontal strands
for i in range(70, 77): B[i] = (15 - RISE*(i - 71), 3.0)                    # b5 leftwards
for j in range(78, 87): B[j] = (B[71][0] - RISE*(85.1 - j), 8.5)            # b6 rightwards (mean reg 155.1)
for i in range(87, 98): B[i] = (B[85][0] - RISE*(i - 89), 14.0)             # b7 leftwards (reg 174)
def close(x, y):  # sheets are close along closed-corner diagonal, splayed elsewhere
    d = (x/14.4 + y/20.0 - 1.0)*11.7
    return math.exp(-d*d/(2*8.0**2))
for a, (xa, ya) in A.items():
    for b, (xb, yb) in B.items():
        d2 = (xa-xb)**2 + (ya-yb)**2
        g = math.exp(-d2/(2*4.5**2))
        add(a, b, 0.75*g*inner[a]*inner[b]*pf(a, b)*close((xa+xb)/2, (ya+yb)/2))

# ---- 3. C-terminal helix packing in the splayed corner next to b1 / b5-b6 turn / b7 end ----
hface = {98: .15, 99: .4, 100: .5, 101: .3, 102: .2, 103: 1, 104: 1, 105: .3, 106: .35,
         107: 1, 108: .85, 109: .2, 110: .35, 111: .6, 112: .3, 113: .2}
H = {k: (-1.5, 14.5 - 1.5*(k - 99)) for k in hface}
tgt = {}
for r, (x, y) in A.items():
    if x <= GAP: tgt[r] = (x, y, max(inner[r], 0.45 if x == 0 else 0.0))
for r, (x, y) in B.items():
    if x < 7: tgt[r] = (x, y, max(inner[r], 0.3))
for k, (xk, yk) in H.items():
    for r, (x, y, wt) in tgt.items():
        d2 = (x-xk)**2 + (y-yk)**2
        add(r, k, 0.5*hface[k]*wt*math.sqrt(w(r)*w(k))*math.exp(-d2/(2*4.5**2)))

# ---- 4. small manual extras (surface salt bridges, loop anchoring) ----
for i, j, v in [(52, 67, .12), (5, 96, .10), (9, 16, .08), (53, 67, .05), (25, 49, .12),
                (24, 49, .06), (22, 49, .05), (36, 49, .05), (36, 63, .04), (25, 51, .05),
                (97, 104, .12), (97, 103, .10), (94, 103, .08), (88, 82, .05), (12, 54, .10),
                (17, 62, .06), (12, 62, .05), (7, 107, .08), (20, 104, .06)]:
    add(i, j, v)

ranked = sorted(S.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_91ecfe_contacts.txt")
with open(out, "w") as f:
    for (i, j), v in ranked:
        f.write(f"{i} {j} {v/top:.4f}\n")
print(len(ranked), "pairs written;", sum(1 for (i, j), _ in ranked if j - i >= 24), "with sep>=24")
for (i, j), v in ranked[:60]:
    print(i, aa(i), j, aa(j), round(v/top, 3))
