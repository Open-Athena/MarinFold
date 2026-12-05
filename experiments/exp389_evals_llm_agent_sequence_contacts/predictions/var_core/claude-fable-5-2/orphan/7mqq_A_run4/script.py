#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_91ecfe (sequence only).
Model: 7-stranded antiparallel meander (PH-like sandwich/open barrel) + C-terminal helix.
Scores are heuristic ranks, not probabilities."""
import os
seq = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(seq); N = 215
aa = lambda i: seq[i-1]
size = dict(F=1, W=1, Y=1, L=1, I=1, M=1, V=.95, R=.85, K=.85, E=.85, Q=.85,
            T=.75, H=.7, N=.7, D=.7, C=.9, A=.6, S=.55, P=.5, G=0)
f = lambda i: size[aa(i)]

# strands: name -> (range, barrel index, height function, sheet)
# heights come from assumed registers: b1/b2 i+j=27, b2/b3 69, b3/b4 116,
# b5/b6 156, b6/b7 174, b7/b1 99.  Even height = side chain points into the core.
strands = {
 'b1': (range(5, 13), 3, lambda i: i,       1),
 'b2': (range(15, 22), 4, lambda i: 27 - i, 1),
 'b3': (range(47, 56), 5, lambda i: i - 42, 1),
 'b4': (range(60, 69), 6, lambda i: 74 - i, 1),
 'b5': (range(72, 77), 0, lambda i: 81 - i, 2),
 'b6': (range(80, 86), 1, lambda i: i - 75, 2),
 'b7': (range(89, 96), 2, lambda i: 99 - i, 2),
}
ends = {5, 12, 15, 21, 47, 48, 55, 60, 67, 68, 72, 76, 80, 95}
pair_base = {('b1','b2'): .92, ('b6','b7'): .95, ('b3','b4'): .78, ('b5','b6'): .55,
             ('b2','b3'): .50, ('b1','b7'): .45, ('b4','b5'): .22}
info = {}
for n, (rg, idx, hf, sh) in strands.items():
    for i in rg:
        info[i] = (n, idx, hf(i), sh)

S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or aa(i) == 'G' or aa(j) == 'G': return
    S[(i, j)] = max(S.get((i, j), 0), s)

res = sorted(info)
for x in range(len(res)):
    for y in range(x + 1, len(res)):
        i, j = res[x], res[y]
        ni, ii, hi, si = info[i]; nj, ij, hj, sj = info[j]
        if ni == nj: continue
        dh = abs(hi - hj)
        w = f(i) * f(j) * (.8 if i in ends else 1) * (.8 if j in ends else 1)
        key = tuple(sorted((ni, nj)))
        inward = (hi % 2 == 0) and (hj % 2 == 0)
        if key in pair_base:                       # H-bonded neighbours
            b = pair_base[key]
            if dh == 0:   s = b * (1.0 if inward else .9)
            elif dh == 2: s = b * .33
            elif dh == 1: s = b * (.5 if key == ('b3','b4') else .22)  # register hedge
            else: continue
            add(i, j, s * w)
        elif inward:
            if si != sj:                            # across the sandwich core
                s = {0: .30, 2: .20, 4: .07}.get(dh)
            else:                                   # next-nearest strand, same sheet
                s = .10 if dh <= 2 else None
            if s: add(i, j, s * w)

# C-terminal amphipathic helix 96-110 (hydrophobic stripe 97,101,103,104,107,108)
outer = [7, 20, 94, 90, 92]          # hydrophobic patch on outer face at b1/b7 corner
corebot = [8, 19, 81, 75, 49, 50, 6, 74, 93, 65]
for h, so, sc in [(104, .30, .22), (107, .24, .18), (97, .22, .14), (103, .18, .12),
                  (101, .12, .08), (108, .12, .08), (100, .07, .04)]:
    for r in outer:   add(r, h, so * f(r) * f(h))
    for r in corebot: add(r, h, sc * f(r) * f(h))
add(90, 97, .30); add(91, 97, .22); add(94, 101, .16); add(94, 100, .10)
for i, j, s in [(97, 104, .14), (100, 107, .10), (96, 103, .09), (101, 108, .07), (103, 110, .06)]:
    add(i, j, s)
# long 21-46 loop aromatics over the outer face of b3/b4; surface salt bridges
for a in (25, 36, 40):
    for b in (49, 51, 63, 65, 74):
        add(a, b, .09)
add(25, 36, .08); add(16, 55, .10); add(27, 46, .06); add(42, 52, .06); add(11, 88, .08)

ranked = sorted(S.items(), key=lambda kv: -kv[1])
# pad if needed with remaining hydrophobic pairs
if len(ranked) < N:
    extra = [((i, j), .01 * f(i) * f(j)) for i in range(1, L + 1) for j in range(i + 6, L + 1)
             if (i, j) not in S and f(i) * f(j) > 0]
    ranked += sorted(extra, key=lambda kv: -kv[1])
ranked = ranked[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_91ecfe_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.3f}\n")
print(len(S), len(ranked))
