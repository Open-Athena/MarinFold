#!/usr/bin/env python3
"""Contact prediction for protein_b7fb7f from sequence only.

Model: immunoglobulin V-type domain (VH/TCR-V-like), N-terminal A strand absent.
Strands (1-based): A' 3-7, B 10-16, C 23-28, C' 34-40, C'' 43-46, D 53-58,
E 61-67, F 76-82, G 89-98.  Sheet 1 = A' B E D ; sheet 2 = C'' C' C F G.
Scores are heuristic ranks (not probabilities).
"""
import os
SEQ = "QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE"
L = len(SEQ); N = 190
S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6: return
    S[(i, j)] = max(S.get((i, j), 0), s)

# ---- hand-ranked pairs: ladder neighbours, core packing, salt bridges ----
manual = """
15 80 .98|25 80 .93|13 65 .92|11 67 .91|27 78 .90|25 37 .89|54 67 .88|15 63 .87
25 65 .86|26 79 .85|27 35 .84|15 25 .83|26 36 .82|23 82 .80|27 74 .78|53 74 .77
79 90 .76|78 94 .75|11 70 .74|13 78 .73
5 70 .70|11 96 .70|5 98 .69|37 54 .68|56 65 .67|24 81 .66|23 63 .65|70 98 .64
57 64 .63|5 11 .62|67 78 .61|13 94 .60|63 82 .60|17 63 .59|12 66 .58|14 64 .57
77 95 .56|28 77 .55|36 90 .55|27 54 .54|17 23 .53|81 90 .52|13 25 .52|28 34 .51
34 90 .50|34 79 .50|11 78 .49|37 65 .49|25 56 .48|55 66 .48|13 96 .47|27 67 .47
5 96 .46|26 90 .46|25 63 .45|23 39 .45|16 62 .44|37 50 .44|10 68 .43|37 56 .43
4 97 .42|26 81 .42|24 38 .40|78 96 .40|54 70 .40|3 96 .39|38 50 .39|18 63 .38
75 97 .38|70 96 .37|4 99 .36|36 79 .36|82 89 .36|79 92 .35|25 54 .35|15 23 .35
81 88 .34|53 68 .33|36 81 .33|10 69 .33|4 95 .33|35 53 .33|40 56 .32|40 58 .32
23 40 .32|15 94 .31|38 54 .31|17 58 .30|59 62 .30|38 45 .30|37 46 .30|65 78 .30
7 68 .30|73 97 .30|77 97 .30|80 94 .30|28 90 .30|53 73 .29|17 82 .29|24 39 .28
40 50 .28|3 11 .28|11 98 .28|54 74 .28|25 58 .27|39 88 .26|13 80 .25|9 69 .25
6 97 .25|17 61 .25|72 97 .25|72 99 .25|24 88 .25|36 88 .25|23 89 .25|43 58 .25
36 47 .24|6 99 .24|20 58 .22|21 58 .22|39 45 .22|67 96 .22|18 58 .22|39 81 .22
"""
for tok in manual.replace("\n", "|").split("|"):
    if tok.strip():
        i, j, s = tok.split(); add(int(i), int(j), float(s))

# ---- low-rank filler: diagonal neighbours of each beta ladder ----
size = dict(G=0, A=.45, S=.45, T=.6, P=.55, C=.7, D=.65, N=.65)
w = lambda i: size.get(SEQ[i-1], 1.0)
anti = [  # (sum i+j, i range)  antiparallel ladders
    (78, range(9, 18)),    # B-E
    (121, range(53, 58)),  # D-E
    (105, range(23, 29)),  # C-F
    (62, range(23, 29)),   # C-C'
    (172, range(74, 79)),  # F-G
    (83, range(36, 41)),   # C'-C''
]
for tot, rng in anti:
    for i in rng:
        j = tot - i
        for d in (-2, 2):
            if 1 <= j + d <= L:
                add(i, j + d, 0.20 * w(i) * w(j + d))
        add(i, j, 0.21 * w(i) * w(j))
for i in range(2, 8):      # A'-G parallel
    for d in (91, 93, 95):
        if i + d <= L: add(i, i + d, 0.19 * w(i) * w(i + d))
# generic cross-sandwich core filler between inward-facing residues
core1 = [5, 11, 13, 15, 54, 56, 63, 65, 67, 70]
core2 = [23, 25, 27, 37, 38, 78, 80, 82, 94, 96, 98]
for a in core1:
    for b in core2:
        add(a, b, 0.12 * w(a) * w(b))

ranked = sorted(S.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_b7fb7f_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print("wrote", len(ranked), "pairs; total candidates", len(S))
