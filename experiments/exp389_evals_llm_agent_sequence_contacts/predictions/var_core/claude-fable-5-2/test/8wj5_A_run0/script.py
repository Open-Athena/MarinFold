#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_8dd5eb (sequence only).
Model: PH-like beta sandwich. Strands A-D (sheet 1), E-F hairpin, short helix,
G-H-I (sheet 2), C-terminal amphipathic helix. Scores are heuristic ranks."""
import os
SEQ = ("GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFF"
       "NDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS")
L = len(SEQ); N = 266
aa = lambda i: SEQ[i - 1]
SIZE = dict(G=0.0, A=0.4, S=0.5, T=0.6, P=0.4, C=0.7, N=0.7, D=0.7, H=0.8,
            Q=0.9, E=0.9, K=0.9, R=0.9)
f = lambda i: SIZE.get(aa(i), 1.0)
score = {}
def add(i, j, w):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    w *= f(i) * f(j)
    score[(i, j)] = 1 - (1 - score.get((i, j), 0.0)) * (1 - w)   # noisy-OR

# strands: (extended range, core range)
S = dict(A=((11, 17), (12, 16)), B=((22, 29), (23, 28)), C=((32, 39), (33, 38)),
         D=((48, 56), (49, 55)), E=((63, 72), (64, 71)), F=((75, 83), (75, 81)),
         G=((96, 102), (97, 101)), H=((108, 115), (109, 115)), I=((118, 125), (118, 124)))
def ladder(a, b, s, w):
    (a0, a1), (c0, c1) = S[a]; (b0, b1), (d0, d1) = S[b]
    for i in range(a0, a1 + 1):
        j = s - i
        if b0 <= j <= b1:
            core = c0 <= i <= c1 and d0 <= j <= d1
            add(i, j, w if core else 0.5 * w)

# antiparallel ladders: i + j = const (primary register, then alternatives)
for a, b, regs in [
    ("B", "C", [(61, .95), (59, .30), (63, .30)]),
    ("H", "I", [(233, .90), (231, .35), (235, .20)]),
    ("C", "D", [(88, .75), (86, .28), (90, .28)]),
    ("A", "B", [(39, .70), (41, .28), (37, .20), (40, .20)]),
    ("E", "F", [(146, .72), (148, .42), (144, .30), (147, .15)]),
    ("G", "H", [(211, .55), (213, .40), (209, .20), (212, .15)]),
    ("D", "E", [(120, .40), (118, .15), (122, .15)]),
    ("F", "G", [(178, .30), (176, .15), (180, .15)]),
]:
    for s, w in regs: ladder(a, b, s, w)

# cross-sheet / helix packing guesses (core faces)
X = """
121 24 .50  121 37 .50  112 26 .45  112 35 .45  112 37 .40  112 24 .40
123 15 .50  110 13 .45  110 15 .40  119 51 .40  119 37 .35  110 26 .35
110 24 .30  123 13 .35  123 24 .30  114 53 .20  114 51 .20  121 15 .30
99 35 .35   99 26 .35   99 33 .30   99 28 .30   101 13 .40  101 26 .35
101 28 .35  99 53 .20   97 55 .15   119 53 .20  121 26 .25  112 33 .2
79 33 .30   79 28 .30   79 35 .25   79 26 .20   77 28 .30   77 13 .25
77 26 .25   81 55 .35   81 53 .30   81 33 .25   67 33 .28   67 28 .28
67 55 .25   69 28 .28   69 13 .22   65 33 .20   65 53 .2    71 13 .15
16 124 .30  16 123 .20  14 123 .20  13 121 .20  15 119 .15
135 13 .45  135 101 .40 135 110 .40 135 28 .35  135 26 .30  135 77 .25
135 69 .22  135 123 .30 135 15 .30  135 121 .2  135 99 .2
132 13 .35  132 15 .35  132 110 .35 132 123 .35 132 121 .25 132 124 .2
128 15 .30  128 110 .25 128 121 .30 128 13 .2   128 119 .15
136 13 .30  136 28 .35  136 101 .30 136 69 .22  136 77 .22  136 26 .2
139 28 .25  139 69 .22  139 101 .25 139 33 .20  139 71 .18  139 75 .18 139 13 .18
133 101 .20 133 110 .20 133 111 .15 131 111 .15 129 123 .15
84 53 .18   84 55 .18   87 55 .18   87 53 .15   90 99 .15   92 99 .25
92 100 .18  84 65 .15   87 65 .15   90 55 .15   92 81 .15   84 77 .15
62 93 .30   92 55 .15   87 97 .12   84 54 .15   87 54 .15
27 77 .12   34 79 .12   54 81 .12   34 67 .12   27 69 .12   38 75 .1  50 71 .1
100 113 .2  43 19 .12   45 25 .1    16 38 .15   16 50 .12   14 36 .1
"""
t = X.split()
for k in range(0, len(t), 3): add(int(t[k]), int(t[k + 1]), float(t[k + 2]))

# filler: weak generic prior for long-range pairs of large hydrophobics
HYD = set("FWYLIMV")
for i in range(1, L + 1):
    for j in range(i + 12, L + 1):
        if aa(i) in HYD and aa(j) in HYD and (i, j) not in score:
            score[(i, j)] = 0.02 + 0.01 * ((aa(i) in "FWYLI") + (aa(j) in "FWYLI"))

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_8dd5eb_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked: fh.write(f"{i} {j} {s:.3f}\n")
