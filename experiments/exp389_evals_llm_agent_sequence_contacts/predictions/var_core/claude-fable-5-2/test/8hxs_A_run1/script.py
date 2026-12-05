#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_b7fb7f (sequence only).

Recognised as an immunoglobulin V-set domain (antibody/TCR-variable-like) that
starts at the A' strand.  Contacts are derived from the remembered V-domain
topology mapped onto this sequence by its landmarks:
  C15 (=Cys23 Kabat-L), W25 (=Trp35), L37 (=Leu47), Y54 (=Phe62), V63 (=71),
  L65 (=73), V67 (=75), F70 (=78), D74 (=Asp82), Y78 (=Tyr86), C80 (=Cys88),
  F90-G91 (=Phe98-Gly99), Y96/V98 (=104/106).
Scores are heuristic ranks (0-1), NOT calibrated probabilities.
"""
import os

SEQ = ("QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDF"
       "RKEDSGKYYCLMVKNRALTFGKPQDYYVEE")
L = len(SEQ)
N_OUT = 190
MINSEP = 6

# ---------------------------------------------------------------- tier 1-3
# Hand-ranked pairs from the fold model (score = heuristic rank).
manual = """
15 80 1.00   # disulfide B-F
25 80 0.98   # Trp on disulfide
15 25 0.97
25 65 0.96   # Trp35-Leu73 core
13 65 0.95   # B-E ladder, inward
25 37 0.94   # C-C' ladder, inward
15 63 0.93   # B-E ladder
11 67 0.92   # B-E ladder
54 67 0.91   # D-E ladder (Phe62-Ile75)
27 35 0.90   # buried salt bridge C-C' (VH Arg38-Glu46 analogue)
53 74 0.89   # Arg61-Asp82 conserved salt bridge
26 81 0.88   # C-F ladder, interface face
28 79 0.87   # C-F ladder, interface face (Gln38-Tyr87)
26 36 0.86   # C-C' ladder, interface face
77 95 0.85   # F-G ladder salt bridge
27 74 0.84   # Arg37-Asp82
25 82 0.83   # C-F ladder inward
23 63 0.82   # 33-71 upper core
13 78 0.81   # 21-86 across sheets
78 94 0.80   # F-G ladder inward
5 98 0.79    # A'-G parallel
37 65 0.78   # 47-73 core
11 96 0.77   # 19-104 lower core
36 90 0.76   # 46-98 interface face
79 90 0.75   # 87-98
81 90 0.74   # F-G ladder before bulge
5 11 0.73
11 70 0.72
54 70 0.71
70 98 0.70
5 70 0.69
56 65 0.68   # D-E ladder inward
27 78 0.67
13 96 0.66
23 82 0.65
82 89 0.64   # 90-97 CDR3 base
17 63 0.63
17 82 0.62
78 96 0.61
74 98 0.60
5 96 0.59
63 82 0.58
25 63 0.57
14 64 0.56   # B-E outward polar
13 80 0.55
34 79 0.54   # Pro44-Tyr87
28 34 0.53
23 40 0.52
40 56 0.51
3 96 0.50
17 23 0.49
27 80 0.48
70 78 0.47
13 94 0.46
37 56 0.45
17 61 0.44
4 97 0.43
24 83 0.42
34 90 0.41
70 96 0.40
67 78 0.39
55 66 0.385  # D-E outward
57 64 0.38
12 66 0.375
27 67 0.37
15 82 0.365
40 63 0.36
56 63 0.355
38 50 0.35
40 50 0.345
38 54 0.34
35 53 0.335
4 99 0.33
75 97 0.325
77 97 0.32
37 54 0.315
18 63 0.31
26 90 0.305
24 38 0.30
23 39 0.295
39 46 0.29
37 46 0.285
38 45 0.28
54 74 0.275
67 74 0.27
3 98 0.265
11 98 0.26
11 78 0.255
65 78 0.25
25 78 0.245
27 65 0.24
15 65 0.235
79 93 0.23
16 62 0.225
20 62 0.22
21 62 0.215
18 61 0.21
24 81 0.205
28 81 0.20
36 79 0.195
36 81 0.19
26 79 0.185
63 80 0.18
65 80 0.175
82 88 0.17
17 89 0.165
23 89 0.16
40 49 0.155
43 56 0.15
43 50 0.145
40 46 0.14
72 99 0.135
73 99 0.13
30 73 0.125
31 73 0.12
27 53 0.115
35 51 0.11
3 94 0.105
13 67 0.10
11 65 0.098
13 63 0.096
54 65 0.094
56 67 0.092
1 94 0.09
5 67 0.088
7 70 0.086
4 70 0.084
10 68 0.082
53 68 0.08
58 82 0.078
18 60 0.076
39 83 0.074
39 88 0.072
83 88 0.070
84 23 0.068
"""

scores = {}
def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < MINSEP or i < 1 or j > L:
        return
    a, b = SEQ[i-1], SEQ[j-1]
    if a == "G" or b == "G":
        return                      # glycine: no side chain
    scores[(i, j)] = max(scores.get((i, j), 0.0), s)

for line in manual.strip().splitlines():
    line = line.split("#")[0].split()
    if len(line) == 3:
        add(int(line[0]), int(line[1]), float(line[2]))

# ---------------------------------------------------------------- filler
# Low-ranked filler generated from the assumed beta-ladder registries
# (antiparallel ladders: partner of i is S - i) and from burial.
SIZE = dict(zip("FWYLIMVKREQHCNDPTSAG",
                [1.0, 1.0, 1.0, .95, .95, .9, .85, .8, .85, .75, .75, .7, .7,
                 .55, .55, .5, .45, .35, .3, 0]))
ladders = [   # (sum, i_from, i_to)
    (78, 9, 18),    # B-E
    (121, 52, 59),  # D-E
    (62, 23, 28),   # C-C'
    (107, 23, 29),  # C-F
    (172, 73, 81),  # F-G
]
for S, a, b in ladders:
    for i in range(a, b + 1):
        for d, base in ((0, 0.060), (2, 0.035), (-2, 0.035)):
            j = S - i + d
            if 1 <= j <= L:
                add(i, j, base * (SIZE[SEQ[i-1]] + SIZE[SEQ[j-1]]) / 2)

inward = [5, 11, 13, 15, 17, 23, 25, 27, 37, 40, 54, 56, 63, 65, 67, 70,
          78, 80, 82, 94, 96, 98]
for x in range(len(inward)):
    for y in range(x + 1, len(inward)):
        i, j = inward[x], inward[y]
        add(i, j, 0.020 * (SIZE[SEQ[i-1]] + SIZE[SEQ[j-1]]) / 2)

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:N_OUT]
assert len(ranked) == N_OUT, len(ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_b7fb7f_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.3f}\n")
print("wrote", out, len(ranked), "pairs")
