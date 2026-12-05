#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_fba9bc (116 aa).

Recognised from memory as a group-I truncated haemoglobin (trHbN, "2-on-2" globin
fold).  No database / alignment / structure-prediction tool is used: the pairs are
derived from (a) helix amphipathicity of this sequence and (b) remembered packing
rules of the globin fold (B10/E11/G8 distal cluster, B/G and G/H antiparallel
registers, B6-E8 crossing, proximal F8/G5/H C-term cluster, apolar tunnel lined by
B2/B5/B6, E15, G12/G16 and the H N-terminal half).
Scores are heuristic ranks, NOT calibrated probabilities.
"""
import os
SEQ = ("SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTGKSMPEAHRSM"
       "NINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA")
L = len(SEQ); N = 220
assert L == 116

# secondary structure (1-based, inclusive)
SS = {"A": (2, 6), "B": (9, 22), "C": (23, 29), "E": (36, 51), "preF": (56, 64),
      "F": (65, 70), "G": (74, 91), "H": (97, 114)}

hand = """
20 45 .95  19 81 .94  19 85 .93  89 102 .93  78 113 .90  82 109 .90  15 89 .90
45 81 .90  20 41 .90  33 41 .88  85 106 .88  85 102 .88  78 109 .87  86 103 .86
15 85 .86  12 89 .86  81 109 .85  16 42 .84  82 106 .84  82 105 .82  20 81 .82
19 45 .80  12 49 .80  49 89 .78  49 85 .78
86 102 .76  20 33 .75  12 102 .72  15 102 .72  23 81 .70  16 45 .70  82 103 .70
23 78 .68  13 49 .68  15 49 .68  79 110 .68  23 33 .66  79 109 .66  79 113 .66
89 99 .66  59 105 .66  81 106 .64  64 109 .64  79 114 .62  90 99 .62  86 106 .62
68 113 .62  6 89 .62  16 85 .62  17 41 .60  20 42 .60  59 109 .60  64 113 .60
89 98 .60  6 49 .60  45 85 .60  71 113 .58  71 114 .58  17 42 .58  3 49 .58
49 102 .58  73 113 .56  73 114 .56  13 46 .55  75 113 .55  75 114 .55  68 78 .55
17 38 .55  12 46 .55  6 102 .55  3 102 .55  41 81 .55
12 94 .52  3 53 .52  48 59 .52  6 12 .50  6 94 .50  6 53 .50  3 50 .50  3 99 .50
12 92 .50  49 106 .50  15 106 .50  19 89 .50  15 88 .50  16 89 .50  22 78 .50
23 29 .50  24 33 .50  33 45 .50  86 99 .50  82 110 .50  85 105 .50
12 85 .50  68 109 .50  20 38 .50  16 46 .50  81 105 .50
22 81 .48  19 82 .45  19 88 .45  29 78 .45  21 38 .45  83 110 .45  86 107 .45
78 110 .45  78 114 .45  89 103 .45  67 113 .45  64 105 .45  3 46 .45  49 105 .45
48 64 .45  53 89 .45  16 106 .45  12 99 .45  16 49 .45  16 81 .45  73 109 .45
2 103 .42  48 105 .42  71 78 .42
2 102 .40  2 99 .40  53 102 .40  12 106 .40  12 98 .40  15 92 .40  24 38 .40
24 41 .40  23 30 .40  14 90 .40  11 93 .40  82 113 .40  81 113 .40  85 109 .40
85 103 .40  89 106 .40  90 103 .40  59 104 .40  51 59 .40  69 77 .40  13 42 .40
13 45 .40  12 53 .40  12 88 .40  15 81 .40  20 85 .40
29 73 .38  12 93 .35  15 99 .35  19 106 .35  22 77 .35  29 77 .35  24 30 .35
33 42 .35  11 92 .35  83 106 .35  83 107 .35  86 110 .35  78 106 .35  90 98 .35
74 114 .35  67 114 .35  64 71 .35  59 108 .35  53 59 .35  49 59 .35  44 59 .35
44 64 .35  69 75 .35  6 92 .35  9 53 .35  13 50 .35  9 49 .35  16 41 .35
16 102 .35  19 49 .35
25 33 .30  29 41 .30  30 77 .30  30 74 .30  90 102 .30  78 112 .30  75 110 .30
71 109 .30  59 101 .30  94 102 .30  6 93 .30  5 93 .30  9 50 .30  13 53 .30
19 46 .30  20 48 .30
"""
tok = hand.split()
score = {}
for k in range(0, len(tok), 3):
    i, j, s = int(tok[k]), int(tok[k + 1]), float(tok[k + 2])
    if i > j: i, j = j, i
    assert j - i >= 6 and 1 <= i and j <= L, (i, j)
    assert (i, j) not in score, (i, j)
    score[(i, j)] = s

# ---- generic filler: remaining pairs between packed helices, ranked by burial,
# ---- antiparallel register (i+j close to the register constant) and residue size.
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
          L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
SIZE = dict(G=0, A=.3, S=.3, T=.4, P=.4, C=.6, D=.5, N=.5, V=.8, E=.7, Q=.7, H=.8,
            I=1, L=1, M=1, K=.8, R=.9, F=1, Y=1, W=1)
buried = {2, 3, 6, 12, 15, 16, 19, 20, 23, 29, 33, 41, 42, 45, 48, 49, 59, 64, 68, 71,
          73, 78, 79, 81, 82, 85, 86, 89, 94, 102, 103, 105, 106, 109, 113, 114}
REG = {("B", "E"): 60, ("B", "G"): 103, ("G", "H"): 190, ("B", "H"): 115,
       ("E", "G"): 132, ("E", "H"): 152, ("A", "E"): 54, ("A", "H"): 104,
       ("preF", "H"): 168, ("F", "H"): 181}
def seg(i):
    for n, (a, b) in SS.items():
        if a <= i <= b: return n
    return None
fill = {}
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) in score: continue
        key = (seg(i), seg(j))
        if key not in REG: continue
        a, b = SEQ[i - 1], SEQ[j - 1]
        if "G" in (a, b): continue
        d = abs(i + j - REG[key])
        if d > 6: continue
        s = 0.25 * SIZE[a] * SIZE[b] * (1 - d / 8.0)
        s *= (1.0 if i in buried else 0.45) * (1.0 if j in buried else 0.45)
        fill[(i, j)] = round(min(s, 0.28), 4)

ranked = sorted(score.items(), key=lambda x: -x[1])
ranked += sorted(fill.items(), key=lambda x: -x[1])
ranked = ranked[:N]
assert len(ranked) == N and len({p for p, _ in ranked}) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_fba9bc_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.3f}\n")
print(len(score), "hand pairs,", len(fill), "filler candidates ->", len(ranked), "written")
