#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_b7fb7f (sequence only).

Model: immunoglobulin V-type domain (CD8-alpha/VL-like), N-terminal A strand absent.
Strands (1-based): A' 2-6 | B 10-17 | C 22-28 | C' 34-40 | C'' 46-50 | D 53-58 |
E 62-68 | F 76-83 | G 93-99.  Sheet 1 = B-E-D, sheet 2 = A'-G-F-C-C'-C''.
Scores are heuristic ranks, not probabilities.
"""
import os
SEQ = "QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE"
L = len(SEQ); N = 190
size = dict(G=0.0, A=0.45, S=0.5, T=0.65, P=0.6, C=0.8, D=0.75, N=0.75)
def sf(i): return size.get(SEQ[i-1], 1.0)
S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or SEQ[i-1] == 'G' or SEQ[j-1] == 'G': return
    S[(i, j)] = max(S.get((i, j), 0), s)

# ---- 1. generic ladder terms (direct cross-strand neighbours + same-face diagonals)
def anti(lo, hi, total, base):
    for i in range(lo, hi+1):
        j = total - i
        add(i, j, base*sf(i)*sf(j))
        for d in (-2, 2):
            add(i, j+d, 0.45*base*sf(i)*sf(j+d))
def par(lo, hi, off, base):
    for i in range(lo, hi+1):
        j = i+off
        add(i, j, base*sf(i)*sf(j))
        add(i, j+2, 0.4*base*sf(i)*sf(j+2)) if j+2 <= L else None
anti(10, 17, 80, 0.50)    # B-E
anti(53, 57, 121, 0.50)   # D-E
anti(22, 28, 105, 0.50)   # C-F
anti(22, 28, 62, 0.50)    # C-C'
anti(79, 82, 171, 0.45)   # F-G (before bulge)
anti(74, 78, 172, 0.45)   # F-G (after bulge)
par(1, 6, 93, 0.40)       # A'-G parallel
anti(37, 41, 87, 0.28)    # C'-C'' (register uncertain)
anti(38, 43, 89, 0.22)    # C'-C'' alternative register

# ---- 2. curated pairs: core packing, salt bridges, interface-face cluster
M = """
15 80 .99|15 25 .94|25 80 .92|25 65 .91|25 37 .89|27 35 .87|53 74 .86|26 36 .85
26 79 .84|79 90 .83|27 78 .82|54 67 .81|13 67 .80|15 65 .79|11 70 .77|70 96 .76
11 96 .75|70 98 .73|23 63 .72|37 54 .71|17 63 .70|5 98 .69|13 78 .68|78 96 .66
23 82 .65|36 90 .64|3 96 .63|78 94 .62|27 74 .61|77 95 .60|25 67 .60|34 90 .57
26 90 .56|17 23 .55|5 70 .55|81 90 .55|4 97 .54|65 80 .52|25 54 .50|28 77 .50
24 81 .50|11 98 .50|17 82 .50|25 13 .48|3 11 .47|13 96 .46|18 63 .45|11 78 .45
67 78 .45|23 65 .45|79 92 .45|36 79 .45|34 79 .45|28 34 .45|23 39 .44|24 38 .44
10 69 .44|35 53 .44|57 64 .44|25 78 .43|82 89 .43|25 56 .40|13 70 .40|54 70 .40
11 67 .40|37 78 .40|73 53 .40|81 88 .40|15 23 .40|70 3 .40|75 97 .38|38 54 .36
5 11 .35|5 96 .35|37 67 .35|54 78 .35|35 78 .35|71 99 .35|71 97 .35|74 96 .35
74 98 .34|20 58 .34|17 58 .34|65 82 .34|15 82 .34|80 23 .34|39 81 .34|24 88 .34
39 48 .34|13 65 .34|70 78 .33|2 95 .33|12 68 .33|14 66 .33|55 66 .33|18 58 .30
35 54 .30|54 74 .30|53 78 .30|27 94 .30|27 96 .30|37 49 .30|37 50 .30|38 49 .30
40 47 .30|7 70 .30|7 72 .30|7 71 .30|6 99 .30|1 94 .30|13 54 .30|15 63 .30
15 67 .30|15 78 .30|80 13 .30|80 63 .30|25 82 .30|24 82 .30|21 84 .30|21 86 .30
18 83 .30|28 79 .30|26 81 .30|26 88 .30|36 88 .30|79 88 .30|36 81 .30|30 73 .30
53 70 .30|53 68 .28|16 64 .28|37 56 .28|19 63 .28|25 63 .28|67 96 .28|3 98 .28
10 70 .28|74 94 .27|20 86 .25|20 84 .25|21 58 .25|20 62 .25|21 62 .25|24 43 .25
43 49 .25|38 56 .25|40 49 .25|39 50 .25|38 51 .25|4 96 .25|78 98 .25|80 94 .25
31 73 .25|30 74 .25|72 100 .25|77 97 .25|34 92 .25|28 90 .25|51 73 .22|3 13 .22
18 82 .28|18 84 .22|17 84 .20|52 69 .20|28 95 .20|13 94 .20|43 50 .20|24 84 .20
"""
for tok in M.replace("\n", "|").split("|"):
    tok = tok.strip()
    if tok:
        a, b, s = tok.split(); add(int(a), int(b), float(s))

# ---- 3. low-level filler: hydrophobic pairs at long range (only used if list is short)
HYD = set("FWYLIMVC")
for i in range(1, L+1):
    for j in range(i+12, L+1):
        if SEQ[i-1] in HYD and SEQ[j-1] in HYD and (i, j) not in S:
            S[(i, j)] = 0.05

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_b7fb7f_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked), "pairs written to", out)
