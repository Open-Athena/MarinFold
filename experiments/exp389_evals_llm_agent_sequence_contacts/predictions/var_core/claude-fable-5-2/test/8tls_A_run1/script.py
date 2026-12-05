#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_fba9bc (sequence only).

Model: group-I truncated (2/2) haemoglobin fold, recalled from memory.
  A  2-6 | B 9-25 | C 27-33 | E 38-53 | pre-F 56-63 | F 64-69 | G 75-91 | H 96-114
Layers: B/E antiparallel pair on top of G/H antiparallel pair; B antiparallel to G;
E crosses G/H; short A turn tucked onto E C-term / H N-term; pre-F strand runs along H.
Scores are heuristic ranks, NOT probabilities.
"""
import math, os
SEQ = "SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTGKSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA"
L = len(SEQ); N = 220

# ---- 1. burial (from helical periodicity + conserved 2/2-Hb core positions) ----
BUR = {2:.7,3:.7,6:.9,12:.9,13:.4,15:.9,16:.6,17:.4,19:1,20:1,23:.7,24:.5,29:.7,32:.3,33:.9,
       38:.4,41:.9,42:.8,44:.6,45:1,46:.5,48:.9,49:1,50:.3,51:.3,53:.5,56:.4,59:.7,60:.3,
       64:.8,67:.4,68:.7,71:.5,73:.8,78:.9,79:.8,81:1,82:.9,85:1,86:.8,87:.3,88:.5,89:1,
       92:.3,94:.7,99:.4,102:.8,103:.9,104:.4,105:.7,106:.7,107:.4,109:.9,110:.5,113:.9,114:.7}
def bur(i):
    return 0.0 if SEQ[i-1] == 'G' else BUR.get(i, 0.15)

# ---- 2. curated interface pairs (i, j, heuristic score) ----
C = """
20 81 .95|20 45 .93|45 81 .92|19 85 .90|49 85 .88|15 89 .86|20 41 .84|33 41 .82|89 103 .80
19 81 .78|12 89 .76|20 33 .74|19 49 .72|6 103 .70|85 106 .69|78 113 .67|15 49 .66|79 113 .65
16 42 .64|12 103 .63|64 113 .62|23 78 .61|15 85 .60|6 89 .59|49 106 .58|82 106 .57|64 109 .56
78 109 .55|86 103 .55|12 49 .54|23 41 .53|6 12 .52|59 105 .51|59 109 .50|16 49 .50|48 81 .50
6 49 .49|6 53 .48|3 53 .47|12 53 .47|79 114 .46|89 102 .46|73 113 .46|19 45 .45|20 85 .45
23 81 .45|16 85 .45|20 42 .45|48 85 .44|49 103 .44|49 102 .44|33 44 .44|3 49 .43|82 110 .42
82 109 .42|86 106 .42|79 110 .41|19 46 .40|16 46 .40|17 42 .40|24 78 .40|20 78 .40|29 78 .40
53 103 .40|48 105 .40|89 99 .40|90 99 .40|85 102 .39|64 73 .39|16 89 .39|33 45 .38|15 53 .36
2 53 .36|2 103 .36|2 104 .36|6 94 .36|94 102 .36|12 94 .35|68 78 .35|64 78 .35|82 113 .35
86 110 .35|86 107 .35|83 110 .35|21 38 .35|23 38 .35|24 41 .35|20 44 .35|16 45 .35|13 49 .35
15 88 .35|19 89 .35|53 89 .35|3 50 .35|48 109 .35|49 105 .35|85 103 .35|53 102 .34|20 48 .34
33 23 .33|48 106 .33|48 82 .33|3 46 .30|3 12 .30|3 104 .30|3 103 .30|2 107 .30|2 49 .30
3 56 .30|6 15 .30|6 102 .30|12 92 .30|13 46 .30|13 42 .30|17 41 .30|24 38 .30|23 44 .30
15 46 .30|12 50 .30|20 49 .30|19 48 .30|29 23 .30|29 20 .30|32 39 .30|33 40 .30|56 105 .30
56 102 .30|59 102 .30|60 109 .30|62 112 .30|59 48 .30|68 113 .30|73 109 .30|73 67 .30
71 114 .30|71 113 .30|71 64 .30|75 114 .30|85 109 .30|85 105 .30|86 102 .30|94 103 .30
68 109 .28|6 99 .25|6 92 .25|2 56 .25|11 92 .25|11 94 .25|16 88 .25|12 88 .25|22 78 .25
29 75 .25|29 73 .25|32 75 .25|29 41 .25|33 39 .25|13 50 .25|17 38 .25|21 42 .25|59 112 .25
59 101 .25|75 113 .25|76 113 .25|93 99 .25|52 0 0
"""
score = {}
for tok in C.replace("\n", "|").split("|"):
    tok = tok.strip()
    if not tok: continue
    a, b, s = tok.split(); a, b, s = int(a), int(b), float(s)
    i, j = min(a, b), max(a, b)
    if i < 1 or j - i < 6 or 'G' in (SEQ[i-1], SEQ[j-1]): continue
    # large side chains make the tight contacts; small ones are damped
    damp = 1.0
    for r in (SEQ[i-1], SEQ[j-1]):
        if r in "AST": damp *= 0.93
    score[(i, j)] = max(score.get((i, j), 0), s * damp)

# ---- 3. register-based filler for the same interfaces (always below curated) ----
# (range1, range2, kind, constant, width): anti -> i+j ~ c ; par -> j-i ~ c
IFACE = [((9,25),(75,92),'anti',102,3.0),   # B / G
         ((75,92),(96,114),'anti',190,3.0), # G / H
         ((9,25),(38,53),'anti',62.5,3.0),  # B / E
         ((44,53),(99,109),'anti',155,3.0), # E / H
         ((1,6),(46,56),'anti',56,3.0),     # A / E
         ((56,69),(101,114),'par',46,3.0),  # pre-F,F / H
         ((41,53),(78,89),'par',36,2.5),    # E / G
         ((27,34),(38,48),'anti',74,3.0),   # C,CD / E N-term
         ((1,6),(99,107),'anti',108,3.0)]   # A / H N-term
for (a0,a1),(b0,b1),kind,c,w in IFACE:
    for i in range(a0, a1+1):
        for j in range(b0, b1+1):
            if j - i < 6: continue
            x = (i + j - c) if kind == 'anti' else (j - i - c)
            s = 0.22 * math.exp(-(x/w)**2) * bur(i) * bur(j)
            if s > 0 and (i, j) not in score:
                score[(i, j)] = s

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N, len(ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_fba9bc_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print("wrote", out, len(ranked))
