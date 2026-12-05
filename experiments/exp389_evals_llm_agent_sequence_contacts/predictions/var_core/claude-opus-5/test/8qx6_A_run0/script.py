#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_d37529 (165 aa) from sequence alone.

Reasoning summary
-----------------
1. Composition: no Cys, one Trp, very rich in N/G/D/E/T/F/V -> all-beta,
   secreted / carbohydrate-active-enzyme accessory module flavour.
2. Ungapped self-comparison (BLOSUM62, all offsets) gives a clear maximum at
   offset 89 (best block: 49-GQYEALTFLLDEAIDFSG-66  vs  138-GQYDEISIFLDFAGFTAG-155).
   => the chain is an internal tandem duplication: half A ~ 1-78, half B ~ 79-165.
3. Each half is parsed into ~7-8 beta strands separated by G/N/D/P/S-rich turns.
   Within a half the strands form an up-and-down (meander) sheet.
4. The two halves stack as the two sheets of a beta-sandwich.  The 2-residue
   linker A8(70-77) -> B1(80-88) can only be spanned if the chain crosses
   between the sheets at the SAME edge, which forces the sheet-B strand order
   to be the mirror image of sheet A:
        sheet A strand positions x = 1 2 3 4 5 6 7 8   (A1..A8)
        sheet B strand positions x = 8 7 6 5 4 3 2     (B1..B7)
   so A_k packs face-to-face against B_(9-k)  ->  a strong ANTI-DIAGONAL in the
   contact map at i+j ~ 160-175.
5. Cross-strand registers (the constants c with i+j=c inside a hairpin) were
   fixed by hydrophobic pairing.  They turn out to be mutually consistent with
   a single alternating buried/exposed face assignment for every strand
   (buried face of strand k implies buried face of strand k+1 via j=c-i),
   which is a non-trivial check that the parsing is self-consistent.

Scores are heuristic ranks (arbitrary units), NOT probabilities.
"""

import math, os

SEQ = ("DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKT"
       "ITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQY"
       "DEISIFLDFAGFTAGDFYIDDIEQN")
L = len(SEQ)
assert L == 165
NPAIRS = 314
OUT = os.path.dirname(os.path.abspath(__file__))

def aa(i):            # 1-based
    return SEQ[i-1]

# ---------------------------------------------------------------- side-chain
# propensity of a residue to make a side-chain contact (size / reach)
SIZE = {'G':0.05,'A':0.40,'S':0.45,'T':0.60,'P':0.50,'C':0.70,'V':0.85,
        'N':0.85,'D':0.85,'I':1.00,'L':1.00,'M':1.00,'E':1.00,'Q':1.00,
        'K':1.00,'R':1.05,'F':1.15,'Y':1.15,'W':1.20,'H':0.95}
def sz(i):
    return SIZE[aa(i)]

# ------------------------------------------------------------- architecture
# name: (first, last, parity_of_buried_face, y(i) lambda, x position)
STR = {
 'A1': (2,  8,  0, lambda i: i,        1),
 'A2': (12, 16, 0, lambda i: 20 - i,   2),
 'A3': (21, 27, 1, lambda i: i - 17,   3),
 'A4': (34, 39, 0, lambda i: 44 - i,   4),
 'A5': (43, 47, 0, lambda i: i - 38,   5),
 'A6': (50, 58, 1, lambda i: 59 - i,   6),
 'A7': (61, 64, 0, lambda i: i - 60,   7),
 'A8': (70, 77, 1, lambda i: 75 - i,   8),
 'B1': (80, 88, 1, lambda i: i - 82,   8),
 'B2': (94, 101,1, lambda i: 100 - i,  7),
 'B3': (108,116,1, lambda i: i - 110,  6),
 'B4': (121,124,0, lambda i: 127 - i,  5),
 'B5': (133,136,1, lambda i: i - 130,  4),
 'B6': (139,149,1, lambda i: 146 - i,  3),
 'B7': (156,164,0, lambda i: i - 159,  2),
}
SHEET = {k: k[0] for k in STR}

def residues(s):
    a, b = STR[s][0], STR[s][1]
    return list(range(a, b+1))
def buried(s, i):
    return (i % 2) == STR[s][2]
def yy(s, i):
    return STR[s][3](i)
def xx(s):
    return STR[s][4]

# antiparallel ladder registers inside each sheet (i + j = c)
LADDER = [('A1','A2',20), ('A2','A3',37), ('A3','A4',61), ('A4','A5',82),
          ('A5','A6',97), ('A6','A7',119),('A7','A8',135),
          ('B1','B2',182),('B2','B3',210),('B3','B4',237),('B4','B5',257),
          ('B5','B6',276),('B6','B7',305)]

# loops, with the end of the sandwich they sit at and their x position
LOOPS = [('L_A12', range(9,12),   'top', 1.5), ('L_A23', range(17,21), 'bot', 2.5),
         ('L_A34', range(28,34),  'top', 3.5), ('L_A45', range(40,43), 'bot', 4.5),
         ('L_A56', range(48,50),  'top', 5.5), ('L_A67', range(59,61), 'bot', 6.5),
         ('L_A78', range(65,70),  'top', 7.5),
         ('L_B12', range(89,94),  'top', 7.5), ('L_B23', range(102,108),'bot',6.5),
         ('L_B34', range(117,121),'top', 5.5), ('L_B45', range(125,133),'bot',4.5),
         ('L_B56', range(137,139),'top', 3.5), ('L_B67', range(150,156),'bot',2.5)]

# ----------------------------------------------------------------- scoring
score = {}
def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if s > score.get((i, j), 0.0):
        score[(i, j)] = s

# ---- 1. in-sheet antiparallel ladders -------------------------------------
for s1, s2, c in LADDER:
    for i in residues(s1):
        for d in (0, 1, -1, 2, -2):
            j = c - i + d
            if j not in residues(s2):
                continue
            w = {0: 1.00, 1: 0.30, -1: 0.30, 2: 0.08, -2: 0.08}[d]
            # same-face (d=0) pairs are the real cross-strand pairs
            core = 1.22 if (buried(s1, i) and buried(s2, j)) else 1.0
            add(i, j, 2.55 * w * core * sz(i) * sz(j))

# ---- 2. cross-sheet packing (A_k against B_(9-k)) -------------------------
for sa in [k for k in STR if k[0] == 'A']:
    for sb in [k for k in STR if k[0] == 'B']:
        dx = abs(xx(sa) - xx(sb))
        if dx > 1.5:
            continue
        base = 4.3 if dx < 0.5 else 1.70          # stacked vs diagonal
        for i in residues(sa):
            for j in residues(sb):
                if not (buried(sa, i) and buried(sb, j)):
                    continue
                dy = abs(yy(sa, i) - yy(sb, j))
                add(i, j, base * math.exp(-(dy * dy) / (2 * 1.7 ** 2))
                           * sz(i) * sz(j))

# ---- 3. edge: N-terminal strand A1 against the C-terminal strand B7 -------
for i in residues('A1'):
    for j in residues('B7'):
        if not (buried('A1', i) and buried('B7', j)):
            continue
        dy = abs(yy('A1', i) - yy('B7', j))
        add(i, j, 1.5 * math.exp(-(dy * dy) / (2 * 2.0 ** 2)) * sz(i) * sz(j))

# ---- 4. loop / loop contacts at the two ends of the sandwich --------------
for n1, r1, e1, x1 in LOOPS:
    for n2, r2, e2, x2 in LOOPS:
        if n1 >= n2 or e1 != e2:
            continue
        if n1[2] == n2[2]:        # same half -> same sheet, skip unless close
            if abs(x1 - x2) > 2.2:
                continue
            fac = 0.30
        else:
            if abs(x1 - x2) > 1.2:
                continue
            fac = 0.80
        for i in r1:
            for j in r2:
                add(i, j, fac * 1.9 * sz(i) * sz(j))

# ---- 5. loop against the strand it folds back onto ------------------------
for n1, r1, e1, x1 in LOOPS:
    for s in STR:
        if abs(xx(s) - x1) > 1.2:
            continue
        if SHEET[s] == n1[2]:
            continue                      # same sheet, already local
        for i in r1:
            for j in residues(s):
                if not buried(s, j):
                    continue
                add(i, j, 0.70 * sz(i) * sz(j))

# ---- 6. broad hedge band along the pseudo-two-fold anti-diagonal ----------
for i in range(1, L + 1):
    for j in range(i + 24, L + 1):
        t = i + j
        if 150 <= t <= 182:
            w = math.exp(-((t - 166) ** 2) / (2 * 9.0 ** 2))
            add(i, j, 0.50 * w * sz(i) * sz(j))

# ---- 7. mild generic local-beta term (turns / short hairpin closures) -----
for i in range(1, L + 1):
    for j in (i + 6, i + 7, i + 8):
        if j <= L:
            add(i, j, 0.030 * sz(i) * sz(j))

# ----------------------------------------------------------------- output
ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
with open(os.path.join(OUT, 'protein_d37529_contacts.txt'), 'w') as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.3f\n" % (i, j, s))

print("wrote", len(ranked), "pairs")
sep = [j - i for (i, j), s in ranked]
print("median |i-j| =", sorted(sep)[len(sep)//2],
      " frac >=24:", round(sum(1 for d in sep if d >= 24)/len(sep), 2))
for (i, j), s in ranked[:30]:
    print(i, aa(i), j, aa(j), round(s, 2))
