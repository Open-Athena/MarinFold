#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_731470 from sequence only.
Scores are heuristic ranks, not probabilities.

Model (hand-assigned from hydrophobic periodicity):
  b1 5-11, b2 14-28, b3 32-42, b4 53-59, b5 65-70, b6 74-78, b7 85-90,
  aA 99-118 (N-term half buried), aB 120-126, b9 127-134, b10 137-142,
  aC 144-156, b11 164-168, b12 171-176, aD 177-186.
  N-terminal part assumed an antiparallel meander (PH-like sandwich closed by b1/b7,
  C-terminal helix packing on the core); C-terminal part two hairpins + helices.
"""
import math, os
from collections import defaultdict

seq = ("GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSKLFGFMPTQPTM"
       "DFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILNCSPFPQGLVDFT"
       "ETQLILVNDTEQKLSALK")
L = len(seq)
N = 353
aa = lambda i: seq[i - 1]

P = dict(G=0.05, A=0.55, S=0.55, T=0.7, P=0.45, C=0.85, D=0.7, N=0.7, E=0.85, Q=0.85,
         K=0.85, R=0.9, H=0.85, V=0.95, I=1.0, L=1.0, M=1.0, F=1.05, Y=1.05, W=1.05)
HYD = set("AVILMFYWC")
POS, NEG = set("KR"), set("DE")

def prop(i, j):
    a, b = aa(i), aa(j)
    p = math.sqrt(P[a] * P[b])
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        p *= 1.15
    elif (a in POS and b in POS) or (a in NEG and b in NEG):
        p *= 0.55
    elif (a in HYD) != (b in HYD) and (a in POS | NEG or b in POS | NEG):
        p *= 0.85
    return p

score = defaultdict(float)

def add(i, j, w):
    if i > j:
        i, j = j, i
    if i < 1 or j > L or j - i < 6:
        return
    s = w * prop(i, j)
    # combine evidence from independent hypotheses (noisy-or style)
    score[(i, j)] = 1 - (1 - score[(i, j)]) * (1 - min(s, 0.95))

def anti(total, lo, hi, w, decay=0.03, diag=0.2):
    """antiparallel pairing i <-> total-i for i in [lo,hi] (i on first strand)."""
    pairs = [(i, total - i) for i in range(lo, hi + 1)]
    top = max(i for i, _ in pairs)  # nearest the turn for a hairpin
    for i, j in pairs:
        ww = w * (1 - decay * (top - i))
        add(i, j, ww)
        add(i, j - 2, ww * diag)
        add(i + 2, j, ww * diag * 0.6)

def para(off, lo, hi, w):
    for i in range(lo, hi + 1):
        add(i, i + off, w)

# ---------------- hairpins (meander) ----------------
# b2/b3 ribbon, turn G29-D30-K31
anti(60, 18, 27, 0.80); anti(62, 20, 28, 0.22); anti(59, 19, 27, 0.12); anti(61, 20, 27, 0.08)
# b1/b2, turn S12-G13
anti(25, 4, 9, 0.50, decay=0.04); anti(27, 5, 10, 0.15); anti(23, 4, 8, 0.10); anti(26, 5, 10, 0.07)
# b4/b5, loop 60-64
anti(124, 53, 59, 0.42); anti(123, 53, 58, 0.26); anti(125, 54, 59, 0.20)
# b5/b6, loop 71-73
anti(144, 65, 69, 0.38); anti(145, 66, 70, 0.26); anti(143, 65, 69, 0.20)
# b6/b7, loop 79-84
anti(163, 73, 78, 0.55); anti(165, 75, 78, 0.15); anti(161, 73, 77, 0.15); anti(164, 74, 78, 0.10)
# b9/b10, turn N135-S136
anti(271, 127, 132, 0.68); anti(273, 130, 134, 0.15); anti(269, 127, 131, 0.15)
anti(272, 128, 133, 0.10); anti(270, 127, 132, 0.10)
# b11/b12, turn E169-T170
anti(339, 162, 166, 0.75); anti(341, 163, 167, 0.15); anti(340, 162, 167, 0.10)

# ---------------- longer-range sheet guesses ----------------
# b3/b4 across loop 43-52
anti(95, 36, 42, 0.17, decay=0.0); anti(97, 37, 42, 0.08, decay=0.0); anti(96, 36, 42, 0.08, decay=0.0)
# b1/b7 closure of the sandwich
anti(97, 5, 11, 0.17, decay=0.0); anti(95, 5, 10, 0.13, decay=0.0); anti(96, 5, 11, 0.07, decay=0.0)
# C-terminal sheet: b9/b12 antiparallel or b10/b11 parallel
anti(304, 128, 134, 0.11, decay=0.0); anti(306, 130, 134, 0.07, decay=0.0); anti(302, 126, 132, 0.07, decay=0.0)
para(26, 137, 142, 0.09); para(28, 136, 140, 0.06); para(24, 139, 143, 0.05)

# ---------------- helix / core packing guesses ----------------
def pack(A, B, w):
    for i in A:
        for j in B:
            add(i, j, w)

sheetA_core = [7, 9, 11, 14, 20, 24, 26, 36, 40, 42]
sheetB_core = [54, 55, 58, 59, 65, 68, 69, 70, 74, 75, 77, 78, 86, 88, 89]
pack([105], [7, 9, 20, 24, 26, 75, 77, 86, 88], 0.11)
pack([103, 106, 107, 100], [7, 9, 20, 24, 75, 77, 86, 88, 89, 68], 0.06)
pack([111, 112, 115], [9, 24, 26, 77, 86, 88], 0.045)
pack([7, 9, 11, 20, 24], [75, 77, 86, 88, 68, 58], 0.05)       # sheet-sheet sandwich
pack([36, 40, 42], [54, 58, 68, 75], 0.04)
pack([92, 93, 96, 97], [65, 75, 77, 86, 88, 105, 106], 0.05)
# C-terminal subdomain
cF = [128, 130, 132, 134, 137, 141]
cG = [165, 167, 172, 174]
aC = [146, 147, 151, 154, 155]
pack(aC, cF, 0.085); pack(aC, cG, 0.085)
pack([111, 112, 115, 116, 118], cF + aC, 0.05)
pack([122, 125], [111, 115, 146, 147, 130, 132, 141], 0.05)
pack([182, 185], aC + cG + [128, 130], 0.05)
pack([160], aC + cG + [130, 132], 0.05)
pack(cF, cG, 0.05)

# weak generic filler so the list is always long enough: hydrophobic pairs, mild
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if aa(i) in "ILMFVYW" and aa(j) in "ILMFVYW" and (i, j) not in score:
            score[(i, j)] = 0.004 * prop(i, j) / (1 + abs(j - i) / 200.0)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_731470_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.4f}\n")
print(len(ranked), "pairs written to", out)
