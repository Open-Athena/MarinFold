#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_731470 (sequence only).
Scores are heuristic ranks, not probabilities."""
import os
seq = ("GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSKLFGFMPTQP"
       "TMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILNCSPFPQG"
       "LVDFTETQLILVNDTEQKLSALK")
L = len(seq); N = 353
aa = lambda i: seq[i-1]
# residue propensity to make side-chain contacts
W = dict(G=0.05, A=0.55, S=0.55, T=0.7, P=0.6, C=0.95, D=0.6, N=0.65, H=0.9, K=0.85, R=0.95,
         E=0.85, Q=0.85, V=1.05, I=1.15, L=1.15, M=1.1, F=1.2, Y=1.15, W=1.2)
HYD = set("VILMFYWC")
S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s *= (W[aa(i)] * W[aa(j)]) ** 0.5
    if s > S.get((i, j), 0): S[(i, j)] = s

def anti(lo1, hi1, lo2, hi2, sm, p):
    """antiparallel ladder: i in [lo1,hi1] pairs with j = sm - i in [lo2,hi2]"""
    for i in range(lo1, hi1 + 1):
        j = sm - i
        if lo2 <= j <= hi2:
            add(i, j, p)
        for d in (-2, 2):                       # same-face diagonal neighbours
            j2 = sm - i + d
            if lo2 <= j2 <= hi2: add(i, j2, p * 0.33)

def par(lo1, hi1, lo2, hi2, off, p):
    for i in range(lo1, hi1 + 1):
        j = i + off
        if lo2 <= j <= hi2: add(i, j, p)
        for d in (-2, 2):
            if lo2 <= j + d <= hi2: add(i, j + d, p * 0.3)

# ---- secondary structure (assumed) ----
# b1 4-12, b2 19-28, b3 32-41, b4 53-60, b5 64-70, b6 83-90, b7 95-100,
# hA 102-118, hB 120-132, b8 137-142, hC 145-156, b9 163-168, b10 171-176, hD 178-186
# ---- tight hairpins (most confident) ----
anti(19, 28, 31, 41, 59, 1.00)     # b2-b3, type II' turn G29-D30
anti(53, 60, 63, 70, 123, 0.95)    # b4-b5, turn D61-S62
anti(162, 168, 171, 177, 339, 0.90)  # b9-b10, turn E169-T170
# ---- meander neighbours ----
anti(4, 12, 19, 28, 31, 0.60)      # b1-b2 (loop 12-18)
anti(32, 41, 53, 60, 94, 0.55)     # b3-b4 (loop 42-52)
# ---- helix A / helix B antiparallel hairpin ----
for i, j, s in [(115, 122, .55), (111, 125, .55), (107, 129, .45), (108, 129, .35), (111, 126, .4),
                (112, 125, .4), (114, 122, .35), (107, 128, .45), (104, 132, .4), (110, 125, .3),
                (104, 129, .35), (103, 132, .35), (111, 122, .35), (115, 125, .3), (107, 125, .3),
                (100, 132, .3), (103, 129, .3), (108, 125, .25), (118, 125, .25), (112, 122, .25)]:
    add(i, j, s)
# ---- alternative registers (hedges) ----
anti(4, 12, 14, 21, 25, 0.38)      # b1-b2 with tight S12-G13 turn
anti(19, 28, 32, 41, 60, 0.30)
anti(53, 60, 63, 70, 124, 0.33)
anti(53, 60, 62, 70, 122, 0.25)
anti(32, 41, 53, 60, 96, 0.25)
anti(32, 41, 52, 60, 92, 0.25)
anti(162, 168, 171, 177, 340, 0.28)
anti(162, 168, 171, 177, 338, 0.25)
# ---- less certain sheet neighbours ----
anti(63, 70, 82, 90, 153, 0.36)    # b5-b6
anti(63, 70, 82, 90, 155, 0.24)
anti(83, 90, 95, 101, 185, 0.36)   # b6-b7
anti(88, 93, 96, 101, 189, 0.24)
par(137, 142, 162, 168, 25, 0.33)  # b8 || b9 (beta-alpha-beta)
par(137, 142, 162, 168, 26, 0.22)
par(137, 142, 162, 168, 24, 0.18)
# ---- helix / sheet packing (generic, hydrophobic face guesses) ----
def pack(A, B, p):
    for i in A:
        for j in B: add(i, j, p)
hA = [103, 106, 107, 110, 111, 114, 115, 118]; hB = [122, 125, 126, 128, 129, 132]
hC = [146, 147, 150, 151, 154, 155]; hD = [182, 185]
faceB = [25, 36, 40, 54, 58, 65, 69]            # hydrophobic residues on the 'B' face of b2-b5
pack(hA, faceB, 0.17); pack(hB, faceB, 0.15)
pack(hC, [137, 139, 140, 141, 164, 165, 167, 172, 173, 174, 175], 0.19)
pack(hC, hD, 0.14); pack(hB, [137, 140, 141], 0.15); pack(hA, [96, 97, 99], 0.13)
pack(hD, [164, 165, 167, 172, 174], 0.13)
pack([74, 75, 77, 78], [84, 86, 88, 65, 68, 55, 57], 0.14)
pack([14, 15], [7, 9, 24, 26, 37, 35], 0.14)
pack([44], [35, 37, 57, 59], 0.13)
# ---- generic filler: hydrophobic pairs, mild preference for mid/long range ----
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in S and aa(i) in HYD and aa(j) in HYD:
            S[(i, j)] = 0.03 * (W[aa(i)] * W[aa(j)]) ** 0.5 / (1 + abs((j - i) - 30) / 60.0)
ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_731470_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {min(s, 0.999):.3f}\n")
print(L, len(ranked))
