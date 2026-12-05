#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_fccd57 (sequence only).
Model: TlpA/ResA-like thioredoxin fold (recognised from CPSC motif, cis-Pro 'ATPTT',
N-terminal hairpin and helix+strand insert). Scores are heuristic ranks, not probabilities.
"""
import os
seq = ("GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKISVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL")
L = len(seq); N = 279
# residue propensity to make side-chain contacts
size = dict(G=0.05, A=0.55, S=0.55, T=0.7, P=0.6, C=0.8, D=0.7, N=0.7, H=0.85,
            V=0.95, I=1.0, L=1.0, M=1.0, F=1.0, Y=1.0, W=1.0, K=0.85, R=0.9, E=0.85, Q=0.85)
S = {}
def add(i, j, s, raw=False):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    if not raw:
        s = s * (size[seq[i-1]] * size[seq[j-1]]) ** 0.5
    S[(i, j)] = max(S.get((i, j), 0), s)

# ---- secondary structure (1-based) ----
# bN1 19-23, bN2 28-32 (N-term hairpin); b1 39-45; a1 50-66 (CPSC N-cap, kink P57)
# b2 69-76; a2 80-91 (insert helix); b3 96-101 (insert strand); a3 103-110
# cis-Pro116; b4 117-122; b5 125-131; a4 135-147
# face A (a1 + a4 side): 39,41,43,45 | 70,72,74,76 | 97,99,101 | 118,120,122 | 125,127,129,131
# face B (a2 + a3 side): 40,42,44 | 71,73,75 | 96,98,100 | 117,119,121 | 126,128,130

def parallel(a0, a1, off, base, diag):
    for i in range(a0, a1 + 1):
        add(i, i + off, base)
        add(i, i + off + 2, diag); add(i, i + off - 2, diag)
def anti(a0, a1, tot, base, diag):
    for i in range(a0, a1 + 1):
        add(i, tot - i, base)
        add(i, tot - i + 2, diag); add(i, tot - i - 2, diag)

# sheet order: (bN1-bN2)-b3-b2-b1-b4-b5
parallel(39, 45, 31, 0.86, 0.30)      # b1/b2 parallel (Trx D26-K57 analogue 43-74)
anti(41, 45, 163, 0.88, 0.28)          # b1/b4 antiparallel (cis-Pro next to CxxC)
anti(117, 121, 247, 0.84, 0.30)        # b4/b5 hairpin, 2:2 turn D123-G124
parallel(71, 76, 25, 0.62, 0.22)       # b2/b3(insert) parallel
anti(19, 23, 52, 0.42, 0.15)           # N-terminal hairpin (3:5 turn DTLG)
anti(28, 33, 129, 0.16, 0.06)          # bN2 / b3 edge (very uncertain)
# boosts for clearly buried same-face pairs
for p, s in {(44,119):.95,(42,121):.93,(42,73):.92,(44,75):.90,(41,72):.90,(43,120):.88,
             (119,126):.62,(39,70):.72,(120,127):.78,(73,98):.70,(119,128):.66,(117,130):.68,
             (118,129):.66,(45,118):.66,(43,74):.64,(41,122):.62,(45,76):.60,(74,99):.55,
             (20,32):.42,(22,30):.36,(75,100):.50,(71,96):.45,(119,130):.36,(42,119):.34,(44,121):.34,
             (44,73):.36,(42,75):.34,(41,74):.30,(43,72):.36,(41,120):.3,(43,118):.3}.items():
    add(*p, s, raw=True)

manual = {
 # a1 (CxxC helix) on face A over b1, touching b2 and b4
 (52,43):.48,(52,45):.42,(49,116):.45,(52,116):.38,(49,118):.25,(53,45):.38,(53,136):.33,
 (56,43):.52,(56,74):.40,(56,120):.40,(56,76):.28,(56,118):.33,(56,139):.36,(56,45):.30,
 (59,120):.58,(59,43):.52,(59,41):.47,(59,118):.33,(59,139):.38,(59,143):.36,(59,122):.25,
 (62,41):.55,(62,72):.52,(62,70):.45,(62,39):.36,(62,143):.30,(62,146):.28,(62,122):.26,
 (63,70):.50,(63,72):.45,(63,99):.36,(63,74):.28,(60,99):.2,(66,70):.2,(66,39):.24,(62,99):.28,
 (55,136):.2,(55,139):.2,(59,72):.3,(63,97):.2,(61,97):.2,(60,74):.18,
 # a4 (C-terminal helix) on face A over b4/b5
 (136,118):.36,(136,129):.33,(136,45):.24,(136,120):.24,(136,116):.28,(136,49):.2,
 (139,131):.48,(139,129):.38,(139,120):.48,(139,118):.42,(139,127):.26,
 (140,127):.30,(140,129):.30,(143,127):.42,(143,120):.47,(143,122):.36,(143,125):.36,(143,129):.28,
 (146,125):.42,(146,122):.36,(146,127):.28,(146,41):.28,(147,125):.34,(147,122):.30,(147,41):.24,
 (144,125):.26,(144,127):.28,(142,120):.24,(138,131):.22,(137,129):.25,(133,129):.18,(147,39):.2,
 (143,41):.24,(147,62):.22,(142,59):.2,
 # a3 + Y110/V112 segment on face B under b4/b5/b1
 (110,44):.52,(110,119):.48,(110,121):.42,(110,42):.40,(110,126):.36,(112,44):.46,(112,119):.50,
 (112,117):.30,(112,75):.28,(112,130):.30,(113,44):.28,(113,130):.28,(113,78):.28,(113,117):.2,
 (105,121):.42,(105,126):.42,(105,130):.36,(105,119):.30,(103,75):.36,(103,44):.34,(103,84):.30,
 (103,87):.30,(103,121):.28,(103,42):.26,(109,128):.30,(104,128):.2,(106,119):.26,(106,130):.24,
 (109,126):.25,(106,128):.2,(110,130):.26,(103,73):.26,(105,42):.24,(111,44):.2,
 # a2 (insert helix) on face B over b2/b3
 (84,75):.47,(83,75):.34,(84,100):.30,(83,100):.24,(87,73):.52,(87,98):.52,(87,75):.34,(87,96):.30,
 (84,98):.36,(84,73):.34,(91,96):.2,(91,98):.42,(91,73):.42,(91,71):.30,(88,98):.30,(88,73):.24,
 (91,42):.26,(87,42):.30,(91,69):.2,(88,96):.26,(80,100):.2,(84,103):.3,(87,44):.24,(91,40):.2,
 (81,75):.2,(90,96):.2,
 # loops / active-site rim
 (78,84):.30,(78,113):.26,(78,103):.28,(78,115):.22,(78,45):.2,(78,53):.2,(47,116):.2,(46,115):.2,
 (76,101):.45,(79,100):.2,(46,117):.3,(40,123):.3,(116,131):.3,(70,95):.25,(39,124):.05,
 # N-terminal hairpin packing (guess: against insert helix / F93 edge)
 (30,93):.2,(32,93):.2,(20,93):.16,(30,86):.18,(32,86):.16,(20,86):.14,(32,96):.18,(30,90):.14,
 (35,69):.14,(32,91):.14,(21,31):.3,(23,29):.24,(20,30):.2,(22,32):.2,
 # surface polar pairs
 (40,123):.22,(69,61):.2,(122,40):.24,(97,61):.18,(100,89):.16,(127,142):.2,(54,137):.12,
}
for (i, j), s in manual.items():
    add(i, j, s, raw=True)

# low-score filler: neighbours of strong pairs (same-face shifts)
strong = sorted(S.items(), key=lambda x: -x[1])
for (i, j), s in strong:
    for di, dj in ((2, 2), (-2, -2), (4, 0), (0, 4), (0, -4), (-4, 0), (3, 0), (0, 3)):
        a, b = i + di, j + dj
        if 1 <= a <= L and 1 <= b <= L and (min(a, b), max(a, b)) not in S and abs(a - b) >= 6:
            if seq[a-1] != 'G' and seq[b-1] != 'G':
                S[(min(a, b), max(a, b))] = 0.08 * s * (size[seq[a-1]] * size[seq[b-1]]) ** 0.5

ranked = sorted(S.items(), key=lambda x: (-x[1], x[0]))[:N]
assert len(ranked) == N, len(ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_fccd57_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        assert i < j and j - i >= 6
        f.write(f"{i} {j} {s:.3f}\n")
print(L, len(ranked))
