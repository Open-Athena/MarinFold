#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_bc2093 from sequence only.
Scores are heuristic ranks, not calibrated probabilities."""
import os
SEQ = ("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKYPENCVV"
       "KELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVKLKRNEPCLTREEF"
       "LKKVEECRK")
L = len(SEQ); N = 323
aa = lambda i: SEQ[i - 1]
BIG = set("FWYLIMV")
def f(i):
    a = aa(i)
    if a == "G": return 0.12
    if a == "A": return 0.70
    if a in "ST": return 0.75
    if a == "P": return 0.60
    if a in "DN": return 0.80
    if a == "C": return 0.88
    if a in BIG: return 1.0
    return 0.90            # K R E Q H
def chg(i):
    return {"K": 1, "R": 1, "D": -1, "E": -1}.get(aa(i), 0)
def pf(i, j):
    s = f(i) * f(j)
    c = chg(i) * chg(j)
    if c < 0: s *= 1.12
    if c > 0: s *= 0.65
    if aa(i) in BIG and aa(j) in BIG: s *= 1.05
    return s
S = {}
def add(i, j, sc):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    S[(i, j)] = max(S.get((i, j), 0.0), sc)

def anti(total, lo, hi, base, diag=0.40, alt=0.0):
    """antiparallel ladder: residue i (lo..hi on first strand) pairs with total-i.
    diag: weight of same-face diagonal pairs; alt: weight of +-1 register alternatives."""
    for k, i in enumerate(range(hi, lo - 1, -1)):
        fray = max(0.6, 1.0 - 0.035 * k)
        j = total - i
        add(i, j, base * fray * pf(i, j))
        for d in (-2, 2):
            add(i, j + d, base * diag * fray * pf(i, j + d))
        if alt:
            for d in (-1, 1):
                add(i, j + d, base * alt * fray * pf(i, j + d))
def para(off, lo, hi, base):
    for i in range(lo, hi + 1):
        add(i, i + off, base * pf(i, i + off))
        for d in (-1, 1):
            add(i, i + off + d, base * 0.5 * pf(i, i + off + d))

# --- secondary structure (from hydrophobic periodicity / turn motifs) ---
# b1 11-14, b2 19-26, b3 29-34, b4 37-43, aA 49-59, aB 62-71, b5 77-83, aC 86-93,
# b6 98-104, b7 106-116, b8 119-127, b9 132-136, b10 142-149, aD 156-168
# tight DG / NG hairpins (most confident)
anti(55, 19, 26, 0.92)          # b2-b3, turn D27-G28
anti(71, 29, 34, 0.90)          # b3-b4, turn D35-G36
anti(235, 107, 116, 0.92)       # b7-b8, turn N117-G118
# looser hairpins
anti(259, 122, 127, 0.60, alt=0.30)   # b8-b9, loop DEPG
anti(33, 10, 14, 0.47, alt=0.45)      # b1-b2, loop KPRE
anti(209, 98, 103, 0.36, alt=0.25)    # b6-b7 via T104-G105
anti(278, 132, 136, 0.33, alt=0.0)    # b9-b10 register A
anti(277, 131, 136, 0.30, alt=0.0)    # b9-b10 register B
# helix hairpin aA-aB
for i, j, s in [(56, 65, .30), (56, 66, .26), (53, 69, .28), (53, 65, .18), (52, 69, .20),
                (53, 68, .16), (56, 69, .20), (57, 65, .14), (49, 69, .12), (53, 66, .16),
                (49, 72, .08), (48, 69, .14), (46, 69, .10), (53, 72, .08), (56, 62, .12)]:
    add(i, j, s * pf(i, j) / 1.05)
# beta-alpha-beta b5 / aC / b6 (parallel alternative)
para(21, 78, 83, 0.22)
for i, j, s in [(79, 90, .18), (80, 90, .16), (83, 90, .14), (86, 100, .14), (90, 100, .16),
                (90, 102, .16), (93, 102, .14), (93, 100, .16), (86, 93, .12), (79, 86, .12),
                (80, 86, .14), (83, 93, .10), (90, 101, .12), (86, 102, .10)]:
    add(i, j, s * pf(i, j) / 1.05)
# helices packing on N-sheet: face B (A21 M23 L25 Y30 M32 L39 Y41 L43), face A weaker
hel = [46, 48, 53, 56, 65, 66, 69]
for h in hel:
    for b in [23, 25, 30, 32, 39, 41, 43, 12]:
        add(b, h, 0.17 * pf(b, h) / 1.05)
    for b in [20, 22, 24, 31, 33, 38, 40, 13, 11]:
        add(b, h, 0.10 * pf(b, h) / 1.05)
for i, j, s in [(43, 53, .22), (41, 53, .2), (39, 56, .2), (43, 56, .2), (25, 65, .2), (23, 69, .2),
                (43, 48, .0), (39, 46, .16), (41, 48, .18), (74, 65, .0), (66, 74, .14), (69, 79, .14),
                (65, 79, .12), (74, 80, .12)]:
    add(i, j, s)
# C-terminal helix on C-sheet / b10
ch = [156, 158, 161, 162, 165, 168]
for h in ch:
    for b in [114, 121, 123, 127, 136, 134, 142, 144]:
        add(b, h, 0.15 * pf(b, h) / 1.05)
    for b in [111, 113, 126, 133, 147, 149, 145, 100, 102, 101, 103]:
        add(b, h, 0.12 * pf(b, h) / 1.05)
for i, j, s in [(149, 156, .24), (147, 161, .22), (147, 158, .14), (144, 162, .18), (145, 165, .14),
                (149, 161, .18), (147, 162, .16), (149, 162, .14), (144, 165, .16), (142, 165, .14)]:
    add(i, j, s)
# sheet-sheet / strand guesses between the two halves and b5 with N-sheet
anti(120, 37, 43, 0.14, diag=0.3)     # b4-b5 antiparallel guess
anti(92, 11, 14, 0.10, diag=0.3)      # b1-b5 antiparallel guess
for a in [20, 22, 24, 31, 33, 38, 13]:
    for b in [100, 102, 101, 103, 111, 113, 126, 133, 79, 80]:
        add(a, b, 0.09 * pf(a, b) / 1.05)
# possible Cys clusters
for i, j in [(78, 99), (40, 78), (134, 155), (99, 116), (116, 134), (40, 99)]:
    add(i, j, 0.13)
# generic filler: hydrophobic pairs, mild preference for long range
HYD = set("FWYLIMVC")
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in S and aa(i) in HYD and aa(j) in HYD:
            S[(i, j)] = 0.03 * pf(i, j) * (1.0 if j - i >= 24 else 0.8) - 1e-5 * abs(j - i - 40)

out = sorted(S.items(), key=lambda kv: -kv[1])[:N]
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_bc2093_contacts.txt"), "w") as fh:
    for (i, j), s in out:
        fh.write(f"{i} {j} {min(s, 0.99):.4f}\n")
