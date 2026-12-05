#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_542cc3 (sequence only).
Model: six short strands forming an antiparallel meander (b1 5-11, b2 15-24,
b3 27-31, b4 34-38, b5 40-44, b6 47-51) + C-terminal helix 53-62.
Scores are heuristic ranks, not probabilities."""
import os
seq = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(seq); N = 118
rf = dict(G=0.02, A=0.6, S=0.6, T=0.65, P=0.5, D=0.7, N=0.7)
hyd = set("FWYLIMV")
S = {}
def add(i, j, w):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    S[(i, j)] = S.get((i, j), 0.0) + w

def ladder(total, lo, hi, w, diag=0.45):
    """antiparallel ladder: direct pairs i+j=total for i in lo..hi, plus diagonals"""
    for i in range(lo, hi + 1):
        j = total - i
        add(i, j, w)
        add(i, j + 2, w * diag); add(i, j - 2, w * diag)

# hairpin b2-b3 (NG type I' turn at 25-26): most confident
ladder(51, 18, 24, 1.00)
ladder(51, 16, 17, 0.30)
# hairpin b1-b2: DG 2:2 turn (i+j=27) vs TDG 3:5 turn (i+j=26) -- hedge both
ladder(27, 3, 11, 0.55)
ladder(26, 3, 11, 0.45)
# hairpin b5-b6 (PS turn, i+j=91)
ladder(91, 40, 44, 0.80)
# hairpin b3-b4 (KD turn, i+j=65)
ladder(65, 27, 31, 0.50)
# hairpin b4-b5: VQG 3:5 (i+j=76) vs QG 2:2 (i+j=77)
ladder(76, 32, 36, 0.45)
ladder(77, 33, 37, 0.38)

# long-range guesses: barrel closure b1:b6, interior packing, helix packing
lr = {
 (9,47):.30,(9,49):.28,(5,49):.25,(11,47):.22,(5,51):.20,(5,47):.12,(11,49):.12,
 (20,44):.25,(20,47):.22,(18,44):.20,(20,40):.22,(18,40):.20,(22,47):.15,
 (9,34):.20,(9,40):.20,(5,34):.15,(29,47):.20,(29,49):.22,(31,47):.18,
 (31,49):.15,(27,49):.18,(24,49):.18,(24,47):.12,(5,31):.15,(5,29):.18,
 (9,29):.15,(9,31):.15,(5,27):.15,(24,44):.15,(22,44):.12,(31,44):.15,
 (31,40):.15,(29,44):.15,(29,40):.12,(20,34):.20,(18,34):.10,(24,34):.12,
 (47,54):.30,(49,57):.22,(47,57):.22,(44,57):.15,(47,61):.15,(8,57):.25,
 (8,54):.20,(10,61):.20,(23,57):.22,(23,61):.22,(10,57):.18,(8,61):.18,
 (23,54):.12,(40,57):.12,(44,61):.12,(49,61):.10,(9,57):.12,(20,57):.10,
 (5,54):.15,(5,57):.12,(8,23):.20,(10,23):.15,(49,58):.10,(43,57):.08,
}
for (i, j), w in lr.items(): add(i, j, w)
# weak generic fill: any pair of large hydrophobics
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if seq[i-1] in hyd and seq[j-1] in hyd:
            add(i, j, 0.03)

out = []
for (i, j), w in S.items():
    a, b = seq[i-1], seq[j-1]
    f = rf.get(a, 1.0) * rf.get(b, 1.0)
    if a in hyd and b in hyd: f *= 1.15
    if (a in "KR" and b in "DE") or (a in "DE" and b in "KR"): f *= 1.1
    if (a in "DE" and b in "DE") or (a in "KR" and b in "KR"): f *= 0.5
    out.append((w * f, i, j))
out.sort(key=lambda t: (-t[0], t[1], t[2]))
out = out[:N]
mx = out[0][0]
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_542cc3_contacts.txt"), "w") as fh:
    for s, i, j in out:
        fh.write(f"{i} {j} {s/mx:.4f}\n")
