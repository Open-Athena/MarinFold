#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_542cc3 (sequence only).
Model: antiparallel beta-meander (tight DG / NG / QG hairpins) + C-terminal helix.
Scores are heuristic ranks, not calibrated probabilities."""
import os
SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ); N = 118
aa = lambda i: SEQ[i-1]
SIZE = dict(G=0.0, A=0.6, S=0.5, T=0.65, P=0.6, D=0.7, N=0.75, C=0.8, H=0.9, V=0.9)
size = lambda a: SIZE.get(a, 1.0)
HYD = set("FWYLIMVA"); POS = set("KR"); NEG = set("DE")

def chem(a, b):
    if a in HYD and b in HYD: return 1.15
    if (a in POS and b in NEG) or (a in NEG and b in POS): return 1.15
    if (a in POS and b in POS) or (a in NEG and b in NEG): return 0.5
    return 1.0

# ladders: antiparallel register i + j = S ; w(i) = belief that pair (i, S-i) is a ladder pair
def rng(d):
    return lambda i: next((w for (a, b, w) in d if a <= i <= b), 0.0)
LADDERS = [
    (27, rng([(5, 12, 0.62), (2, 4, 0.45)])),      # b1-b2, DG type I' turn 13-14
    (28, rng([(4, 12, 0.22)])),                    # alt register b1-b2
    (26, rng([(3, 11, 0.08)])),                    # alt register b1-b2
    (51, rng([(18, 24, 0.80), (15, 17, 0.45)])),   # b2-b3, NG turn 25-26
    (77, rng([(33, 37, 0.80), (27, 32, 0.40)])),   # b3(C half)/b4 - b5, QG turn 38-39; long-strand variant
    (65, rng([(27, 31, 0.33)])),                   # alt: b3-b4 hairpin with KD turn (SH3-like)
    (76, rng([(27, 31, 0.10)])),                   # alt: bulge at 32/33
]
score = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or s <= 0: return
    score[(i, j)] = score.get((i, j), 0.0) + s

for S, w in LADDERS:
    for i in range(1, L + 1):
        j = S - i
        if not (i < j <= L): continue
        f = lambda x, y: size(aa(x)) * size(aa(y)) * chem(aa(x), aa(y))
        if w(i) > 0: add(i, j, 0.6 * w(i) * f(i, j))                 # directly across
        for k in (-2, 2):                                            # diagonal, same face
            jj = j + k
            ww = min(w(i), w(i - k))
            if ww > 0 and i < jj <= L: add(i, jj, 0.3 * ww * f(i, jj))

# manual low-confidence long-range hedges (helix packing, sheet curling, second neighbours)
EXTRA = {
 (49,57):.14,(47,57):.12,(47,54):.12,(49,61):.08,(47,61):.07,(49,58):.05,
 (24,57):.09,(27,54):.08,(29,57):.08,(22,57):.06,(24,61):.08,(29,54):.07,(22,61):.06,
 (5,61):.06,(24,54):.06,(20,57):.05,(20,61):.05,(9,61):.05,(31,57):.05,(27,57):.06,
 (23,57):.07,(23,61):.08,(8,61):.05,(23,54):.05,(10,61):.04,
 (9,43):.08,(10,43):.08,(8,47):.08,(23,49):.10,(8,43):.06,(10,47):.05,
 (20,34):.07,(31,43):.07,(9,31):.07,(9,29):.05,(18,34):.06,(23,37):.06,(21,35):.08,
 (8,32):.05,(8,40):.05,(10,40):.05,(23,40):.04,(10,44):.05,(44,57):.04,(40,61):.04,
}
for (i, j), s in EXTRA.items(): add(i, j, s)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
assert len(ranked) >= N, len(ranked)
top = max(s for _, s in ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_542cc3_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked[:N]:
        fh.write(f"{i} {j} {min(0.99, s / top * 0.9):.3f}\n")
print(len(ranked), "candidates;", N, "written")
