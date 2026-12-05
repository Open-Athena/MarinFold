#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_542cc3 (sequence only).

Model (de novo, fold not recognised):
  strands A 5-11, B 16-24, C 27-30, D 34-38, E 40-44, F 47-50, helix 52-62.
  Antiparallel meander A-B-C-D-E-F curled into a small barrel / folded sandwich.
  Hairpin registers (i+j constant): A-B 27 (DG turn), B-C 51 (NG turn),
  C-D 64 (3-residue IKD turn), D-E 77 (QG turn), E-F 91 (PS turn).
  Inner face: V5 L9 H11 Y18 Y20 A22 I24 V27 I29 (I31) E35 V37 F40 Q42 I44 I47 I49.
  Outer face: F8 F10 F23 R21 E28 I34 T36 Q41 I43 N48 -> partly covered by helix
  (V54 I57 M61).
Scores are hand-set heuristic ranks, NOT calibrated probabilities.
"""
SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
N = 118
L = len(SEQ)

P = {}
def add(i, j, s):
    if i > j: i, j = j, i
    assert j - i >= 6, (i, j)
    assert SEQ[i-1] != 'G' and SEQ[j-1] != 'G', (i, j)
    P[(i, j)] = max(P.get((i, j), 0), s)

# ---- tier 1: hairpin ladder pairs (direct and same-face diagonal) ----
for i, j, s in [
    (20,31,.90),(9,18,.88),(22,29,.86),(9,20,.84),(34,43,.83),(20,29,.80),
    (11,18,.76),(18,31,.74),(40,49,.73),(27,37,.72),(42,49,.71),(35,42,.68),
    (5,22,.63),(6,21,.62),(8,21,.60),(21,28,.58),(29,35,.56),(10,17,.55),
    (29,37,.52),(5,24,.48),(18,33,.45),(36,43,.45),(35,44,.45),(5,20,.42),
    (6,23,.40),(34,41,.40),(40,51,.40),(29,36,.38),(28,37,.36),(8,23,.35),
    (8,17,.30),(27,38,.30),(28,36,.30),(41,50,.30),(41,48,.30),(42,51,.30),
    (43,50,.25),(33,44,.22),(10,18,.22),(8,20,.20)]:
    add(i, j, s)

# ---- tier 2: inner-face (core) pairs across the barrel / sandwich ----
for i, j, s in [
    (24,40,.60),(20,44,.58),(27,40,.55),(5,49,.52),(20,47,.52),(9,47,.50),
    (24,37,.45),(22,49,.42),(29,49,.42),(22,40,.42),(29,40,.42),(31,44,.42),
    (31,47,.40),(18,44,.40),(9,44,.40),(18,47,.38),(9,49,.38),(5,29,.38),
    (29,42,.38),(5,47,.36),(20,49,.36),(20,40,.36),(9,31,.35),(5,44,.33),
    (20,42,.33),(22,37,.33),(24,44,.30),(22,44,.30),(22,42,.30),(5,42,.30),
    (5,40,.30),(27,49,.30),(11,47,.30),(22,47,.28),(11,44,.28),(22,35,.28),
    (24,49,.26),(5,37,.25),(9,29,.25),(11,31,.25),(18,40,.25),(31,49,.24),
    (5,35,.22),(24,51,.22),(27,51,.22),(18,29,.20),(9,22,.20),(5,31,.20),
    (5,51,.20),(37,51,.20)]:
    add(i, j, s)

# ---- tier 3: C-terminal helix packing (outer Phe strip / I34,I43 / barrel top) ----
for i, j, s in [
    (23,54,.45),(8,57,.42),(23,57,.42),(47,54,.42),(10,61,.40),(8,61,.40),
    (49,57,.38),(43,57,.35),(40,54,.35),(43,54,.33),(34,57,.30),(34,61,.30),
    (10,57,.30),(47,57,.30),(54,61,.30),(8,54,.28),(37,54,.28),(24,54,.28),
    (23,61,.25),(27,54,.25),(51,57,.25),(43,61,.25),(8,60,.22),(23,58,.22),
    (21,57,.20),(10,60,.18),(48,54,.18),(40,57,.18),(23,60,.16),(6,61,.15)]:
    add(i, j, s)

# ---- tier 4: surface polar / loop pairs ----
for i, j, s in [
    (15,33,.25),(13,32,.24),(16,32,.24),(18,32,.20),(28,38,.20),(25,38,.20),
    (11,33,.18),(12,33,.16),(21,58,.15),(28,58,.14)]:
    add(i, j, s)

# ---- fallback filler (only if the curated table is short) ----
HYD = dict(zip("FWYLIMVKREQHTASNDCPG",
               [1,1,.9,1,1,.9,.9,.5,.5,.5,.5,.5,.3,.3,.2,.3,.3,.6,.1,0]))
if len(P) < N:
    extra = []
    for i in range(1, L+1):
        for j in range(i+6, L+1):
            if (i, j) not in P and 'G' not in (SEQ[i-1], SEQ[j-1]):
                extra.append((0.1*HYD[SEQ[i-1]]*HYD[SEQ[j-1]], i, j))
    extra.sort(reverse=True)
    for s, i, j in extra[:N-len(P)]:
        P[(i, j)] = s

ranked = sorted(P.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
with open("protein_542cc3_contacts.txt", "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(P), "candidates;", len(ranked), "written")
