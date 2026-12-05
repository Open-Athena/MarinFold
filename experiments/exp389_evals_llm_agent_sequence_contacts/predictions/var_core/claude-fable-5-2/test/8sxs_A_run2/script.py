#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_417273 (sequence only).

Model: Nudix-hydrolase-like alpha/beta/alpha sandwich (recognised from the
degenerate Nudix box  G32..R47-E48-A49-x-E51-E52-x-G54-F55).
Assumed elements (1-based):
  bA 3-10 | bB 16-19 | bC 26-29 | helix I 40-53 | bD 60-66 | bE 69-78
  bF 94-99 | helix II 111-123
Sheet order B-A-E-D (beta-grasp-like): A/B antiparallel hairpin, A parallel to
E, D/E antiparallel hairpin (turn G67-D68).  Face 1 (odd residues of A, odd of
E, even of D) = nucleotide-pocket face covered by bC, bF, 104-108 and helix II;
face 2 = covered by helix I.
Scores are heuristic ranks, not probabilities.
"""
import os

SEQ = ("GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGDIVWYKG"
       "TVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS")
L = len(SEQ)
N = 239
S = {}

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6:
        return
    if SEQ[i-1] == 'G' or SEQ[j-1] == 'G':
        return
    S[(i, j)] = max(S.get((i, j), 0.0), s)

def many(lst):
    for i, j, s in lst:
        add(i, j, s)

# --- D/E hairpin (register i+j = 135), cross-strand pairs + diagonals
many([(63,72,.95),(62,73,.92),(62,71,.86),(63,70,.84),(60,75,.83),
      (60,73,.66),(62,75,.63),(65,72,.60),(61,72,.56),(59,76,.55),
      (61,76,.46),(60,77,.40),(57,78,.36),(66,73,.28),(59,78,.25),
      (63,76,.30),(61,70,.25)])
# --- A parallel to E (offset 66 main; 64 / 68 hedges)
many([(5,71,.88),(7,73,.80),(3,69,.74),(10,76,.72),(4,70,.70),(8,72,.68),
      (9,75,.64),(7,71,.58),(5,69,.57),(8,76,.54),(4,72,.44),(9,73,.42),
      (3,71,.42),(5,73,.40),(7,75,.40),(10,78,.30),(9,77,.28),(10,72,.30),
      (8,70,.30)])
# --- A/B hairpin (register i+j = 25 main; 26 hedge)
many([(7,18,.78),(8,17,.76),(9,16,.66),(10,17,.62),(8,19,.60),(5,20,.42),
      (7,16,.42),(9,18,.42),(5,18,.40),(4,19,.36),(10,16,.38),(8,18,.36),
      (9,17,.34),(7,19,.34),(4,21,.20),(3,20,.22)])
# --- face-1 cross-sheet second neighbours (B..E, A..D via long side chains)
many([(18,73,.34),(16,75,.30),(5,66,.36),(3,66,.36),(7,62,.34),(9,60,.28),
      (17,72,.30),(17,76,.30),(19,70,.24),(8,63,.26),(10,63,.22),(4,65,.20)])
# --- strand C (pre-Nudix-box) over the pocket end of face 1
many([(5,28,.46),(3,28,.44),(28,71,.42),(28,69,.40),(3,26,.38),(5,26,.34),
      (26,69,.30),(26,71,.30),(19,26,.32),(17,26,.26),(18,28,.24),(20,26,.20)])
# --- C / F antiparallel pair (i+j = 124 main, 122 hedge)
many([(28,96,.46),(26,98,.42),(26,96,.32),(27,97,.26),(28,94,.24),(27,95,.24),
      (29,95,.20)])
# --- F strand and 104-108 aromatic lid on face 1
many([(66,96,.36),(69,96,.34),(71,96,.32),(62,98,.28),(66,98,.30),(96,104,.34),
      (98,104,.30),(71,104,.34),(69,104,.30),(66,104,.28),(3,104,.28),
      (28,104,.28),(26,104,.26),(71,108,.30),(5,108,.26),(28,108,.24),
      (98,105,.28),(96,105,.22),(105,116,.30),(108,115,.28),(105,119,.24),
      (104,115,.22),(98,116,.22),(96,115,.22)])
# --- helix II on face 1
many([(7,115,.40),(5,115,.36),(71,115,.36),(73,117,.30),(7,119,.38),
      (9,119,.34),(18,119,.34),(16,119,.26),(71,116,.34),(62,116,.32),
      (62,119,.30),(73,116,.26),(9,122,.30),(16,122,.30),(18,122,.28),
      (75,119,.26),(60,119,.24),(60,123,.22),(18,115,.26),(69,115,.26),
      (62,120,.22),(16,123,.20),(18,118,.22),(7,116,.26),(75,122,.22)])
# --- helix I on face 2 (diagonal across B-A-E-D), plus post-helix F55/L57
many([(8,45,.46),(45,72,.44),(49,72,.42),(10,49,.40),(10,45,.38),(8,44,.36),
      (44,70,.34),(41,70,.30),(4,41,.30),(4,44,.28),(17,45,.30),(17,41,.34),
      (49,63,.36),(45,63,.32),(49,76,.34),(52,76,.24),(48,72,.26),(17,44,.24),
      (19,41,.24),(10,48,.22),(8,41,.26),(8,49,.28),(52,63,.22),(4,48,.20),
      (55,63,.34),(57,63,.36),(55,76,.36),(57,76,.38),(10,55,.34),(49,55,.40),
      (45,55,.28),(55,61,.26),(55,78,.24),(10,57,.26),(19,45,.22),(46,61,.24),
      (50,61,.26),(42,65,.18)])
# --- Nudix-box loop (GG-L33-D34-V35...) packing on helix I, active-site cluster
many([(33,49,.34),(33,55,.36),(35,45,.32),(35,41,.34),(33,45,.28),(27,41,.30),
      (27,33,.28),(27,35,.26),(28,35,.22),(33,52,.24),(30,52,.34),(30,48,.30),
      (48,86,.28),(52,86,.28),(30,86,.22),(47,86,.18),(34,47,.26),(37,46,.20),
      (40,46,.20),(40,47,.18),(29,41,.22),(27,44,.22),(33,48,.22),(26,33,.20)])
# --- helix i/i+7 same-face contacts (weak)
many([(41,48,.24),(45,52,.24),(42,49,.20),(44,51,.18),(115,122,.22),
      (112,119,.20),(116,123,.20),(114,121,.16)])
# --- alternative meander 69-72 / 75-78 and loop III guesses
many([(69,78,.20),(70,77,.20),(78,87,.18),(76,87,.20),(87,96,.20),(87,98,.18),
      (79,86,.14),(90,117,.12),(88,100,.12),(95,113,.16),(97,113,.14),
      (102,113,.16),(100,110,.12),(94,100,.12)])

# --- generic filler so that exactly N lines are produced
HYD = dict(zip("FWYLIMVCKREQHTASPDNG",
               [1,1,.9,1,1,.9,.9,.7,.4,.45,.4,.4,.5,.35,.3,.25,.3,.2,.2,0]))
core = [3,5,7,8,9,10,16,17,18,19,26,27,28,33,35,41,44,45,49,55,57,60,62,63,
        66,69,70,71,72,76,96,98,104,105,108,115,116,119,122]
fill = {}
for a in range(len(core)):
    for b in range(a+1, len(core)):
        i, j = core[a], core[b]
        if j - i >= 6 and (i, j) not in S:
            fill[(i, j)] = 0.10*HYD[SEQ[i-1]]*HYD[SEQ[j-1]] + 0.00001*(j-i)

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))
extra = sorted(fill.items(), key=lambda kv: (-kv[1], kv[0]))
out = (ranked + extra)[:N]
assert len(out) == N
for (i, j), s in out:
    assert 1 <= i < j <= L and j - i >= 6

d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_417273_contacts.txt"), "w") as fh:
    for (i, j), s in out:
        fh.write(f"{i} {j} {s:.3f}\n")
print(len(ranked), "explicit pairs;", len(out), "written")
