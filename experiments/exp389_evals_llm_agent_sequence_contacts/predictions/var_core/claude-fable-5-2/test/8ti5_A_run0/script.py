#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_3e3875 (profilin-like fold).
Sequence only + remembered profilin topology. Scores are heuristic ranks, not probabilities."""
import math
seq = "SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSNPNSFLEGGIHLGGEKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNNVVEKLGDYLKANNY"
L = len(seq); N = 255
aa = lambda i: seq[i-1]
size = dict(G=0.0, A=0.6, S=0.55, T=0.65, C=0.75, P=0.5, D=0.6, N=0.6, H=0.8,
            K=0.8, R=0.85, E=0.8, Q=0.8, L=1, I=1, V=0.95, F=1, W=1, Y=1, M=1)
pf = lambda i, j: math.sqrt(size[aa(i)] * size[aa(j)])

# --- beta sheet model: order 2-1-7-6-5-4-3, all antiparallel -----------------
# each strand: x (position in sheet), residues, height function h(res).
# even h = face B (N/C-terminal helices), odd h = face A (helix 2 / helix 3).
strands = {
    'b2': (0, range(32, 39), lambda r: 38 - r),
    'b1': (1, range(21, 28), lambda r: r - 21),
    'b7': (2, range(103, 111), lambda r: 110 - r),
    'b6': (3, range(94, 101), lambda r: r - 93),
    'b5': (4, range(84, 88), lambda r: 88 - r),
    'b4': (5, range(75, 82), lambda r: r - 77),
    'b3': (6, range(69, 72), lambda r: 70 - r),
}
conf = {(0, 1): 0.95, (1, 2): 0.72, (2, 3): 1.0, (3, 4): 0.85, (4, 5): 0.8, (5, 6): 0.55}
P = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or s <= 0: return
    if aa(i) == 'G' or aa(j) == 'G': return
    P[(i, j)] = max(P.get((i, j), 0), s)

names = sorted(strands, key=lambda k: strands[k][0])
for a, b in zip(names, names[1:]):
    xa, ra, ha = strands[a]; xb, rb, hb = strands[b]
    c = conf[(xa, xb)]
    for i in ra:
        for j in rb:
            dh = ha(i) - hb(j)
            if dh == 0:   add(i, j, 0.92 * c * pf(i, j))      # directly cross-strand
            elif abs(dh) == 2: add(i, j, 0.45 * c * pf(i, j)) # diagonal, same face
            elif abs(dh) == 1: add(i, j, 0.18 * c * pf(i, j)) # register-shift alternative

# --- helix / loop packing (manual, from fold memory + amphipathic faces) ------
manual = [
 # poly-Pro aromatic patch and N-helix / C-helix antiparallel pair
 (6,34,.97),(6,134,.78),(34,134,.55),(9,128,.5),(10,129,.6),(14,125,.62),(9,129,.45),
 (6,129,.35),(6,130,.3),(6,133,.4),(9,132,.35),(9,133,.3),(10,125,.45),(13,125,.35),
 (13,129,.3),(14,122,.5),(14,121,.4),(14,118,.35),(17,121,.4),(17,122,.4),(18,118,.5),
 (18,121,.45),(18,122,.4),(10,133,.3),(10,132,.3),(13,122,.3),(17,118,.35),(11,130,.3),
 (17,123,.3),(6,131,.25),(10,122,.25),(7,134,.3),(9,134,.35),(10,128,.3),(14,129,.35),(13,128,.25),
 # N-helix on face B of b1/b2
 (6,25,.45),(6,32,.35),(9,34,.45),(10,25,.5),(10,34,.45),(9,36,.3),(10,23,.35),(13,36,.3),
 (14,23,.45),(14,25,.4),(14,108,.3),(14,21,.3),(17,21,.3),(18,110,.35),(18,23,.3),(10,36,.3),
 (17,38,.25),(13,38,.25),(10,106,.3),(14,106,.3),(11,36,.3),(18,113,.3),(14,113,.25),
 # C-helix on face B of b7/b6/b5
 (95,118,.45),(86,118,.35),(110,118,.4),(93,118,.2),(95,121,.4),(95,122,.45),(108,122,.45),
 (110,122,.35),(86,121,.35),(97,125,.52),(106,125,.45),(108,125,.4),(95,125,.3),(97,129,.4),
 (106,129,.45),(104,129,.5),(99,129,.35),(99,128,.4),(104,128,.3),(104,132,.35),(99,132,.3),
 (104,133,.25),(25,129,.4),(25,125,.35),(23,125,.3),(23,122,.3),(97,128,.3),(97,121,.25),
 (86,122,.25),(108,118,.3),(21,118,.25),(110,121,.25),(25,134,.4),(104,134,.25),
 # helix 2 / helix 3 on face A
 (37,45,.5),(22,45,.45),(24,45,.3),(22,41,.3),(41,113,.25),(22,113,.3),(45,113,.25),(22,49,.3),
 (22,50,.4),(24,50,.47),(24,49,.25),(50,107,.42),(50,109,.35),(24,53,.35),(53,107,.45),
 (53,105,.42),(53,96,.4),(53,98,.3),(54,107,.25),(26,53,.25),(57,98,.4),(57,96,.35),(57,85,.4),
 (57,105,.3),(57,64,.45),(53,64,.3),(64,85,.45),(64,80,.35),(64,98,.25),(65,78,.3),(65,80,.3),
 (65,71,.3),(64,71,.3),(65,76,.3),(64,78,.3),(35,45,.3),(35,46,.2),(35,49,.2),(24,46,.25),
 (46,107,.2),(50,96,.25),(54,96,.25),(54,98,.25),(35,50,.2),(37,46,.2),(37,113,.2),(56,64,.2),
 (58,64,.2),(28,103,.3),(28,105,.3),(28,57,.25),(28,53,.2),
 # surface polar / salt-bridge guesses and weak helix i,i+7
 (87,123,.2),(89,127,.2),(90,127,.2),(43,49,.2),(58,66,.25),(74,89,.25),(118,125,.22),
 (122,129,.22),(121,128,.18),(128,134,.22),(50,57,.2),(45,52,.15),(10,17,.15),(7,14,.12),
 (38,43,.2),(39,49,.15),(44,51,.12),(124,130,.12),(40,113,.15),(20,113,.2),(20,110,.2),
 (76,90,.2),(80,87,.2),(62,69,.2),(59,65,.15),(60,66,.15),
]
for i, j, s in manual: add(i, j, s)

ranked = sorted(P.items(), key=lambda kv: -kv[1])
assert len(ranked) >= N, len(ranked)
ranked = ranked[:N]
with open(__file__.rsplit('/', 1)[0] + "/protein_3e3875_contacts.txt" if '/' in __file__ else "protein_3e3875_contacts.txt", "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(P), "candidates;", len(ranked), "written")
for (i, j), s in ranked[:40]: print(i, aa(i), j, aa(j), round(s, 3))
