#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_7469ad (sequence only).

Fold assumed from sequence motifs (HPFS = RxYS-like, GGIGITP, CGP, C-terminal
aromatic): ferredoxin-NADP-reductase-like / NOX-type dehydrogenase domain =
six-stranded antiparallel FAD-binding barrel (order 1-2-5-4-3-6) followed by a
Rossmann-like parallel sheet (order 3-2-1-4-5).  Scores are heuristic ranks,
not probabilities.
"""
import os
SEQ = ("QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFESAPHPFSISGGHGQTLYFTVKTSGDHTKNIYDNLQAGSKVTLDRAYGHMIIEEGRENQVWIAGGIGITPFISYIREHPILDKQVHFYYSFRGDENAVYLDLLRNYAQKNPNFELHLIDSTKDGYLNFEQKEVPEHATVYMCGPISMMKALAKQIKKQNPKTELIYEGWKFK")
L = len(SEQ); N = 420
W = dict(G=0.05, A=0.6, S=0.6, T=0.72, P=0.65, C=0.85, D=0.7, N=0.72, H=0.88,
         E=0.9, Q=0.9, K=0.9, R=0.95, V=1.0, I=1.08, L=1.08, M=1.08, F=1.12, Y=1.12, W=1.12)
raw = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    raw[(i, j)] = 1 - (1 - raw.get((i, j), 0.0)) * (1 - min(s, 0.97))

def anti(S, lo, hi, base, diag=0.4):
    """antiparallel ladder: i pairs with S-i for i in lo..hi; diagonal neighbours weaker"""
    for i in range(lo, hi + 1):
        add(i, S - i, base)
        add(i, S - i - 2, base * diag); add(i, S - i + 2, base * diag)

def par(off, lo, hi, base, diag=0.35):
    """parallel ladder: i pairs with i+off"""
    for i in range(lo, hi + 1):
        add(i, i + off, base)
        add(i, i + off - 2, base * diag); add(i, i + off + 2, base * diag)

def many(lst):
    for i, j, s in lst: add(i, j, s)

# ---------------- FAD-binding barrel (res 7-97) ----------------
# b4 (49-59) / b5 (64-72) hairpin, turn GGHG 60-63
anti(123, 54, 58, 0.90); anti(123, 51, 53, 0.65, 0.3)
# b3 (38-45) / b4 hairpin, turn QEG 46-48
anti(95, 38, 44, 0.78); anti(94, 39, 44, 0.2, 0); anti(96, 39, 45, 0.2, 0)
# b1 (7-17) / b2 (21-28) hairpin, turn NHD; register uncertain (bulge in b1)
many([(17,22,.8),(16,23,.7),(15,24,.5),(14,25,.35),(13,26,.4),(12,27,.3),(11,28,.5),
      (14,24,.6),(15,23,.45),(13,25,.25),(12,26,.5),(11,27,.25),(10,28,.35),
      (14,26,.5),(12,28,.4),(16,24,.3),(17,23,.25),(11,26,.3),(17,24,.3)])
# b2 / b5 antiparallel (sheet A: 1-2-5)
anti(94, 22, 28, 0.55, 0.35); add(24,70,.2); add(26,68,.2); add(28,66,.15)
# b3 / b6 (89-96) antiparallel (sheet B: 4-3-6)
anti(134, 38, 45, 0.5, 0.4); add(44,90,.2); add(42,92,.2)
# b1 / b6 barrel closure, register poorly determined
for S, b in ((101,.25),(102,.38),(103,.3),(104,.38)):
    anti(S, 7, 14, b, 0.0)
# barrel core: inward residues of the two sheets facing each other (level 0=top,1=bottom)
inw = {1:[(17,0.0),(14,.4),(11,.7),(8,1.0)], 2:[(22,.05),(24,.35),(26,.65),(28,.95)],
       5:[(72,.05),(70,.35),(68,.65),(66,.95)], 4:[(51,.2),(53,.45),(55,.7),(57,.95)],
       3:[(44,.1),(42,.4),(40,.7),(38,1.0)], 6:[(90,.15),(92,.45),(94,.75),(96,1.0)]}
import math
for a, b, f in ((2,3,1.0),(2,6,.6),(2,4,.6),(1,3,.6),(5,3,.6),(1,4,.15),(5,6,.15)):
    for i, zi in inw[a]:
        for j, zj in inw[b]:
            add(i, j, 0.34 * f * math.exp(-((zi - zj) / 0.3) ** 2))
# helix Fa1 (76-84) capping top / outer face of b3-b4, N-term at FAD pyrophosphate
many([(80,70,.35),(80,72,.3),(80,44,.3),(80,45,.35),(80,90,.35),(80,41,.25),
      (81,45,.3),(81,41,.3),(81,49,.3),(81,43,.22),(81,90,.2),
      (84,90,.4),(84,45,.3),(84,44,.3),(84,41,.25),(84,92,.2),
      (77,70,.2),(77,49,.2),(77,56,.22),(77,54,.25),(76,54,.25),(83,89,.2),(80,89,.15)])
# b2-b3 loop (29-37) and N-terminal tail capping the barrel bottom
many([(34,28,.25),(32,40,.25),(34,40,.2),(32,66,.3),(34,66,.25),(32,68,.2),(32,57,.2),
      (32,92,.2),(34,96,.2),(32,11,.25),(34,8,.25),(32,8,.2),(7,96,.08),(5,96,.15),
      (7,34,.2),(5,32,.2),(3,94,.12),(30,66,.12),(22,47,.2),(47,89,.2),(50,89,.15),
      (39,54,.15),(41,56,.2),(67,54,.2),(27,65,.15)])
# ---------------- NAD-binding Rossmann-like domain (107-221) ----------------
par(79, 107, 112, 0.72); par(78, 108, 112, 0.2, 0); par(80, 107, 112, 0.2, 0)   # Nb1/Nb4
par(28, 107, 112, 0.55); par(26, 108, 112, 0.35, 0); par(27, 108, 112, 0.22, 0)   # Nb1/Nb2
par(28, 134, 140, 0.68); par(27, 135, 140, 0.18, 0); par(29, 134, 139, 0.18, 0)   # Nb2/Nb3
par(25, 186, 191, 0.72); par(24, 187, 191, 0.18, 0); par(26, 186, 190, 0.18, 0)   # Nb4/Nb5
# Na1 (117-127) over Nb1/Nb2
many([(121,110,.4),(121,112,.3),(117,140,.3),(117,138,.3),(120,138,.4),(120,140,.4),
      (121,138,.4),(121,136,.35),(124,136,.45),(124,110,.4),(124,134,.4),(121,111,.25),
      (124,109,.25),(127,134,.25),(128,134,.2),(130,136,.3),(129,136,.2),(130,124,.3),
      (123,151,.3),(123,155,.25),(120,147,.3),(120,148,.25),(123,148,.25),(124,155,.25),
      (127,155,.2),(124,151,.25),(111,117,.2),(112,118,.12),(110,151,.15),(117,147,.2)])
# Na2 (144-158) over Nb2/Nb3
many([(147,140,.45),(147,138,.3),(148,140,.35),(148,166,.4),(147,166,.3),(151,138,.45),
      (151,136,.4),(151,166,.35),(151,164,.35),(152,166,.4),(152,164,.45),(155,136,.3),
      (155,134,.35),(155,164,.35),(155,162,.45),(152,162,.3),(156,162,.3),(152,167,.2),
      (148,167,.2),(148,168,.15),(146,140,.2),(141,168,.2),(159,134,.12),(144,141,.0)])
# Na4 (193-207) over Nb4/Nb5/Nb1
many([(194,215,.4),(194,111,.3),(197,190,.45),(197,215,.45),(197,213,.35),(197,111,.3),
      (200,188,.4),(200,213,.45),(201,213,.3),(201,188,.25),(200,109,.25),(204,213,.4),
      (204,211,.3),(204,188,.3),(196,215,.25),(200,215,.3),(204,186,.2),(197,214,.2),
      (200,214,.2),(197,189,.2),(200,189,.2),(205,212,.2),(198,216,.12),(201,109,.2),(197,109,.2)])
# Na3 (174-182) on the Na4 side, over Nb1/Nb2/Nb3
many([(175,111,.3),(175,137,.35),(175,167,.3),(174,167,.3),(174,137,.25),(177,137,.35),
      (177,109,.3),(177,167,.25),(177,165,.3),(177,135,.25),(182,109,.3),(182,188,.35),
      (182,135,.25),(178,165,.2),(180,163,.25),(175,197,.25),(177,200,.2),(177,197,.2),
      (175,194,.2),(182,200,.2),(182,204,.25),(169,175,.12),(174,139,.2)])
# active site / interdomain (Ser of HPFS, Cys of CGP, Glu of b5, C-terminal aromatic), linker
many([(57,191,.3),(57,216,.3),(57,218,.25),(56,218,.2),(191,218,.25),(67,218,.12),
      (96,115,.2),(96,119,.2),(100,189,.2),(100,214,.2),(101,214,.15),(100,92,.2),
      (101,110,.15),(99,215,.12),(58,218,.15),(56,191,.12),(189,218,.15),(54,118,.12)])

scored = sorted(((s * W[SEQ[i-1]] * W[SEQ[j-1]], i, j) for (i, j), s in raw.items() if s > 0),
                reverse=True)
# pad if needed with generic hydrophobic long-range pairs (lowest rank)
if len(scored) < N:
    have = {(i, j) for _, i, j in scored}; H = set("VILMFYW"); extra = []
    for i in range(1, L + 1):
        for j in range(i + 24, L + 1):
            if (i, j) not in have and SEQ[i-1] in H and SEQ[j-1] in H:
                extra.append((0.01 * W[SEQ[i-1]] * W[SEQ[j-1]] / (1 + abs(j - i) / 50.0), i, j))
    scored += sorted(extra, reverse=True)[:N - len(scored)]
scored = scored[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_7469ad_contacts.txt")
with open(out, "w") as f:
    for s, i, j in scored:
        f.write(f"{i} {j} {s:.4f}\n")
print(len(raw), "candidate pairs;", len(scored), "written to", out)
