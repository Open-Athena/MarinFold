#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_578de4 (sequence only).

Model: alpha+beta two-layer fold (microbial-RNase-like arrangement assumed):
  A 4-9, A' 11-15 (N-terminal hairpin), helix 21-37,
  meander sheet B 44-51, C 55-61, D 69-84 (bulge ~76/77), E 89-96, F 108-113, G 117-121.
Scores are heuristic ranks (mixture over strand registers), not probabilities.
"""
import os
from collections import defaultdict

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWRAIIW"
       "RVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
NPAIRS = 230
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.05, A=0.55, S=0.6, T=0.72, C=0.8, P=0.6, D=0.7, N=0.75, H=0.9, V=0.92)
size = lambda i: SIZE.get(aa(i), 1.0)
HYD = set("VILMFWYC")

S = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        S[(i, j)] += s

# ---- antiparallel strand pairings: (range1, range2, adjacency confidence, {i+j register: weight})
PAIRINGS = [
    ((44, 52), (54, 63), 0.92, {107: 0.75, 106: 0.10, 108: 0.15}),          # B-C hairpin (KGN turn)
    ((75, 85), (87, 97), 0.88, {173: 0.48, 171: 0.22, 172: 0.25}),          # D-E hairpin (DEN turn)
    ((106, 114), (115, 121), 0.80, {231: 0.42, 229: 0.25, 230: 0.30}),      # F-G hairpin (NPN turn)
    ((54, 63), (68, 78), 0.62, {131: 0.40, 129: 0.20, 133: 0.25, 135: 0.10}),  # C-D
    ((88, 97), (106, 114), 0.50, {203: 0.32, 201: 0.22, 205: 0.22, 202: 0.08, 204: 0.08}),  # E-F
    ((3, 9), (11, 17), 0.50, {20: 0.45, 21: 0.22, 19: 0.15}),               # A-A' hairpin
    ((1, 6), (116, 121), 0.42, {122: 0.6}),                                  # N-term - G (around C3-C119)
]
for (a0, a1), (b0, b1), conf, regs in PAIRINGS:
    for i in range(a0, a1 + 1):
        for j in range(b0, b1 + 1):
            t = i + j
            v = 0.0
            for s, w in regs.items():
                d = abs(t - s)
                v += w * (1.0 if d == 0 else 0.30 if d == 2 else 0.10 if d == 1 else 0.0)
            if v > 0:
                bonus = 1.12 if (aa(i) in HYD and aa(j) in HYD) else 1.0
                add(i, j, conf * v * size(i) * size(j) * bonus)

# ---- cysteine cluster: N/C-terminal disulfide and helix(CxxxC)-strand(CxC) pair of disulfides
for i, j, s in [(3, 119, 0.80), (22, 69, 0.74), (26, 71, 0.74), (22, 71, 0.66), (26, 69, 0.66)]:
    add(i, j, s)

# ---- helix (buried N-terminal half) and 41/42 packing on the B/C/D(N-term) part of the sheet
HELIX = [(25,73,.40),(29,73,.34),(22,73,.30),(26,73,.30),(25,71,.28),(25,69,.28),(29,69,.28),
         (29,71,.22),(22,60,.24),(26,60,.30),(25,60,.30),(29,60,.34),(29,58,.24),(26,58,.24),
         (25,58,.18),(29,45,.34),(33,45,.28),(37,45,.28),(29,49,.28),(33,49,.22),(26,49,.20),
         (25,49,.18),(29,47,.22),(33,47,.24),(26,45,.24),(30,47,.20),(29,56,.18),(25,56,.18),
         (29,75,.15),(25,75,.15),(33,41,.28),(29,41,.24),(29,42,.24),(33,42,.20),(30,41,.14),
         (36,42,.14),(22,58,.15),(37,47,.16),(41,62,.16),(42,62,.14),(41,64,.14),(37,49,.14),
         (26,62,.16),(22,62,.14),(34,47,.14),(21,69,.12),(18,71,.10),(42,60,.14),(41,60,.12)]
for i, j, s in HELIX: add(i, j, s)

# ---- N-terminal hairpin packing over the D(C-term)/E/F/G part of the sheet; loop I102
NT = [(6,120,.24),(6,112,.22),(8,110,.22),(6,110,.20),(8,112,.20),(8,93,.20),(8,108,.20),
      (12,108,.20),(12,95,.20),(14,78,.20),(14,95,.20),(12,93,.18),(14,80,.18),(12,80,.16),
      (6,117,.20),(8,91,.16),(6,91,.14),(14,108,.18),(12,78,.16),(8,120,.16),(6,93,.14),
      (4,119,.18),(3,117,.16),(3,120,.14),(3,112,.14),(5,119,.14),(14,93,.14),(8,95,.14),
      (102,108,.26),(95,102,.20),(93,102,.16),(97,108,.14),(80,108,.14),(78,108,.16),
      (78,110,.12),(80,110,.12),(73,95,.12),(56,78,.14),(58,78,.12),(73,93,.10),(49,73,.14),
      (51,73,.10),(49,75,.10),(47,71,.12),(45,69,.12),(48,57,.14),(57,76,.12),(48,74,.10),
      (59,85,.08),(79,85,.10),(74,85,.08),(82,107,.08),(17,104,.06),(10,107,.06),(19,30,.08)]
for i, j, s in NT: add(i, j, s)

# ---- weak generic filler: hydrophobic pairs between the two layers
layer1 = [6, 8, 12, 14, 25, 29, 37, 41, 42]
layer2 = [45, 49, 51, 56, 58, 60, 73, 75, 78, 80, 84, 89, 91, 93, 95, 108, 110, 112, 117, 120]
for i in layer1:
    for j in layer2:
        add(i, j, 0.03 * size(i) * size(j))

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
assert len(ranked) == NPAIRS
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_578de4_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s / top:.4f}\n")
print(L, len(ranked))
