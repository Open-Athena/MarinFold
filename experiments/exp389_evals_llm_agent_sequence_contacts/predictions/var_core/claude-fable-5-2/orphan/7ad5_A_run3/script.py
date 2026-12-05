#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_578de4 (sequence only).

Model (hand-built from sequence periodicity; scores are heuristic ranks, not probabilities):
  b1 5-14 | helix 17-37 | b2 41-51 | b3 55-62 | b4 68-84 | b5 88-96 | b6 108-113 | tail 114-121
  - CxxxC (22,26) on the helix + CxC (69,71) on b4 -> cysteine-stabilised helix/strand pair
  - C3-C119 ties N- and C-termini
  - antiparallel meander b2-b3-b4-b5(-b6); several registers per hairpin are mixed with weights
  - helix packs on the face holding C69/C71/W73 ("P" face); b1/b6 assumed to cover the other face
"""
import itertools, collections

seq = "HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK"
L = len(seq)
N_OUT = 230
aa = lambda i: seq[i - 1]

# side-chain "size / contact propensity" factor
size = dict(G=0.0, A=0.45, S=0.5, T=0.6, P=0.5, C=0.75, D=0.6, N=0.65, H=0.85, Q=0.85, E=0.85,
            K=0.85, R=0.9, V=0.92, I=1.0, L=1.0, M=1.0, F=1.0, Y=1.0, W=1.05)
HYD = set("VILMFYWC")

def pair_factor(i, j):
    a, b = aa(i), aa(j)
    f = size[a] * size[b]
    if a in HYD and b in HYD:
        f *= 1.15
    if (a in "KR" and b in "DE") or (a in "DE" and b in "KR"):
        f *= 1.15
    if (a in "KR" and b in "KR") or (a in "DE" and b in "DE"):
        f *= 0.6
    return f

sources = collections.defaultdict(list)   # (i,j) -> list of probabilities-like scores

def add(i, j, p):
    if i > j:
        i, j = j, i
    if j - i >= 6 and p > 0:
        sources[(i, j)].append(min(p, 0.95))

def antiparallel(irange, jrange, registers, direct=0.65, diag=0.25, off=0.03):
    """registers: {i+j sum: weight}. Direct cross-strand pairs share a face; (i, j+-2) are diagonals."""
    for i in range(irange[0], irange[1] + 1):
        for j in range(jrange[0], jrange[1] + 1):
            p = 0.0
            for s, w in registers.items():
                d = abs(i + j - s)
                if d == 0:
                    p += w * direct
                elif d == 2:
                    p += w * diag
                elif d in (1, 3, 4):
                    p += w * off
            add(i, j, p * pair_factor(i, j))

# ---- strand pairings (register mixtures) -------------------------------------------------
# b4-b5 hairpin, turn D85-E86-N87 (3:5 with N87 in alpha-L favoured -> 84:88, sum 172)
antiparallel((72, 85), (87, 98), {172: 0.40, 171: 0.22, 173: 0.20, 174: 0.12, 170: 0.06})
# b2-b3 hairpin, turn G53-N54 (type II' -> 52:55, sum 107) or 3:5 (sum 106)
antiparallel((41, 52), (54, 63), {107: 0.50, 106: 0.30, 108: 0.10, 105: 0.10})
# b3-b4 across the 63-68 loop
antiparallel((55, 63), (68, 79), {133: 0.35, 131: 0.30, 129: 0.10, 132: 0.10, 130: 0.08, 134: 0.07})
# b5-b6 (long 97-107 loop; register poorly defined)
antiparallel((88, 98), (106, 114), {203: 0.20, 205: 0.12, 201: 0.12, 202: 0.05, 204: 0.05})
# b1-b6 (antiparallel edge / second layer; consistent with C3-C119)
antiparallel((4, 14), (106, 116), {122: 0.12, 120: 0.10, 118: 0.08})
# b1-b2 alternative (cystatin-like N-terminal strand next to b2)
antiparallel((5, 14), (41, 52), {57: 0.08, 55: 0.05, 59: 0.05})

# ---- cysteine cluster and termini --------------------------------------------------------
manual = {
    (22, 69): 0.90, (26, 71): 0.89, (3, 119): 0.86, (22, 71): 0.70, (26, 69): 0.69,
    # N-/C-terminal segments around the 3-119 bridge
    (4, 118): 0.20, (2, 120): 0.14, (5, 117): 0.14, (1, 119): 0.12, (3, 118): 0.10, (4, 119): 0.10,
    (3, 120): 0.10, (3, 117): 0.10, (6, 117): 0.12, (1, 118): 0.10, (4, 120): 0.08, (6, 120): 0.08,
    (8, 117): 0.08, (4, 117): 0.08, (1, 121): 0.06, (2, 119): 0.08, (3, 121): 0.06,
    # helix buried face (C22, V25, C26, I29, T33, L37) on the P face of b4 / b3 / b2
    (29, 73): 0.34, (26, 73): 0.32, (22, 73): 0.27, (25, 73): 0.26, (29, 71): 0.27, (25, 69): 0.27,
    (29, 69): 0.24, (25, 71): 0.22, (25, 60): 0.22, (29, 60): 0.22, (26, 60): 0.15, (29, 62): 0.15,
    (25, 62): 0.14, (22, 62): 0.12, (26, 62): 0.12, (22, 60): 0.10, (29, 58): 0.12, (33, 73): 0.15,
    (33, 75): 0.12, (37, 77): 0.14, (33, 77): 0.10, (37, 81): 0.08, (30, 73): 0.12, (30, 69): 0.12,
    (33, 69): 0.10, (33, 62): 0.10, (33, 60): 0.10, (36, 77): 0.06, (37, 75): 0.08, (37, 73): 0.08,
    (37, 45): 0.20, (33, 45): 0.15, (29, 45): 0.16, (29, 42): 0.15, (33, 42): 0.12, (29, 41): 0.10,
    (25, 42): 0.10, (26, 42): 0.08, (37, 49): 0.10, (33, 49): 0.08, (29, 49): 0.10, (25, 45): 0.12,
    (33, 41): 0.08, (30, 42): 0.06, (36, 45): 0.07, (37, 56): 0.10, (33, 56): 0.08, (29, 56): 0.10,
    (25, 58): 0.08, (25, 95): 0.08, (29, 95): 0.08, (26, 95): 0.06, (25, 93): 0.06,
    (19, 71): 0.10, (18, 73): 0.08, (19, 73): 0.10, (23, 69): 0.10, (22, 68): 0.10, (26, 68): 0.08,
    (20, 69): 0.08, (21, 69): 0.06, (23, 71): 0.06, (26, 70): 0.06,
    # b1 end next to helix start
    (14, 25): 0.12, (14, 22): 0.10, (14, 29): 0.10, (12, 25): 0.08, (12, 29): 0.07, (14, 21): 0.06,
    (14, 20): 0.05, (12, 22): 0.06,
    # b2 N-terminus (I41, I42) against b3/b4 start
    (42, 69): 0.10, (42, 62): 0.10, (41, 62): 0.08, (42, 71): 0.07, (45, 71): 0.07, (45, 69): 0.08,
    (45, 73): 0.06, (49, 73): 0.06,
    # loop residue I102 / tail hydrophobics
    (93, 102): 0.08, (95, 102): 0.10, (102, 108): 0.10, (102, 110): 0.08, (91, 102): 0.06,
    (110, 117): 0.08, (112, 120): 0.06, (108, 117): 0.06, (112, 119): 0.06, (110, 119): 0.06,
    (14, 102): 0.06, (12, 102): 0.05,
}
for (i, j), p in manual.items():
    add(i, j, p)

# ---- second layer: b1 / b6 hydrophobics covering the Q face (I76 W78 V80 Y84 Y48 I57 [+b5]) ----
layer = [6, 8, 12, 14, 108, 110, 112]
qface = [76, 78, 80, 84, 48, 57]
b5hyd = [89, 91, 93, 95]
for i in layer:
    for j in qface:
        add(i, j, 0.075 * pair_factor(i, j))
    for j in b5hyd:
        add(i, j, 0.06 * pair_factor(i, j))
    for j in (77, 81):
        add(i, j, 0.035 * pair_factor(i, j))
# Q-face patch within the sheet-1 itself (Y48 / I57 with b4)
for (i, j), p in {(48, 76): 0.08, (48, 78): 0.08, (48, 57): 0.20, (57, 78): 0.10, (48, 74): 0.06}.items():
    add(i, j, p)

# ---- combine independent-ish sources: 1 - prod(1 - p) ----------------------------------------
final = {}
for k, ps in sources.items():
    q = 1.0
    for p in ps:
        q *= (1.0 - p)
    final[k] = 1.0 - q

ranked = sorted(final.items(), key=lambda kv: (-kv[1], kv[0]))
assert len(ranked) >= N_OUT, len(ranked)
with open("protein_578de4_contacts.txt", "w") as fh:
    for (i, j), s in ranked[:N_OUT]:
        assert 1 <= i < j <= L and j - i >= 6
        fh.write(f"{i} {j} {s:.4f}\n")
print(len(ranked), "candidates; wrote", N_OUT)
for (i, j), s in ranked[:40]:
    print(i, aa(i), j, aa(j), round(s, 3))
