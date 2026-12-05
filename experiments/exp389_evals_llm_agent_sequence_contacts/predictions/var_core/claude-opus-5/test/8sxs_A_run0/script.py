#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_417273 (126 aa), from sequence only.

Recognition: the segment W26-I27-L28-P29 ... R47-E48-A49-R50-E51-E52-G53-G54-F55
matches the NUDIX box  G-x5-E-x7-R-E-U-x-E-E-x-G-U  (cf. MutT 'RELQEEVGI',
NUDT3/DIPP 'REVYEEAGV').  The protein is therefore modelled as a NUDIX
hydrolase domain (alpha/beta/alpha sandwich, strongly curved mixed beta-sheet,
Nudix loop-helix on one face, C-terminal helix on the other).

Assumed secondary structure (from hydrophobic periodicity + Nudix template):
  b1  4-10   RCGVVPF
  b2  13-19  TSEVWMV
  b3  25-29  GWILP
  b4  33-37  LDVQD
  a1  44-57  CVRREAREEGGFTL   (Nudix helix; E48/E51/E52 -> metal site)
  b5  59-63  PVEYL
  b6  68-73  DIVWYK
  b7  76-80  VTHKS
  (long surface loop 81-94)
  b8  95-99  HFTIS
  b9  104-108 YLTGY
  a2  112-124 KKDAMLEALNAATR

Assumed sheet adjacency (single curved sheet / half barrel):
  b4 - b3 - b2 - b1 - b9 - b8 - b7 - b6 - b5   (+ weak b4/b5 closure)
Face A (V8,W17,V19,W26,L28,F96,I98,Y104,Y108 ...) is capped by helix a2.
Face B / concave core (V7,V16,M18,I27,L33,V35,V60,Y62,I69,W71,L105) is capped
by the Nudix helix a1 and by the curvature of the sheet.

Scores below are heuristic confidence ranks, NOT calibrated probabilities.
"""

SEQ = ("GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEY"
       "LGTFGDIVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS")
L = len(SEQ)
assert L == 126, L
NPRED = 239

W = {}


def add(i, j, w):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if W.get((i, j), 0.0) < w:
        W[(i, j)] = w


def ladder(r1, r2, C, w, anti=True, d=None):
    """antiparallel: pairs (i, C-i); parallel: pairs (i, i+d)."""
    for i in range(r1[0], r1[1] + 1):
        j = (C - i) if anti else (i + d)
        if r2[0] <= j <= r2[1]:
            add(i, j, w)


b1, b2, b3, b4 = (4, 10), (13, 19), (25, 29), (33, 37)
b5, b6, b7 = (59, 63), (68, 73), (76, 80)
b8, b9 = (95, 99), (104, 108)

# ---------------- beta ladders (adjacent strands) ----------------
# b1 x b2 hairpin -- main register C=23, alternatives +/-1
for i, (C, w) in enumerate([(23, 0.80), (22, 0.42), (24, 0.34)]):
    ladder(b1, b2, C, w)
add(7, 16, 0.84); add(5, 18, 0.82); add(6, 17, 0.78); add(8, 15, 0.72)

# b2 x b3 hairpin -- C=45
for C, w in [(45, 0.80), (46, 0.44), (44, 0.36)]:
    ladder(b2, b3, C, w)
add(17, 28, 0.90); add(18, 27, 0.88); add(19, 26, 0.86); add(16, 29, 0.62)

# b3 x b4 (across the Gly-rich loop K30-G31-G32)
for C, w in [(62, 0.46), (63, 0.38), (61, 0.30)]:
    ladder(b3, b4, C, w)
add(27, 35, 0.55); add(28, 34, 0.46); add(26, 36, 0.42)

# b5 x b6 hairpin -- C=131
for C, w in [(131, 0.80), (132, 0.50), (130, 0.36)]:
    ladder(b5, b6, C, w)
add(62, 69, 0.89); add(60, 71, 0.86); add(61, 70, 0.74); add(63, 68, 0.72)
add(59, 72, 0.58)

# b6 x b7 hairpin -- C=149
for C, w in [(149, 0.70), (148, 0.44), (150, 0.40)]:
    ladder(b6, b7, C, w)
add(71, 78, 0.79); add(70, 79, 0.75); add(69, 80, 0.70)

# b7 x b8 (across the long 81-94 loop) -- C=175 (parity fixed by face analysis)
for C, w in [(175, 0.48), (177, 0.30), (173, 0.24)]:
    ladder(b7, b8, C, w)
add(77, 98, 0.52); add(79, 96, 0.50); add(76, 99, 0.44)

# b8 x b9 hairpin -- C=204 / 203 both kept high (register ambiguous)
for C, w in [(204, 0.62), (203, 0.58), (205, 0.32)]:
    ladder(b8, b9, C, w)
add(96, 108, 0.74); add(98, 105, 0.66); add(98, 106, 0.62); add(99, 105, 0.56)
add(95, 108, 0.52); add(96, 107, 0.50)

# b9 x b1 (antiparallel, C=112)
for C, w in [(112, 0.44), (113, 0.30), (111, 0.24)]:
    ladder(b1, b9, C, w)
ladder(b1, b9, None, 0.26, anti=False, d=100)
add(8, 104, 0.56); add(7, 105, 0.54); add(6, 106, 0.40); add(5, 107, 0.38)
add(4, 108, 0.36)

# weak b4 x b5 closure (beta-alpha-beta, parallel d=27)
for d, w in [(27, 0.30), (26, 0.20), (28, 0.20)]:
    ladder(b4, b5, None, w, anti=False, d=d)
add(35, 62, 0.34); add(33, 60, 0.30)

# ---------------- Nudix helix a1 packing on the concave face ----------------
a1_pack = [
    (41, 33, 0.48), (41, 35, 0.44), (41, 27, 0.40), (41, 71, 0.26),
    (41, 62, 0.24), (41, 69, 0.24), (44, 35, 0.30), (44, 33, 0.28),
    (45, 35, 0.47), (45, 33, 0.42), (45, 27, 0.32), (45, 62, 0.26),
    (45, 60, 0.24), (49, 27, 0.30), (49, 62, 0.30), (49, 60, 0.24),
    (49, 35, 0.24), (52, 69, 0.20), (53, 62, 0.20),
    (55, 62, 0.46), (55, 69, 0.42), (55, 71, 0.36), (55, 66, 0.30),
    (55, 63, 0.28), (56, 62, 0.30), (56, 66, 0.24), (57, 69, 0.30),
    (57, 71, 0.26), (57, 66, 0.24), (48, 27, 0.18), (46, 35, 0.18),
]
for i, j, w in a1_pack:
    add(i, j, w)

# ---------------- C-terminal helix a2 packing on face A ----------------
a2_pack = [
    (115, 104, 0.48), (115, 108, 0.46), (116, 108, 0.42), (116, 104, 0.36),
    (114, 108, 0.32), (114, 104, 0.26), (119, 104, 0.26),
    (116, 17, 0.42), (119, 17, 0.44), (119, 19, 0.42), (118, 19, 0.32),
    (118, 17, 0.32), (116, 19, 0.32), (115, 19, 0.26), (115, 96, 0.36),
    (116, 96, 0.30), (115, 98, 0.30), (119, 8, 0.32), (122, 8, 0.26),
    (118, 8, 0.26), (119, 26, 0.26), (122, 19, 0.22), (112, 104, 0.22),
    (123, 15, 0.14), (112, 108, 0.20), (120, 17, 0.18), (122, 26, 0.18),
]
for i, j, w in a2_pack:
    add(i, j, w)

# ---------------- active site / Nudix box / Gly-rich loop ----------------
site = [
    (42, 48, 0.40), (42, 51, 0.30), (42, 52, 0.26), (41, 48, 0.22),
    (30, 52, 0.26), (30, 51, 0.24), (36, 48, 0.18), (40, 47, 0.20),
    (34, 41, 0.20), (37, 48, 0.16), (30, 41, 0.18), (26, 41, 0.20),
]
for i, j, w in site:
    add(i, j, w)

# ---------------- long 81-94 loop / misc surface ----------------
misc = [
    (87, 96, 0.26), (87, 98, 0.22), (76, 87, 0.24), (78, 87, 0.20),
    (89, 96, 0.18), (84, 88, 0.18), (81, 88, 0.18), (90, 100, 0.18),
    (94, 100, 0.16), (88, 100, 0.14), (73, 79, 0.16), (22, 30, 0.14),
    (15, 22, 0.12), (18, 33, 0.18), (16, 35, 0.14), (105, 62, 0.14),
    (10, 105, 0.20), (10, 17, 0.18), (10, 104, 0.16), (3, 109, 0.16),
    (9, 103, 0.14), (110, 117, 0.12), (100, 113, 0.12),
]
for i, j, w in misc:
    add(i, j, w)

# ---------------- heuristic background (hydrophobic burial x separation) ----
HYD = {'W': 1.0, 'F': 1.0, 'Y': 0.9, 'L': 0.9, 'I': 0.9, 'M': 0.85, 'V': 0.8,
       'C': 0.7, 'K': 0.5, 'R': 0.5, 'E': 0.45, 'Q': 0.4, 'H': 0.6, 'T': 0.35,
       'N': 0.35, 'D': 0.35, 'S': 0.25, 'A': 0.3, 'P': 0.3, 'G': 0.02}
SSE = set()
for a, b in [b1, b2, b3, b4, (44, 57), b5, b6, b7, b8, b9, (112, 124)]:
    SSE.update(range(a, b + 1))

for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        h = HYD[SEQ[i - 1]] * HYD[SEQ[j - 1]]
        sep = 1.0 if (j - i) >= 24 else 0.65
        s = 0.075 * h * sep
        if i in SSE and j in SSE:
            s *= 1.3
        if W.get((i, j), 0.0) < s:
            W[(i, j)] = s

ranked = sorted(W.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:NPRED]

import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_417273_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))
print("wrote", out, len(ranked))
