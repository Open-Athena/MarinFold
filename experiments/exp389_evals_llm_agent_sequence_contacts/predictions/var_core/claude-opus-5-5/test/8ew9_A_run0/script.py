#!/usr/bin/env python3
"""Heuristic contact prediction for protein_116a9d from sequence only.
Secondary structure assigned by eye from hydrophobic periodicity / turn motifs;
hairpin registers chosen so that the hydrophobic (inward) faces of adjacent
strands pair. Scores are heuristic ranks, not probabilities."""
import os
from collections import defaultdict

seq = ("DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVSEVLDS"
       "KFLSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMDGTKKSVLKNPD"
       "SQSQDKDRLEAGFQELHDCFRSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHYLA"
       "AVDPPSPEARKEVIDALVSLS")
L = len(seq)
N = 471
aa = lambda i: seq[i - 1]

# residue propensity to form side-chain contacts
size = {'G': 0.05, 'A': 0.35, 'S': 0.35, 'T': 0.5, 'C': 0.7, 'P': 0.3, 'D': 0.55, 'N': 0.55,
        'V': 0.85, 'I': 1.0, 'L': 1.0, 'M': 0.95, 'F': 1.0, 'Y': 0.95, 'W': 1.0,
        'H': 0.75, 'K': 0.75, 'R': 0.85, 'E': 0.75, 'Q': 0.7}
hyd = set("VILMFYWC")
pos, neg = set("KR"), set("DE")


def pairf(i, j):
    a, b = aa(i), aa(j)
    f = size[a] * size[b]
    if a in hyd and b in hyd:
        f *= 1.35
    elif (a in pos and b in neg) or (a in neg and b in pos):
        f *= 1.25
    return f


S = defaultdict(float)


def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    S[(i, j)] = max(S[(i, j)], s)


# ---- antiparallel hairpins: (strandA, strandB, register sum i+j, weight)
hairpins = [
    ((32, 40), (43, 52), 83, 1.0),     # b1-b2  (turn G41-K42)
    ((44, 52), (56, 63), 109, 1.0),    # b2-b3  (turn K53-G56)
    ((56, 63), (66, 74), 129, 0.95),   # b3-b4  (turn E64-D65)
    ((176, 180), (183, 189), 364, 0.9),  # C-sheet hairpin
    ((183, 189), (193, 200), 382, 0.95),
    ((193, 200), (204, 212), 404, 0.95),
    ((134, 139), (143, 149), 283, 0.8),
    ((120, 126), (134, 140), 260, 0.5),  # less certain (long loop)
]
for (a0, a1), (b0, b1), s, w in hairpins:
    for i in range(a0, a1 + 1):
        j = s - i
        if b0 <= j <= b1:
            add(i, j, w * (0.55 + 0.45 * pairf(i, j)))
            # diagonal neighbours (i, j+-2) weaker
            for d in (-2, 2):
                if b0 <= j + d <= b1:
                    add(i, j + d, 0.35 * w * pairf(i, j + d))

# ---- parallel b-a-b guess: strand 144-148 // strand 177-180
for i in range(144, 149):
    add(i, i + 32, 0.35 * (0.5 + 0.5 * pairf(i, i + 32)))

# ---- antiparallel C-terminal helix hairpin 215-229 / 234-247
for i in range(214, 231):
    for j in range(233, 249):
        d = abs(i + j - 465)
        if d <= 4 and aa(i) in hyd | set("AK") and aa(j) in hyd | set("AKE"):
            add(i, j, (0.85 - 0.12 * d) * pairf(i, j) ** 0.5)

# ---- helix-on-sheet packing (low weight, hydrophobic face vs inward strand face)
inwardN = [33, 35, 37, 39, 44, 46, 48, 50, 52, 57, 59, 61, 68, 70, 72]
helixN = [78, 81, 82, 85, 77]
inwardC = [121, 123, 135, 137, 139, 146, 147, 177, 178, 184, 186, 188, 194, 196, 198, 206, 208, 207, 209]
helix1 = [160, 164, 167, 171, 174, 170]
helix2 = [216, 217, 220, 221, 222, 224, 225, 226, 229]
helix3 = [240, 241, 244, 245, 247]
for h in helixN:
    for s in inwardN:
        # helix follows b4: favour b3/b4 contacts
        w = 0.45 if s >= 57 else 0.33
        add(h, s, w * pairf(h, s))
for hl, wt in ((helix1, 0.3), (helix2, 0.36), (helix3, 0.3)):
    for h in hl:
        for s in inwardC:
            add(h, s, wt * pairf(h, s))
# helix1 vs helix2/3 packing
for h in helix1:
    for g in helix2 + helix3:
        add(h, g, 0.25 * pairf(h, g))
# short helices 98-104 / 110-118 against C-sheet / helix2
for h in [99, 103, 111, 112, 113, 116, 117]:
    for s in inwardC + helix2:
        add(h, s, 0.2 * pairf(h, s))
# N-terminal W31/F33 region against N-sheet/helix
for h in [31, 26]:
    for s in inwardN + helixN:
        add(h, s, 0.18 * pairf(h, s))

ranked = sorted(S.items(), key=lambda x: -x[1])[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_116a9d_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked), "pairs written")
