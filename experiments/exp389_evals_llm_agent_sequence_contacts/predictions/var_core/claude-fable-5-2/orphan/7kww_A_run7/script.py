#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_542cc3 (sequence only).

Model: SH3-like small barrel = two 3-stranded antiparallel sheets packed face to
face (orthogonally), sharing a long kinked strand, plus a C-terminal helix on the
outer face of sheet I.
  b1 5-11, b2 16-24, b3N 27-32 | b3C 33-37, b4 40-44, b5 47-51 | helix 53-61
Hairpin registers (i+j = const): b1/b2 27 (DG turn), b2/b3 51 (NG turn),
b3C/b4 76 (VQG 3:5 turn), b4/b5 91 (PS turn).
Scores are heuristic ranks, not probabilities.
"""
import math, os

seq = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(seq); N = 118
size = dict(G=0.0, A=0.5, S=0.5, T=0.6, P=0.45, D=0.6, N=0.65, C=0.8, H=0.8,
            E=0.8, Q=0.8, K=0.8, R=0.9, V=0.85, I=1.0, L=1.0, M=1.0, F=1.05,
            Y=1.05, W=1.1)
def w(i, j): return math.sqrt(size[seq[i-1]] * size[seq[j-1]])

S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or s <= 0: return
    S[(i, j)] = max(S.get((i, j), 0), s)

# ---- 1. beta ladders: direct cross-strand pairs and diagonals -------------
# (sum, residues of first strand, confidence in register, in-facing parity)
ladders = [(27, range(3, 13), 0.95), (51, range(18, 25), 1.00),
           (76, range(32, 37), 0.80), (91, range(40, 45), 0.85)]
core_face = {5,7,9,11, 16,18,20,22,24, 27,29,31, 34,36, 40,42,44, 47,49,51}
for tot, rng, conf in ladders:
    for i in rng:
        j = tot - i
        if not (1 <= j <= L): continue
        f = 1.0 if i in core_face else 0.85      # core-face pairs a bit safer
        add(i, j, 0.95 * conf * f * w(i, j))
        for d in (-2, 2):                        # diagonal neighbours
            if 1 <= j + d <= L and j + d - i >= 3:
                add(i, j + d, 0.60 * conf * f * w(i, j + d))
# alternative b3C/b4 register (2:2 QG turn, sum 77) kept as a low-rank hedge
for i in range(33, 37):
    add(i, 77 - i, 0.40 * w(i, 77 - i))

# ---- 2. sheet-on-sheet packing (lattice model, in-plane coords in Angstrom) --
sheetI = {}
for r in (27, 29, 31): sheetI[r] = ((r - 32) * 3.3, 0.0)
for r in (16, 18, 20, 22, 24): sheetI[r] = ((19 - r) * 3.3, 4.8)
for r in (3, 5, 7, 9, 11): sheetI[r] = ((r - 8) * 3.3, 9.6)
sheetII = {}
for r in (34, 36): sheetII[r] = (-1.0, (r - 33) * 3.3 - 0.3)
for r in (40, 42, 44): sheetII[r] = (-5.8, (43 - r) * 3.3 - 0.3)
for r in (47, 49, 51): sheetII[r] = (-10.6, (r - 48) * 3.3 - 0.3)
for a, (xa, ya) in sheetI.items():
    for b, (xb, yb) in sheetII.items():
        d2 = (xa - xb) ** 2 + (ya - yb) ** 2
        add(a, b, 0.80 * math.exp(-d2 / (2 * 4.5 ** 2)) * w(a, b))
# Phe40 is modelled sitting over the Gly7 hole next to Val5/Leu9/Tyr20
for a, s in ((5, 0.62), (9, 0.60), (20, 0.58)): add(a, 40, s)

# ---- 3. C-terminal helix under the outer face of sheet I (F8, F10, F23) ----
outerI = {6: (-6.6, 9.6), 8: (0, 9.6), 10: (6.6, 9.6), 12: (13.2, 9.6),
          17: (6.6, 4.8), 21: (-6.6, 4.8), 23: (-13.2, 4.8), 28: (-13.2, 0),
          2: (-19.8, 9.6)}
helix = {54: (-9.0, 7.5), 57: (-4.5, 7.5), 58: (-3.0, 6.0), 61: (1.5, 7.5),
         60: (0.0, 9.5), 53: (-10.5, 10.0)}
for a, (xa, ya) in outerI.items():
    for b, (xb, yb) in helix.items():
        d2 = (xa - xb) ** 2 + (ya - yb) ** 2
        add(a, b, 0.50 * math.exp(-d2 / (2 * 5.0 ** 2)) * w(a, b))
# alternative helix site: outer face of sheet II (I43) ; helix/b5 local packing
for a, b, s in ((43, 54, .22), (43, 57, .22), (47, 54, .25), (49, 57, .2),
                (51, 57, .22), (50, 57, .12), (2, 23, .25), (48, 54, .12),
                (51, 58, .15), (43, 58, .12), (54, 61, .12), (2, 54, .15)):
    add(a, b, s)

# ---- 3b. manual re-weighting of uncertain pairs --------------------------
for k, f in {(18, 33): 0.70, (20, 33): 0.70, (5, 51): 0.60, (3, 24): 0.75,
             (22, 51): 0.60, (3, 51): 0.5, (3, 49): 0.5, (3, 40): 0.5}.items():
    if k in S: S[k] *= f
for k, f in {(21, 28): 1.15, (22, 29): 1.15, (6, 21): 1.1, (9, 20): 1.1}.items():
    if k in S: S[k] *= f

# ---- 4. generic fallback so that N lines always exist ---------------------
hyd = set("FILVMYW")
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in S:
            h = (seq[i-1] in hyd) + (seq[j-1] in hyd)
            S[(i, j)] = 0.02 * w(i, j) * (1 + h) / 3

ranked = sorted(S.items(), key=lambda kv: -kv[1])[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_542cc3_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.3f}\n")
print(len(ranked), "pairs written to", out)
