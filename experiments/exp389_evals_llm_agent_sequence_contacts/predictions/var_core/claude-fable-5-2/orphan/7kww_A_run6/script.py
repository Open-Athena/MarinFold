#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_542cc3 (sequence only).
Model: 5-stranded antiparallel meander (all tight hairpins) + C-terminal helix
packed on the hydrophobic face ("face A") of the sheet.
Scores are heuristic ranks, not probabilities."""
import math
seq = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(seq); N = 118
aa = lambda i: seq[i-1]
W = dict(G=0.0, A=0.62, S=0.6, T=0.7, P=0.55, C=0.9, D=0.78, N=0.75, H=0.85,
         K=0.88, R=0.92, E=0.88, Q=0.88, F=1.0, W=1.0, Y=1.0, L=1.0, I=1.0, M=1.0, V=0.95)
HYD = set("FWYLIMVA")
cand = {}
END = {4, 15, 36, 38, 45, 46, 52}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s *= math.sqrt(W[aa(i)] * W[aa(j)]) if W[aa(i)] * W[aa(j)] > 0 else 0
    if s <= 0: return
    if (aa(i) in "KR" and aa(j) in "KR") or (aa(i) in "DE" and aa(j) in "DE"): s *= 0.35  # like charges
    if i in END or j in END: s *= 0.7      # frayed strand ends / loop residues
    cand[(i, j)] = max(cand.get((i, j), 0), s)

# ---- antiparallel ladders: (sum of paired indices, lo range of first strand, base weight)
# b1(5-11)/b2(15-24): DG turn 13-14 -> T12:K15 ; b2/b3(27-37): NG turn 25-26 -> I24:V27
# b3/b4(40-44): main = QG turn 38-39 -> V37:F40 ; alternative = 5-res loop, I34:F40
# b4/b5(47-51): type-I turn 44-47 (Pro45) -> I43:N48
ladders = [  # (S, i_min, i_max, direct, diag)
    (27, 4, 11, 0.90, 0.50),
    (51, 15, 24, 0.90, 0.50),
    (77, 31, 37, 0.66, 0.36),   # main b3/b4 register
    (74, 29, 34, 0.36, 0.17),   # alternative b3/b4 register
    (91, 39, 44, 0.52, 0.28),
]
for S, lo, hi, d, g in ladders:
    for i in range(lo, hi + 1):
        j = S - i
        if not (1 <= j <= L): continue
        add(i, j, d * (1.08 if aa(i) in HYD and aa(j) in HYD else 1.0))
        for jj in (j - 2, j + 2):          # diagonal neighbours on the same face
            if not (1 <= jj <= L): continue
            across = S - jj                # residue directly opposite jj
            b = g
            # a Gly directly opposite leaves room -> the diagonal pair closes over it
            if aa(j) == 'G' or (1 <= across <= L and aa(across) == 'G'): b *= 1.45
            if aa(i) in HYD and aa(jj) in HYD: b *= 1.15
            add(i, jj, b)

# ---- sheet coordinates (strand index, position along strand) for face assignment
pos = {}
for r in range(4, 12):  pos[r] = (1, 27 - r)
for r in range(15, 25): pos[r] = (2, r)
for r in range(27, 38): pos[r] = (3, 51 - r)
for r in range(40, 45): pos[r] = (4, r - 26)
for r in range(47, 52): pos[r] = (5, 65 - r)
faceA = lambda r: (pos[r][1] % 2) == 0          # Y18,Y20,A22,I24 face
# next-nearest-strand contacts between big residues on the same face
for a in pos:
    for b in pos:
        if a < b and pos[b][0] - pos[a][0] == 2 and faceA(a) == faceA(b):
            dy = abs(pos[a][1] - pos[b][1])
            if dy <= 2 and aa(a) in "FYLIMV" and aa(b) in "FYLIMV":
                add(a, b, 0.24 if dy == 0 else 0.17)

# ---- C-terminal helix 53-62 lying diagonally across face A
hx = {54: (4.3, 14.5, 1.0), 57: (3.4, 18.5, 1.0), 58: (2.6, 18.0, 0.6),
      61: (2.3, 22.5, 1.0), 60: (3.2, 23.0, 0.7), 53: (4.9, 13.0, 0.5), 50: None}
for h, v in hx.items():
    if v is None: continue
    x, y, w = v
    for r in pos:
        if not faceA(r): continue
        dx = (pos[r][0] - x) * 4.8; dy = (pos[r][1] - y) * 3.3
        d = math.hypot(dx, dy)
        hb = 1.0 if aa(r) in "FYLIMV" else 0.55
        add(r, h, 0.50 * w * hb * math.exp(-(d / 6.5) ** 2))

# ---- low-confidence alternatives: barrel closure b5/b1 (parallel), helix on face B
for i, j, s in [(9, 47, .22), (9, 49, .20), (11, 49, .18), (5, 47, .12), (7, 47, .0),
                (8, 57, .14), (10, 57, .14), (23, 61, .14), (34, 54, .13), (43, 54, .0),
                (10, 54, .12), (8, 61, .12), (23, 57, .12), (51, 58, .0),
                (54, 61, .10), (53, 59, .0), (55, 62, .09), (55, 61, .06)]:
    add(i, j, s)

ranked = sorted(cand.items(), key=lambda kv: (-kv[1], kv[0]))
# filler if needed: remaining pairs of hydrophobic residues, very low score
if len(ranked) < N:
    extra = [((i, j), 0.01 * W[aa(i)] * W[aa(j)] / (1 + abs(j - i) / 30))
             for i in range(1, L + 1) for j in range(i + 6, L + 1)
             if (i, j) not in cand and W[aa(i)] * W[aa(j)] > 0]
    ranked += sorted(extra, key=lambda kv: (-kv[1], kv[0]))
ranked = ranked[:N]
mx = ranked[0][1]
with open(__file__.replace("_script.py", "_contacts.txt"), "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s / mx * 0.95:.4f}\n")
