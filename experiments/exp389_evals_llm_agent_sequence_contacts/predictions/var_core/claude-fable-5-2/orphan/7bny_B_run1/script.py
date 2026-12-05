#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_36765b (sequence only).
Scores are heuristic ranks, NOT calibrated probabilities.
Model: N-terminal antiparallel meander S1-S2-S3-S4-S4', amphipathic helix 71-82,
C-terminal hairpins S5-S6 and S7-S8; speculative S6-S7 and S1-S8 pairing (meander
closure) and a hydrophobic-face packing term for the tail of the list."""
import os
SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAVLRAE"
       "PHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ); N = 266
aa = lambda i: SEQ[i-1]
# side-chain size / contact propensity factor
F = dict(G=0.08, A=0.6, S=0.65, T=0.78, P=0.6, D=0.75, N=0.75, C=0.9,
         F=1.12, W=1.12, Y=1.1, L=1.1, I=1.1, M=1.08, V=1.05,
         K=0.95, R=1.0, E=0.95, Q=0.95, H=1.0)
# antiparallel strand pairings: (range a, range b, {i+j register: weight})
PAIRINGS = [
    ((11, 19), (24, 32), {43: 0.75}),                                  # S1-S2, turn NHRG
    ((24, 31), (33, 41), {64: 0.55, 63: 0.20, 66: 0.10}),              # S2-S3, turn HGQ
    ((38, 46), (48, 55), {93: 0.40, 95: 0.40}),                        # S3-S4, turn RSKT(K)
    ((49, 55), (58, 64), {113: 0.35}),                                 # S4-S4', NG type I' turn
    ((86, 96), (98, 106), {194: 0.30, 192: 0.15, 196: 0.12, 193: 0.12, 195: 0.08}),  # S5-S6
    ((114, 125), (128, 139), {252: 0.35, 253: 0.15, 250: 0.15, 251: 0.10, 255: 0.08}),  # S7-S8
    ((12, 19), (128, 136), {147: 0.10, 148: 0.10, 149: 0.10}),         # S1-S8 (speculative)
    ((98, 104), (114, 121), {218: 0.08, 219: 0.08, 220: 0.06}),        # S6-S7 (speculative)
]
DIAG = 0.35   # weight of diagonal neighbours (i, j+-2) relative to the direct pair
score = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6: return
    score[(i, j)] = score.get((i, j), 0.0) + s
for (a0, a1), (b0, b1), regs in PAIRINGS:
    for i in range(a0, a1 + 1):
        for j in range(b0, b1 + 1):
            s = 0.0
            for reg, w in regs.items():
                d = abs(i + j - reg)
                if d == 0: s += w
                elif d == 2: s += w * DIAG
            if s > 0:
                add(i, j, s * F[aa(i)] * F[aa(j)])
# hydrophobic face of the N-terminal sheet packing on C-terminal hydrophobics (tail filler)
NFACE = {13: 1.0, 15: 1.1, 17: 1.1, 19: 1.0, 24: 1.0, 28: 1.2, 34: 1.1, 42: 1.2, 44: 1.0, 51: 1.1, 53: 1.1,
         16: 0.6, 29: 0.7, 35: 0.7}
CHYD = {71: 0.9, 75: 1.0, 78: 0.9, 79: 1.0, 86: 0.8, 88: 1.0, 90: 1.0, 98: 0.9, 100: 1.0, 102: 1.0, 107: 0.8,
        115: 1.0, 117: 1.1, 118: 1.0, 120: 1.0, 121: 1.1, 128: 0.9, 129: 1.0, 132: 1.1, 133: 1.0, 134: 1.0}
for i, wi in NFACE.items():
    for j, wj in CHYD.items():
        add(i, j, 0.045 * wi * wj * F[aa(i)] * F[aa(j)])
# helix 71-82 hydrophobic face against S5/S7/S8 hydrophobics (tail filler)
for i in (71, 75, 78, 79):
    for j in (88, 90, 100, 102, 117, 118, 120, 121, 129, 132, 133):
        add(i, j, 0.04 * F[aa(i)] * F[aa(j)])
ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
mx = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        assert 1 <= i < j <= L and j - i >= 6
        fh.write(f"{i} {j} {s / mx:.4f}\n")
print(L, len(score), len(ranked))
