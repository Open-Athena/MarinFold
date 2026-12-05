#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_36765b (sequence only).
Model: all-beta, ten strands forming sequential antiparallel hairpins (meander).
Scores are heuristic ranks, not probabilities."""
import os
seq = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQ"
       "AVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(seq); N = 266
size = dict(G=0.0, A=0.5, S=0.55, T=0.65, P=0.45, D=0.7, N=0.7, C=0.8, H=0.9, Q=0.9,
            E=0.9, K=0.9, R=0.95, V=0.9, L=1.0, I=1.0, M=1.0, F=1.0, W=1.0, Y=1.0)
sz = lambda i: size[seq[i-1]]

# (range strand a, range strand b, {i+j register: weight}, confidence that the pairing exists)
pairings = [
    ((11, 19), (24, 32), {43: .6, 45: .3, 41: .1}, 1.00),                    # S1-S2 hairpin, turn NHRG
    ((24, 31), (33, 41), {64: .4, 63: .35, 66: .15, 65: .1}, 0.75),         # S2-S3, turn HG(Q)
    ((38, 46), (49, 56), {95: .7, 93: .15, 97: .15}, 0.95),                 # S4-S5, turn SKTK
    ((70, 82), (85, 96), {167: .7, 165: .15, 169: .15}, 0.90),              # S6-S7, turn EPHR
    ((86, 95), (98, 109), {193: .3, 195: .35, 197: .35}, 0.55),             # S7-S8, loop RPFRLP
    ((98, 108), (113, 125), {222: .35, 223: .25, 221: .15, 224: .15, 220: .1}, 0.85),  # S8-S9, turn TCEEN
    ((113, 125), (128, 138), {253: .5, 251: .4, 255: .05, 249: .05}, 0.95), # S9-S10, turn (HY)AG
    ((11, 19), (128, 138), {147: .4, 145: .3, 149: .3}, 0.25),              # S1-S10 barrel closure (speculative)
    ((49, 55), (71, 80), {128: .4, 126: .3, 130: .3}, 0.20),                # S5-S6 closure (speculative)
]
DIAG = 0.33
score = {}
for (a0, a1), (b0, b1), regs, conf in pairings:
    for i in range(a0, a1 + 1):
        for j in range(b0, b1 + 1):
            if j - i < 6: continue
            p = 0.0
            for s, w in regs.items():
                d = abs(i + j - s)
                if d == 0: p += w
                elif d == 2: p += w * DIAG
            if p == 0: continue
            decay = max(0.65, 1.0 - 0.015 * (j - i))      # pairs far from the turn are less certain
            v = conf * p * decay * (sz(i) * sz(j)) ** 0.75
            score[(i, j)] = score.get((i, j), 0) + v

# low-rank filler: buried ("a") faces of the two half-sheets packing on each other
faceA = [13, 15, 17, 19, 24, 26, 28, 34, 36, 38, 40, 42, 44, 51, 53]
faceB = [71, 75, 77, 79, 86, 88, 90, 92, 103, 107, 115, 117, 119, 121, 125, 128, 132, 134]
for i in faceA:
    for j in faceB:
        score[(i, j)] = score.get((i, j), 0) + 0.03 * sz(i) * sz(j)
# N-terminal segment / long loop hydrophobics covering the second face of S8-S10
for i in (4, 6, 10, 59, 62, 68):
    for j in (98, 100, 102, 114, 118, 120, 129, 133, 137):
        if j - i >= 6:
            score[(i, j)] = score.get((i, j), 0) + 0.02 * sz(i) * sz(j)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
ranked = [(p, v) for p, v in ranked if v > 0 and p[1] - p[0] >= 6][:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as f:
    for (i, j), v in ranked:
        f.write(f"{i} {j} {v:.4f}\n")
print(L, len(ranked)); print(ranked[:30])
