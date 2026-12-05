#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_36765b from sequence only.

Model: all-beta up-and-down meander (barrel / orthogonal sandwich-like) built from
beta-hairpins whose turns are read off the sequence (NHRG, HG, SKT, NG, EP, RP, AG).
For every pair of neighbouring strands a set of candidate registers (i + j = const)
is given a heuristic weight; the register that puts the alternating hydrophobic
residues of both strands on the same sheet face gets the highest weight.
Scores are heuristic ranks, NOT calibrated probabilities.
"""
import os

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ)
N_PAIRS = 266
aa = lambda i: SEQ[i - 1]

# propensity of a residue to make a side-chain contact
SIZE = dict(G=0.05, A=0.5, S=0.55, T=0.6, P=0.5, D=0.6, N=0.6, C=0.8, H=0.85)
HYD = set("FWYLIMVC")
POS, NEG = set("KR"), set("DE")

def resfac(a, b):
    f = SIZE.get(a, 1.0) * SIZE.get(b, 1.0)
    if a in HYD and b in HYD:
        f *= 1.15
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.10
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.60
    return f

# (name, strand1 range, strand2 range, {register sum: weight})
LADDERS = [
    # confident local hairpins
    ("B-C", (12, 19), (24, 31), {43: 1.00, 44: 0.40, 45: 0.30, 41: 0.25, 42: 0.10}),
    ("C-D", (24, 30), (34, 40), {64: 0.90, 63: 0.45, 62: 0.25, 66: 0.30, 65: 0.15}),
    ("D-E", (38, 45), (48, 55), {93: 0.90, 94: 0.35, 95: 0.30, 91: 0.25, 92: 0.15}),
    ("G-H", (71, 81), (84, 95), {165: 1.00, 166: 0.35, 167: 0.30, 163: 0.30, 164: 0.15}),
    # less certain hairpins
    ("K-M", (114, 125), (128, 139), {253: 0.70, 251: 0.35, 255: 0.30, 254: 0.20, 252: 0.20}),
    ("K-L", (115, 121), (124, 130), {245: 0.30, 246: 0.20}),
    ("E-F", (50, 55), (58, 63), {113: 0.50, 115: 0.20, 114: 0.15, 111: 0.15}),
    ("H-I", (88, 95), (98, 105), {192: 0.30, 193: 0.25, 194: 0.30, 195: 0.30}),
    # long-range guesses: meander continuation and barrel closure
    ("F-G", (58, 62), (71, 77), {133: 0.25, 135: 0.20}),
    ("H-K", (85, 94), (114, 123), {207: 0.12, 208: 0.12, 209: 0.12}),
    ("B-M", (12, 19), (128, 137), {147: 0.15, 149: 0.15, 148: 0.10, 150: 0.10}),
    ("E-G", (49, 55), (71, 79), {126: 0.08, 128: 0.08}),
]

scores = {}
for name, (a0, a1), (b0, b1), regs in LADDERS:
    for s, w in regs.items():
        for i in range(a0, a1 + 1):
            j = s - i
            if j < b0 or j > b1 or j - i < 6:
                continue
            # fraying: pairs far from the turn / strand centre are less certain
            k = (j - i - 6) / 2.0 if j - i < 30 else abs(i - (a0 + a1) / 2.0)
            decay = max(0.6, 1.0 - 0.035 * k)
            sc = w * decay * resfac(aa(i), aa(j))
            scores[(i, j)] = max(scores.get((i, j), 0.0), sc)

# a few extra specific guesses (surface polar pairs, helix 102-112 packing)
EXTRA = {(14, 31): 0.20, (27, 37): 0.95, (18, 25): 0.80, (98, 107): 0.15,
         (100, 107): 0.15, (103, 110): 0.10, (107, 114): 0.12, (6, 15): 0.08,
         (4, 13): 0.08, (10, 17): 0.08}
for p, sc in EXTRA.items():
    scores[p] = max(scores.get(p, 0.0), sc)

# weak generic filler so the list always reaches N_PAIRS
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in scores and aa(i) in HYD and aa(j) in HYD:
            scores[(i, j)] = 0.01 / (1 + abs((j - i) - 30) / 30.0)

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:N_PAIRS]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), sc in ranked:
        assert i < j and j - i >= 6
        fh.write(f"{i} {j} {min(0.99, sc / top * 0.9):.4f}\n")
print(len(ranked), "pairs written to", out)
