#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_91ecfe (sequence only).
Assumed fold: PH-like beta sandwich + C-terminal helix.
 b1 6-12, b2 15-20, (b3 23-27, b4 ~32-36 weak), b5 49-55, b6 60-66, b7 72-76, helix 78-99.
Scores are heuristic ranks, not probabilities."""
import os
seq = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(seq); N = 215
size = dict(G=0.0, A=0.45, S=0.55, T=0.7, P=0.6, D=0.7, N=0.7, C=0.9, H=0.9,
            E=0.9, Q=0.9, K=0.9, R=0.95, V=1.0, I=1.05, L=1.05, M=1.05, F=1.1, Y=1.1, W=1.1)
S = {}
def add(i, j, s, scale=True):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    if scale: s *= min(size[seq[i-1]], 1.0) * min(size[seq[j-1]], 1.0) if s < 0.75 else 1.0
    if seq[i-1] == 'G' or seq[j-1] == 'G': return
    S[(i, j)] = max(S.get((i, j), 0), s)

def ladder(ra, rb, regs):
    """antiparallel ladder: regs = {i+j sum: weight}"""
    for i in range(ra[0], ra[1] + 1):
        for j in range(rb[0], rb[1] + 1):
            w = regs.get(i + j)
            if w: add(i, j, w * min(size[seq[i-1]], 1) * min(size[seq[j-1]], 1), scale=False)

# b1-b2 hairpin (turn S13-G14): register i+j=27, diagonals 25/29
ladder((5, 12), (15, 22), {27: 0.95, 25: 0.60, 29: 0.55, 26: 0.15, 28: 0.15})
# b5-b6 hairpin (turn S57-S58-G59): register 116 preferred, 115 alternative
ladder((48, 55), (60, 67), {116: 0.92, 114: 0.55, 118: 0.50, 115: 0.33, 117: 0.12})
# b6-b7: registers 137 / 139 (mutually diagonal), 138 = face-flipped alternative
ladder((60, 67), (72, 77), {137: 0.72, 139: 0.72, 138: 0.28, 135: 0.25, 141: 0.25})
# b7 with b1 (barrel/sandwich closure)
ladder((7, 12), (72, 76), {85: 0.42, 83: 0.42, 87: 0.36, 81: 0.30, 84: 0.15, 82: 0.18})
# b2-b3 (weak strand 23-27)
ladder((16, 20), (23, 27), {43: 0.30, 44: 0.30, 45: 0.18})
# b3-b4 weak hairpin, and loop aromatics against b5
for i, j, s in [(24, 35, .15), (23, 36, .15), (25, 36, .2), (25, 40, .15), (36, 49, .17), (40, 49, .2),
                (40, 51, .17), (36, 51, .15), (25, 50, .2), (25, 54, .2), (25, 49, .15), (36, 53, .12),
                (20, 36, .15), (25, 51, .14), (40, 53, .12), (36, 50, .13)]:
    add(i, j, s, scale=False)
# explicit top picks / hand tuning
hand = [
 (8, 19, .97), (54, 62, .95), (10, 17, .93), (52, 64, .92), (7, 20, .90), (51, 65, .88), (50, 66, .86),
 (53, 63, .85), (64, 75, .82), (9, 18, .80), (62, 75, .78), (64, 73, .77), (8, 17, .70), (10, 19, .66),
 (66, 73, .62), (63, 74, .60), (65, 74, .58), (9, 16, .58), (55, 61, .55), (49, 67, .50),
 (54, 64, .60), (50, 64, .60), (52, 62, .55), (52, 66, .50), (51, 63, .52), (49, 65, .52), (53, 65, .48),
 (53, 61, .40), (7, 18, .50), (9, 20, .50),
 # helix (78-99): F85 = PH 'Trp' position plugging the corner; I81 near b7
 (75, 81, .50), (8, 85, .50), (19, 85, .42), (62, 85, .42), (75, 85, .42), (54, 85, .36), (7, 85, .33),
 (64, 85, .30), (73, 85, .30), (20, 85, .30), (17, 85, .25), (50, 85, .22), (12, 85, .2),
 (73, 81, .32), (74, 81, .27), (62, 81, .22), (12, 81, .25), (10, 81, .2), (64, 81, .18),
 (8, 89, .36), (7, 89, .33), (20, 89, .30), (19, 89, .30), (54, 89, .26), (62, 89, .20), (5, 89, .2),
 (73, 83, .27), (75, 83, .25), (8, 83, .25), (10, 83, .2), (62, 83, .2), (54, 83, .2), (9, 82, .2), (74, 82, .15),
 (7, 90, .26), (54, 90, .24), (20, 90, .2), (8, 90, .2), (62, 90, .16),
 (20, 93, .24), (7, 93, .24), (19, 93, .2), (8, 93, .18), (54, 93, .16), (25, 93, .15),
 (54, 94, .2), (20, 94, .18), (7, 94, .16), (20, 97, .2), (25, 97, .18), (7, 97, .15), (54, 97, .13),
 (7, 86, .15), (5, 86, .1), (55, 82, .15), (61, 82, .15), (60, 79, .15), (61, 79, .15), (55, 79, .12),
 # sheet-sheet core (inner faces)
 (19, 64, .32), (19, 62, .32), (8, 62, .32), (17, 64, .32), (19, 50, .30), (19, 54, .32), (17, 75, .32),
 (8, 64, .26), (17, 50, .26), (17, 73, .25), (8, 54, .27), (19, 75, .25), (17, 66, .2), (12, 64, .25),
 (10, 64, .2), (12, 66, .2), (8, 50, .2), (17, 62, .22), (17, 54, .22), (17, 52, .2), (19, 52, .2),
 (8, 75, .44), (12, 75, .42), (10, 75, .44), (10, 73, .40), (12, 73, .40), (8, 73, .36), (7, 74, .30),
 (9, 74, .25), (11, 74, .2), (12, 63, .15), (12, 62, .18), (10, 62, .18), (50, 73, .2), (50, 75, .15),
 (54, 75, .2), (54, 73, .15), (50, 62, .25), (54, 66, .2),
 # C-terminal segment 101-108 (helix continuation or fold-back) - speculative
 (97, 104, .16), (93, 104, .1), (94, 103, .1), (90, 104, .1), (89, 107, .1), (97, 103, .1), (100, 107, .08),
]
for i, j, s in hand: add(i, j, s, scale=False)
S[(55, 61)] = 0.55   # Arg-Arg next to the turn: demote
S[(5, 20)] = 0.40; S[(5, 22)] = 0.15  # N-terminal tail likely frayed
# filler: weak generic score for hydrophobic pairs between assumed-buried positions
core = [7, 8, 10, 12, 17, 19, 20, 25, 36, 40, 49, 50, 51, 54, 62, 63, 64, 65, 73, 74, 75, 81, 83, 85, 89, 90, 93, 94, 97, 103, 104, 107]
for a in core:
    for b in core:
        if b - a >= 6 and (a, b) not in S:
            S[(a, b)] = 0.04 * size[seq[a-1]] * size[seq[b-1]] * (1.2 if b - a >= 24 else 1.0)
out = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(out) == N
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_91ecfe_contacts.txt"), "w") as f:
    for (i, j), s in out:
        assert i < j and j - i >= 6
        f.write(f"{i} {j} {s:.3f}\n")
print(len(out)); print("\n".join(f"{i}{seq[i-1]} {j}{seq[j-1]} {s:.3f}" for (i, j), s in out[:60]))
