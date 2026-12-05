#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_36765b (sequence only).

Model: divergent PARP-like ADP-ribosyltransferase (ART) fold, recalled from memory
(no database / tool lookup).  Sheet I (mixed): b4-b5-b2-b1 (b1 || b2);
sheet II: b3-b6, joined to sheet I through the b3-b4 and b5-b6 hairpin corners.
Scores are heuristic ranks, NOT calibrated probabilities.
"""
import math, os

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNP"
       "WKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ)
NPAIRS = 266
aa = lambda i: SEQ[i - 1]

# crude side-chain "contact-forming" weight per residue type
W = dict(G=0.12, A=0.55, S=0.6, T=0.72, P=0.5, D=0.72, N=0.7, C=0.9, H=0.92, Q=0.85,
         E=0.85, K=0.85, R=0.9, V=0.95, I=1.0, L=1.0, M=1.0, F=1.05, Y=1.05, W=1.05)
HYD = set("VILMFYWC")
POS, NEG = set("KR"), set("DE")

def pairfac(i, j):
    a, b = aa(i), aa(j)
    f = math.sqrt(W[a] * W[b])
    if a in HYD and b in HYD:
        f *= 1.10
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.15
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.6
    return f

scores = {}
def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    # noisy-or combination of independent evidence
    scores[(i, j)] = 1 - (1 - scores.get((i, j), 0.0)) * (1 - min(s, 0.95))

def anti(ri, rj, regs, taper=0.0, turn_sum_gap=None):
    """antiparallel ladder: pairs with i+j == S; regs = {S: weight}"""
    for i in range(ri[0], ri[1] + 1):
        for j in range(rj[0], rj[1] + 1):
            w = regs.get(i + j)
            if not w:
                continue
            k = (j - i) / 2.0
            k0 = (turn_sum_gap or 0) / 2.0
            t = max(0.5, 1 - taper * max(0.0, k - k0))
            add(i, j, w * t * pairfac(i, j))

def par(ri, rj, regs):
    for i in range(ri[0], ri[1] + 1):
        for j in range(rj[0], rj[1] + 1):
            w = regs.get(j - i)
            if w:
                add(i, j, w * pairfac(i, j))

# ---- secondary structure (1-based) -------------------------------------
# N-term ext 4-9 | b1 12-19 | a1 23-30 | S3 33-38 | S4 40-46 (D-loop equivalent)
# b2 50-55 | a2/loop 58-66 | b3 71-80 | b4 85-93 | S8 98-103 | helix 104-112
# b5 114-122 | b6 128-137

# A. b3-b4 hairpin (turn A81-H84), register i+j=165 (hydrophobic face L79/A77/Y75 + V86/M88/V90)
anti((71, 80), (85, 94), {165: 0.86, 163: 0.36, 167: 0.36, 164: 0.20, 166: 0.20}, taper=0.06, turn_sum_gap=5)
# B. b5-b6 hairpin / corner (loop T123-G127), even registers preferred
anti((114, 123), (127, 137), {250: 0.62, 252: 0.50, 248: 0.22, 254: 0.18,
                               249: 0.24, 251: 0.24, 253: 0.12}, taper=0.08, turn_sum_gap=6)
# C. b1 || b2 parallel (beta-alpha-beta crossover), core face L13/I15/L17/F19 with I51/F53
par((13, 19), (50, 55), {36: 0.62, 34: 0.40, 38: 0.40, 35: 0.10, 37: 0.10})
# D. b2-b5 antiparallel
anti((49, 55), (114, 122), {170: 0.50, 172: 0.45, 168: 0.28, 174: 0.18, 169: 0.20, 171: 0.20, 173: 0.10})
# E. b4-b5 antiparallel
anti((85, 93), (114, 122), {207: 0.47, 205: 0.30, 209: 0.30, 206: 0.20, 208: 0.20})
# F. b3-b6 antiparallel (sheet II)
anti((71, 80), (128, 137), {208: 0.34, 206: 0.18, 210: 0.18, 207: 0.14, 209: 0.14})
# G. S8 on free edge of b4
anti((86, 93), (98, 103), {192: 0.28, 190: 0.25, 191: 0.12})
# H. N-terminal extension on free edge of b1
anti((3, 9), (12, 19), {23: 0.22, 21: 0.20})
# I. D-loop equivalent folding back on b2
anti((40, 46), (50, 55), {95: 0.30, 97: 0.18, 96: 0.12})
# J. S3/S4 mini-hairpin alternative
anti((33, 38), (41, 46), {78: 0.18})

# ---- manual tertiary guesses -------------------------------------------
manual = {
    # helix a1 (L24, I28, F29) packing on the non-core face of b1/b2 (H14, L16, Q18, L54)
    (16, 28): 0.42, (16, 24): 0.30, (14, 28): 0.22, (16, 29): 0.25, (28, 54): 0.30,
    (24, 54): 0.22, (29, 54): 0.20, (14, 29): 0.18, (18, 28): 0.18, (18, 24): 0.15,
    (28, 35): 0.25, (29, 35): 0.20, (28, 34): 0.18, (24, 34): 0.12, (25, 35): 0.10,
    # D-loop / pseudo-active-site cover (W35, V43, L44) over L16, L54, Y118, V120
    (35, 54): 0.18, (16, 35): 0.18, (35, 118): 0.15, (43, 54): 0.22, (44, 54): 0.20,
    (16, 43): 0.15, (16, 44): 0.12, (43, 118): 0.12, (34, 44): 0.12,
    # a2 region (Y59, M62) over the same face
    (16, 62): 0.20, (59, 118): 0.20, (62, 118): 0.18, (28, 62): 0.15, (18, 59): 0.14,
    (62, 68): 0.18, (62, 71): 0.14, (59, 71): 0.12, (68, 75): 0.15, (54, 62): 0.15,
    (59, 120): 0.12, (54, 118): 0.10,
    # b1-b3 corner
    (13, 71): 0.25, (13, 73): 0.18, (15, 73): 0.18, (15, 75): 0.24, (12, 72): 0.14, (17, 75): 0.15,
    # inter-sheet core (sheet II inner face on sheet I core face)
    (51, 75): 0.22, (75, 121): 0.20, (75, 119): 0.16, (77, 121): 0.14, (79, 121): 0.25,
    (88, 129): 0.25, (86, 129): 0.25, (51, 133): 0.20, (53, 133): 0.20, (15, 133): 0.20,
    (15, 135): 0.15, (17, 135): 0.15, (53, 75): 0.15, (13, 137): 0.12, (17, 133): 0.14,
    (79, 129): 0.10, (71, 137): 0.08,
    # His/Asp cluster in the core (possible shared site)
    (92, 119): 0.20, (119, 135): 0.20, (92, 135): 0.15, (92, 131): 0.14,
    # corner salt-bridge cluster R80 / R85 / E122 / Y128
    (80, 122): 0.22, (85, 128): 0.20, (80, 128): 0.10, (85, 122): 0.12,
    # 98-112 segment (F98, L100, L102, W107)
    (91, 107): 0.20, (100, 107): 0.20, (107, 115): 0.20, (103, 114): 0.15, (91, 100): 0.18,
    (91, 98): 0.15, (99, 106): 0.12, (107, 114): 0.12, (98, 107): 0.12, (95, 107): 0.12,
    (100, 115): 0.12, (102, 115): 0.12, (88, 115): 0.10, (95, 102): 0.10,
    # N-terminal extension
    (10, 16): 0.12, (4, 71): 0.10, (6, 73): 0.10, (10, 28): 0.10,
}
for (i, j), s in manual.items():
    add(i, j, s)

# ---- generic filler so that the list always reaches NPAIRS ---------------
core = [13, 15, 17, 19, 51, 53, 71, 75, 77, 79, 86, 88, 90, 92, 115, 117, 119, 121,
        129, 131, 133, 135, 137]
for a in core:
    for b in core:
        if b - a >= 24 and (a, b) not in scores:
            scores[(a, b)] = 0.03 * pairfac(a, b)

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
assert len(ranked) == NPAIRS, len(ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        assert i < j and j - i >= 6
        fh.write(f"{i} {j} {s:.4f}\n")
print("wrote", out, len(ranked), "pairs; L =", L)
for (i, j), s in ranked[:45]:
    print(i, aa(i), j, aa(j), round(s, 3), "LR" if j - i >= 24 else "")
