#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_578de4 (sequence only).

Model (de novo, not a recognised family):
  b1 5-14 | helix 18-37 | b2 41-51 | b3 55-62 | b4 69-84 | b5 89-97 | b6 108-114
  antiparallel meander sheet, order b2-b3-b4-b5-b6-b1; helix lies across the
  b2/b3/b4(N-half) face, tied to b4 by Cys22/Cys26 - Cys69/Cys71; Cys3-Cys119.
Scores are heuristic ranks, not probabilities.
"""
import math, os

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSC"
       "TWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
NPAIRS = 230
aa = lambda i: SEQ[i - 1]

SIZE = dict(G=0.0, A=0.55, S=0.55, T=0.65, P=0.55, C=0.75, D=0.65, N=0.70,
            H=0.85, E=0.85, Q=0.85, K=0.85, R=0.90, V=0.95, I=1.0, L=1.0,
            M=1.0, F=1.0, Y=1.0, W=1.0)
HYD = set("VILMFYWCA")
POS, NEG = set("KR"), set("DE")

def pair_factor(i, j):
    a, b = aa(i), aa(j)
    f = math.sqrt(SIZE[a] * SIZE[b])
    if a in HYD and b in HYD:
        f *= 1.10
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        f *= 1.10
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        f *= 0.80
    return f

scores = {}
def add(i, j, w, raw=False):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    s = w if raw else w * pair_factor(i, j)
    if s <= 0:
        return
    old = scores.get((i, j), 0.0)
    scores[(i, j)] = max(old, s) + 0.15 * min(old, s)

def ladder(rng_a, rng_b, total, w, diag=0.0):
    """antiparallel ladder: i in rng_a pairs with total-i in rng_b."""
    a0, a1 = rng_a
    b0, b1 = rng_b
    for i in range(a0, a1 + 1):
        j = total - i
        if b0 <= j <= b1:
            taper = 0.75 if (i in (a0, a1) or j in (b0, b1)) else 1.0
            add(i, j, w * taper)
        if diag:
            for d in (-2, 2):
                j2 = total - i + d
                if b0 <= j2 <= b1:
                    add(i, j2, diag)

# --- disulfides ------------------------------------------------------------
add(3, 119, 0.95, raw=True)
add(22, 71, 0.93, raw=True); add(26, 69, 0.92, raw=True)   # helix antiparallel to b4
add(22, 69, 0.80, raw=True); add(26, 71, 0.79, raw=True)   # CS-alpha/beta-like alternative

# --- hairpin b2-b3 (turn G53-N54) -------------------------------------------
ladder((43, 52), (55, 64), 107, 0.90, diag=0.28)
ladder((44, 51), (55, 62), 106, 0.22)
# --- hairpin b4-b5 (turn D85-S88) -------------------------------------------
ladder((76, 84), (89, 97), 173, 0.80, diag=0.24)
ladder((75, 84), (88, 97), 172, 0.58)
ladder((77, 85), (89, 97), 174, 0.15)
# --- b3-b4 (loop 65-68) -----------------------------------------------------
ladder((55, 64), (69, 78), 133, 0.60, diag=0.15)
ladder((55, 62), (69, 76), 131, 0.55, diag=0.12)
ladder((56, 63), (69, 76), 132, 0.15)
# --- b5-b6 (loop 98-107) ----------------------------------------------------
ladder((89, 96), (107, 114), 203, 0.50, diag=0.12)
ladder((91, 97), (108, 114), 205, 0.50, diag=0.12)
# --- b1-b6 (register fixed by Cys3-Cys119) ----------------------------------
ladder((7, 14), (108, 115), 122, 0.65, diag=0.22)
for i, j, w in ((6, 116, 0.35), (5, 117, 0.40), (4, 118, 0.55), (2, 120, 0.35),
                (1, 121, 0.25), (1, 118, 0.40), (4, 120, 0.22), (1, 119, 0.22),
                (3, 117, 0.25), (5, 119, 0.22), (3, 121, 0.2), (6, 117, 0.2)):
    add(i, j, w)

# --- helix (18-37) on the Y face of b2/b3/b4-N ------------------------------
helix = [
 (22, 73, .45), (18, 73, .30), (19, 73, .30), (19, 75, .22), (25, 71, .40),
 (25, 60, .45), (25, 62, .35), (22, 60, .40), (26, 60, .35), (26, 62, .35),
 (26, 45, .35), (29, 69, .40), (29, 45, .40), (29, 43, .40), (29, 41, .35),
 (29, 62, .30), (29, 64, .30), (29, 67, .35), (29, 42, .28), (33, 41, .35),
 (33, 43, .30), (33, 42, .22), (37, 43, .35), (36, 42, .20), (25, 45, .30),
 (25, 47, .25), (18, 47, .30), (21, 47, .30), (22, 47, .22), (18, 49, .25),
 (19, 49, .22), (22, 58, .25), (25, 69, .28), (26, 73, .22), (22, 75, .22),
 (20, 97, .25), (20, 94, .20), (19, 97, .18), (33, 67, .22), (30, 68, .22),
 (26, 64, .22), (18, 75, .2), (21, 73, .2), (26, 67, .2), (30, 67, .18),
]
for i, j, w in helix:
    add(i, j, w)

# --- loop 98-107 / misc packing on the X-face core of b4C-b5-b6-b1 ----------
misc = [(102, 108, .25), (95, 102, .25), (93, 102, .2), (78, 102, .2),
        (102, 110, .2), (14, 102, .15), (98, 108, .18), (57, 78, .3),
        (76, 95, .2), (78, 108, .22), (80, 110, .15), (12, 95, .12),
        (8, 117, .2), (6, 112, .2), (14, 106, .15), (48, 57, .25),
        (42, 63, .15), (41, 64, .15), (73, 81, .15), (77, 84, .12),
        # low-weight alternative: b1 beside b4-N (CS-alpha/beta-like)
        (14, 69, .14), (12, 71, .14), (10, 73, .14), (8, 75, .14), (6, 77, .14)]
for i, j, w in misc:
    add(i, j, w)

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
# filler (should not be needed): long strands' i,i+6 pairs
if len(ranked) < NPAIRS:
    have = set(scores)
    for i in range(1, L - 5):
        for j in range(i + 6, L + 1):
            if (i, j) not in have and len(ranked) < NPAIRS and aa(i) in HYD and aa(j) in HYD:
                ranked.append(((i, j), 0.01)); have.add((i, j))
ranked = ranked[:NPAIRS]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_578de4_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {min(0.99, s / top * 0.95):.3f}\n")
print(L, len(scores), len(ranked))
