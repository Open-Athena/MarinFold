#!/usr/bin/env python3
"""
Contact prediction for protein_d37529 (L=165) from sequence alone.

Model: a two-sheet all-beta sandwich (concanavalin-A / jelly-roll-like
carbohydrate-binding-module architecture).  Strands and registers were
assigned by hand from hydrophobic periodicity + loop lengths; the two
sheets are meanders joined by one crossover (88-96).

Sheet 1 (strand order):  A(2-8) B(11-16) C(21-27) D(33-39) E(43-47)
                         F(51-66) G(71-85)
Sheet 2 (strand order):  H(97-103) I(108-117) J(120-124) K(133-137)
                         L(140-150) M(156-163)
Stacking (sheet1 over sheet2): G|H, F|I, E|J, D|K, C|L, B|M, A|M-edge.

Output: ranked "i j score" list, 1-based, j-i >= 6.
"""

SEQ = ("DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKT"
       "ITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQY"
       "DEISIFLDFAGFTAGDFYIDDIEQN")
L = len(SEQ)
N_OUT = 314

def aa(i):            # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- side-chain
# crude "how much side chain is there to make a contact with"
SIZE = dict(G=0.05, A=0.35, S=0.45, T=0.60, C=0.70, P=0.55, V=0.85, N=0.75,
            D=0.75, I=1.00, L=1.00, M=1.00, E=0.95, Q=0.95, K=0.95, H=0.95,
            F=1.10, R=1.05, Y=1.15, W=1.25)
HYD = dict(F=1.0, I=1.0, L=1.0, V=0.9, M=0.9, W=0.9, Y=0.7, C=0.7, A=0.5,
           T=0.3, G=0.1, S=0.2, P=0.3, H=0.3, K=0.1, R=0.1, Q=0.1, N=0.1,
           E=0.05, D=0.05)

def pairw(i, j):
    """size/chemistry weight of a putative contact"""
    a, b = aa(i), aa(j)
    w = SIZE[a] * SIZE[b]
    # hydrophobic-hydrophobic bonus (core packing)
    w *= (1.0 + 0.55 * HYD[a] * HYD[b])
    # salt-bridge / H-bond bonus
    pos, neg = set("KRH"), set("DE")
    pol = set("NQSTY")
    if (a in pos and b in neg) or (a in neg and b in pos):
        w *= 1.30
    elif (a in pol and b in (pos | neg | pol)) or (b in pol and a in (pos | neg | pol)):
        w *= 1.08
    return w

# ---------------------------------------------------------------- strands
# name: (start, end, core-face parity)   parity = residue index %2 that
# points into the sandwich interior
STRAND = {
    'A': (2, 8, 0), 'B': (11, 16, 0), 'C': (21, 27, 1), 'D': (33, 39, 0),
    'E': (43, 47, 0), 'F': (51, 66, 0), 'G': (71, 85, 1),
    'H': (97, 103, 1), 'I': (108, 117, 1), 'J': (120, 124, 0),
    'K': (133, 137, 1), 'L': (140, 150, 1), 'M': (156, 163, 0),
}

# antiparallel neighbours inside a sheet: (s1, s2, i+j register, weight)
LADDER = [
    ('A', 'B', 20, 1.00),
    ('B', 'C', 37, 1.00),
    ('C', 'D', 59, 0.85),
    ('D', 'E', 82, 0.75),
    ('E', 'F', 98, 0.85),
    ('F', 'G', 137, 1.05),
    ('H', 'I', 212, 1.00),
    ('I', 'J', 237, 0.95),
    ('J', 'K', 257, 0.55),      # long 125-132 loop, register uncertain
    ('K', 'L', 283, 0.55),
    ('L', 'M', 307, 1.00),
]

# ------------------------------------------------- position along the barrel
# u = coordinate along the strand direction, common to both sheets.
# Sheet 1 turns alternate between ends P (u=0) and Q (u large).
U = {}
def setu(s, anchor_res, anchor_u, direction):
    a, b, _ = STRAND[s]
    for r in range(a, b + 1):
        U[r] = anchor_u + direction * (r - anchor_res)

setu('A', 8, 0, -1)      # 8 at end P
setu('B', 11, 0, +1)
setu('C', 27, 0, -1)
setu('D', 33, 0, +1)
setu('E', 47, 0, -1)
setu('F', 51, 0, +1)
setu('G', 85, 0, -1)
# sheet 2: v measured from end R; end P of sheet1 faces end S of sheet2
setu('H', 103, 9, -1)    # 103 at R (v=0 -> u=9)
setu('I', 117, 0, -1)    # 117 at S (u=0)
setu('J', 120, 0, +1)
setu('K', 137, 5, -1)
setu('L', 150, 9, -1)
setu('M', 163, 2, -1)

# which sheet-1 strand sits on which sheet-2 strand
STACK = [('G', 'H', 1.00), ('F', 'I', 1.10), ('E', 'J', 0.80),
         ('D', 'K', 0.60), ('C', 'L', 1.05), ('B', 'M', 0.95),
         ('A', 'M', 0.70)]
# diagonal (weaker) cross-sandwich neighbours
DIAG = [('G', 'I', 0.45), ('F', 'H', 0.45), ('F', 'J', 0.40),
        ('E', 'I', 0.40), ('D', 'L', 0.35), ('C', 'K', 0.35),
        ('C', 'M', 0.40), ('B', 'L', 0.40), ('A', 'L', 0.30),
        ('E', 'K', 0.30), ('D', 'J', 0.30)]

cand = {}
def add(i, j, s):
    if j < i:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if aa(i) == 'G' or aa(j) == 'G':      # Gly has no side chain
        s *= 0.12
    if cand.get((i, j), 0) < s:
        cand[(i, j)] = s

# ---------------------------------------------------------------- 1. ladders
for s1, s2, reg, w in LADDER:
    a1, b1, _ = STRAND[s1]
    a2, b2, _ = STRAND[s2]
    for i in range(a1, b1 + 1):
        for j in range(a2, b2 + 1):
            d = (i + j) - reg
            if d == 0:
                add(i, j, 3.0 * w * pairw(i, j))
            elif abs(d) == 2:
                add(i, j, 1.55 * w * pairw(i, j))
            elif abs(d) == 4:
                add(i, j, 0.55 * w * pairw(i, j))

# ------------------------------------------------- 2. cross-sandwich packing
def cross(s1, s2, w, base):
    a1, b1, p1 = STRAND[s1]
    a2, b2, p2 = STRAND[s2]
    for i in range(a1, b1 + 1):
        if i % 2 != p1:
            continue
        for j in range(a2, b2 + 1):
            if j % 2 != p2:
                continue
            du = abs(U[i] - U[j])
            if du <= 1:
                f = 1.0
            elif du <= 3:
                f = 0.52
            elif du <= 5:
                f = 0.18
            else:
                continue
            add(i, j, base * w * f * pairw(i, j))

for s1, s2, w in STACK:
    cross(s1, s2, w, 3.4)
for s1, s2, w in DIAG:
    cross(s1, s2, w, 3.4)

# ------------------------------------------------- 3. loop / edge extras
# big aromatics and the single Trp anchoring loops onto the core
EXTRA = [
    (108, 103, 1.9), (108, 101, 1.5), (108, 134, 1.3), (108, 60, 1.1),
    (152, 143, 1.6), (152, 145, 1.4), (152, 157, 1.2), (152, 147, 1.2),
    (134, 122, 1.4), (134, 146, 1.2), (134, 124, 1.1), (135, 143, 1.1),
    (64, 115, 1.3), (62, 113, 1.3), (85, 99, 1.3), (83, 103, 1.0),
    (8, 159, 1.2), (6, 161, 1.0), (2, 157, 1.0), (4, 159, 1.0),
    (23, 147, 1.2), (25, 145, 1.2), (21, 149, 1.0), (27, 143, 1.0),
    (14, 160, 1.1), (12, 162, 1.1), (16, 158, 0.9),
    (56, 111, 1.2), (54, 113, 1.2), (58, 109, 1.0),
    (76, 99, 1.0), (81, 101, 1.1), (79, 103, 1.0),
    (44, 122, 1.0), (46, 120, 0.9), (34, 137, 0.8), (36, 135, 0.8),
    (51, 86, 0.9), (53, 84, 0.9), (87, 97, 0.9),
    (91, 108, 0.7), (95, 110, 0.7), (94, 119, 0.7), (92, 113, 0.6),
    (127, 131, 0.0), (126, 139, 0.6), (129, 136, 0.6), (123, 134, 0.8),
    (31, 35, 0.0), (29, 57, 0.6), (30, 24, 0.0), (28, 59, 0.6),
    (67, 71, 0.0), (69, 74, 0.6), (104, 100, 0.0), (106, 110, 0.0),
    (118, 122, 0.0), (140, 155, 0.6), (150, 156, 0.7), (141, 164, 0.7),
    (143, 162, 0.9), (145, 160, 0.8), (147, 158, 0.9),
    (17, 21, 0.0), (19, 23, 0.0), (41, 55, 0.7), (43, 53, 0.7),
    (39, 43, 0.0), (37, 45, 0.6), (72, 89, 0.6), (74, 87, 0.6),
    (78, 95, 0.6), (80, 93, 0.5), (99, 113, 0.6), (101, 111, 0.6),
    (97, 115, 0.5), (121, 136, 0.6), (120, 138, 0.5),
]
for i, j, s in EXTRA:
    if s > 0:
        add(i, j, s * pairw(i, j))

# ------------------------------------------------- 4. rank and trim
ranked = sorted(cand.items(), key=lambda kv: -kv[1])

# gentle preference for long-range pairs (3/4 of real contacts have |i-j|>=24)
resc = []
for (i, j), s in ranked:
    sep = j - i
    if sep >= 24:
        s *= 1.12
    elif sep >= 12:
        s *= 1.0
    else:
        s *= 0.88
    resc.append(((i, j), s))
resc.sort(key=lambda kv: -kv[1])

out = resc[:N_OUT]
if len(out) < N_OUT:                     # pad with plausible leftovers
    seen = set(k for k, _ in out)
    pool = []
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            if (i, j) in seen:
                continue
            if aa(i) == 'G' or aa(j) == 'G':
                continue
            if j - i < 24:
                continue
            pool.append(((i, j), 0.02 * pairw(i, j)))
    pool.sort(key=lambda kv: -kv[1])
    out += pool[:N_OUT - len(out)]

import os
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_d37529_contacts.txt"), "w") as fh:
    for rank, ((i, j), s) in enumerate(out):
        score = round(1.0 - 0.95 * rank / len(out), 4)
        fh.write(f"{i} {j} {score}\n")
print("wrote", len(out), "pairs")
