#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_731470 (sequence only).
Scores are heuristic ranks, not probabilities.
Model: N-terminal amphipathic beta-meander A(4-12) A'(14-20) B(22-28) C(33-42),
core strands D(53-59) E(65-70) F(73-78) G(85-90), then an alpha/beta C-terminal
half: H1(98-117) H2(119-132) S8(134-141) H3(144-157) S9(164-168) S10(171-175) H4(177-186).
"""
import os
seq = ("GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSKLFGFM"
       "PTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILN"
       "CSPFPQGLVDFTETQLILVNDTEQKLSALK")
L = len(seq); N = 353
aa = lambda i: seq[i-1]
size = dict(F=1, L=1, I=1, M=1, V=.95, Y=1, W=1, C=.8, A=.5, T=.55, S=.4, H=.65,
            K=.6, R=.65, E=.6, Q=.6, D=.4, N=.4, P=.35, G=.03)
S = {}
def put(i, j, s, scale=True):
    if i > j: i, j = j, i
    if j - i < 6: return
    if scale: s *= (size[aa(i)] * size[aa(j)]) ** 0.5
    if s > S.get((i, j), 0): S[(i, j)] = s

def ladder(total, lo, hi, direct, diag):
    """antiparallel pairing i+j=total for i in lo..hi; diagonals i+j=total+-2"""
    for i in range(lo, hi + 1):
        put(i, total - i, direct)
        put(i, total - i + 2, diag); put(i, total - i - 2, diag)

# ---- tier 1: tight hairpins with matching amphipathic faces ----
ladder(59, 22, 26, 0.92, 0.42)     # B-C  (turn G29-D30)
ladder(25, 5, 9, 0.88, 0.38)       # A-A' (turn S12-G13)
ladder(44, 16, 19, 0.78, 0.36)     # A'-B (turn S21-D23)
ladder(339, 164, 166, 0.86, 0.45)  # S9-S10 (turn E169-T170)
ladder(145, 67, 69, 0.80, 0.52)    # E-F  (turn P71-S72/K73)
put(66, 77, 0.52); put(65, 78, 0.40); put(66, 79, 0.45)
for p in [(69,75),(67,77),(66,78),(68,76)]: put(*p, 0.30)       # E-F alt register
for p in [(165,173),(164,174),(166,172)]: put(*p, 0.28)         # S9-S10 alt
put(4, 21, 0.35); put(14, 30, 0.25); put(20, 39, 0.22); put(22, 39, 0.2)

# ---- tier 2: sequential strand pairs with longer loops, helical hairpin ----
ladder(163, 73, 78, 0.55, 0.32)    # F-G
ladder(125, 54, 59, 0.45, 0.27)    # D-E
for p in [(58,68),(56,70),(57,69),(56,68),(57,67),(55,69)]: put(*p, 0.18)
for p, s in [((40,55),.36),((40,57),.36),((42,55),.32),((42,53),.22),((42,57),.2),
             ((37,59),.24),((37,57),.22),((35,59),.2),((40,54),.18),((42,54),.18),
             ((37,58),.16),((40,59),.15),((36,59),.14)]: put(*p, s)   # C-D
for p, s in [((115,122),.5),((111,125),.5),((107,128),.42),((112,125),.34),((108,129),.3),
             ((104,132),.32),((103,132),.32),((111,122),.3),((114,122),.28),((107,129),.3),
             ((108,125),.28),((111,126),.22),((104,128),.25),((116,122),.28),((118,125),.24),
             ((107,125),.2),((100,132),.2),((108,128),.26),((111,129),.2),((115,125),.2)]:
    put(*p, s)                       # H1-H2 antiparallel hairpin
# beta-alpha-beta unit S8-H3-S9 and neighbours
for p, s in [((140,146),.26),((141,147),.26),((140,147),.2),((155,164),.22),((154,164),.18),
             ((155,165),.18),((151,165),.18),((151,164),.15),((154,160),.22),((151,160),.2),
             ((147,160),.15),((137,164),.2),((139,166),.16),((140,167),.22),
             ((138,165),.18),((140,165),.2),((141,166),.12),((137,165),.12),((141,167),.14),
             ((175,182),.16),((173,182),.16),((174,181),.12),((172,182),.12),((175,185),.12),
             ((164,182),.1),((137,151),.14),((141,151),.14),((137,147),.14),((139,147),.1)]:
    put(*p, s)

# ---- tier 3: packing between layers (face sets) ----
A_ = [5,7,9,11]; Ap = [14,16,18,20]; B_ = [24,26,28]; C_ = [33,35,37,40,42]
S1 = A_ + Ap + B_ + C_
P = [55,57,59,66,68,70,75,77,86,88]; Q = [54,56,58,65,67,69,74,78,87,89]
H1a = [99,100,103,106,107,110,111,114,115,118]; H1b = [105,112,116]
H2 = [122,125,127,128,129,130,132]; H3 = [146,147,151,152,154,155]
CS = [134,137,139,140,141,164,165,167,172,173,174,175]; S0 = [92,93,96,97]
H4 = [181,182,185]
def block(X, Y, w):
    for i in X:
        for j in Y: put(i, j, w)
block(S1, P, .11); block(S1, Q, .07)
block(B_, [66,68,70], .15); block(Ap, [75,77], .15)       # stacked strands across the core
block(A_, [86,88], .15); block(A_, [87,89], .10)          # A-G closure
block(Q, H1a, .09); block(P, H1a, .06); block(Q, H1b, .07); block(Q, H2, .05)
block(H1a + H1b, CS, .09); block(H2, CS, .08); block(H3, CS, .10)
block(H1a + H1b, H3, .08); block(H2, H3, .07)
block(S0, CS, .09); block(S0, H1a, .07); block(S0, [86,87,88,89], .08); block(S0, H3, .06)
block(H4, CS + H3 + H2, .06); block(S1, H1a + H2 + H3, .035)

# ---- generic fill: hydrophobic pairs anywhere ----
hyd = set("FLIMVYWC")
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if aa(i) in hyd and aa(j) in hyd:
            put(i, j, 0.02 + (0.005 if j - i >= 24 else 0))

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_731470_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.4f}\n")
print("wrote", out, len(ranked))
