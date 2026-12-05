#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_a1a09b.
Sequence-only; topology taken from memory of the class III periplasmic
binding protein fold (FhuD / BtuF / FeuA-like siderophore binders):
two Rossmann-like a/b domains joined by one long helix.
Scores are heuristic ranks, not probabilities."""
import math, os
from collections import defaultdict

SEQ = ("SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPILAKTVKKAKQVAATDLEAITTLKPDLIVVGSTEENIKQLAEIAPVISIEARKRDYLQVLSDFGRIFNKEGKAKKWLKDWKTKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRGGEIIHQAFHYDAPEKVKTEVFKQGYLSLSQEVLPDYIGDYVVIAAEDDKTGSALYESKLWQSIPAVKKHHVIKVNANVFYFTDPLSLEYQLETLREAILSSEN")
L = len(SEQ)
NPAIRS = 538
aa = lambda i: SEQ[i - 1]

PROP = dict(W=1.1, F=1.1, Y=1.1, L=1.1, I=1.1, M=1.1, V=1.05, C=1.0,
            K=0.85, R=0.9, E=0.85, Q=0.85, H=0.8, N=0.7, D=0.7,
            T=0.7, A=0.6, S=0.6, P=0.5, G=0.08)

score = defaultdict(float)

def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    s *= math.sqrt(PROP[aa(i)] * PROP[aa(j)])
    score[(i, j)] = max(score[(i, j)], s) + 0.15 * min(score[(i, j)], s)

def ladder(a0, b0, n, parallel, S, lo=0, alt1=0.30, alt2=0.42):
    """beta ladder: a0+k pairs with b0+k (parallel); a0-k with b0+k (anti)."""
    for k in range(lo, n):
        a = a0 + k if parallel else a0 - k
        b = b0 + k
        add(a, b, S)
        for d, w in ((1, alt1), (-1, alt1), (2, alt2), (-2, alt2)):
            add(a, b + d, S * w)

def pack(A, a0, pa, B, b0, pb, direction, S, sigma=4.5):
    """Pack element A against element B.  A, B: lists of residues or
    (residue, weight).  a0/b0: residues assumed to sit side by side.
    pa/pb: rise per residue (1.5 helix, 3.3 strand).  direction: +1
    parallel, -1 antiparallel."""
    for x in A:
        i, wi = x if isinstance(x, tuple) else (x, 1.0)
        for y in B:
            j, wj = y if isinstance(y, tuple) else (y, 1.0)
            d = (i - a0) * pa - direction * (j - b0) * pb
            add(i, j, S * wi * wj * math.exp(-d * d / (2 * sigma ** 2)))

H, E = 1.5, 3.3
# ---------------------------------------------------------------- N domain
# strands: b1 29-33, b2 48-52, b2' 69-72, b3 85-90, b4 104-109
# sheet order 2'-2-1-3-4, all parallel
ladder(30, 48, 4, True, 1.00)          # b1-b2
ladder(30, 86, 4, True, 0.95)          # b1-b3
ladder(86, 105, 4, True, 0.92)         # b3-b4
ladder(48, 70, 4, True, 0.40)          # b2-b2'
faceP = {30, 32, 48, 50, 86, 88, 105, 107}   # helix a1/a4 side (assumed)
faceQ = {31, 33, 49, 51, 87, 89, 106, 108}   # helix a2/a3 side (assumed)
def strand(rs, pref):
    return [(r, 1.0 if r in pref else 0.55) for r in rs]
a1 = [37, 40, 41, 44, (36, 0.5), (45, 0.4)]
a2 = [76, 79, 80, 82, 83, (78, 0.6)]
a3 = [96, 99, 100, 102, 103, (95, 0.4)]
a4 = [115, 116, 118, 119, 122, (125, 0.8), (126, 0.8)]
pack(a1, 41, H, strand(range(29, 34), faceP), 31, E, -1, 0.62)
pack(a1, 41, H, strand(range(48, 53), faceP), 49, E, -1, 0.62)
pack(a2, 79, H, strand(range(85, 91), faceQ), 87, E, -1, 0.60)
pack(a2, 79, H, strand(range(29, 34), faceQ), 31, E, -1, 0.50)
pack(a2, 79, H, strand(range(48, 53), faceQ), 50, E, -1, 0.25)
pack(a3, 99, H, strand(range(85, 91), faceQ), 88, E, -1, 0.60)
pack(a3, 99, H, strand(range(104, 110), faceQ), 107, E, -1, 0.62)
pack(a2, 79, H, a3, 99, H, +1, 0.45, 5.0)                 # a2-a3
pack(a4, 117, H, strand(range(104, 110), faceP), 108, E, -1, 0.45, 6)
pack(a4, 117, H, strand(range(85, 91), faceP), 89, E, -1, 0.35, 6)
pack(a4, 118, H, [93, 96, 97, 100], 96, H, -1, 0.25, 6)
pack(a4, 118, H, a1, 40, H, -1, 0.22, 7)
# 58-66 crossover segment over b2 / b2'
seg = [60, 61, 64, 65, (62, 0.6)]
pack(seg, 62, H, strand(range(48, 53), faceP), 50, E, -1, 0.35, 6)
pack(seg, 62, H, [69, 70, 71, 72], 71, E, -1, 0.30, 6)
pack(seg, 62, H, a1 + [46], 42, H, -1, 0.30, 6)
pack([46, 47], 46, E, [54, 60, 61, 65, 71], 61, H, +1, 0.25, 8)
# N-terminal hairpin 14-23 (low confidence)
ladder(17, 20, 4, False, 0.28)
pack([14, 17, 19, 20, 23], 19, E, [29, 30, 76, 79, 82, 83, 44, 41], 79, H, +1, 0.14, 12)
# long linker helix 128-153: N half against a4 and N domain
lhN = [(131, 0.6), 132, 135, 136, 139, (140, 0.5), (142, 0.6)]
pack(lhN, 135, H, a4, 122, H, -1, 0.48, 6)
pack(lhN, 136, H, [(96, 0.6), 99, 102, 103, 105, 106], 102, H, -1, 0.26, 7)
add(119, 126, 0.40); add(118, 125, 0.35); add(119, 125, 0.35); add(116, 126, 0.22)

# ---------------------------------------------------------------- C domain
# bA 158-166, bB 170-175 (hairpin), X 196-206, bC 220-225, bD 250-254
ladder(165, 170, 7, False, 0.88, lo=2)   # bA-bB antiparallel hairpin
ladder(160, 220, 6, True, 0.80)          # bA-bC parallel
ladder(221, 250, 5, True, 0.75)          # bC-bD parallel
ladder(254, 258, 4, False, 0.30)         # bD-bE (NAN turn), weak
f1 = {160, 162, 164, 166, 171, 173, 220, 222, 224, 251, 253}
allA = [(r, 0.8) for r in range(159, 167)]
allC = [(r, 0.8) for r in range(220, 226)]
allD = [(r, 0.8) for r in range(250, 255)]
allB = [(r, 0.8) for r in range(170, 174)]
c1 = [183, 184, 187, 188, (190, 0.6)]
c2 = [208, 212, 213, 216, (217, 0.6), (205, 0.6), (206, 0.6)]
c3 = [(234, 0.7), 235, 239, (240, 0.8), 243, (246, 0.8)]
c4 = [267, (270, 0.6), 271, 274, (275, 0.5), 278, (279, 0.7), (265, 0.5)]
pack(c1, 185, H, allB, 172, E, +1, 0.42, 6)
pack(c1, 185, H, allA, 163, E, -1, 0.40, 6)
pack(c1, 186, H, [196, 198, 200, 201, 205, 206], 201, E, -1, 0.30, 7)
pack(c2, 212, H, allC, 222, E, -1, 0.55)
pack(c2, 212, H, allA, 162, E, -1, 0.42, 5.5)
pack(c3, 239, H, allC, 223, E, -1, 0.55)
pack(c3, 240, H, allD, 252, E, -1, 0.55)
pack(c2, 212, H, c3, 239, H, +1, 0.30, 6)
pack(c4, 272, H, allD, 252, E, -1, 0.40, 6)
pack(c4, 272, H, allC, 223, E, -1, 0.36, 6)
pack(c4, 272, H, allA, 162, E, -1, 0.30, 6)
pack(c4, 272, H, c1, 186, H, -1, 0.26, 7)
# X strand (196-206) beside bB
pack([196, 198, 200, 201, 205, 206], 200, E, allB + [(175, 0.6), (177, 0.9)], 172, E, -1, 0.28, 6)
# aromatic loop 258-261 against sheet / helices
pack([258, 259, 260, 261], 259, E, [(220, 0.8), 222, (224, 0.6), 251, 252, 254, 235, 239, 243], 252, E, -1, 0.24, 9)
pack([258, 259, 260, 261, 265], 260, E, [267, 268, 269, 271, 272], 269, H, +1, 0.22, 7)
# long linker helix C half against C domain
lhC = [(142, 0.6), 143, 146, 147, 149, 150, 153]
pack(lhC, 152, H, [159, 160, 161, 162], 160, E, -1, 0.45, 5)
pack(lhC, 148, H, c4 + [269], 272, H, -1, 0.36, 8)
pack(lhC, 148, H, c3, 238, H, -1, 0.20, 8)
pack(lhC, 148, H, c2, 212, H, -1, 0.16, 8)
pack([177], 177, H, [183, 184, 187, 160, 162, 171, 173, 205], 184, H, +1, 0.22, 20)

# ---------------------------------------------------------------- filler
KD = dict(I=4.5, V=4.2, L=3.8, F=2.8, C=2.5, M=1.9, A=1.8, G=-0.4, T=-0.7, S=-0.8,
          W=-0.9, Y=-1.3, P=-1.6, H=-3.2, E=-3.5, Q=-3.5, D=-3.5, N=-3.5, K=-3.9, R=-4.5)
core = [set(list(range(29, 34)) + list(range(48, 53)) + list(range(85, 90)) + list(range(104, 109))),
        set(list(range(159, 167)) + list(range(220, 226)) + list(range(250, 255)))]
for dom in core:
    for i in dom:
        for j in dom:
            if j - i >= 6 and (i, j) not in score:
                add(i, j, 0.04 + 0.004 * (KD[aa(i)] + KD[aa(j)]))

pairs = sorted(score.items(), key=lambda kv: -kv[1])
assert len(pairs) >= NPAIRS, len(pairs)
pairs = pairs[:NPAIRS]
top = pairs[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_a1a09b_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in pairs:
        f.write(f"{i} {j} {s / top:.4f}\n")
print(len(score), "candidates;", len(pairs), "written to", out)
