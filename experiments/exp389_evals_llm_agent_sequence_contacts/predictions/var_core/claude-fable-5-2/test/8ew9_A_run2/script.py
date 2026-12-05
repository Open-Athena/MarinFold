#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_116a9d (sequence only).
Fold assumed from memory: chalcone-isomerase-like (CHI) open-faced beta-sandwich.
Scores are heuristic ranks, not probabilities."""
import math, os
SEQ = ("DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVSEVLDSKFLSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMDGTKKSVLKNPDSQSQDKDRLEAGFQELHDCFRSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHYLAAVDPPSPEARKEVIDALVSLS")
L = len(SEQ); N = 471
W = dict(F=1, W=1, Y=1, L=1, I=1, M=1, V=.9, K=.7, R=.75, E=.7, Q=.7, H=.8, C=.7,
         T=.55, A=.45, S=.4, N=.55, D=.5, P=.4, G=.05)
w = lambda i: W[SEQ[i-1]]
S = {}
def add(i, j, s, weight=True):
    if i > j: i, j = j, i
    if j - i < 6: return
    if weight: s = s * math.sqrt(w(i) * w(j))
    if s > S.get((i, j), 0): S[(i, j)] = s

# ---- secondary structure (1-based) ----
# b1a 12-16, b1b 18-22, b2 31-35 (back of sheet); b3a 36-47, b3b 50-62,
# a1 64-73, a2 76-82, a2' 96-105, a3 108-118, b3c 121-126, a4 130-148,
# a5 158-175, b3d 184-189, b3e 192-199, b3f 205-212, a6 214-229, a7 234-246
# Sheet order assumed: d-e-f-a-b-c, all antiparallel; helices on one face.

def ladder(lo, hi, total, s, diag=0.0):
    for i in range(lo, hi + 1):
        add(i, total - i, s)
        if diag:
            add(i, total - i - 2, diag); add(i, total - i + 2, diag)

# hairpin b3a-b3b (register i+j=100; possible bulge at GKG -> 99 for i<=40)
ladder(44, 47, 100, 1.00, 0.48)
ladder(37, 40, 100, 0.92, 0.42)
ladder(41, 43, 100, 0.60, 0.30)
ladder(37, 40, 99, 0.40)
# hairpin b3d-b3e (i+j=382)
ladder(184, 189, 382, 1.00, 0.46)
add(183, 199, 0.5)
# hairpin b3e-b3f (i+j=404; alternatives 402/406 double as diagonals)
ladder(192, 199, 404, 0.90)
ladder(192, 198, 402, 0.50)
ladder(194, 199, 406, 0.42)
# b3f-b3a antiparallel (253 preferred, 251/255 alternatives)
ladder(205, 212, 253, 0.62)
ladder(205, 212, 251, 0.45)
ladder(207, 212, 255, 0.36)
# b3b-b3c antiparallel (178 preferred)
ladder(121, 126, 178, 0.55)
ladder(121, 126, 180, 0.36)
ladder(121, 126, 176, 0.34)
ladder(121, 126, 177, 0.28)
ladder(121, 126, 179, 0.28)
# alternative topology: b3c next to b3d
ladder(121, 125, 309, 0.24)

# ---- crude 3D model for the three core helices over the sheet ----
pts = {}   # residue -> (x,y,z) side-chain centroid
def strand(res_y, x, up_parity):
    for r, y in res_y.items():
        z = 2.5 if r % 2 == up_parity else -2.5
        pts[r] = (x, y, z)
strand({r: (r - 184) * 3.3 for r in range(183, 190)}, 0.0, 0)      # d
strand({r: (198 - r) * 3.3 for r in range(192, 200)}, 4.8, 0)      # e
strand({r: (r - 206) * 3.3 for r in range(205, 213)}, 9.6, 0)      # f
strand({r: (47 - r) * 3.3 for r in range(36, 48)}, 14.4, 1)        # a
strand({r: (r - 53) * 3.3 for r in range(52, 63)}, 19.2, 1)        # b
strand({r: (125 - r) * 3.3 for r in range(121, 127)}, 24.0, 1)     # c
def helix(lo, hi, x, y0, direc, down_res, z=10.0, rad=5.0):
    for r in range(lo, hi + 1):
        phi = math.radians(180 + (r - down_res) * 100)
        y = y0 + direc * (r - lo) * 1.5
        pts[r] = (x + direc * rad * math.sin(phi), y, z + rad * math.cos(phi))
helix(158, 175, 2.0, 24.0, -1, 160)       # a5 over d/e
helix(214, 229, 11.5, 22.0, -1, 220.5)    # a6 over f/a
helix(130, 148, 22.5, -4.0, +1, 134.75)   # a4 over b/c
segs = dict(d=range(183, 190), e=range(192, 200), f=range(205, 213), a=range(36, 48),
            b=range(52, 63), c=range(121, 127), h5=range(158, 176), h6=range(214, 230),
            h4=range(130, 149))
def g(d, d0=6.0, sig=3.5):
    return 1.0 if d < d0 else math.exp(-((d - d0) / sig) ** 2)
for h, base in (("h5", 0.50), ("h6", 0.55), ("h4", 0.52)):
    for s in "defabc":
        for i in segs[h]:
            for j in segs[s]:
                add(i, j, base * g(math.dist(pts[i], pts[j])))
for h1, h2, base in (("h5", "h6", 0.40), ("h6", "h4", 0.30)):
    for i in segs[h1]:
        for j in segs[h2]:
            add(i, j, base * g(math.dist(pts[i], pts[j]), 6.5, 3.5))

# ---- rule-based outer elements (low confidence) ----
def block(A, B, s):
    for i in A:
        for j in B: add(i, j, s)
# a6-a7 antiparallel helical hairpin
for i, j, s in ((229, 237, .30), (226, 240, .42), (225, 241, .34), (222, 244, .42), (223, 244, .30),
                (222, 245, .32), (226, 241, .32), (219, 247, .30), (218, 248, .25), (222, 241, .28),
                (229, 240, .30), (219, 244, .25), (215, 248, .2), (226, 237, .25), (223, 240, .25)):
    add(i, j, s)
# a1 covers upper half of the a/b hairpin (helix face)
block((68, 69, 72, 73), (37, 39, 59, 61), 0.30)
block((68, 69, 72, 73), (57,), 0.2)
block((65, 66), (37, 39, 61), 0.15)
# a2 / a2' / a3 helical sub-domain
block((77, 78, 81, 82, 83), (111, 112, 113, 116, 117), 0.22)
block((77, 78, 81, 82), (99, 102, 103), 0.20)
block((99, 102, 103), (111, 112, 116), 0.20)
block((68, 69, 72, 73), (77, 78, 81, 82), 0.18)
block((68, 72, 73), (112, 116, 117), 0.16)
block((111, 112, 113, 116, 117), (130, 137, 146, 147, 144), 0.22)
block((116, 117, 113), (121, 123), 0.18)
block((77, 82, 73), (216, 217, 160, 164), 0.14)
block((240, 241, 244, 245, 247), (164, 167, 168, 171), 0.14)
block((240, 244, 247), (68, 72, 77, 78), 0.12)
# N-terminal strands on the back face of the sheet
block((31, 33), (40, 60, 38, 62, 42), 0.30)
block((13, 15, 19, 22, 26), (44, 46, 52, 207, 209, 40, 60), 0.17)
block((50,), (46, 207, 22, 33), 0.2)
for i, j, s in ((13, 22, .30), (13, 21, .2), (15, 22, .2), (12, 22, .15), (22, 31, .22), (22, 33, .22),
                (19, 33, .2), (15, 33, .18), (13, 31, .15), (26, 33, .2), (19, 31, .15), (5, 13, .12),
                (5, 22, .12), (24, 31, .15), (26, 46, .15), (31, 37, .2)):
    add(i, j, s)
# a few surface salt bridges / polar pairs
for i, j, s in ((45, 214, .25), (53, 205, .2), (42, 205, .2), (187, 201, .2), (122, 140, .2),
                (64, 108, .12), (159, 187, .2), (172, 183, .2), (180, 187, .15), (203, 239, .12),
                (224, 168, .3), (45, 131, .25), (66, 38, .2)):
    add(i, j, s, weight=False)

# filler: weak generic hydrophobic pairs so the list always reaches N
HYD = set("FWYLIMV")
for i in range(1, L + 1):
    for j in range(i + 24, L + 1):
        if SEQ[i-1] in HYD and SEQ[j-1] in HYD and (i, j) not in S:
            S[(i, j)] = 0.01 * w(i) * w(j) / (1 + abs((i + j) / 2 - L / 2) / L)

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_116a9d_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(L, len(ranked), sum(1 for _, s in ranked if s > 0.02))
