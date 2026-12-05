"""Contact prediction for protein_b7fb7f (Ig V-set domain, built from a crude
pseudo-3D beta-sandwich model + hand priors).  Scores are heuristic ranks."""
import math, itertools

seq = "QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE"
L = len(seq)
N = 190
aa = lambda i: seq[i - 1]

# ---- strand model -------------------------------------------------------
# sheet 1 (z=0, core direction +z): A B E D ; sheet 2 (z=10, core -z): G F C C' C''
# h = height along strand (CDR/top side positive); pairing registers chosen so
# that buried residues on paired strands sit at equal height.
strands = {
    # name: (start, end, x, sheet, h(i), inward parity)
    "A":   (2, 7,   -4.8, 1, lambda i: 3 - i,  1),
    "B":   (10, 18,  0.0, 1, lambda i: i - 15, 1),
    "E":   (61, 68,  4.8, 1, lambda i: 63 - i, 1),
    "D":   (51, 58,  9.6, 1, lambda i: i - 56, 0),
    "G":   (89, 99, -4.8, 2, lambda i: 92 - i, 0),
    "F":   (75, 85,  0.0, 2, lambda i: i - 80, 0),
    "C":   (22, 29,  4.8, 2, lambda i: 25 - i, 1),
    "Cp":  (34, 41,  9.6, 2, lambda i: i - 37, 1),
    "Cpp": (43, 48, 14.4, 2, lambda i: 46 - i, 0),
}
reach = dict(G=0.0, A=1.5, S=1.6, C=1.9, T=1.9, P=1.9, V=2.0, D=2.4, N=2.4,
             I=2.3, L=2.6, M=2.9, E=3.0, Q=3.0, H=3.0, K=3.4, F=3.4, Y=3.8,
             R=4.0, W=3.9)
cent, inward = {}, {}
for name, (s, e, x, sheet, h, par) in strands.items():
    for i in range(s, e + 1):
        z0 = 0.0 if sheet == 1 else 10.0
        core = (i % 2 == par)
        d = (1 if sheet == 1 else -1) * (1 if core else -1)
        cent[i] = (x, 3.4 * h(i), z0 + d * reach[aa(i)])
        inward[i] = core

hyd = set("FWYLIMVC")
big_polar = set("KREQHDN")
def type_w(a, b):
    def w1(c):
        if c == "G": return 0.05
        if c in "AST": return 0.55
        if c == "P": return 0.45
        if c in hyd: return 1.0
        return 0.8
    w = w1(a) * w1(b)
    pos, neg = set("KR"), set("DE")
    if (a in pos and b in neg) or (a in neg and b in pos): w *= 1.3
    if (a in pos and b in pos) or (a in neg and b in neg): w *= 0.6
    return w

score = {}
for i, j in itertools.combinations(sorted(cent), 2):
    if j - i < 6: continue
    d = math.dist(cent[i], cent[j])
    s = 1.0 if d < 4.5 else math.exp(-((d - 4.5) / 1.8) ** 2)
    s *= type_w(aa(i), aa(j))
    if inward[i] and inward[j]: s *= 1.15          # core packing bonus
    if s > 0.02: score[(i, j)] = s
    elif d < 12: score[(i, j)] = 0.02 * math.exp(-((d - 4.5) / 4.0) ** 2) * type_w(aa(i), aa(j))

# ---- hand priors from the V-set fold -----------------------------------
priors = {
    (15, 80): 3.0,   # conserved B-F disulfide
    (25, 80): 1.6, (15, 25): 1.4,   # Trp under the disulfide
    (27, 74): 1.2,   # Arg38-Asp86-like salt bridge (C strand - EF loop)
    (25, 37): 1.2, (25, 65): 1.0, (25, 54): 0.8, (25, 67): 0.6,
    (13, 78): 0.9, (11, 76): 0.4, (17, 82): 0.8, (13, 65): 0.9, (15, 63): 0.9,
    (70, 11): 0.6, (70, 78): 0.6, (70, 65): 0.4, (70, 5): 0.5, (70, 13): 0.5,
    (70, 96): 0.4, (5, 96): 0.5, (5, 98): 0.5, (5, 78): 0.4, (3, 98): 0.3,
    (37, 54): 0.7, (39, 54): 0.5, (23, 63): 0.6, (23, 82): 0.8,
    (26, 36): 0.9, (26, 79): 0.6, (36, 79): 0.5, (81, 90): 0.7, (79, 97): 0.5,
    (26, 90): 0.4, (36, 90): 0.4, (88, 81): 0.4, (24, 38): 0.5,
    (71, 73 + 6): 0.0,
    (84, 92): 0.4, (82, 94): 0.5, (78, 96): 0.8, (80, 94): 0.4, (76, 98): 0.4,
    (96, 11): 0.5, (98, 11): 0.3, (82, 63): 0.5, (80, 65): 0.5, (78, 67): 0.5,
}
for (i, j), v in priors.items():
    if v <= 0: continue
    i, j = min(i, j), max(i, j)
    if j - i < 6: continue
    score[(i, j)] = score.get((i, j), 0) + v

ranked = sorted(score.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
with open("protein_b7fb7f_contacts.txt", "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
for (i, j), s in ranked[:60]:
    print(i, aa(i), j, aa(j), round(s, 2))
