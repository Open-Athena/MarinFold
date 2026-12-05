#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_91ecfe (sequence only).

Assumed fold: PH-like orthogonal beta-sandwich (b1-b4 sheet over b5-b7 sheet)
capped by a C-terminal helix.  A crude pseudo-3D model of side-chain centroids
is built for an ensemble of strand registers; pair scores are the
ensemble-weighted closeness, modulated by side-chain size / chemistry.
Scores are heuristic ranks, not probabilities.
"""
import itertools, math, os

SEQ = ("GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQP"
       "IIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR")
L = len(SEQ)
NPAIRS = 215
aa = lambda i: SEQ[i - 1]

# secondary structure (1-based, inclusive)
B1, B2, B3, B4 = (6, 12), (15, 20), (48, 55), (60, 66)
B5, B6, B7 = (72, 76), (80, 85), (88, 94)
HELIX = (96, 111)

SIZE = dict(G=0.0, A=0.5, S=0.5, T=0.7, P=0.6, D=0.7, N=0.75, C=1.0, H=0.9,
            E=0.9, Q=0.9, K=0.9, R=1.0, V=1.0, I=1.1, L=1.1, M=1.1, F=1.2,
            Y=1.15, W=1.2)
HYD = set("FWYLIMVC")
POS, NEG = set("KR"), set("DE")
BIG = set("FWYRKMLQE")

RISE, GAP, CB = 3.3, 4.8, 2.4


def half_sep(x, y):
    # sheets splay apart at the (-x,+y) [helix] and (+x,-y) [open] corners
    return 5.0 + 2.0 * max(0.0, -x * y) / 49.0 - 1.0 * max(0.0, x * y) / 49.0


def build(S12, S23, S34, S56, S67, dx, dy):
    """Return {res: (x,y,z)} pseudo side-chain centroids for one hypothesis."""
    c = {}
    # ---- sheet 1 (strands along x, z>0), inward = toward z=0
    x1 = {i: RISE * (i - 9) + dx for i in range(B1[0], B1[1] + 1)}
    in1 = {i: i % 2 == 0 for i in x1}                       # I8,T10,W12 inward
    x2 = {j: RISE * ((S12 - j) - 9) + dx for j in range(B2[0], B2[1] + 1)}
    in2 = {j: (S12 - j) % 2 == 0 for j in x2}
    x3 = {k: RISE * ((S12 - (S23 - k)) - 9) + dx for k in range(B3[0], B3[1] + 1)}
    in3 = {k: (S12 - (S23 - k)) % 2 == 0 for k in x3}
    x4 = {l: RISE * ((S12 - (S23 - (S34 - l))) - 9) + dx
          for l in range(B4[0], B4[1] + 1)}
    in4 = {l: (S12 - (S23 - (S34 - l))) % 2 == 0 for l in x4}
    for xs, ins, y in ((x1, in1, 1.5 * GAP), (x2, in2, 0.5 * GAP),
                       (x3, in3, -0.5 * GAP), (x4, in4, -1.5 * GAP)):
        for r, x in xs.items():
            h = half_sep(x, y)
            c[r] = (x, y, h - CB if ins[r] else h + CB)
    # ---- sheet 2 (strands along y, z<0), inward = toward z=0
    y6 = {i: -RISE * (i - 82.5) + dy for i in range(B6[0], B6[1] + 1)}
    in6 = {i: i % 2 == 1 for i in y6}                       # I81,I83,F85 inward
    y5 = {j: -RISE * ((S56 - j) - 82.5) + dy for j in range(B5[0], B5[1] + 1)}
    in5 = {j: (S56 - j) % 2 == 1 for j in y5}
    y7 = {k: -RISE * ((S67 - k) - 82.5) + dy for k in range(B7[0], B7[1] + 1)}
    in7 = {k: (S67 - k) % 2 == 1 for k in y7}
    for ys, ins, x in ((y7, in7, GAP), (y6, in6, 0.0), (y5, in5, -GAP)):
        for r, y in ys.items():
            h = half_sep(x, y)
            c[r] = (x, y, -(h - CB) if ins[r] else -(h + CB))
    # ---- C-terminal helix capping the splayed (-x,+y) corner
    d = (-0.936, -0.340, 0.085)
    u = (0.340, -0.936, 0.0)                                # points into the core
    v = (d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2],
         d[0] * u[1] - d[1] * u[0])
    for k in range(HELIX[0], HELIX[1] + 1):
        t = 1.5 * (k - 96)
        th = math.radians(100.0 * (k - 104) + 10.0)
        c[k] = tuple(p0 + t * d[n] + 3.5 * (math.cos(th) * u[n] + math.sin(th) * v[n])
                     for n, p0 in enumerate((5.0 + 0.5 * dx, 12.0 + 0.5 * dy, -1.0)))
    return c


def chem(i, j):
    a, b = aa(i), aa(j)
    m = SIZE[a] * SIZE[b]
    if a in HYD and b in HYD:
        m *= 1.1
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        m *= 1.15
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        m *= 0.6
    return m


def closeness(dist, i, j):
    mid = 6.0 + (0.5 if aa(i) in BIG and aa(j) in BIG else 0.0)
    return 1.0 / (1.0 + math.exp((dist - mid) / 0.9))


HYP = dict(
    S12=[(27, .7), (25, .3)],
    S23=[(69, .5), (68, .25), (70, .25)],
    S34=[(115, .45), (117, .30), (116, .25)],
    S56=[(156, .5), (154, .3), (155, .2)],
    S67=[(174, .55), (173, .45)],
    SH=[((0, 0), .4), ((3.3, 0), .15), ((-3.3, 0), .15), ((0, 3.3), .15), ((0, -3.3), .15)],
)

score = {}
for combo in itertools.product(*HYP.values()):
    w = 1.0
    for _, wi in combo:
        w *= wi
    (s12, s23, s34, s56, s67, (dx, dy)) = [v for v, _ in combo]
    c = build(s12, s23, s34, s56, s67, dx, dy)
    res = sorted(c)
    for a in range(len(res)):
        for b in range(a + 1, len(res)):
            i, j = res[a], res[b]
            if j - i < 6:
                continue
            dist = math.dist(c[i], c[j])
            if dist > 11:
                continue
            score[(i, j)] = score.get((i, j), 0.0) + w * closeness(dist, i, j)

# helix-to-strand contacts are less certain than within-sheet ladders
def seg(i):
    for n, (a, b) in enumerate((B1, B2, B3, B4, B5, B6, B7, HELIX)):
        if a <= i <= b:
            return n
final = {}
for (i, j), s in score.items():
    s *= chem(i, j)
    si, sj = seg(i), seg(j)
    if sj == 7 and si != 7:
        s *= 0.42                       # helix packing (single placement, least certain)
    elif (si <= 3) != (sj <= 3):
        s *= 0.62                       # cross-sheet packing
    final[(i, j)] = s

ranked = sorted(final.items(), key=lambda kv: -kv[1])[:NPAIRS]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_91ecfe_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / top:.4f}\n")
print(len(ranked), "pairs written to", out)
