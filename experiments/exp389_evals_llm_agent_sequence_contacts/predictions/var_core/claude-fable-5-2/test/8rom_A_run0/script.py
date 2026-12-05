#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_fef4d8 (sequence only).

Recognised as a PAPS-reductase-like / PP-loop (adenine nucleotide alpha-hydrolase)
domain (FAD synthase C-terminal domain family).  A coarse 3-D cartoon of that fold
(sheet order 3-2-1-4-6 parallel + antiparallel edge strand 5, helices on both faces)
is built for an ensemble of strand registers / face choices, and pair scores are the
ensemble-averaged closeness of pseudo side-chain centroids.  Scores are heuristic ranks.
"""
import itertools, math, os
import numpy as np

SEQ = ("GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRKLPDVPNPL"
       "QILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYSCSLCPFSPTDPGWPAF"
       "MRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT")
L = len(SEQ); NPAIRS = 384
aa = lambda i: SEQ[i - 1]
SIZE = dict(G=0.0, A=0.5, S=0.5, T=0.65, C=0.75, P=0.55, V=0.9, D=0.7, N=0.75, H=0.9,
            L=1.15, I=1.15, M=1.15, F=1.2, W=1.2, Y=1.15, K=0.95, R=1.0, E=0.95, Q=0.95)
HYD = dict(F=3.5, W=3.0, Y=2.0, L=3.8, I=4.2, V=3.8, M=3.0, C=2.5, A=1.5, G=0.0, T=-0.5,
           S=-0.8, P=-1.0, H=-1.5, N=-3.0, Q=-3.0, D=-3.5, E=-3.5, K=-3.5, R=-3.5)

# strands (residue ranges) -------------------------------------------------
B1, B2, B3, B4, B5, B6 = (45, 52), (79, 86), (106, 113), (129, 136), (143, 148), (158, 164)
XS = dict(b3=-9.6, b2=-4.8, b1=0.0, b4=4.8, b6=9.6, b5=14.4)
ROWY = lambda row: 3.3 * (row - 49.0)

def helix(coords, start, end, zsign, top, bot=None, anchor_bottom=None):
    """Place helix residues start..end; axis runs N->C from 'top' downwards."""
    n = end - start + 1
    length = 1.5 * (n - 1)
    if anchor_bottom is not None:           # (x_top, x_bot, y_bot)
        xt, xb, yb = anchor_bottom
        dy = math.sqrt(max(length ** 2 - (xb - xt) ** 2, 1.0))
        p0 = np.array([xt, yb + dy, 10.0 * zsign]); p1 = np.array([xb, yb, 10.0 * zsign])
    else:                                   # top=(x_top,y_top), bot=x_bot
        xt, yt = top; xb = bot
        dy = math.sqrt(max(length ** 2 - (xb - xt) ** 2, 1.0))
        p0 = np.array([xt, yt, 10.0 * zsign]); p1 = np.array([xb, yt - dy, 10.0 * zsign])
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    e1 = np.array([0, 0, -zsign], float)    # towards the sheet
    e2 = np.cross(d, e1)
    w = math.radians(100.0)
    m = sum(HYD[aa(start + k)] * complex(math.cos(w * k), math.sin(w * k)) for k in range(n))
    th0 = -math.atan2(m.imag, m.real)       # hydrophobic moment points at the sheet
    for k in range(n):
        r = 2.3 + 2.0 * SIZE[aa(start + k)]
        th = th0 + w * k
        coords[start + k] = p0 + 1.5 * k * d + r * (math.cos(th) * e1 + math.sin(th) * e2)

def build(o12, o23, o14, o46, s65, faceA, arr):
    c = {}
    rows = {}
    for i in range(B1[0], B1[1] + 1): rows[i] = ('b1', i)
    for i in range(B2[0], B2[1] + 1): rows[i] = ('b2', i - o12)
    for i in range(B3[0], B3[1] + 1): rows[i] = ('b3', i - o23 - o12)
    for i in range(B4[0], B4[1] + 1): rows[i] = ('b4', i - o14)
    for i in range(B6[0], B6[1] + 1): rows[i] = ('b6', i - o46 - o14)
    for i in range(B5[0], B5[1] + 1): rows[i] = ('b5', (s65 - i) - o46 - o14)
    for i, (s, row) in rows.items():
        z = 2.5 * (1 if row % 2 == 0 else -1)           # even rows -> face A (+z)
        c[i] = np.array([XS[s], ROWY(row), z])
    X, Y = faceA, -faceA                                 # face of a3/a4 ; face of a5
    helix(c, 58, 73, X, (0.5, 14.0), -3.0)               # alpha3 (PP-loop helix)
    helix(c, 92, 105, X, (-7.0, 13.0), -11.0)            # alpha4
    if arr == 1:
        helix(c, 170, 182, X, (8.0, 14.0), 9.5)          # alpha6
        helix(c, 115, 127, Y, (0.0, 11.0), 6.0)          # alpha5
        helix(c, 25, 43, Y, None, anchor_bottom=(-9.0, -3.5, -13.0))  # alpha2
    else:
        helix(c, 170, 182, Y, (10.0, 14.0), 11.0)
        helix(c, 115, 127, Y, (-3.0, 11.0), 4.0)
        helix(c, 25, 43, X, None, anchor_bottom=(9.5, 6.0, -13.0))
    return c

score = np.zeros((L + 1, L + 1))
dims = [
    [(34, .5), (32, .25), (33, .25)],          # beta1/beta2 register
    [(27, .7), (26, .15), (28, .15)],          # beta2/beta3 register
    [(84, .5), (85, .35), (83, .15)],          # beta1/beta4 register
    [(28, .4), (27, .3), (29, .3)],            # beta4/beta6 register
    [(305, .2), (306, .2), (307, .2), (308, .2), (309, .2)],  # beta5/beta6 antiparallel
    [(1, .55), (-1, .45)],                     # which sheet face carries alpha3/alpha4
    [(1, .7), (2, .3)],                        # helix arrangement
]
for combo in itertools.product(*dims):
    wgt = float(np.prod([w for _, w in combo]))
    c = build(*[v for v, _ in combo])
    idx = sorted(c); P = np.array([c[i] for i in idx])
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    G = 1.0 / (1.0 + np.exp((D - 6.5) / 1.0))
    for a, i in enumerate(idx):
        for b in range(a + 1, len(idx)):
            j = idx[b]
            if j - i >= 6:
                score[i, j] += wgt * G[a, b] * math.sqrt(SIZE[aa(i)] * SIZE[aa(j)])

for i in range(B5[0], B5[1] + 1):              # beta5 itself is uncertain
    score[i, :] *= 0.6; score[:, i] *= 0.6

# hand-added pairs outside the cartoon (loops, N-terminal helix, C-terminal motif)
HAND = {
    # PP-loop / GxRR loop / top of sheet (shared nucleotide site)
    (57, 138): .30, (53, 137): .25, (56, 139): .22, (57, 86): .28, (53, 86): .2, (57, 162): .18,
    (52, 61): .3, (56, 138): .2, (58, 137): .15,
    # beta2-alpha4 loop (S-I-S-P-F-P-E)
    (61, 91): .30, (62, 91): .25, (65, 91): .2, (61, 88): .2, (84, 91): .25, (86, 93): .25,
    (82, 91): .15, (88, 94): .2, (62, 88): .18,
    # after beta6 (NPLLDW) and alpha6 / C-terminal conserved Y..LY..GY motif
    (166, 174): .2, (135, 166): .2, (133, 166): .15, (167, 175): .15, (163, 174): .2,
    (175, 188): .2, (178, 188): .2, (174, 185): .18, (178, 185): .18, (171, 189): .15,
    (181, 188): .15, (177, 187): .15, (138, 190): .14, (139, 189): .14, (162, 189): .12,
    (169, 189): .12, (56, 190): .1, (185, 193): .12, (139, 168): .15, (162, 168): .2,
    # N-terminal helix alpha1 packing back on alpha2 (antiparallel hairpin)
    (18, 29): .25, (15, 29): .2, (15, 32): .22, (15, 33): .25, (14, 33): .15, (11, 36): .25,
    (12, 36): .15, (11, 33): .18, (8, 40): .25, (8, 36): .2, (7, 40): .18, (8, 37): .15,
    (18, 26): .12, (16, 29): .15, (11, 37): .15, (8, 43): .15, (19, 30): .12, (4, 43): .08,
    # short connections
    (43, 105): .2, (45, 105): .2, (45, 80): .2, (102, 109): .2, (105, 127): .12,
}
for (i, j), s in HAND.items():
    score[i, j] += s

pairs = [(score[i, j], i, j) for i in range(1, L + 1) for j in range(i + 6, L + 1)
         if score[i, j] > 0 and 'G' not in (aa(i), aa(j))]
pairs.sort(reverse=True)
top = pairs[:NPAIRS]
assert len(top) == NPAIRS, len(top)
mx = top[0][0]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_fef4d8_contacts.txt")
with open(out, "w") as f:
    for s, i, j in top:
        f.write(f"{i} {j} {s / mx:.4f}\n")
print("wrote", out, len(top))
