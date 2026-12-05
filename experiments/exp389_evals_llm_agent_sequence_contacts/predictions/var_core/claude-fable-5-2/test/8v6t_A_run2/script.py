#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_2afe93 (sequence only).

Assumed fold: flavodoxin-like / TIR-like alpha/beta sandwich,
parallel sheet order 2-1-3-4-5, helices A,E on face X, helices B,C,(D) on face Y.
A crude idealised 3D layout (strand lattice + helices as cylinders) is built,
side-chain centroids are placed, and pairs are scored by centroid distance
times residue-size weights.  Scores are heuristic ranks, not probabilities.
"""
import math, os

SEQ = ("SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQVVLLGSGNTKRKGSDGVS"
       "FLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPKIIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL")
L = len(SEQ)
NPAIRS = 327
aa = lambda r: SEQ[r - 1]

W = dict(F=1.0, W=1.0, Y=0.95, L=0.95, I=0.95, M=0.95, V=0.8, K=0.65, R=0.75, E=0.65, Q=0.65,
         H=0.7, N=0.5, D=0.5, C=0.6, P=0.45, T=0.5, S=0.33, A=0.4, G=0.02)
REACH = dict(G=0.0, A=1.5, S=1.7, C=2.0, T=2.0, V=2.0, P=2.0, D=2.3, N=2.3, L=2.7, I=2.7,
             E=2.9, Q=2.9, M=3.0, H=2.9, F=3.3, Y=3.6, K=3.5, R=3.8, W=3.6)
POLAR = set('KREQDNSTH')
DX, DY, ZH = 4.8, 3.3, 9.5   # strand spacing, rise per strand residue, helix axis height

def build(b1_shift=0):
    """return {res: (ca_xyz, unit side-chain direction, element)}"""
    pos = {}
    # strands: (first, last, x slot, residue at level 0); even level -> face X (+z)
    strands = {'b1': (10, 16, 0, 10 + b1_shift), 'b2': (34, 39, 1, 34), 'b3': (68, 73, -1, 68),
               'b4': (102, 107, -2, 102), 'b5': (129, 135, -3, 129)}
    for name, (a, b, xs, r0) in strands.items():
        for r in range(a, b + 1):
            lvl = r - r0
            up = 1 if lvl % 2 == 0 else -1
            pos[r] = ((xs * DX, lvl * DY, 0.9 * up), (0, 0, up), name)
    # helices: (first, last, x slot, face(+1=X,-1=Y), level of first res, ref residue, angle of ref)
    helices = {'aA': (17, 31, 0.45, +1, 6.5, 21, -10),
               'aE': (137, 151, -1.9, +1, 6.5, 140, -10),
               'aB': (54, 67, 0.35, -1, 6.2, 60, 0),
               'aC': (86, 100, -1.7, -1, 6.8, 93, 30),
               'aD': (111, 118, -3.5, -1, 6.0, 114, -20)}
    for name, (a, b, xs, face, lv0, ref, th0) in helices.items():
        for r in range(a, b + 1):
            lvl = lv0 - (r - a) * 0.45
            th = math.radians(100 * (r - ref) + th0)
            d = (face * math.sin(th), 0.0, -face * math.cos(th))
            ax = (xs * DX, lvl * DY, face * ZH)
            ca = tuple(ax[k] + 2.3 * d[k] for k in range(3))
            pos[r] = (ca, d, name)
    return pos

def conf(e1, e2):
    s1, s2 = e1[0] == 'b', e2[0] == 'b'
    c = 1.0 if (s1 and s2) else (0.9 if (s1 or s2) else 0.8)
    if 'aD' in (e1, e2):
        c *= 0.5
    return c

def model_scores(b1_shift):
    pos = build(b1_shift)
    cen = {r: tuple(p[0][k] + REACH[aa(r)] * p[1][k] for k in range(3)) for r, p in pos.items()}
    out = {}
    rs = sorted(pos)
    for i in rs:
        for j in rs:
            if j - i < 6 or pos[i][2] == pos[j][2]:
                continue
            d = math.dist(cen[i], cen[j])
            dca = math.dist(pos[i][0], pos[j][0])
            if dca > 13.5:
                continue
            s = math.exp(-max(0.0, d - 3.5) ** 2 / (2 * 2.6 ** 2))
            s *= math.sqrt(W[aa(i)] * W[aa(j)]) * conf(pos[i][2], pos[j][2])
            # a charged/polar residue against an apolar one is a weaker bet than
            # apolar-apolar or polar-polar (salt bridge / H-bond) pairs
            if (aa(i) in POLAR) != (aa(j) in POLAR):
                s *= 0.7
            out[(i, j)] = s
    return out

A = model_scores(0)    # preferred: beta1 X-face = V12/F14 (pairs with I34/F36/F38, V70/L72)
B = model_scores(1)    # alternative beta1 register/parity: X-face = Y11/A13/A15
scores = dict(A)
for k, v in B.items():
    scores[k] = max(scores.get(k, 0.0), 0.5 * v)

# hand-added lower-confidence contacts outside the idealised core model
manual = {
    # BB loop (40-53) folding over top of beta2 / helix B / helix C
    (39, 45): 0.30, (45, 56): 0.30, (45, 88): 0.24, (44, 88): 0.20, (45, 60): 0.20, (46, 56): 0.20,
    (45, 89): 0.18, (44, 56): 0.16, (39, 46): 0.15, (46, 57): 0.14, (42, 56): 0.10, (15, 45): 0.14,
    # polar / salt-bridge pairs
    (35, 63): 0.50, (37, 59): 0.40, (57, 92): 0.40, (61, 92): 0.36, (61, 98): 0.2, (35, 61 - 2): 0.2,
    (16, 40): 0.18, (18, 138): 0.14, (20, 141): 0.2, (23, 145): 0.1, (107, 134): 0.3,
    # beta4-beta5 crossover region (108-128), weak helix D
    (108, 114): 0.20, (108, 118): 0.20, (123, 129): 0.18, (97, 124): 0.16, (97, 119): 0.16,
    (95, 118): 0.16, (95, 114): 0.14, (101, 124): 0.15, (101, 123): 0.14, (119, 130): 0.12,
    (94, 112): 0.10, (118, 124): 0.12,
    # N-terminal tail and C-terminal tail (guessed hairpin 159-162 / 166-170, packs on face X)
    (6, 28): 0.14, (6, 34): 0.12, (6, 32): 0.08, (160, 167): 0.15, (159, 168): 0.08, (158, 169): 0.06,
    (147, 160): 0.10, (151, 160): 0.10, (139, 162): 0.08, (143, 162): 0.08, (151, 167): 0.08,
    (19, 162): 0.06, (22, 170): 0.06, (144, 161): 0.07, (152, 161): 0.06, (129, 151): 0.2,
    (148, 172): 0.05, (161, 170): 0.07, (162, 172): 0.05,
}
for (i, j), v in manual.items():
    i, j = min(i, j), max(i, j)
    if j - i >= 6:
        scores[(i, j)] = max(scores.get((i, j), 0.0), v)

ranked = sorted(scores.items(), key=lambda kv: -kv[1])
# pad if needed with weakest plausible hydrophobic pairs
if len(ranked) < NPAIRS:
    hyd = [r for r in range(1, L + 1) if aa(r) in 'FWYLIMV']
    extra = [((i, j), 0.01 / (1 + abs(j - i))) for i in hyd for j in hyd if j - i >= 6 and (i, j) not in scores]
    ranked += sorted(extra, key=lambda kv: -kv[1])
ranked = ranked[:NPAIRS]
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, 'protein_2afe93_contacts.txt'), 'w') as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.4f}\n")
if __name__ == '__main__':
    print(L, len(ranked), len(scores))
    for (i, j), s in ranked[:110]:
        print(f"{aa(i)}{i}-{aa(j)}{j} {s:.3f}", end=' | ')
