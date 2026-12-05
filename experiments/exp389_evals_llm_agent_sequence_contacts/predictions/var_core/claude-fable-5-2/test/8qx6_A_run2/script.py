#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_d37529 (sequence only).

Assumed fold: CBM-like beta jelly-roll sandwich.
  sheet 1 (x order): A(2-8)? A'(10-15) B(20-27) I(139-149) D(50-59) G(94-103)
  sheet 2 (x order): A? J(156-164) C(38-45) H(107-116) E(68-77) F(79-88)
A coarse 3-D lattice model of the sandwich is built for an ensemble of strand
registers (weighted alternatives); side-chain-centroid proximity is averaged
over the ensemble and multiplied by residue-size factors. Scores are heuristic
ranks, not probabilities.
"""
import os, math, random
import numpy as np

SEQ = ("DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKTITMKVYSEVAYQVLFKLE"
       "TGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQYDEISIFLDFAGFTAGDFYIDDIEQN")
L = len(SEQ)
NPAIRS = 314
aa = lambda i: SEQ[i - 1]

SC_LEN = dict(G=0.0, A=1.5, S=1.8, T=2.0, V=2.0, P=1.9, C=2.0, L=2.6, I=2.6, N=2.5, D=2.5,
              M=3.0, E=3.1, Q=3.1, K=3.5, H=3.1, F=3.5, Y=3.8, W=3.9, R=4.0)
TYPE_F = dict(G=0.0, A=0.45, S=0.5, T=0.65, P=0.6, D=0.6, N=0.65, C=1.0, V=0.95,
              E=0.85, Q=0.85, K=0.85, R=0.9, H=0.85, L=1.1, I=1.1, M=1.1, F=1.2, Y=1.2, W=1.2)

RANGES = dict(A=(2, 8), Ap=(10, 15), B=(20, 27), C=(38, 45), D=(50, 59), E=(68, 77),
              F=(79, 88), G=(94, 103), H=(107, 116), I=(139, 149), J=(156, 164))

def pick(opts):
    r, acc = random.random(), 0.0
    for v, w in opts:
        acc += w
        if r <= acc:
            return v
    return opts[-1][0]

def child(par, S):
    s, c, p = par
    return (-s, S - c, int(round(S - p)) % 2)

def build():
    """one sample of the sandwich; returns dict res -> (xyz centroid)"""
    st = {}
    # sheet 2 reference: strand E, runs +y, odd residues face the core
    st['E'] = (1, 73.0, 1)
    st['F'] = child(st['E'], pick([(154, .7), (156, .3)]))
    st['H'] = child(st['E'], pick([(184, .5), (186, .5)]))
    st['C'] = child(st['H'], pick([(154, .3), (156, .25), (152, .15), (155, .15), (153, .15)]))
    st['J'] = child(st['C'], pick([(200, .2), (201, .2), (202, .2), (203, .2), (204, .2)]))
    # sheet 1 reference: strand D, runs -y, even residues face the core
    d0 = pick([(53, .25), (54, .5), (55, .25)]) + random.uniform(-0.7, 0.7)
    st['D'] = (-1, d0, 0)
    st['I'] = child(st['D'], pick([(201, .5), (199, .35), (203, .15)]))
    st['G'] = child(st['D'], pick([(155, .5), (153, .4), (157, .1)]))
    st['B'] = child(st['I'], pick([(170, .4), (168, .4), (166, .1), (172, .1)]))
    st['Ap'] = child(st['B'], pick([(35, .5), (37, .25), (33, .25)]))
    sheet = dict(Ap=1, B=1, I=1, D=1, G=1, J=2, C=2, H=2, E=2, F=2)
    xi = dict(Ap=0, B=1, I=2, D=3, G=4, J=0, C=1, H=2, E=3, F=4)
    if random.random() < 0.5:           # N-terminal strand: hairpin with A' ...
        st['A'] = child(st['Ap'], 20); sheet['A'] = 1; xi['A'] = -1
    else:                               # ... or pairs with C-terminal strand J
        st['A'] = child(st['J'], pick([(163, .25), (164, .25), (165, .25), (166, .25)]))
        sheet['A'] = 2; xi['A'] = -1
    xs1 = random.gauss(0, 1.5)
    pos = {}
    for name, (lo, hi) in RANGES.items():
        s, c, p = st[name]
        for i in range(lo, hi + 1):
            inward = (i % 2 == p)
            z0 = 5.0 if sheet[name] == 1 else -5.0
            toward = -1.0 if sheet[name] == 1 else 1.0
            d = SC_LEN[aa(i)]
            z = z0 + (toward if inward else -toward) * d
            x = 4.8 * xi[name] + (xs1 if sheet[name] == 1 else 0.0)
            y = s * 3.3 * (i - c)
            pos[i] = (x, y, z)
    return pos

def main():
    random.seed(7)
    NS = 3000
    acc = np.zeros((L + 1, L + 1))
    for _ in range(NS):
        pos = build()
        idx = sorted(pos)
        P = np.array([pos[i] for i in idx])
        D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        pr = 1.0 / (1.0 + np.exp((D - 6.3) / 0.9))
        for a, i in enumerate(idx):
            acc[i, idx] += pr[a]
    acc /= NS

    score = {}
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            f = TYPE_F[aa(i)] * TYPE_F[aa(j)]
            s = acc[i, j] * f
            if s <= 0:
                continue
            a, b = aa(i), aa(j)
            if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'):
                s *= 1.25
            if a in 'FYW' and b in 'FYW':
                s *= 1.1
            score[(i, j)] = s

    # ---- hand-added low-confidence loop / edge contacts -------------------
    def add(i, j, s):
        if i > j: i, j = j, i
        if j - i >= 6 and TYPE_F[aa(i)] > 0 and TYPE_F[aa(j)] > 0:
            score[(i, j)] = max(score.get((i, j), 0.0), s)
    # D-E loop hydrophobics (I62, F64) plug the bottom of the core
    for r, s in ((62, .16), (64, .18)):
        for q in (58, 85, 87, 115, 143, 69, 97, 56):
            add(r, q, s)
    add(62, 87, .2); add(64, 115, .2); add(64, 143, .19)
    # I-J loop F152 caps the top of the core
    for q in (149, 21, 75, 79, 109, 52, 108, 12):
        add(152, q, .13)
    # F-G loop M91
    for q in (87, 85, 62, 97, 64):
        add(91, q, .12)
    # long H-I loop (117-139) hydrophobics pack on bottom / sheet-1 face
    for r in (122, 123, 134, 135):
        for q in (115, 140, 143, 87, 62, 64, 27, 34, 57, 146, 113):
            add(r, q, .10)
    add(122, 134, .12); add(123, 135, .1); add(122, 135, .1); add(123, 134, .1)
    add(34, 27, .1); add(34, 25, .1); add(34, 143, .09); add(34, 115, .09); add(34, 41, .1)
    # putative edge Ca/acidic cluster: beta1 (D11,E13) with C-terminal D160/D161/E163
    for r in (11, 13):
        for q in (160, 161, 163):
            add(r, q, .14)
    # N-terminal hydrophobics vs C-terminal strand
    for r in (2, 4, 6, 8):
        for q in (157, 158, 159, 162):
            add(r, q, .09)

    ranked = sorted(score.items(), key=lambda kv: -kv[1])[:NPAIRS]
    assert len(ranked) == NPAIRS
    top = ranked[0][1]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_d37529_contacts.txt")
    with open(out, "w") as fh:
        for (i, j), s in ranked:
            fh.write(f"{i} {j} {s / top:.4f}\n")
    print("wrote", out, len(ranked))

if __name__ == "__main__":
    main()
