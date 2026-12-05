#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_fef4d8 (sequence only).

Recognised as a PAPS-reductase-like / FAD-synthetase (FMN adenylyltransferase)
domain of the adenine-nucleotide alpha-hydrolase superfamily (PP-loop NGGKD).
A crude 3-D cartoon of that Rossmann-like alpha/beta/alpha sandwich is built:
  sheet order  b3-b2-b1-b4-b5-(b5')  (five parallel strands + one antiparallel edge)
  face A: a3, a2, a1, a0      face B: a4 (diagonal crossover), a5
Side-chain centroids are placed, and pairs are ranked by centroid distance
times residue-type and element-confidence weights.  Scores are heuristic ranks,
not probabilities.
"""
import math, os, itertools

SEQ = ("GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRK"
       "LPDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPY"
       "SCSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT")
L = len(SEQ)
NPAIRS = 384
aa = lambda i: SEQ[i - 1]

# side-chain reach beyond C-beta (A) and contact propensity
EXT = dict(G=0, A=0.3, S=0.6, T=0.9, C=1.0, P=0.9, V=1.1, D=1.4, N=1.4, I=1.8, L=1.9,
           M=2.2, E=2.2, Q=2.2, H=2.2, F=2.6, Y=2.9, W=3.0, K=2.8, R=3.2)
PROP = dict(G=0.03, A=0.5, S=0.5, T=0.6, C=0.8, P=0.5, V=0.95, D=0.65, N=0.65, I=1.0,
            L=1.0, M=1.0, E=0.8, Q=0.8, H=0.85, F=1.05, Y=1.05, W=1.05, K=0.8, R=0.85)
HYD = dict(G=0.0, A=0.5, S=-0.3, T=-0.1, C=0.8, P=-0.3, V=1.0, D=-1.2, N=-1.0, I=1.2,
           L=1.2, M=0.9, E=-1.2, Q=-0.9, H=-0.3, F=1.3, Y=0.6, W=1.0, K=-1.3, R=-1.2)

coords, elem = {}, {}

# ---------------- beta sheet (strands along +y, sheet in z=0) ----------------
# name: (first, last, x position, y-reference function, residues with z>0 parity)
RISE = 3.3
def strand(name, first, last, x, yfun, up_parity):
    for i in range(first, last + 1):
        sgn = 1 if i % 2 == up_parity else -1      # face A (z>0) / face B (z<0)
        z = sgn * (1.0 + EXT[aa(i)])
        coords[i] = (x, yfun(i), z)
        elem[i] = name
# registers (parallel, ends aligned): b1 i <-> b2 i+33 ; b2 j <-> b3 j+27 ;
# b1 i <-> b4 i+83 ; b4 k <-> b5 k+29 ; b5' antiparallel to b5 with i+j=310
strand('b1', 47, 52, 0.0,  lambda i: RISE * (i - 50), 0)   # L48,V50,F52 on face A
strand('b2', 80, 86, -4.8, lambda i: RISE * (i - 83), 1)   # Q81,L83,I85 on face A
strand('b3', 107, 113, -9.6, lambda i: RISE * (i - 110), 0)
strand('b4', 130, 136, 4.8, lambda i: RISE * (i - 133), 1)
strand('b5', 159, 164, 9.6, lambda i: RISE * (i - 162), 0)
strand('b5p', 145, 151, 14.4, lambda i: RISE * ((310 - i) - 162), 0)

# ---------------- helices ----------------
def helix(name, first, last, p0, p1, target):
    n = last - first + 1
    u = [b - a for a, b in zip(p0, p1)]
    nu = math.sqrt(sum(c * c for c in u)); u = [c / nu for c in u]
    mid = [(a + b) / 2 for a, b in zip(p0, p1)]
    t = [b - a for a, b in zip(mid, target)]
    d = sum(a * b for a, b in zip(t, u)); e1 = [a - d * b for a, b in zip(t, u)]
    n1 = math.sqrt(sum(c * c for c in e1)); e1 = [c / n1 for c in e1]
    e2 = [u[1]*e1[2]-u[2]*e1[1], u[2]*e1[0]-u[0]*e1[2], u[0]*e1[1]-u[1]*e1[0]]
    # phase that points the hydrophobic moment at the target
    best = max(range(0, 360, 5), key=lambda th0: sum(
        HYD[aa(first + k)] * math.cos(math.radians(th0 + 100 * k)) for k in range(n)))
    for k in range(n):
        i = first + k
        ax = [m + c * 1.5 * (k - (n - 1) / 2) for m, c in zip(mid, u)]
        th = math.radians(best + 100 * k); r = 3.3 + EXT[aa(i)]
        coords[i] = tuple(a + r * (math.cos(th) * x1 + math.sin(th) * x2)
                          for a, x1, x2 in zip(ax, e1, e2))
        elem[i] = name
ZA, ZB = 9.5, -9.5
helix('a0', 5, 20,   (17, -4, ZA - 1), (17, 19, ZA - 1), (9, 8, 3))
helix('a1', 24, 45,  (9, 20, ZA), (4.5, -12, ZA), (6, 4, 0))
helix('a2', 58, 71,  (-1, 10, ZA), (-2.5, -9.5, ZA), (-1.5, 0, 0))
helix('a3', 92, 106, (-9, 10, ZA), (-10.5, -11, ZA), (-7, 0, 0))
helix('a4', 115, 127, (-8, 8, ZB), (3, -9, ZB), (-2, 0, 0))
helix('a5', 170, 182, (11, 10, ZB), (13, -8, ZB), (10, 0, 0))

# ---------------- confidence weights for element pairs ----------------
W = {('b1','b2'):1.0, ('b1','b4'):1.0, ('b2','b3'):0.9, ('b4','b5'):0.8, ('b5','b5p'):0.4,
     ('a2','b1'):0.62, ('a2','b2'):0.62, ('a2','a3'):0.6, ('a3','b2'):0.6, ('a3','b3'):0.6,
     ('a4','b1'):0.55, ('a4','b2'):0.55, ('a4','b3'):0.45, ('a4','b4'):0.5,
     ('a1','b1'):0.4, ('a1','b4'):0.42, ('a1','b5'):0.4, ('a1','a2'):0.42, ('a0','a1'):0.45,
     ('a0','b5'):0.2, ('a0','b5p'):0.2, ('a5','b5'):0.42, ('a5','b5p'):0.35, ('a5','b4'):0.4,
     ('a4','a5'):0.35, ('a1','b5p'):0.2}
def w(e1, e2):
    return W.get((e1, e2), W.get((e2, e1), 0.15))

scores = {}
for i, j in itertools.combinations(sorted(coords), 2):
    if j - i < 6 or elem[i] == elem[j]:
        continue
    d = math.dist(coords[i], coords[j])
    s = 1.0 / (1.0 + math.exp((d - 6.3) / 1.3))
    f = PROP[aa(i)] * PROP[aa(j)]
    if HYD[aa(i)] > 0.4 and HYD[aa(j)] > 0.4:
        f *= 1.15
    if (aa(i) in 'KR' and aa(j) in 'DE') or (aa(i) in 'DE' and aa(j) in 'KR'):
        f *= 1.25
    if (aa(i) in 'KR' and aa(j) in 'KR') or (aa(i) in 'DE' and aa(j) in 'DE'):
        f *= 0.5
    scores[(i, j)] = s * f * w(elem[i], elem[j])

# ---------------- explicit extras not covered by the cartoon ----------------
extra = {
    # helix a1 C-term / b1 N-term junction with bottoms of b2, b4 and helix ends
    (43, 73): 0.30, (40, 69): 0.30, (45, 130): 0.30, (45, 80): 0.25, (43, 130): 0.22,
    (73, 80): 0.12, (69, 80): 0.28, (73, 105): 0.25, (69, 105): 0.25,
    # active-site cluster at the C-terminal edge of the sheet (PP-loop, RR, D)
    (57, 138): 0.24, (53, 138): 0.18, (56, 141): 0.22, (57, 139): 0.18, (86, 141): 0.15,
    (52, 88): 0.25, (52, 91): 0.22, (61, 91): 0.25, (88, 97): 0.15, (61, 88): 0.2,
    (135, 166): 0.28, (133, 166): 0.2, (135, 169): 0.22, (163, 175): 0.3,
    # b5 -> a5 -> C-terminal YCILYDRGY segment
    (166, 175): 0.2, (167, 174): 0.2, (169, 185): 0.2, (171, 187): 0.2, (174, 188): 0.25,
    (178, 187): 0.25, (175, 189): 0.2, (147, 187): 0.2, (150, 178): 0.2, (157, 171): 0.2,
    (150, 157): 0.2, (143, 163): 0.2, (147, 161): 0.22, (145, 163): 0.2,
    # alternative registers (hedge)
    (50, 84): 0.3, (48, 82): 0.3, (133, 161): 0.3, (135, 163): 0.3, (83, 109): 0.28,
    (50, 134): 0.25, (52, 136 - 2): 0.2, (48, 132): 0.2,
    (120, 181): 0.15, (123, 178): 0.15, (116, 84): 0.0,
}
for (i, j), s in extra.items():
    if i > j: i, j = j, i
    if j - i >= 6 and s > 0:
        scores[(i, j)] = max(scores.get((i, j), 0), s)

ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:NPAIRS]
assert len(ranked) == NPAIRS
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_fef4d8_contacts.txt')
with open(out, 'w') as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print("wrote", out, len(ranked))
