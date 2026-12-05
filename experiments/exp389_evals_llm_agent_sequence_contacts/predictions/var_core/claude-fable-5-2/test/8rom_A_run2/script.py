#!/usr/bin/env python3
"""Heuristic contact prediction for protein_fef4d8 (sequence only).
Fold hypothesis: PAPS-reductase-like / PP-loop adenine-nucleotide alpha-hydrolase
(FAD synthase-like) Rossmann-type a/b/a sandwich.  A crude 3-layer coordinate
model (side-chain centroids) is built from assumed secondary structure, strand
order 3-2-1-4-6(-5) and helix placement; pairs are scored by centroid distance.
Scores are heuristic ranks, not probabilities."""
import math, os
seq = ("GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRKLPDVPNPL"
       "QILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYSCSLCPFSPTDPGWPAF"
       "MRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT")
L = len(seq); N = 384
aa = lambda i: seq[i-1]
size = dict(G=0.05, A=0.5, S=0.45, T=0.6, P=0.5, C=0.8, D=0.7, N=0.7)
sw = lambda i: size.get(aa(i), 1.0)
hyd = dict(A=.5, V=1, I=1, L=1, M=1, F=1, W=1, Y=.7, C=.7, D=-1, E=-1, K=-1, R=-1, N=-1, Q=-.8,
           S=-.2, T=-.1, G=0, P=0, H=-.3)

# ---- strands: name -> (first, last, end-aligned residue, x position, confidence)
DX = 4.8
strands = {  # parallel strands, C-terminal ends aligned at z=0
    'b1': (46, 53, 52, 0 * DX, 1.0),
    'b2': (79, 87, 86, -1 * DX, 1.0),
    'b3': (105, 112, 111, -2 * DX, 1.0),
    'b4': (129, 137, 136, 1 * DX, 1.0),
    'b6': (157, 164, 163, 2 * DX, 0.7),
}
# ---- helices: name -> (first, last, x, z of first residue, confidence, face(+1=X,-1=Y))
helices = {
    'a1': (24, 44, 12.0, 12.0, 0.40, +1),
    'a2': (58, 72, 2.0, 4.0, 0.60, +1),
    'a3': (92, 105, -8.0, 3.0, 0.60, +1),
    'a4': (115, 127, -4.0, 2.0, 0.55, -1),
    'a5': (170, 182, 7.0, 3.0, 0.45, -1),
}

def build(flip):
    """return {res: (x,y,z,element,conf)}; flip=-1 swaps the helix layers."""
    P = {}
    for nm, (a, b, e, x, c) in strands.items():
        for i in range(a, b + 1):
            y = 3.0 if (e - i) % 2 == 0 else -3.0
            P[i] = (x, y, -3.3 * (e - i), nm, c)
    # b5: antiparallel hairpin partner of b6, pairing i + j = 308, on the outer edge
    for i in range(143, 151):
        j = 308 - i
        y = 3.0 if (163 - j) % 2 == 0 else -3.0
        P[i] = (3 * DX, y, -3.3 * (163 - j), 'b5', 0.5)
    for nm, (a, b, x, z0, c, face) in helices.items():
        f = face * flip
        best = None
        for ph in range(0, 360, 10):       # choose phase: hydrophobic side faces the sheet
            m = sum(hyd[aa(i)] * (-f) * math.sin(math.radians(ph + 100 * (i - a))) for i in range(a, b + 1))
            if best is None or m > best[0]: best = (m, ph)
        ph = best[1]
        for i in range(a, b + 1):
            t = math.radians(ph + 100 * (i - a))
            P[i] = (x + 5.0 * math.cos(t), f * 10.0 + 5.0 * math.sin(t), z0 - 1.5 * (i - a), nm, c)
    return P

S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    if s > S.get((i, j), 0): S[(i, j)] = s

for flip, wflip in ((+1, 1.0), (-1, 0.5)):      # preferred layer assignment, and the mirror hedge
    P = build(flip)
    ids = sorted(P)
    for u in range(len(ids)):
        for v in range(u + 1, len(ids)):
            i, j = ids[u], ids[v]
            if j - i < 6: continue
            xi, yi, zi, ei, ci = P[i]; xj, yj, zj, ej, cj = P[j]
            if ei == ej: continue
            d = math.dist((xi, yi, zi), (xj, yj, zj))
            g = 1.0 / (1.0 + math.exp((d - 6.5) / 1.5))
            both_strand = ei[0] == 'b' and ej[0] == 'b'
            w = ci * cj * sw(i) * sw(j) * (1.0 if both_strand else wflip)
            if not both_strand and hyd[aa(i)] > 0.4 and hyd[aa(j)] > 0.4: w *= 1.25
            if both_strand:   # core hydrophobic ladder pairs first, polar strand-end pairs slightly lower
                for r in (i, j):
                    if hyd[aa(r)] < 0: w *= 0.88
                    if abs(P[r][2]) > 14.0 or P[r][2] > 0.1: w *= 0.85
            if not both_strand and (hyd[aa(i)] < -0.5 and hyd[aa(j)] > 0.4 or hyd[aa(j)] < -0.5 and hyd[aa(i)] > 0.4): w *= 0.6
            add(i, j, g * w)

# ---- manual additions (same heuristic scale) -------------------------------------------
manual = [
    # alternative: b5 inserted antiparallel next to b4 (i+j=277)
    (134, 143, .25), (132, 145, .20), (130, 147, .25), (133, 144, .12),
    # cysteine cluster (CxxC 145/148 + C186, C58, C49): possible disulfide / metal site
    (145, 186, .30), (148, 186, .30), (58, 148, .20), (49, 58, .25), (58, 145, .15),
    # active-site polar cluster at C-terminal edge of sheet (PP-loop, Arg-loop, FPE motif)
    (57, 138, .30), (57, 139, .25), (56, 93, .20), (86, 93, .30), (162, 168, .25),
    (53, 137, .20), (139, 168, .20), (141, 162, .25), (56, 138, .15), (86, 113, .20),
    # buried loop hydrophobics
    (88, 94, .30), (88, 97, .25), (91, 97, .30), (91, 98, .20), (88, 116, .25), (91, 116, .20),
    (85, 91, .25), (84, 91, .15), (166, 174, .25), (167, 174, .30), (167, 175, .20), (169, 175, .20),
    (157, 169, .20), (150, 157, .20), (157, 166, .20), (160, 167, .20), (135, 166, .22), (73, 80, .22),
    (45, 130, .22), (45, 82, .15), (76, 82, .15), (65, 76, .2), (69, 76, .2),
    # C-terminal tail packing back on a5 / b5-b6
    (181, 188, .20), (178, 187, .20), (177, 188, .18), (182, 189, .15), (175, 185, .18),
    (147, 187, .15), (150, 189, .15), (160, 185, .15), (171, 189, .15), (189, 196, .12), (185, 193, .12),
    # N-terminal helix a0 (5-20) as antiparallel hairpin on a1
    (18, 25, .25), (15, 29, .30), (11, 33, .25), (8, 36, .25), (14, 30, .15), (12, 32, .15),
    (18, 29, .18), (15, 25, .15), (8, 40, .12), (4, 40, .10), (16, 28, .12),
]
for i, j, s in manual: add(i, j, s)

# ---- generic fallback so that the list always reaches N ---------------------------------
big = set('FWYLIMV')
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in S and aa(i) in big and aa(j) in big:
            add(i, j, 0.02 + 0.02 * math.exp(-abs(j - i - 30) / 40.0))

rank = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(rank) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_fef4d8_contacts.txt')
with open(out, 'w') as f:
    for (i, j), s in rank:
        f.write(f"{i} {j} {s:.4f}\n")
print("wrote", out, len(rank))
