#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_a1a09b (sequence only).
Assumed fold: class III periplasmic binding protein (siderophore-binding lipoprotein,
FhuD/BtuF-like): two Rossmann-like a/b/a domains joined by a long backbone helix.
A crude ideal-geometry model (flat parallel sheets, helices 10 A above/below) plus
rule-based strand ladders and a few manual pairs.  Scores are heuristic ranks only."""
import math, itertools, os
SEQ = ("SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPILAKTVKKAKQVAATDLEAITTLKPDLIVVGSTEENIKQLAEIAPVISIEARKRDYLQVLSDFGRIFNKEGKAKKWLKDWKTKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRGGEIIHQAFHYDAPEKVKTEVFKQGYLSLSQEVLPDYIGDYVVIAAEDDKTGSALYESKLWQSIPAVKKHHVIKVNANVFYFTDPLSLEYQLETLREAILSSEN")
L = len(SEQ); N = 538
aa = lambda i: SEQ[i-1]
SIZE = dict(G=0, A=.45, S=.4, T=.55, P=.5, C=.8, V=.9, I=1., L=1., M=1., F=1.1, Y=1.05, W=1.1,
            K=.75, R=.85, E=.7, Q=.7, D=.5, N=.5, H=.8)
EXT = dict(G=0, A=0, S=.5, T=.7, V=.8, P=.8, C=.8, D=1.2, N=1.2, I=1.4, L=1.5, E=1.9, Q=1.9,
           M=2., H=2., F=2.3, Y=2.6, W=2.8, K=2.6, R=3.2)
HYD = dict(I=1.38, F=1.19, V=1.08, L=1.06, W=.81, M=.64, A=.62, G=.48, C=.29, Y=.6, P=.12, T=-.05,
           S=-.18, H=-.4, E=-.74, N=-.78, Q=-.85, D=-.9, K=-1.5, R=-2.53)
score = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or s <= 0: return
    if aa(i) == 'G' or aa(j) == 'G': return
    score[(i, j)] = max(score.get((i, j), 0), s)
sz = lambda i, j: math.sqrt(SIZE[aa(i)] * SIZE[aa(j)])

# ---- secondary structure / topology ----------------------------------------
# strands: name -> (first, last, anchor residue at y=0, x slot, domain)
STR = {'bx': (69, 73, 70, -2, 'N'), 'b2': (47, 53, 48, -1, 'N'), 'b1': (28, 34, 30, 0, 'N'),
       'b3': (85, 90, 86, 1, 'N'), 'b4': (104, 109, 105, 2, 'N'),
       'bB': (188, 192, 189, -1, 'C'), 'bA': (158, 164, 159, 0, 'C'),
       'bC': (219, 225, 220, 1, 'C'), 'bD': (250, 254, 251, 2, 'C')}
# helices: name -> (first, last, x(A), face(+1=A,-1=B), y of first residue, domain, conf)
HEL = {'a0': (58, 67, -12.0, +1, 14.0, 'N', .45), 'a1': (36, 45, -2.4, +1, 13.3, 'N', .8),
       'a4': (112, 126, 7.2, +1, 15.0, 'N', .7), 'a2': (75, 83, -2.4, -1, 12.6, 'N', .75),
       'a3': (93, 103, 7.2, -1, 14.1, 'N', .8),
       'a6': (181, 188, -2.4, +1, 11.5, 'C', .65), 'a9': (264, 280, 7.2, +1, 16.5, 'C', .65),
       'a7': (205, 213, -2.4, -1, 13.0, 'C', .65), 'a8': (232, 243, 7.2, -1, 15.0, 'C', .7)}
LADDERS = [('b1', 'b3', 1.0), ('b3', 'b4', 1.0), ('b1', 'b2', .9), ('b2', 'bx', .45),
           ('bA', 'bC', .95), ('bC', 'bD', .95), ('bA', 'bB', .45)]

# ---- 1. parallel strand ladders (rule based, register spread) ---------------
for a, b, conf in LADDERS:
    fa, la, aa_, _, _ = STR[a]; fb, lb, ab, _, _ = STR[b]
    for i in range(fa, la + 1):
        for j in range(fb, lb + 1):
            k = (i - aa_) - (j - ab)
            w = {0: 1.0, 2: .4, -2: .4, 1: .22, -1: .22}.get(k)
            if w is None: continue
            edge = .7 if (i in (fa, la) or j in (fb, lb)) else 1.0
            add(i, j, conf * w * edge * sz(i, j))

# ---- 2. crude 3-D model for helix/sheet and helix/helix packing ------------
def build(flip):
    pos = {}  # res -> (centroid xyz, domain, element, conf)
    for nm, (f, l, anc, slot, dom) in STR.items():
        for r in range(f, l + 1):
            up = 1 if (r - anc) % 2 == 0 else -1
            up *= -1 if flip else 1
            z = up * (1.5 + EXT[aa(r)])
            pos[r] = ((slot * 4.8, 3.3 * (r - anc), z), dom, nm, 1.0)
    for nm, (f, l, x, face, y0, dom, conf) in HEL.items():
        # hydrophobic moment -> phase so that the apolar face points at the sheet
        mx = sum(HYD[aa(r)] * math.cos(math.radians(100 * (r - f))) for r in range(f, l + 1))
        my = sum(HYD[aa(r)] * math.sin(math.radians(100 * (r - f))) for r in range(f, l + 1))
        ph0 = -math.atan2(my, mx)
        for r in range(f, l + 1):
            ph = ph0 + math.radians(100 * (r - f))
            rad = 3.3 + EXT[aa(r)]
            # helix runs toward -y; u points to sheet (-face*z), v = d x u
            ux, uz = 0.0, -face
            vx, vz = face * 1.0, 0.0     # d=(0,-1,0); d x u = (-1*uz, 0, 0)... sign folded in
            px = x + rad * (math.cos(ph) * ux + math.sin(ph) * vx)
            pz = face * 10.0 + rad * (math.cos(ph) * uz + math.sin(ph) * vz)
            pos[r] = ((px, y0 - 1.5 * (r - f), pz), dom, nm, conf)
    return pos
for flip, fw in ((False, 1.0), (True, .5)):
    pos = build(flip)
    for i, j in itertools.combinations(sorted(pos), 2):
        (pi, di, ei, ci), (pj, dj, ej, cj) = pos[i], pos[j]
        if di != dj or ei == ej: continue
        if ei in STR and ej in STR: continue          # ladders handled above
        d = math.dist(pi, pj)
        g = 1 / (1 + math.exp((d - 6.0) / 1.3))
        conf = min(ci, cj) * (.6 if (ei in HEL and ej in HEL) else 1.0)
        hyd = 1.0 if (HYD[aa(i)] > 0 and HYD[aa(j)] > 0) else .6
        add(i, j, .85 * fw * conf * g * hyd * sz(i, j))

# ---- 3. manual pairs: backbone helix, hairpins, loops ----------------------
MAN = [  # a4 / backbone-helix N half
    (122, 135, .40), (122, 136, .36), (125, 136, .30), (119, 139, .36), (122, 139, .32),
    (118, 139, .28), (125, 132, .25), (126, 135, .28), (115, 139, .22), (119, 136, .30),
    (126, 132, .22), (115, 143, .20), (119, 143, .20), (116, 139, .22),
    # backbone-helix C half vs C domain (bA start, bC lead-in, C-terminal helix)
    (153, 160, .30), (150, 160, .26), (150, 158, .22), (153, 217, .24), (150, 217, .24),
    (146, 217, .20), (153, 216, .20), (150, 279, .24), (146, 279, .24), (146, 278, .22),
    (153, 278, .20), (146, 275, .20), (143, 279, .16), (139, 279, .16), (150, 275, .18),
    (146, 271, .16), (149, 275, .18), (142, 272, .15),
    # C-domain hairpin 162-166 / 170-173
    (163, 172, .40), (165, 171, .38), (163, 173, .28), (162, 173, .30), (165, 172, .22),
    (161, 173, .18), (160, 173, .20), (163, 171, .22),
    # N-terminal hairpin and its packing on the bx/b2 edge
    (17, 23, .28), (17, 24, .22), (18, 25, .24), (14, 27, .20), (17, 26, .18), (19, 25, .20),
    (14, 29, .18), (14, 71, .15), (17, 49, .14), (19, 51, .14), (17, 71, .15), (20, 54, .14),
    (23, 49, .14), (23, 71, .14), (19, 60, .13), (20, 61, .13),
    # loops after bD and around bB
    (259, 265, .26), (261, 267, .24), (258, 251, .22), (252, 259, .22), (254, 261, .2),
    (260, 269, .2), (201, 208, .2), (196, 190, .18), (200, 206, .18), (201, 190, .2),
    (216, 205, .22), (217, 208, .22), (217, 160, .22), (216, 160, .18), (217, 221, 0),
    (171, 183, .2), (173, 184, .2), (172, 188, .16), (177, 184, .16), (173, 188, .16),
    # salt bridges / polar guesses on helix-helix or strand surfaces
    (29, 85, .22), (109, 113, 0), (111, 121, .15), (114, 137, .15), (124, 138, .15),
    (253, 268, .22), (253, 272, .2), (226, 238, .16), (219, 248, .16), (45, 111, .12)]
for i, j, s in MAN: add(i, j, s)

# ---- 4. filler: weak same-domain apolar pairs so the list has N lines ------
dom = lambda r: 'N' if r <= 140 else 'C'
core = [r for r in range(1, L + 1) if aa(r) in 'VILMFYW']
for i, j in itertools.combinations(core, 2):
    if j - i >= 6 and dom(i) == dom(j) and (i, j) not in score:
        score[(i, j)] = .02 * sz(i, j) / (1 + abs(j - i) / 60)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_a1a09b_contacts.txt')
with open(out, 'w') as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(L, len(ranked))
