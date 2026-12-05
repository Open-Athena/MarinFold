#!/usr/bin/env python3
"""Heuristic contact prediction for protein_3c5cb5 (sequence only).
Assumed fold: class I SAM-dependent methyltransferase (Rossmann-like),
sheet order 3-2-1-4-5-7-6 (b7 antiparallel), helices Z/A/B on one face,
C/D/E on the other.  Scores are heuristic ranks, not probabilities."""
import math, os
seq = ("GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELPDSEVVLVDRSELMLTQARGRF"
       "ASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREALRPGGVFVNVEQVQGPLPHLESLYDSQHELHVIREQAPAHEW"
       "AAGRERMKFDVCIDLETQLQWLRDAGFRSVDCLAKDFRFATYAGWVS")
L = len(seq); N = 435
aa = lambda i: seq[i-1]
size = dict(G=0.05, A=0.6, S=0.65, T=0.8, P=0.6, D=0.85, N=0.85, C=0.9)       # generic side-chain factor
core = dict(G=0.05, A=0.7, S=0.6, T=0.65, P=0.5, D=0.6, N=0.6, C=0.95, K=0.75, R=0.8, E=0.75, Q=0.8, H=0.8,
            F=1.15, L=1.15, I=1.15, M=1.15, V=1.1, W=1.15, Y=1.1)
fs = lambda i: size.get(aa(i), 1.0)
fc = lambda i: core.get(aa(i), 1.0)
S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    S[(i, j)] = max(S.get((i, j), 0.0), s) + 0.15 * min(S.get((i, j), 0.0), s)

# ---------- 1. sheet: strand ladders --------------------------------------
strands = dict(b1=(50, 54), b2=(73, 78), b3=(96, 101), b4=(113, 118), b5=(145, 152), b6=(210, 215), b7=(219, 228))
def ladder(a, b, kind, k, conf):
    a0, a1 = strands[a]; b0, b1 = strands[b]
    for i in range(a0, a1 + 1):
        j = i + k if kind == 'par' else k - i
        for d, w in ((0, 1.3), (2, 0.5), (-2, 0.5), (1, 0.22), (-1, 0.22)):
            jj = j + d
            if b0 <= jj <= b1:
                add(i, jj, conf * w * fs(i) * fs(jj))
ladder('b1', 'b2', 'par', 23, 1.00)
ladder('b1', 'b4', 'par', 64, 0.95)
ladder('b4', 'b5', 'par', 31, 0.90)
ladder('b2', 'b3', 'par', 24, 0.65)
ladder('b2', 'b3', 'par', 22, 0.55)
ladder('b5', 'b7', 'anti', 371, 0.75)
ladder('b5', 'b7', 'anti', 370, 0.25)
ladder('b6', 'b7', 'anti', 435, 0.75)
ladder('b6', 'b7', 'anti', 434, 0.35)

# ---------- 2. crude 3-D model: helices packed on the sheet ----------------
P = {}   # residue -> (x,y,z) pseudo side-chain centroid ; E[res] = element
E = {}
def strand(name, x, zfun, up):          # up(i) True -> side chain on face X (+y)
    a, b = strands[name]
    for i in range(a, b + 1):
        P[i] = (x, 2.5 if up(i) else -2.5, zfun(i)); E[i] = name
strand('b3', -9.6, lambda i: 3.3 * (i - 99), lambda i: (i - 99) % 2 == 0)
strand('b2', -4.8, lambda i: 3.3 * (i - 75), lambda i: (i - 75) % 2 == 0)
strand('b1', 0.0, lambda i: 3.3 * (i - 52), lambda i: (i - 52) % 2 == 0)
strand('b4', 4.8, lambda i: 3.3 * (i - 116), lambda i: (i - 116) % 2 == 0)
strand('b5', 9.6, lambda i: 3.3 * (i - 147), lambda i: (i - 147) % 2 == 0)
strand('b7', 14.4, lambda i: 3.3 * (224 - i), lambda i: (224 - i) % 2 == 0)
strand('b6', 19.2, lambda i: 3.3 * (i - 211), lambda i: (i - 211) % 2 == 0)
def helix(name, a, b, x, face, zref, ref, direc, buried):
    y = 9.5 * face
    ang = lambda n: direc * 100.0 * (n - ref)
    sx = sum(math.cos(math.radians(ang(n))) for n in buried)
    sy = sum(math.sin(math.radians(ang(n))) for n in buried)
    mean = math.degrees(math.atan2(sy, sx))
    th0 = (270.0 if face > 0 else 90.0) - mean
    for n in range(a, b + 1):
        t = math.radians(th0 + ang(n))
        P[n] = (x + 3.5 * math.cos(t), y + 3.5 * math.sin(t), zref + direc * 1.5 * (n - ref)); E[n] = name
helix('aA', 58, 70, -2.4, +1, 9.0, 58, -1, [61, 64, 65, 68])
helix('aB', 80, 92, -7.6, +1, 8.0, 80, -1, [83, 84, 87, 91])
helix('aZ', 29, 45, 7.2, +1, -8.0, 45, -1, [34, 37, 38, 41, 45])
helix('h1', 17, 27, 16.0, +1, 12.0, 27, +1, [19, 22, 23, 26])
helix('aD', 129, 142, 3.6, -1, -7.0, 142, -1, [133, 134, 137, 140, 141])
helix('aE', 196, 208, 14.0, -1, -6.0, 207, -1, [197, 200, 201, 204])
pairconf = {('aA', 'b1'): .75, ('aA', 'b2'): .75, ('aB', 'b2'): .7, ('aB', 'b3'): .7, ('aA', 'aB'): .6,
            ('aD', 'b1'): .5, ('aD', 'b4'): .65, ('aD', 'b5'): .6, ('aE', 'b5'): .5, ('aE', 'b7'): .65,
            ('aE', 'b6'): .6, ('aD', 'aE'): .55, ('aZ', 'b4'): .35, ('aZ', 'b5'): .35, ('aZ', 'b1'): .25,
            ('aA', 'aZ'): .4, ('aZ', 'h1'): .35, ('h1', 'b5'): .2, ('h1', 'b7'): .28, ('h1', 'b6'): .25,
            ('aA', 'b4'): .2, ('aE', 'b4'): .2}
res = sorted(P)
for a in res:
    for b in res:
        if b - a < 6: continue
        c = pairconf.get((E[a], E[b])) or pairconf.get((E[b], E[a]))
        if not c: continue
        d = math.dist(P[a], P[b])
        g = math.exp(-max(0.0, d - 4.5) ** 2 / (2 * 2.2 ** 2))
        s = c * g * fc(a) * fc(b)
        if s > 0.02: add(a, b, s)

# ---------- 3. hand-placed contacts (loops, insertion, N-term, salt bridges)
manual = [
 # aC-like segment 103-110 and post-b4 loop 119-128 on face Y over b2/b1
 (104,76,.45),(108,74,.40),(108,51,.33),(104,122,.38),(104,120,.30),(108,76,.28),(104,74,.22),
 (108,141,.25),(108,140,.18),(104,134,.2),(122,133,.42),(125,133,.30),(125,134,.32),(122,134,.28),
 (122,76,.28),(120,76,.25),(123,53,.25),(124,53,.18),(125,137,.2),(113,140,.3),(113,141,.3),(113,137,.22),
 (113,108,0),(91,97,.35),(91,104,.15),(98,108,.2),(100,104,0),(120,53,.2),(78,103,.22),(78,120,.15),
 # N-terminal helix hairpin (h1 / aZ) and N-term tail
 (22,34,.38),(26,33,.36),(19,38,.36),(23,34,.3),(19,37,.25),(22,33,.3),(26,32,.25),(27,33,.25),(22,38,.25),
 (19,34,.22),(15,38,.12),(14,22,.2),(13,19,.2),(6,14,.15),(6,22,.15),(8,26,.15),(14,41,.15),(6,19,.12),
 (30,60,.2),(33,60,.2),(30,56,.12),
 # insertion helices 157-176 / 180-190 (lid) : helical hairpin + docking guesses
 (173,182,.32),(173,183,.3),(170,186,.3),(170,183,.22),(170,182,.2),(166,189,.2),(167,186,.22),(163,189,.18),
 (174,181,.15),(169,186,.18),(166,190,.15),(163,190,.15),(160,191,.15),(164,191,.15),(160,193,.12),
 (157,163,.12),(160,219,.15),(164,30,.15),(164,34,.12),(160,30,.12),(157,219,.12),(153,160,.2),(153,219,.2),
 (182,189,.12),(182,191,.22),(189,195,.2),(183,193,.15),
 # 191-196 extended segment against aE / aD
 (195,201,.3),(193,201,.22),(193,203,.2),(195,204,.15),(191,203,.2),(193,134,.18),(195,134,.15),(191,200,.15),
 (195,221,.15),(193,133,.12),
 # C-terminal residues
 (209,221,.3),(209,223,.25),(209,225,.2),(203,227,.3),(204,227,.3),(207,227,.2),(203,214,.2),(203,212,.25),
 (141,227,.2),(137,201,.3),(141,204,.3),(134,197,.28),
 # salt bridges / polar guesses
 (67,81,.2),(68,79,.15),(88,95,.12),(135,139,0),(132,138,.15),(131,198,.18),(138,202,.15),(205,213,.15),
 (188,192,0),(23,31,.18),(24,31,.15),(39,68,.18),(35,67,.12),(210,225,.3),(217,220,0),(151,220,.6),
]
for i, j, s in manual:
    if s > 0: add(i, j, s * math.sqrt(fs(i) * fs(j)) if s < .5 else s)

# ---------- 4. filler: weak generic hydrophobic pairs so the list has N lines
hyd = set('FLIMVWYC')
if len(S) < N + 50:
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            if (i, j) in S: continue
            if aa(i) in hyd and aa(j) in hyd and i in P and j in P:
                d = math.dist(P[i], P[j])
                S[(i, j)] = 0.02 * math.exp(-d / 15.0)

ranked = sorted(S.items(), key=lambda kv: -kv[1])[:N]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_3c5cb5_contacts.txt')
with open(out, 'w') as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s / top:.4f}\n")
print(L, len(S), len(ranked))
