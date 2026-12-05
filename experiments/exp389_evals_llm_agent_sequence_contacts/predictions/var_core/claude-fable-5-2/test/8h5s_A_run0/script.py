#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_4c435d (sequence only).

Recognised as a HAD-superfamily hydrolase of the beta-phosphoglucomutase type
(motif I DxDG-TDT, motif II VVSSS, motif III GKPAPD, motif IV FEDA).
Model: Rossmann-like core (parallel sheet, strand order 6-5-4-1-2-3) plus an
inserted four-helix cap.  Scores are heuristic ranks, not probabilities.
"""
import math, os
from collections import defaultdict

SEQ = ("MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGEKFVPFDPAADYHTYVDGKKR"
       "EDGVRSFLSSRAIEIPDGSPDDPGAAETVYGLGNRKNDMLLKLMRDDGAQVFDGSRRYLEAVTAAGLGVAVVSSSANTRD"
       "VLATTGLDRFVQQRVDGVTLREEHIAGKPAPDSFMRAAEMLGVTPDAAAVFEDALSGVAAGRAGNFAVVVGINRTGRAAQ"
       "AAQLRRHGADVVVTDLAELL")
L = len(SEQ); N = 494
aa = lambda i: SEQ[i-1]

# general side-chain contact propensity (sheet / polar pairs)
PG = dict(G=0.0, A=0.45, S=0.5, T=0.6, C=0.8, D=0.6, N=0.6, E=0.7, Q=0.7, K=0.7, R=0.8,
          H=0.8, P=0.4, V=0.9, I=1.0, L=1.0, M=1.0, F=1.0, Y=1.0, W=1.0)
# hydrophobic packing propensity (helix packing)
PH = dict(G=0.05, A=0.5, S=0.3, T=0.45, C=0.8, D=0.25, N=0.25, E=0.35, Q=0.35, K=0.4,
          R=0.5, H=0.5, P=0.3, V=0.9, I=1.0, L=1.0, M=1.0, F=1.0, Y=1.0, W=1.0)
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5,
          L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)

S = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or s <= 0: return
    S[(i, j)] = max(S[(i, j)], s)

# ---------------- burial: helix facing from hydrophobic moment -------------
def facing(a, b):
    sx = sy = 0.0
    for i in range(a, b+1):
        t = math.radians(100.0*i)
        sx += KD[aa(i)]*math.cos(t); sy += KD[aa(i)]*math.sin(t)
    phi = math.atan2(sy, sx)
    return {i: 0.25 + 0.75*max(0.0, math.cos(math.radians(100.0*i) - phi)) for i in range(a, b+1)}

# ---------------- core sheet (all parallel), order 6-5-4-1-2-3 -------------
# strand: (first, last, reference residue at common "top" level)
STR = {1: (21, 27, 27), 2: (147, 153, 153), 3: (170, 176, 176),
       4: (207, 213, 213), 5: (226, 231, 232), 6: (250, 254, 256)}
# face X (N-side helices aA, aB) parity per strand; other parity = face Y
XPAR = {1: 0, 2: 0, 3: 1, 4: 0, 5: 1, 6: 1}
zs = lambda s, i: 3.3*(i - STR[s][2])
face = lambda s, i: 'X' if i % 2 == XPAR[s] else 'Y'

def sheet(sa, sb, base, alt):
    for i in range(STR[sa][0], STR[sa][1]+1):
        for j in range(STR[sb][0], STR[sb][1]+1):
            d = abs((i - STR[sa][2]) - (j - STR[sb][2]))
            w = {0: 1.0, 1: alt, 2: 0.35, 3: 0.08}.get(d, 0)
            add(i, j, base*w*(PG[aa(i)]*PG[aa(j)])**0.75)
sheet(1, 2, 0.60, 0.20); sheet(1, 4, 0.60, 0.20); sheet(4, 5, 0.52, 0.25)
sheet(2, 3, 0.36, 0.55); sheet(5, 6, 0.36, 0.55)

# ---------------- core helices (antiparallel to strands) -------------------
HEL = {'A': (134, 146), 'B': (156, 167), 'C': (190, 202), 'D': (214, 224), 'E': (236, 247),
       'N': (118, 126)}
zh = lambda h, i: -1.0 - 1.5*(i - HEL[h][0])
FW = {h: facing(*HEL[h]) for h in HEL}
def helix_sheet(h, strands, fc, base, sig=5.5):
    for i in range(HEL[h][0], HEL[h][1]+1):
        for s in strands:
            for j in range(STR[s][0], STR[s][1]+1):
                if face(s, j) != fc: continue
                dz = zh(h, i) - zs(s, j)
                add(i, j, base*math.exp(-(dz/sig)**2)*FW[h][i]*PH[aa(i)]*PH[aa(j)])
helix_sheet('A', [1, 2], 'X', 0.36); helix_sheet('B', [2, 3], 'X', 0.34)
helix_sheet('C', [1, 2], 'Y', 0.34); helix_sheet('C', [4], 'Y', 0.2)
helix_sheet('D', [4, 5], 'Y', 0.36); helix_sheet('E', [5, 6], 'Y', 0.30)
helix_sheet('N', [1, 4, 5], 'X', 0.20, sig=9.0)

def helix_helix(h1, h2, base, sig=5.5):
    for i in range(HEL[h1][0], HEL[h1][1]+1):
        for j in range(HEL[h2][0], HEL[h2][1]+1):
            dz = zh(h1, i) - zh(h2, j)
            add(i, j, base*math.exp(-(dz/sig)**2)*(0.5+0.5*FW[h1][i])*(0.5+0.5*FW[h2][j])
                * PH[aa(i)]*PH[aa(j)])
helix_helix('A', 'B', 0.24); helix_helix('C', 'D', 0.22); helix_helix('D', 'E', 0.22)
helix_helix('N', 'A', 0.16, sig=9.0)

# ---------------- cap: four-helix bundle (res 36-117) ----------------------
CAP = {1: (36, 57, +1, 36), 2: (68, 76, -1, 77), 3: (79, 95, +1, 79), 4: (105, 117, -1, 117)}
zc = lambda h, i: 1.5*CAP[h][2]*(i - CAP[h][3])
CW = {h: facing(CAP[h][0], CAP[h][1]) for h in CAP}
def cap_pair(h1, h2, base, sig=4.5):
    for i in range(CAP[h1][0], CAP[h1][1]+1):
        for j in range(CAP[h2][0], CAP[h2][1]+1):
            dz = zc(h1, i) - zc(h2, j)
            add(i, j, base*math.exp(-(dz/sig)**2)*CW[h1][i]*CW[h2][j]*PH[aa(i)]*PH[aa(j)])
cap_pair(1, 2, 0.34); cap_pair(3, 4, 0.34); cap_pair(1, 4, 0.34); cap_pair(2, 3, 0.28)
cap_pair(1, 3, 0.18); cap_pair(2, 4, 0.14)
# inserted loop 58-67 folds back on the top of the bundle
for i, z in ((62, 25.0), (63, 23.0), (65, 19.0)):
    for h in (1, 3, 4):
        for j in range(CAP[h][0], CAP[h][1]+1):
            add(i, j, 0.16*math.exp(-((z - zc(h, j))/6.0)**2)*PH[aa(i)]*PH[aa(j)])
    add(i, 71, 0.12); add(i, 74, 0.08)

# ---------------- active site / catalytic and other curated pairs ----------
CUR = [(27, 188, .62), (27, 213, .52), (27, 153, .50), (29, 35, .42), (188, 213, .36),
       (188, 212, .36), (153, 188, .30), (27, 212, .28), (29, 213, .26), (29, 39, .26),
       (39, 116, .26), (29, 116, .20), (157, 188, .20), (27, 157, .20), (29, 212, .18),
       (35, 80, .16), (80, 157, .16), (80, 116, .15), (80, 155, .12), (116, 157, .12),
       (35, 116, .12), (39, 80, .12), (43, 80, .12), (43, 116, .14), (29, 188, .22),
       # hinge loop hydrophobics (V31, L32) against the first core helix / K-loop
       (32, 120, .16), (32, 124, .14), (31, 120, .12), (32, 121, .12), (31, 185, .12),
       (32, 185, .10), (28, 120, .10), (28, 124, .10),
       # loop before motif-III Lys
       (185, 151, .16), (185, 25, .12), (185, 194, .14), (180, 194, .10), (178, 195, .08),
       (180, 162, .10), (178, 161, .10),
       # linker 127-133
       (132, 138, .12), (131, 139, .08), (132, 161, .08), (132, 26, .08),
       # C-terminal tail on face X of strands 5/6
       (251, 259, .12), (253, 259, .12), (253, 260, .10), (229, 256, .12), (229, 259, .10),
       (251, 260, .08), (227, 256, .08)]
for i, j, s in CUR: add(i, j, s)

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))
if len(ranked) < N:   # generic filler: hydrophobic pairs at long range
    have = set(k for k, _ in ranked); extra = []
    for i in range(11, L+1):
        for j in range(i+24, L+1):
            if (i, j) not in have:
                extra.append(((i, j), 1e-4*PH[aa(i)]*PH[aa(j)]))
    extra.sort(key=lambda kv: (-kv[1], kv[0])); ranked += extra
ranked = ranked[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_4c435d_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.4f}\n")
print(len(S), "candidates;", len(ranked), "written")
