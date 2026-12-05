#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_4da4f5 (sequence only).

Model: GH16-like (laminarinase/lichenase-like) beta-jelly-roll sandwich recalled from
memory of the fold.  Each strand residue gets (sheet, x = strand slot, z = height, face);
contacts are scored from that lattice.  Scores are heuristic ranks, not probabilities.
"""
import math, os
SEQ = ("MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPNNPKWKGRQPTFFAKENTTFEDGCCVMRTYK"
       "PEAGSLPEGYTHTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNERNWWTLIDICENCPGNPANRHDLNSNVHVFKAPADKGDIKK"
       "HINFPAKYYIPFELQKDFHVWGLDWSKEYIRLYIDGVLYREIENKYWHQPLRINLNNESNKWFGALPDDNNMDSEYLIDYVRVWYKK")
L = len(SEQ); assert L == 267
NPAIRS = 507
aa = lambda i: SEQ[i-1]
W = dict(G=0.0, A=0.6, S=0.6, T=0.75, P=0.55, C=0.8, D=0.7, N=0.75, V=0.9, H=0.95,
         L=1, I=1, M=1, F=1, W=1, Y=1, K=0.9, R=0.95, E=0.9, Q=0.9)
HYD = set("LIMFWYVCA")

# strand: name -> (sheet, x slot, first, last, z(i), core-face parity test)
S = {}
def strand(name, sheet, x, a, b, zf, core):
    S[name] = dict(sheet=sheet, x=x, res={i: (zf(i), core(i)) for i in range(a, b+1)})
odd = lambda i: i % 2 == 1
even = lambda i: i % 2 == 0
# concave ("cleft") sheet, slots 2..8 ; z in a common frame
strand('O', 'c', 2, 230, 238, lambda i: 236-i, odd)
strand('F', 'c', 3,  99, 109, lambda i: i-104, odd)
strand('G', 'c', 4, 112, 123, lambda i: 117-i, even)
strand('H', 'c', 5, 128, 137, lambda i: i-134, odd)
def zI(i):   # beta-bulge at C149 (laminarinase-like L-I-D-I-C-E)
    return 145-i if i <= 148 else {149: -3.5, 150: -4, 151: -5}[i]
strand('I', 'c', 6, 142, 151, zI, lambda i: i in (144, 146, 148, 149, 151))
strand('J', 'c', 7, 161, 174, lambda i: i-169, even)
strand('K', 'c', 8, 177, 194, lambda i: 183-i, even)
# convex sheet, slots 1..7
strand('A', 'v', 1,  36,  47, lambda i: i-46, odd)
strand('P', 'v', 2, 254, 267, lambda i: 259-i, even)
strand('D', 'v', 3,  70,  80, lambda i: i-78, odd)
strand('E', 'v', 4,  83,  90, lambda i: 85-i, even)
strand("N'", 'v', 5, 217, 223, lambda i: i-220, odd)
strand('N', 'v', 6, 208, 215, lambda i: 211-i, even)
strand('M', 'v', 7, 197, 205, lambda i: i-204, odd)

# confidence in the registry of each neighbouring pair of strands
CONF = {('D','E'): .95, ('F','G'): .95, ('N',"N'"): .95, ('M','N'): .85, ('G','H'): .75,
        ('H','I'): .75, ('I','J'): .65, ('J','K'): .6, ('D','P'): .65, ('A','P'): .5,
        ('F','O'): .55, ('E',"N'"): .5}
score = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or W[aa(i)] == 0 or W[aa(j)] == 0: return
    score[(i, j)] = max(score.get((i, j), 0), s)

names = list(S)
for a in names:
    for b in names:
        if a >= b: continue
        sa, sb = S[a], S[b]
        if sa['sheet'] == sb['sheet'] and abs(sa['x']-sb['x']) == 1:
            c = CONF.get((a, b), CONF.get((b, a)))
            for i, (zi, ci) in sa['res'].items():
                for j, (zj, cj) in sb['res'].items():
                    dz = abs(zi-zj); w = W[aa(i)]*W[aa(j)]
                    if ci == cj and dz <= 0.6:   f = 1.0          # directly across, same face
                    elif ci == cj and 1.4 <= dz <= 2.6: f = 0.42  # diagonal, hedges +-2 registry
                    elif ci != cj and dz <= 1.1: f = 0.12         # +-1 registry hedge
                    else: continue
                    if ci and ci == cj: f *= 1.05                 # core face slightly favoured
                    add(i, j, c*f*w)
        elif sa['sheet'] != sb['sheet']:
            # packing across the sandwich: core faces only
            xa = sa['x'] + (0.25 if sa['sheet'] == 'v' else 0)
            xb = sb['x'] + (0.25 if sb['sheet'] == 'v' else 0)
            for i, (zi, ci) in sa['res'].items():
                for j, (zj, cj) in sb['res'].items():
                    if not (ci and cj): continue
                    g = math.exp(-(xa-xb)**2/(2*1.0**2) - (zi-zj)**2/(2*2.0**2))
                    h = (1.0 if aa(i) in HYD else 0.6)*(1.0 if aa(j) in HYD else 0.6)
                    add(i, j, 0.46*g*h*W[aa(i)]*W[aa(j)])

# alternative: 177-184 / 187-194 as a separate hairpin (3-residue turn P185-A186-K187)
for i in range(177, 185):
    add(i, 372-i, 0.25*W[aa(i)]*W[aa(372-i)])
# Gly105/Gly116 hole in the concave core is expected to take an aromatic from the convex sheet
add(79, 107, 0.40); add(79, 114, 0.38); add(79, 235, 0.40)
# buried / semi-buried polar network on the convex core face
add(45, 262, 0.45); add(41, 75, 0.25); add(45, 75, 0.2)
# edge segment 61-67 (lichenase Tyr24/Asn26 equivalent) beside strand O, low confidence
for i, j in [(64, 236), (64, 238), (66, 236), (65, 237), (67, 235), (68, 234), (69, 233), (71, 231),
             (64, 234), (68, 232), (70, 232)]:
    add(i, j, 0.2*W[aa(i)]*W[aa(j)])
# lower-left mini core (A / P / D bottoms with Trp57, Phe58, Trp64), low confidence
for i, j in [(64, 264), (57, 264), (58, 264), (39, 71), (37, 71), (57, 71), (39, 57), (64, 71),
             (57, 73), (58, 266), (37, 57), (41, 73), (39, 73), (64, 73), (57, 231), (58, 39)]:
    add(i, j, 0.17*W[aa(i)]*W[aa(j)])
# 238-253 loop (lichenase Trp192 equivalent Trp242 lies over the cleft face), low confidence
for i, j in [(242, 234), (242, 106), (242, 236), (242, 104), (243, 232), (242, 64), (243, 108),
             (246, 256), (243, 113), (242, 115), (252, 258), (246, 233)]:
    add(i, j, 0.16*W[aa(i)]*W[aa(j)])
# arches between the sheets (K->M, E->F, O->P), residues flanking the connections
for i, j in [(192, 199), (190, 199), (194, 201), (192, 201), (88, 101), (90, 99), (86, 101), (237, 260)]:
    add(i, j, 0.3*W[aa(i)]*W[aa(j)])

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
if len(ranked) < NPAIRS:      # filler: remaining pairs between strand residues by lattice distance
    pos = {i: (s['sheet'], s['x'], z) for s in S.values() for i, (z, _) in s['res'].items()}
    extra = []
    for i in pos:
        for j in pos:
            if j - i >= 6 and (i, j) not in score and W[aa(i)]*W[aa(j)] > 0:
                d = math.hypot(4.8*(pos[i][1]-pos[j][1]), 3.3*(pos[i][2]-pos[j][2]))
                d = math.hypot(d, 0 if pos[i][0] == pos[j][0] else 10)
                extra.append(((i, j), 0.02*math.exp(-d/8)*W[aa(i)]*W[aa(j)]))
    ranked += sorted(extra, key=lambda kv: -kv[1])
ranked = ranked[:NPAIRS]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_4da4f5_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(len(score), "scored pairs;", len(ranked), "written")
