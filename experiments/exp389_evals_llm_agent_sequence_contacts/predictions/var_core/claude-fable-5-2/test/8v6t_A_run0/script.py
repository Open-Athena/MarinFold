#!/usr/bin/env python3
"""Sequence-only contact prediction for protein_2afe93.
Assumed fold: flavodoxin-like / TIR-like doubly wound a/b sandwich,
parallel sheet order 2-1-3-4-5, helices A,E on one face, B,C,D on the other.
A coarse 3D lattice model is built from the assumed registers and pseudo-CB
distances are converted into heuristic rank scores (NOT probabilities)."""
import math, itertools, os
seq = ("SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQVVLLGSGNTKRKGSDG"
       "VSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPKIIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL")
L = len(seq); N = 327
aa = lambda i: seq[i-1]
W = dict(G=0.0, A=0.5, S=0.45, T=0.6, P=0.5, C=0.8, D=0.6, N=0.6, V=0.9, L=1, I=1, F=1, M=1, W=1, Y=1,
         K=0.75, R=0.8, E=0.75, Q=0.75, H=0.8)
HYD = dict(A=0.3, C=1.5, D=-0.8, E=-0.6, F=1.8, G=0, H=0.1, I=1.8, K=-1.0, L=1.7, M=1.2, N=-0.6, P=0.5,
           Q=-0.2, R=-1.0, S=0, T=0.3, V=1.2, W=2.2, Y=1.0)
pos = {}   # residue -> (x,y,z) pseudo-CB

# ---- sheet: strands along +y, face A = +z; x: b2=4.8, b1=0, b3=-4.8, b4=-9.6, b5=-14.4
# level 0 residues (top, C-terminal ends): A15, F39, G74, N107, Q136 ; level -1 residues point to face A
strands = {  # name: (x, residue at level 0, first res, last res)
    'b1': (0.0, 15, 9, 15), 'b2': (4.8, 39, 33, 39), 'b3': (-4.8, 74, 68, 74),
    'b4': (-9.6, 107, 101, 107), 'b5': (-14.4, 136, 129, 135)}
for nm, (x, top, a, b) in strands.items():
    for r in range(a, b+1):
        lev = r - top
        z = 2.4 if (lev % 2 == 1) else -2.4       # odd levels (-1,-3,-5) -> face A
        pos[r] = (x, 3.3*lev, z)

def helix(a, b, yfun, xtop, xbot, face, lean=0.0):
    """ideal right-handed helix, axis roughly along -y (running down from sheet top);
    hydrophobic moment is rotated to point at the sheet (with optional lean in x)."""
    res = list(range(a, b+1))
    ys = [yfun(r) for r in res]
    ytop, ybot = max(ys), min(ys)
    zc = 9.5*face
    # axis direction w (N->C); frame u,v,w right handed
    r0, r1 = res[0], res[-1]
    def axis(r):
        y = yfun(r); t = (ytop - y)/(ytop - ybot)
        return (xtop + t*(xbot - xtop), y, zc)
    A0, A1 = axis(r0), axis(r1)
    w = [A1[k]-A0[k] for k in range(3)]; n = math.sqrt(sum(c*c for c in w)); w = [c/n for c in w]
    target = [lean, 0.0, -face]                       # desired direction of hydrophobic face
    d = sum(target[k]*w[k] for k in range(3)); u = [target[k]-d*w[k] for k in range(3)]
    n = math.sqrt(sum(c*c for c in u)); u = [c/n for c in u]
    v = [w[1]*u[2]-w[2]*u[1], w[2]*u[0]-w[0]*u[2], w[0]*u[1]-w[1]*u[0]]
    # hydrophobic moment angle
    sx = sum(HYD[aa(r)]*math.cos(math.radians(100*(r-r0))) for r in res)
    sy = sum(HYD[aa(r)]*math.sin(math.radians(100*(r-r0))) for r in res)
    th0 = -math.atan2(sy, sx)
    for r in res:
        th = th0 + math.radians(100*(r-r0)); c = axis(r)
        pos[r] = tuple(c[k] + 3.3*(math.cos(th)*u[k] + math.sin(th)*v[k]) for k in range(3))

helix(17, 32, lambda r: 4.0 - 1.5*(r-17), 0.0, 3.0, +1, lean=-0.3)      # aA over b1/b2, face A
helix(137, 152, lambda r: 2.0 - 1.5*(r-137), -11.5, -8.0, +1, lean=0.3)   # aE over b5/b4/b3, face A
helix(52, 67, lambda r: -21.0 + 1.5*(67-r), 5.0, 0.0, -1, lean=-0.3)     # aB over b2/b1, face B
helix(86, 100, lambda r: -21.0 + 1.5*(100-r), -5.0, -8.5, -1, lean=0.0)  # aC over b3/b4, face B
helix(119, 127, lambda r: -20.0 + 1.5*(127-r), -14.0, -16.0, -1, lean=0.3)  # short aD over b4/b5, face B

S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s *= W[aa(i)] * W[aa(j)]
    if s <= 0: return
    S[(i, j)] = max(S.get((i, j), 0), s)

def elem(r):
    for nm, (x, top, a, b) in strands.items():
        if a <= r <= b: return nm
    for nm, a, b in (('aA',17,32),('aE',137,152),('aB',52,67),('aC',86,100),('aD',119,127)):
        if a <= r <= b: return nm
    return None

# ---- model-derived scores
for i, j in itertools.combinations(sorted(pos), 2):
    if j - i < 6: continue
    d = math.dist(pos[i], pos[j]); ei, ej = elem(i), elem(j)
    if ei == ej: continue
    if ei[0] == 'b' and ej[0] == 'b':
        dx = abs(pos[i][0]-pos[j][0]); same = pos[i][2]*pos[j][2] > 0
        if dx < 5 and same:
            dy = abs(pos[i][1]-pos[j][1])
            if dy < 1: add(i, j, 1.0)            # lateral neighbour in parallel ladder
            elif dy < 7: add(i, j, 0.42)         # diagonal (also covers register shift by 2)
        continue
    base = 0.80 if ('b' in (ei[0], ej[0])) else 0.62   # helix-strand vs helix-helix
    if 'aD' in (ei, ej): base *= 0.6                   # aD position is a guess
    hyd = (HYD[aa(i)] > 0.9) + (HYD[aa(j)] > 0.9)
    base *= (0.55, 0.75, 1.0)[hyd]
    s = base * math.exp(-max(d-5.0, 0)/2.6)
    if d < 10.5: add(i, j, s)

# ---- hand-added pairs (raw score before residue weights)
extra = [
 # BB-loop hydrophobics (44-46) packing on top of face B / aB / aC N-term
 (45,56,.40),(46,56,.36),(44,60,.25),(45,89,.33),(46,86,.30),(45,86,.30),(44,56,.28),(46,89,.28),(45,15,.25),
 (46,53,.22),(42,15,.2),(39,45,.3),(39,56,.3),(45,52,.2),(44,13,.2),
 # loop 109-119 and aD hydrophobics on aC / b5
 (118,99,.38),(118,95,.36),(119,95,.30),(123,99,.36),(124,99,.30),(118,134,.25),(119,132,.28),(123,132,.25),
 (114,95,.25),(114,88,.22),(108,118,.3),(108,114,.25),(108,88,.3),(108,135,.3),(118,105,.28),(123,130,.28),
 (124,130,.25),(119,134,.25),(114,91,.2),(112,84,.2),(111,80,.2),(109,79,.2),
 # C-terminal tail: guessed hairpin 159-162 / 165-168 packing on aE / b5 edge
 (160,167,.33),(159,168,.22),(160,169,.2),(161,170,.2),(162,151,.25),(160,147,.22),(161,144,.22),(167,151,.22),
 (166,147,.2),(162,129,.2),(160,131,.2),(151,160,.22),(152,162,.2),(148,161,.2),(170,140,.15),(172,144,.12),
 # N-terminal residues
 (6,33,.2),(6,68,.22),(7,32,.18),(4,28,.18),(6,151,.18),(8,150,.15),
 # surface salt bridges / polar pairs between neighbouring elements
 (9,32,.3),(9,65,.25),(20,145,.2),(23,35,.25),(29,35,.2),(17,138,.25),(18,141,.2),(40,52,.25),(40,57,.25),
 (35,61,.25),(37,57,.25),(58,92,.25),(62,98,.22),(65,98,.2),(68,100,.25),(94,121,.2),(98,125,.22),(127,141,.2),
 (16,76,.2),(16,107,.2),(18,107,.25),(17,79,.2),(84,112,.2),(81,111,.2),(107,136,.3),(109,136,.2),(43,80,.15),
 # alternative register (b1-b3 shifted by one: face parity flipped) -- hedges
 (12,70,.40),(14,72,.42),(13,71,.36),(15,73,.38),(11,69,.3),(10,68,.2),
 # alternative b4-b5 registers
 (103,131,.36),(105,133,.38),(107,135,.3),(101,129,.28),(105,135,.3),(103,133,.3),
 # alternative b3-b4 (shift one)
 (70,104,.3),(72,106,.25),(71,105,.33),(73,107,.25),(69,103,.25),
 # alternative b1-b2
 (12,35,.2),(14,37,.25),(13,36,.3),(15,38,.3),(11,34,.3),
 # alternative face assignment: aC onto 71/73/104/106, aA/aE onto other parity
 (89,73,.3),(93,71,.3),(96,104,.3),(93,106,.25),(89,15,.3),(21,15,.3),(25,13,.28),(28,11,.3),(140,134,.25),
 (144,132,.25),(147,130,.25),(143,105,.25),(147,103,.28),(151,101,.3),(144,72,.25),
]
for i, j, s in extra:
    i, j = min(i, j), max(i, j)
    if j - i >= 6 and W[aa(i)]*W[aa(j)] > 0:
        S[(i, j)] = max(S.get((i, j), 0), s * (0.6 + 0.4*W[aa(i)]*W[aa(j)]))

# demote like-charge pairs and the fraying N-terminal ends of the strands (level -6)
POSQ, NEGQ = set("KR"), set("DE")
for (i, j) in list(S):
    a, b = aa(i), aa(j)
    if (a in POSQ and b in POSQ) or (a in NEGQ and b in NEGQ):
        S[(i, j)] *= 0.3
    elif i in (9, 33, 68, 101, 129) or j in (9, 33, 68, 101, 129):
        S[(i, j)] *= 0.7
ranked = sorted(S.items(), key=lambda kv: -kv[1])
# pad if needed with generic i,i+~30 hydrophobic pairs (should not be necessary)
if len(ranked) < N:
    for i, j in itertools.combinations(range(1, L+1), 2):
        if j - i >= 24 and (i, j) not in S and HYD[aa(i)] > 1 and HYD[aa(j)] > 1:
            ranked.append(((i, j), 0.01))
        if len(ranked) >= N: break
ranked = ranked[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_2afe93_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.4f}\n")
if __name__ == "__main__":
    print(L, len(S), len(ranked))
    for k, ((i, j), s) in enumerate(ranked[:120]):
        print(k+1, f"{aa(i)}{i}-{aa(j)}{j} {elem(i)}-{elem(j)} {s:.3f}")
