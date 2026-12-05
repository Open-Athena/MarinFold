"""Heuristic contact prediction for protein_fba9bc (2/2 truncated hemoglobin, group I-like).
Helix boundaries and helix-pair packing are assigned from memory of the 2-on-2 globin fold
plus helical-wheel hydrophobic moments computed from this sequence. Scores are heuristic ranks."""
import math, os

s = 'SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTGKSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA'
L = len(s)
N = 220

kd = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I':4.5,'L':3.8,
      'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
# side-chain contact propensity (size / hydrophobicity)
w = {'G':0.05,'A':0.35,'S':0.3,'T':0.4,'C':0.6,'P':0.3,'D':0.4,'N':0.4,'E':0.5,'Q':0.5,'H':0.6,
     'K':0.5,'R':0.6,'V':0.85,'I':1.0,'L':1.0,'M':0.95,'F':1.0,'Y':0.9,'W':1.0}

helices = {'A':(1,6),'B':(9,25),'C':(27,33),'E':(36,51),'F':(62,71),'G':(72,91),'H':(96,115)}

def face(a, b):
    mx = my = 0.0
    for i in range(a, b+1):
        t = math.radians(100*i); h = kd[s[i-1]]
        mx += h*math.cos(t); my += h*math.sin(t)
    ph = math.atan2(my, mx)
    return {i: math.cos(math.radians(100*i)-ph) for i in range(a, b+1)}

fc = {}
for k,(a,b) in helices.items():
    fc.update(face(a,b))
# G and H are largely buried in globins: soften the face penalty there
def burial(i):
    c = fc.get(i, 0.0)
    f = 0.35 + 0.65*(1+c)/2
    if 72 <= i <= 115 and s[i-1] in 'ILVMFY':
        f = max(f, 0.75)
    return f

def hel(i):
    for k,(a,b) in helices.items():
        if a <= i <= b: return k
    return None

# helix-pair packing models: (helix1, helix2, type, anchor_i, anchor_j, spread, confidence)
pairs = [
    ('G','H','anti', 82,106, 2.2, 1.00),   # G/H antiparallel pair, short GH turn
    ('B','E','cross',17, 44, 4.5, 0.80),   # B/E crossing, distal heme pocket side
    ('B','G','cross',19, 83, 4.0, 0.55),   # B/G crossing (classic globin contact)
    ('F','G','cross',64, 78, 3.0, 0.50),   # proximal F4/G5 cluster
    ('F','H','cross',64,109, 3.0, 0.45),   # proximal F/H cluster
    ('E','H','cross',49,113, 4.0, 0.35),   # E C-term against H C-term (replaces A/H)
    ('A','H','cross', 3,113, 3.5, 0.30),   # short A helix onto H C-terminus
    ('A','E','cross', 3, 48, 3.5, 0.20),
    ('B','H','cross',12,113, 3.5, 0.25),
]

score = {}
def add(i, j, v):
    if i > j: i, j = j, i
    if j - i < 6: return
    score[(i,j)] = score.get((i,j), 0.0) + v

for h1,h2,typ,a0,b0,sp,conf in pairs:
    a1,a2 = helices[h1]; b1,b2 = helices[h2]
    for i in range(a1, a2+1):
        for j in range(b1, b2+1):
            if typ == 'anti':
                d = (i-a0) + (j-b0)
                g = math.exp(-(d/sp)**2)
            else:
                d = math.hypot(i-a0, j-b0)
                g = math.exp(-(d/sp)**2)
            v = conf*g*w[s[i-1]]*w[s[j-1]]*burial(i)*burial(j)
            add(i, j, v)

# explicit heme-pocket / special contacts (memory of trHb distal & proximal pockets)
explicit = [
    (20,45,0.85),  # B10 - E11 distal pocket
    (20,33,0.60),  # B10 - CD1
    (20,41,0.50),  # B10 - E7
    (33,41,0.40),  # CD1 - E7
    (33,45,0.35),
    (33,44,0.30),
    (45,82,0.30),  # E11 - G8 distal
    (20,82,0.30),
    (64,105,0.25),
    (68,109,0.25), # proximal His - H
    (68,78,0.25),
    (48,59,0.25),  # E C-term with pre-F Tyr
    (49,59,0.20),
    (29,20,0.20),
    (29,16,0.20),
    (59,64,0.0),
]
for i,j,v in explicit:
    add(i, j, v)

# local helix i,i+7 ... skip; add weak sequence-distant generic hydrophobic background
for i in range(1, L+1):
    for j in range(i+6, L+1):
        if s[i-1] in 'ILVMFYW' and s[j-1] in 'ILVMFYW':
            add(i, j, 0.01*burial(i)*burial(j))

# a few plausible long-range salt bridges (low confidence)
for i,j,v in [(4,110,0.08),(14,47,0.08),(38,47,0.0),(21,43,0.08),(83,99,0.06),(84,91,0.0),(90,98,0.07),(77,112,0.05)]:
    add(i, j, v)

ranked = sorted(score.items(), key=lambda kv: -kv[1])[:N]
mx = ranked[0][1]
os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_fba9bc_contacts.txt')
with open(out, 'w') as f:
    for (i,j),v in ranked:
        f.write(f'{i} {j} {v/mx:.3f}\n')
print(len(ranked))
for (i,j),v in ranked[:60]:
    print(i, s[i-1], j, s[j-1], round(v/mx,3), hel(i), hel(j))
