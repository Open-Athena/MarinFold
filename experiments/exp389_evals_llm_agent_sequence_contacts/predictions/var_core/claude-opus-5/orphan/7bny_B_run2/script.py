"""
Contact prediction for protein_36765b (140 aa) from sequence alone.

Method
------
1. Secondary structure from hydrophobic periodicity + turn residues (P/G/N/D/S).
   The chain is almost entirely beta, with one clearly amphipathic helix (36-47:
   A36/A40/L44 and E37/E41/R45 i,i+4 ladders).
2. Beta-hairpin registers fixed at every tight turn by maximising hydrophobic
   complementarity across the ladder.
3. Those registers chain together into two meander sheets, which are then stacked
   into a beta-sandwich; an explicit (x = strand index across sheet,
   y = position along strand) frame is built so that cross-sandwich pairs can be
   enumerated geometrically.
4. Scores are heuristic ranks (not probabilities): ladder pairs > in-sheet
   diagonals > cross-sandwich core packing > third-layer / helix packing.
"""

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPW"
       "KSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(SEQ)
assert L == 140
NPAIR = 266

def aa(i):            # 1-based
    return SEQ[i-1]

# side-chain "reach / contact-forming propensity"
SZ = {'G':0.05,'A':0.40,'S':0.45,'P':0.50,'T':0.55,'C':0.80,'D':0.80,'N':0.80,
      'V':0.90,'E':1.00,'Q':1.00,'H':1.00,'I':1.00,'L':1.00,'K':1.00,'M':1.00,
      'R':1.10,'F':1.15,'Y':1.20,'W':1.25}
# hydrophobic (core-packing) weight
HY = {'G':0.1,'A':0.5,'S':0.2,'P':0.3,'T':0.3,'C':0.9,'D':0.1,'N':0.15,
      'V':1.0,'E':0.15,'Q':0.2,'H':0.5,'I':1.1,'L':1.1,'K':0.3,'M':1.0,
      'R':0.3,'F':1.2,'Y':0.9,'W':1.1}
sz = lambda i: SZ[aa(i)]
hy = lambda i: HY[aa(i)]

# ----------------------------------------------------------------- topology --
# Sheet A (x = across-sheet index, y = along-strand coordinate)
#   S3  24-31   x=0    y = 29 - i
#   S2  12-19   x=1    y = i - 14          (N-terminal continuation 4-10 carries
#   S1   4-10   x=1    y = i - 13           a beta-bulge at P11 -> parity flip)
#   S13 132-139 x=2    y = 137 - i
#   S12 125-129 x=3    y = i - 124
#   S11 114-121 x=4    y = 122 - i
#   S10 102-109 x=5    y = i - 102
# Sheet B (yA = yB - 3 places it over sheet A)
#   S5  50-55   x=0.0  y = i - 54
#   S6  62-66   x=1.5  y = 63 - i
#   S7  71-80   x=3.0  y = i - 74
#   S8  84-91   x=4.5  y = 91 - i
#   S9  92-96   x=5.5  y = 91 - i   (continuation of S8 past a bulge)
STRANDS = {
 'S3' :(24,31, 0.0, lambda i: 29.0-i, 0),   # last field: core-face parity
 'S2' :(12,19, 1.0, lambda i: i-14.0,  1),
 'S1' :( 4,10, 1.0, lambda i: i-13.0,  0),
 'S13':(132,139,2.0,lambda i: 137.0-i, 0),
 'S12':(125,129,3.0,lambda i: i-124.0, 1),
 'S11':(114,121,4.0,lambda i: 122.0-i, 1),
 'S10':(102,109,5.0,lambda i: i-102.0, 1),
 'S5' :(50,55, 0.0, lambda i: i-54.0,  1),
 'S6' :(62,66, 1.5, lambda i: 63.0-i,  0),
 'S7' :(71,80, 3.0, lambda i: i-74.0,  1),
 'S8' :(84,91, 4.5, lambda i: 91.0-i,  0),
 'S9' :(92,96, 5.5, lambda i: 91.0-i,  1),
}
SHEET = {'S3':'A','S2':'A','S1':'A','S13':'A','S12':'A','S11':'A','S10':'A',
         'S5':'B','S6':'B','S7':'B','S8':'B','S9':'B'}

def core_face(name, i):
    lo, hi, x, yf, par = STRANDS[name]
    return (i % 2) == par

def strand_of(i):
    for n,(lo,hi,x,yf,par) in STRANDS.items():
        if lo <= i <= hi: return n
    return None

def coord(i):
    n = strand_of(i)
    if n is None: return None
    lo,hi,x,yf,par = STRANDS[n]
    y = yf(i)
    if SHEET[n] == 'B': y -= 3.0
    return n, x, y

# sheet-internal neighbouring strand pairs and their antiparallel register sums
LADDERS = [('S3','S2',43), ('S2','S13',151), ('S13','S12',261),
           ('S12','S11',246), ('S11','S10',224),
           ('S1','S13',143),                      # N-term tail along S13's far end
           ('S5','S6',117), ('S6','S7',137), ('S7','S8',165)]

HELIX = (36,47)
HELIX_CORE = [36,39,40,43,44,47]

pairs = {}
def add(i,j,w,tag):
    if i > j: i,j = j,i
    if j-i < 6: return
    if i < 1 or j > L: return
    w *= sz(i)*sz(j)
    if w <= 0.02: return
    if (i,j) not in pairs or pairs[(i,j)][0] < w:
        pairs[(i,j)] = (w,tag)
    else:
        pairs[(i,j)] = (pairs[(i,j)][0] + 0.25*w, pairs[(i,j)][1])

# ---------------------------------------------------- 1. in-sheet ladder pairs
for a,b,S in LADDERS:
    la,ha = STRANDS[a][0], STRANDS[a][1]
    lb,hb = STRANDS[b][0], STRANDS[b][1]
    for i in range(la,ha+1):
        j = S - i
        if not (lb <= j <= hb): continue
        same = (core_face(a,i) == core_face(b,j))
        if not same: continue
        bonus = 1.35 if core_face(a,i) else 1.0      # core face slightly favoured
        add(i,j, 3.0*bonus, 'ladder')
        # same-face diagonals (one rung up / down on the partner strand)
        for d in (-2,2):
            if lb <= j+d <= hb:
                add(i, j+d, 1.02*bonus, 'diag')

# ------------------------------------------------- 2. cross-sandwich packing
A = [i for i in range(1,L+1)
     if strand_of(i) and SHEET[strand_of(i)]=='A' and core_face(strand_of(i),i)]
B = [i for i in range(1,L+1)
     if strand_of(i) and SHEET[strand_of(i)]=='B' and core_face(strand_of(i),i)]
import math
for i in A:
    _,xi,yi = coord(i)
    for j in B:
        _,xj,yj = coord(j)
        dx, dy = xi-xj, yi-yj
        if abs(dx) > 2.6 or abs(dy) > 4.0: continue
        g = math.exp(-(dx*dx)/2.2 - (dy*dy)/4.0)
        w = 4.5*g*(0.35 + 0.65*hy(i))*(0.35 + 0.65*hy(j))
        add(i,j,w,'sandwich')

# --------------------------------------- 3. third layer: helix + 97-101 loop
# helix 36-47 and W35 pack on the OUTER face of sheet A near low x (S3/S2 edge)
# and on the edge of sheet B (S5/S6).
outerA_edge = [25,27,29,31,12,14,16,18]
for h in HELIX_CORE + [35]:
    for o in outerA_edge:
        _,xo,yo = coord(o)
        w = 1.15*(0.3+0.7*hy(h))*(0.3+0.7*hy(o))*math.exp(-abs(yo+1.0)/3.0)
        add(h,o,w,'helix')
for h in [35,36,39,40,43,44]:
    for o in [50,51,53,62,64]:
        add(h,o,1.05*(0.3+0.7*hy(h))*(0.3+0.7*hy(o)),'helix')
# W35 against the S3 core face and the N-terminal tail
for o in [26,28,30,24,10,8]:
    add(35,o,1.9*(0.3+0.7*hy(o)),'W35')

# 97-101 loop (P97 F98 R99 L100 P101) caps the S8/S9 - S10 corner and the
# outer face of sheet A at high x
for h in [98,100,95,96]:
    for o in [102,104,106,108,114,116,118,120,88,90,86,109,107,103]:
        if abs(h-o) < 6: continue
        _,xo,yo = coord(o) if strand_of(o) else (None,0,0)
        w = 1.15*(0.3+0.7*hy(h))*(0.3+0.7*hy(o))
        add(h,o,w,'loop97')

# 56-61 / 67-70 loops cap the low-y end of sheet B
for h in [59,62,66,68,71]:
    for o in [51,53,55,50,10,8,6]:
        if abs(h-o) < 6: continue
        add(h,o,0.75*(0.3+0.7*hy(h))*(0.3+0.7*hy(o)),'loopcap')

# C-terminal strand / N-terminal tail closure
for h in [4,6,8,10]:
    for o in [135,137,139,29,31,33]:
        if abs(h-o) < 6: continue
        add(h,o,0.9*(0.3+0.7*hy(h))*(0.3+0.7*hy(o)),'closure')

# --------------------------------------------------------------- 4. ranking
out = []
for (i,j),(w,tag) in pairs.items():
    sep = j-i
    s = w
    if sep >= 24: s *= 1.18            # ~3/4 of real contacts are long-range
    elif sep < 12: s *= 0.88
    out.append((s,i,j,tag))
out.sort(key=lambda t:-t[0])
out = out[:NPAIR]

mx = out[0][0]
with open('protein_36765b_contacts.txt','w') as f:
    for s,i,j,tag in out:
        f.write("%d %d %.4f\n" % (i,j,s/mx))
print("wrote", len(out), "pairs")
from collections import Counter
print(Counter(t[3] for t in out))
print("sep>=24:", sum(1 for t in out if t[2]-t[1]>=24)/len(out))
print("top 30:")
for s,i,j,tag in out[:30]:
    print("  %3d %3d  %s-%s  %.3f  %s"%(i,j,aa(i),aa(j),s/mx,tag))
