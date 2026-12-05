# Heuristic contact prediction for protein_4da4f5 (GH16-like beta-jelly-roll, ConA-like fold).
# Scores are heuristic ranks, not probabilities.
s='MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPNNPKWKGRQPTFFAKENTTFEDGCCVMRTYKPEAGSLPEGYTHTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNERNWWTLIDICENCPGNPANRHDLNSNVHVFKAPADKGDIKKHINFPAKYYIPFELQKDFHVWGLDWSKEYIRLYIDGVLYREIENKYWHQPLRINLNNESNKWFGALPDDNNMDSEYLIDYVRVWYKK'
L=len(s); N=507
aa=lambda i:s[i-1]
big=set('FWYLIMVKREQH'); hyd=set('FWYLIMVC')
def rw(i):  # residue weight
    a=aa(i)
    if a=='G': return 0.15
    if a in 'AST': return 0.55
    if a in 'P': return 0.4
    if a in 'DN': return 0.75
    return 1.0
score={}
def add(i,j,w):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    v=w*rw(i)*rw(j)
    if (aa(i) in hyd and aa(j) in hyd): v*=1.1
    if (aa(i) in 'KR' and aa(j) in 'DE') or (aa(i) in 'DE' and aa(j) in 'KR'): v*=1.08
    score[(i,j)]=max(score.get((i,j),0),v)
def anti(a1,a2,b1,b2,sumij,w):
    # antiparallel ladder: pairs i+j=sumij, i in [a1,a2], j in [b1,b2]
    for i in range(a1,a2+1):
        j=sumij-i
        if b1<=j<=b2:
            add(i,j,w)
            add(i,j+2,w*0.35); add(i,j-2,w*0.35)
# local hairpins (most confident)
anti(198,206,209,216,413,0.95)   # HxW..W / YIRLYID hairpin
anti(198,206,209,216,415,0.75)
anti(198,206,209,216,414,0.55)
anti(205,215,216,226,431,0.85)   # YIRLYID-G-VLYREIE (DG turn)
anti(100,109,112,123,221,0.9)    # GFLVS-KE-LFLYGYFEARLR
anti(100,109,112,123,219,0.55)
anti(100,109,112,123,223,0.55)
anti(72,81,82,92,163,0.75)       # NTTFE-DG-CCVMRTY
anti(68,75,76,82,151,0.6)        # TFFAK-EN-TTFED
anti(175,184,187,196,371,0.7)    # IKKHINF-PA-KYYIPFE
anti(216,224,226,236,449,0.5)    # VLYREIE-NK-YWHQPLRIN
anti(54,59,62,68,121,0.45)       # ERWFP-NNP-KWKG
anti(127,136,140,151,276,0.5)    # WVFGFWM / NWWTLIDICE
anti(127,136,140,151,278,0.4)
anti(164,171,176,185,348,0.4)    # VHVFK / IKKHINF
anti(239,246,253,266,500,0.35)   # KWFGA / EYLIDYVRVWY
# long-range (jelly-roll guesses, lower confidence)
anti(34,42,253,267,298,0.55)     # N-terminal strand with C-terminal strand
anti(34,42,253,267,300,0.45)
anti(110,124,140,152,262,0.4)    # ExR strand with catalytic strand
anti(140,152,207,217,357,0.35)   # catalytic strand with YIRLYID strand
anti(110,124,196,206,318,0.3)
anti(226,236,253,267,490,0.3)
anti(83,92,253,267,348,0.3)
anti(126,136,186,194,322,0.3)
anti(83,92,166,171,256,0.25)
# background: hydrophobic residues in strands, long range (sheet packing)
strands=[(36,41),(55,59),(70,74),(76,81),(83,89),(104,109),(112,123),(129,135),(141,150),(166,170),(178,184),(187,193),(198,205),(209,215),(217,223),(226,235),(241,245),(255,265)]
inS=set(i for a,b in strands for i in range(a,b+1))
for i in inS:
    for j in inS:
        if j-i>=12 and aa(i) in hyd and aa(j) in hyd:
            d=j-i
            add(i,j,0.12+0.04*(d>=24))
# Cys pairs (possible disulfide)
cys=[i for i in range(1,L+1) if aa(i)=='C']
for a in cys:
    for b in cys:
        if b-a>=6: add(a,b,0.2)
ranked=sorted(score.items(),key=lambda x:-x[1])[:N]
assert len(ranked)==N
with open('protein_4da4f5_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
print(len(ranked)); print(ranked[:15])
