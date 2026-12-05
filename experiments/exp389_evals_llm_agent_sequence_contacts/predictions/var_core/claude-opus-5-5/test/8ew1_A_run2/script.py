# Heuristic contact prediction for protein_4da4f5 (GH16-like beta-jellyroll sandwich).
# Scores are heuristic ranks, not probabilities.
s=('MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPNNPKWKGRQPTFFAKENTTFEDGCCVMRTYK'
   'PEAGSLPEGYTHTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNERNWWTLIDICENCPGNPANRHDLNSNVHVFKAPADKGDIKK'
   'HINFPAKYYIPFELQKDFHVWGLDWSKEYIRLYIDGVLYREIENKYWHQPLRINLNNESNKWFGALPDDNNMDSEYLIDYVRVWYKK')
L=len(s); N=507
aa=lambda i:s[i-1]
# side-chain size / contact propensity weight
w={'W':1.0,'F':1.0,'Y':0.95,'L':0.95,'I':0.95,'M':0.9,'V':0.85,'K':0.7,'R':0.75,'E':0.7,'Q':0.7,
   'H':0.75,'C':0.8,'N':0.55,'D':0.55,'T':0.5,'S':0.4,'A':0.45,'P':0.35,'G':0.05}
hyd=set('FWYLIMVC')
def pw(i,j):
    a,b=aa(i),aa(j); x=w[a]*w[b]
    if a in hyd and b in hyd: x*=1.15
    if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'): x*=1.15
    return x
# strands (start,end)
strands=[(36,41),(55,59),(69,74),(77,81),(83,90),(100,109),(112,122),(128,135),(141,150),
         (165,170),(182,193),(197,205),(208,215),(217,223),(230,235),(241,246),(255,266)]
def instrand(i): return any(a<=i<=b for a,b in strands)
# antiparallel pairings: (lo,hi range of i, pairing sum, confidence)
pairs=[((207,214),431,1.00),   # YIDG hairpin
       ((197,205),413,0.85),
       ((73,79),163,0.85),     # FEDG hairpin
       ((115,122),251,0.75),
       ((101,108),221,0.70),
       ((128,135),277,0.65),
       ((186,193),391,0.65),
       ((231,235),476,0.55),
       ((69,72),150,0.45),
       ((37,41),301,0.45),     # N-term / C-term strands
       ((243,247),501,0.40),
       ((55,59),129,0.30)]
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
for (lo,hi),S,c in pairs:
    for i in range(lo,hi+1):
        j=S-i
        add(i,j,c*pw(i,j))
        for d in (-2,2):
            add(i,j+d,0.45*c*pw(i,j+d))
# possible disulfides (4 Cys)
for i,j in [(83,149),(84,152),(83,152),(84,149)]: add(i,j,0.35)
# cross-sheet core packing filler: hydrophobic strand residues far apart in sequence
hp=[i for i in range(1,L+1) if instrand(i) and aa(i) in hyd]
for a in hp:
    for b in hp:
        if b-a>=12: add(a,b,0.18*pw(a,b))
# generic filler
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if instrand(i) and instrand(j): add(i,j,0.05*pw(i,j))
ranked=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_4da4f5/protein_4da4f5_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f'{i} {j} {v:.4f}\n')
print(len(ranked))
