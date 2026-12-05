# Heuristic contact prediction for protein_a1a09b (class III periplasmic binding protein, FhuD/FeuA-like)
import itertools
s='SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPILAKTVKKAKQVAATDLEAITTLKPDLIVVGSTEENIKQLAEIAPVISIEARKRDYLQVLSDFGRIFNKEGKAKKWLKDWKTKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRGGEIIHQAFHYDAPEKVKTEVFKQGYLSLSQEVLPDYIGDYVVIAAEDDKTGSALYESKLWQSIPAVKKHHVIKVNANVFYFTDPLSLEYQLETLREAILSSEN'
L=len(s); N=538
aa=lambda i:s[i-1]
# side-chain contact propensity (size/hydrophobicity)
hp={'I':1.0,'L':1.0,'V':0.9,'F':1.0,'M':0.9,'W':0.95,'Y':0.85,'C':0.7,'A':0.45,'T':0.4,'S':0.25,'G':0.05,'P':0.3,
    'H':0.55,'K':0.45,'R':0.5,'E':0.4,'Q':0.45,'D':0.3,'N':0.3}
SSE={ # name:(start,end,type)
 'b1':(29,33,'E'),'a1':(36,46,'H'),'b2':(47,52,'E'),'a2':(58,70,'H'),'a2b':(74,82,'H'),
 'b3':(85,90,'E'),'a3':(92,102,'H'),'b4':(104,109,'E'),'a4':(114,128,'H'),'a5':(130,153,'H'),
 'b5':(157,163,'E'),'b6':(169,174,'E'),'a6':(181,191,'H'),'a6b':(194,202,'H'),'b7':(204,209,'E'),
 'b8':(218,224,'E'),'a7':(231,243,'H'),'b9':(248,254,'E'),'b10':(257,262,'E'),'a8':(264,280,'H')}
score={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    score[(i,j)]=score.get((i,j),0)+v
# strand pairings: (strandA residues, partner mapping function, weight)
def par(a0,b0,n,w):   # parallel: a0+k <-> b0+k
    for k in range(n):
        i,j=a0+k,b0+k
        add(i,j,w*(0.5+hp[aa(i)]*hp[aa(j)]))
        add(i,j+2,0.25*w*hp[aa(i)]*hp[aa(j+2)]); add(i+2,j,0.25*w*hp[aa(i+2)]*hp[aa(j)])
def anti(a0,b0,n,w):  # antiparallel: a0+k <-> b0-k
    for k in range(n):
        i,j=a0+k,b0-k
        add(i,j,w*(0.6+hp[aa(i)]*hp[aa(j)]))
# N-domain sheet order b2-b1-b3-b4 (parallel)
par(29,47,6,3.0)   # b1-b2
par(29,85,6,3.0)   # b1-b3
par(85,104,6,2.6)  # b3-b4
# C-domain: b5/b6 hairpin, b9/b10 hairpin, parallel b5-b8, b8-b9, b7 edge next to b8
anti(157,175,7,2.6)  # 163<->169
anti(250,262,5,1.6); anti(249,262,5,1.0)
par(158,218,6,2.4)
par(218,249,6,2.2)
par(204,218,5,1.4)
# helix/strand and helix/helix packing priors (both faces, hydrophobic weighted)
pack=[('a1','b1',1.2),('a1','b2',1.2),('a1','a4',0.8),('a4','b4',1.0),('a4','b1',0.6),('a4','b3',0.6),
      ('a2','b2',0.8),('a2','b3',1.0),('a2b','b3',0.9),('a3','b3',0.9),('a3','b4',1.0),('a2','a3',0.7),('a2b','a3',0.6),('a2','a2b',0.4),
      ('a5','a4',0.7),('a5','a1',0.4),('a5','a8',0.5),('a5','a7',0.3),
      ('a6','b5',1.0),('a6','b6',0.9),('a6','b8',0.6),('a6b','b7',0.8),('a6b','a6',0.5),
      ('a7','b8',1.0),('a7','b9',1.0),('a8','b9',0.9),('a8','b10',0.9),('a8','b5',0.6),('a7','a8',0.5),('a7','a6',0.4),
      ('a6b','b8',0.5),('b7','a6',0.5)]
for a,b,w in pack:
    A=SSE[a];B=SSE[b]
    for i in range(A[0],A[1]+1):
        for j in range(B[0],B[1]+1):
            h=hp[aa(i)]*hp[aa(j)]
            if h<0.35: continue
            add(i,j,w*h**2*0.9)
# salt bridges / polar pairs between helices (weak)
chg={'K':1,'R':1,'E':-1,'D':-1}
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if chg.get(aa(i),0)*chg.get(aa(j),0)==-1 and (i,j) in score:
            score[(i,j)]+=0.3
# long-range filler: hydrophobic pairs within same domain
dom=lambda i:0 if i<=154 else 1
for i in range(25,L+1):
    for j in range(i+6,L+1):
        h=hp[aa(i)]*hp[aa(j)]
        if h>0.6 and dom(i)==dom(j): add(i,j,0.05*h)
ranked=sorted(score.items(),key=lambda x:-x[1])[:N]
with open('protein_a1a09b_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
print(len(ranked)); print(ranked[:30])
