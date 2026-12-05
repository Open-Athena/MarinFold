# Heuristic contact prediction for protein_bc2093 from sequence-pattern analysis only.
import itertools
s='MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKYPENCVVKELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVKLKRNEPCLTREEFLKKVEECRK'
L=len(s); N=323
aa=lambda i:s[i-1]
size={'G':0.05,'A':0.4,'S':0.45,'T':0.55,'C':0.8,'P':0.4,'D':0.6,'N':0.6,'H':0.8,
      'E':0.75,'Q':0.75,'K':0.75,'R':0.85,'V':0.9,'I':1.0,'L':1.0,'M':0.95,'F':1.0,'Y':0.95,'W':1.0}
hyd=set('VILMFYWC')
def pw(i,j):
    a,b=aa(i),aa(j); w=size[a]*size[b]
    if a in hyd and b in hyd: w*=1.3
    if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'): w*=1.25
    return w
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v*pw(i,j))
# strands (guessed): b1 10-15, b2 18-26, b3 30-34, b4 37-43, b5 65-70, b6 78-82,
# b7 98-104, b8 109-116, b9 120-128, b10 132-137, b11 142-149; helices 49-59, 157-170
ladders=[((10,15),(18,26),33,3.0),((18,26),(30,34),55,3.0),((30,34),(37,43),71,3.0),
         ((98,104),(109,116),213,3.2),((109,116),(120,128),235,3.0),((120,128),(132,137),259,2.8),
         ((132,137),(142,149),279,2.8),((64,70),(78,82),147,1.4)]
for (a,b),(c,d),S,w in ladders:
    for i in range(a,b+1):
        j=S-i
        if c<=j<=d:
            add(i,j,w)
            for dj in (-2,2): add(i,j+dj,w*0.35)
# Sheet faces (from register): N-sheet faceA / faceB, C-sheet faceX / faceY
NA=[11,13,20,22,24,31,33,40]; NB=[12,21,23,25,30,32,39,41]
CX=[99,101,103,110,114,121,123,127,134,136,147]; CY=[100,102,111,113,126,133,142,144,146]
H1=[46,48,49,52,53,56,57]; H2=[158,161,162,165,168,169]
def block(A,B,w):
    for i in A:
        for j in B: add(i,j,w)
block(NA,CX,0.9)      # sandwich: N-sheet face A against C-sheet face X
block(NB,H1,0.8)      # helix 1 on N-sheet face B
block(CY,H2,0.8)      # C-terminal helix on C-sheet face Y
block([65,66,69,79,80,81],CX+NA,0.45)
block([86,90,93],CY+NB,0.35)
# possible barrel closure b1 with b11 (antiparallel, speculative)
for i in range(10,16): add(i,155-i,1.0)
# cysteine cluster (possible metal site), speculative
cys=[i+1 for i,c in enumerate(s) if c=='C']
for i,j in itertools.combinations(cys,2): add(i,j,0.6)
# helix i,i+7 within helices
for h in [(49,59),(157,170)]:
    for i in range(h[0],h[1]-6): add(i,i+7,0.5)
# fill with weak sequence-separation prior among hydrophobics
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if (i,j) not in sc and aa(i) in hyd and aa(j) in hyd: sc[(i,j)]=0.05*pw(i,j)
r=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_bc2093/protein_bc2093_contacts.txt','w') as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
print(len(r)); print(r[:40])
