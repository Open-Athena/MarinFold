# Contact prediction for protein_3e3875 (recognised as a profilin; plant/protist-like)
# Heuristic ranks, not probabilities.
seq='SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSNPNSFLEGGIHLGGEKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNNVVEKLGDYLKANNY'
L=len(seq); N=255
size={'G':0.1,'A':0.5,'S':0.5,'T':0.6,'C':0.75,'P':0.5,'D':0.7,'N':0.7,'V':0.85,'I':1,'L':1,'M':1,'F':1,'W':1,'Y':1,
      'K':0.85,'R':0.9,'E':0.8,'Q':0.8,'H':0.85}
aa=lambda i: seq[i-1]
S={}
def add(i,j,base):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s=base*(0.55+0.45*size[aa(i)]*size[aa(j)])
    S[(i,j)]=max(S.get((i,j),0),s)
# SSE: aN 6-16, b1 20-27, b2 32-38, a2 44-58, b3 63-71, b4 74-81, b5 84-90, b6 93-100, b7 103-110, aC 117-133
def ladder(r1,r2,ssum,base,diag=True):
    for i in range(r1[0],r1[1]+1):
        j=ssum-i
        if r2[0]<=j<=r2[1]:
            add(i,j,base)
            if diag:
                add(i,j+2,base*0.55); add(i,j-2,base*0.55)
# sheet order assumed 2-1-7-6-5-4-3, all antiparallel
ladder((93,100),(103,110),203,1.0)
ladder((20,27),(32,38),59,1.0)
ladder((63,71),(74,81),145,0.95)
ladder((84,90),(93,99),183,0.92)
ladder((74,81),(84,90),165,0.88)
ladder((20,27),(103,110),130,0.7)
# alternative registers (lower)
ladder((93,100),(103,110),201,0.45,False)
ladder((74,81),(84,90),163,0.45,False)
ladder((20,27),(103,110),128,0.4,False)
ladder((63,71),(74,81),147,0.4,False)
# N/C helix antiparallel packing (i+j ~ 139-141), buried faces
Nb=[6,9,10,13,14,17]; Cb=[118,121,122,125,128,129,132,134]
for i in Nb:
    for j in Cb:
        d=abs(i+j-139.5)
        if d<=2.5: add(i,j,0.85-0.08*d)
# poly-Pro aromatic cluster (W6,Y9,W34,Y128,L129,Y134)
for p in [(6,34),(6,134),(9,134),(34,128),(34,134),(6,128),(9,34),(34,129)]:
    add(*p,0.75)
# helix side of sheet (face A/Y)
faceA={1:[21,23,25,27],2:[34,36,38],7:[103,105,107,109],6:[96,98,100],5:[85,87,89],4:[76,78,80],3:[65,67,69,71]}
faceB={1:[20,22,24,26],2:[33,35,37],7:[104,106,108,110],6:[95,97,99],5:[84,86,88],4:[75,77,79,81],3:[64,66,68,70]}
hyd=set('VILMFWYCA')
def hp(i): return aa(i) in hyd
# N-helix over b2,b1,b7 ; C-helix over b1,b7,b6,b5,b4 (C-term near b2/b1, N-term near b5/b4)
for i in [10,14,6,13,17]:
    for st,w in [(1,0.6),(2,0.55),(7,0.5)]:
        for j in faceA[st]:
            if hp(i) and hp(j): add(i,j,w)
Cmap={118:[(5,0.5),(4,0.5),(6,0.45)],121:[(6,0.55),(5,0.5)],122:[(6,0.55),(7,0.5)],125:[(7,0.6),(6,0.5),(1,0.45)],
      128:[(1,0.55),(7,0.5),(2,0.45)],129:[(1,0.55),(7,0.5)],132:[(2,0.45),(1,0.45)]}
for i,lst in Cmap.items():
    for st,w in lst:
        for j in faceA[st]:
            if hp(j): add(i,j,w)
# alpha2 on the other face (B/X), over b1,b7,b6,b5 mostly
a2=[45,49,50,53,54,57]
for i in a2:
    for st,w in [(1,0.5),(2,0.45),(7,0.5),(6,0.5),(5,0.4),(4,0.35)]:
        for j in faceB[st]:
            if hp(j) and aa(i) in 'ILAV': add(i,j,w*(0.8 if aa(i)=='A' else 1))
# F113 / loops into core
for j in [22,24,104,106,97,64,77,79,37]: add(113,j,0.4)
for j in [37,22,33,104]: add(41,j,0.35)
for j in [64,65,69,77]: add(57,j,0.38)
# salt bridges / polar
for p,w in [((21,38),0.8),((39,66),0.3),((87,96),0.4),((123,130),0.0),((11,128),0.3),((49,82),0.3),((58,64),0.3)]:
    if w>0: add(*p,w)
# filler: generic hydrophobic pairs at long range
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if (i,j) not in S and hp(i) and hp(j) and aa(i)!='A' and aa(j)!='A':
            S[(i,j)]=0.1*size[aa(i)]*size[aa(j)]
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
assert len(ranked)==N
with open('protein_3e3875/protein_3e3875_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
