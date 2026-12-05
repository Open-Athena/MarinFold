# Heuristic contact prediction for protein_8dd5eb from sequence pattern only.
seq='GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFFNDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS'
L=len(seq); N=266
aa=lambda i: seq[i-1]
big=dict(F=1.0,W=1.0,Y=0.9,L=0.9,I=1.0,M=0.85,V=0.85,K=0.6,R=0.65,E=0.55,Q=0.5,D=0.4,N=0.4,H=0.6,C=0.7,T=0.35,S=0.25,A=0.3,P=0.3,G=0.0)
hyd=set('FWYLIMVC')
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    w=s*(0.5+0.5*min(big[aa(i)],big[aa(j)]))
    if aa(i) in hyd and aa(j) in hyd: w*=1.15
    if {aa(i),aa(j)} in ({'K','E'},{'K','D'},{'R','E'},{'R','D'}): w*=1.1
    S[(i,j)]=max(S.get((i,j),0),w)
# strands: b1 12-16, b2 23-28, b3 33-38, b4 49-55, b5 63-69, helix 73-91,
# b6 97-102, b7 109-115, b8 118-124, b9 130-136
# antiparallel hairpins: (start,end of residues 1, pair-sum, weight)
ladders=[((12,17),39,0.7),((12,17),40,0.55),((23,28),61,1.0),((33,38),88,0.9),
         ((49,55),120,0.9),((97,102),211,0.85),((109,115),233,1.0),
         ((118,124),255,0.7),((118,124),256,0.6)]
for (a,b),s,w in ladders:
    for i in range(a,b+1):
        j=s-i
        add(i,j,w)
        add(i,j+2,w*0.45); add(i,j-2,w*0.45)
# speculative long-range strand pairings: b1 with b5 edge, b5-b6, b1-b9
for (a,b),s,w in [((12,16),80,0.45),((63,69),165,0.35),((12,16),149,0.35)]:
    for i in range(a,b+1): add(i,s-i,w)
# helix intra contacts i,i+7 / i+4 beyond 6 not counted; i+7 face
hel=list(range(73,92))
hface=[75,76,79,80,83,84,87,90,91]
for i in hface:
    for j in hface:
        if 6<=j-i<=8: add(i,j,0.45)
# core: sheet faces
faceA=[24,26,28,33,35,37,51,53,55,65,67,69,13,15]
faceB=[25,27,34,36,38,50,52,54,64,66,68,14,16]
sh2=[99,101,110,112,114,119,121,123,133,135,132,136]
core=[i for i in faceA+faceB+sh2+hface if aa(i) in hyd]
for x in range(len(core)):
    for y in range(x+1,len(core)):
        i,j=sorted((core[x],core[y]))
        if (i,j) in S or j-i<6: continue
        # helix vs sheet2 / sheet1 faceB, sheet1 faceA vs sheet2
        s=0.18
        if (i in hface)!=(j in hface): s=0.22
        if (i in faceA and j in sh2) or (j in faceA and i in sh2): s=0.2
        add(i,j,s)
ranked=sorted(S.items(),key=lambda kv:-kv[1])
# fill if short
out=ranked[:N]
k=0
while len(out)<N:
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in S and len(out)<N and aa(i) in hyd and aa(j) in hyd:
                S[(i,j)]=0.01; out.append(((i,j),0.01))
with open('protein_8dd5eb_contacts.txt','w') as f:
    for (i,j),s in out: f.write(f"{i} {j} {s:.3f}\n")
print(len(out)); print(out[:30])
