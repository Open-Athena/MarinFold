# Heuristic contact prediction for protein_116a9d from sequence only.
# Scores are heuristic ranks, not probabilities.
import itertools
s=('DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVSEVLDSKFLSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMDGTKKSVLKNPDSQSQDKDRLEAGFQELHDCFRSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHYLAAVDPPSPEARKEVIDALVSLS')
L=len(s); N=471
aa=lambda i:s[i-1]
hyd=dict(I=1.0,L=1.0,V=0.9,F=1.0,M=0.9,W=0.9,Y=0.8,C=0.7,A=0.4,T=0.3,S=0.2,G=0.0,P=0.2,
         H=0.5,K=0.5,R=0.6,E=0.45,Q=0.5,D=0.35,N=0.35)
size=dict(G=0.05,A=0.4,S=0.45,T=0.55,P=0.4,C=0.7,D=0.65,N=0.65,V=0.85,I=1,L=1,M=1,F=1,Y=1,W=1,
          H=0.85,K=0.9,R=1,E=0.9,Q=0.9)
def pf(i,j):  # pair residue factor
    a,b=aa(i),aa(j)
    f=size[a]*size[b]
    if (a in 'KR' and b in 'DE') or (b in 'KR' and a in 'DE'): f*=1.25
    return f
score={}
def add(i,j,w):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    score[(i,j)]=score.get((i,j),0)+w*pf(i,j)

# strands and antiparallel ladders (i+j = const)
ladders=[ # (range1, range2, sum, weight)
 ((35,40),(44,51),86,1.0),((35,40),(44,51),84,0.35),     # S1/S2 hairpin
 ((48,54),(57,63),111,1.1),                              # S2/S3 hairpin
 ((133,140),(142,148),281,0.7),((133,140),(142,148),283,0.7), # S4/S5 hairpin
 ((174,181),(183,189),363,1.1),((174,181),(183,189),365,0.3), # S6/S7 hairpin
 ((183,189),(194,200),384,0.8),                          # S7/S8
 ((193,201),(204,212),405,1.1),((193,201),(204,212),403,0.3), # S8/S9 hairpin
]
for (a1,a2),(b1,b2),sm,w in ladders:
    for i in range(a1,a2+1):
        j=sm-i
        if b1<=j<=b2:
            add(i,j,w)
            add(i,j+2,0.3*w); add(i,j-2,0.3*w)
# parallel S5/S6 (beta-alpha-beta, low confidence)
for i in range(143,149): add(i,i+32,0.35)
# H6/H7 antiparallel helical hairpin (i+j ~ 466)
for i in range(214,231):
    for j in range(234,249):
        d=abs(i+j-466)
        if d<=2 and hyd[aa(i)]>0.6 and hyd[aa(j)]>0.6: add(i,j,0.75-0.15*d)
# helix-sheet packing (faces inferred from ladder registers)
faceA=[177,179,184,186,188,194,196,198,207,209,211]
faceB=[178,185,187,195,197,199,206,208,146,137,135]
H5=[160,164,167,170,171,174]
H67=[217,220,221,224,225,228,240,241,244,245,248]
faceX=[36,38,40,44,46,48,50,52,59,61]
H1=[68,69,72,73,77,78,81,82,83]
H4=[111,112,113,116,117,121,123,124]
def pack(A,B,w):
    for i in A:
        for j in B:
            if hyd[aa(i)]>0.6 and hyd[aa(j)]>0.6: add(i,j,w*hyd[aa(i)]*hyd[aa(j)])
pack(H5,faceA,0.28); pack(H67,faceB,0.25); pack(H1,faceX,0.25); pack(H4,faceX,0.15)
pack(H1,H4,0.15); pack(H5,H67,0.08)
# background: hydrophobic pairs at separation >=6 weighted mildly
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if 28<=i and j<=248:
            b=0.04*hyd[aa(i)]*hyd[aa(j)]
            if j-i<15: b*=1.3
            add(i,j,b) if b>0.02 else None
ranked=sorted(score.items(),key=lambda x:-x[1])[:N]
mx=ranked[0][1]
with open('protein_116a9d/protein_116a9d_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v/mx:.3f}\n")
print(len(ranked)); print(ranked[:40])
