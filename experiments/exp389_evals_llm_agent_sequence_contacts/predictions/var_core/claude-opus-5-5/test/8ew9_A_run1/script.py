# Heuristic contact prediction for protein_116a9d (sequence only; no fold recognised).
import os
S=('DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVSEVLDSKFLSQAFID'
   'TAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMDGTKKSVLKNPDSQSQDKDRLEAGFQELHDCF'
   'RSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHYLAAVDPPSPEARKEVIDALVSLS')
L=len(S); N=471
aa=lambda i:S[i-1]
# residue "contact propensity" (big side chains high, G ~0)
W={'G':0.05,'A':0.35,'S':0.35,'T':0.45,'C':0.7,'P':0.3,'D':0.5,'N':0.5,'E':0.7,'Q':0.7,'K':0.7,'R':0.8,
   'H':0.7,'V':0.8,'I':0.95,'L':0.95,'M':0.9,'F':1.0,'Y':0.95,'W':1.0}
HYD=set('VILMFYWC')
def pw(i,j):
    a,b=aa(i),aa(j); w=W[a]*W[b]
    if a in HYD and b in HYD: w*=1.25
    if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'): w*=1.2
    return w
score={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    score[(i,j)]=max(score.get((i,j),0),s*pw(i,j)) if (i,j) in score else s*pw(i,j)
    # accumulate weakly if added by several rules
def antipar(a0,a1,b0,b1,const,s,diag=0.35):
    for i in range(a0,a1+1):
        j=const-i
        if b0<=j<=b1:
            add(i,j,s)
            for d in (-2,2):  # same-face diagonal neighbours
                if b0<=j+d<=b1: add(i,j+d,s*diag)
def par(a0,a1,b0,b1,off,s):
    for i in range(a0,a1+1):
        j=i+off
        if b0<=j<=b1: add(i,j,s)
def pack(A,B,s):
    for i in A:
        for j in B: add(i,j,s)
# --- secondary structure (predicted) ---
# b0 12-20, b1 33-40, b2 44-52, b3 57-63, b4 68-73, a1 75-86, a2 96-104, a3 110-118,
# b5 121-125, b6 134-139, a4 156-175, b7 183-188, b8 193-199, b9 205-212, a5 215-229, a6 234-248
# Meander sheet b1-b2-b3-b4 (antiparallel hairpins, register chosen to keep hydrophobic faces together)
antipar(33,40,44,52,85,1.0)
antipar(44,52,57,63,109,1.0)
antipar(57,63,67,74,131,0.85)
# C-terminal hairpins b7-b8, b8-b9
antipar(183,188,193,199,382,0.8)
antipar(193,199,204,212,404,0.55)
# b6 parallel/antiparallel to b9 (low confidence)
par(134,139,204,212,71,0.4)
# N-terminal strand b0 pairs with b1 edge? (low)
antipar(12,20,33,40,52,0.35)
# b4 next to b6 (low)
antipar(68,73,134,139,207,0.3)
# helix hairpin a5/a6
a5=[216,217,220,221,222,224,225,226,228,229]; a6=[236,237,240,241,243,244,245,247,248]
for i in a5:
    for j in a6:
        d=abs((i+j)-465)
        if d<=3: add(i,j,0.95-0.12*d)
a4=[160,164,167,168,171,174,175]
a1=[77,78,81,82,85]; a3=[111,112,113,116,117]
sheetin=[33,35,37,39,46,50,52,57,59,61,68,70,72]
sheetout=[34,36,38,40,45,47,49,51,58,60,62,69,71,73]
csheet=[184,186,188,194,196,198,206,208,212,135,137,139]
csheet2=[185,187,195,197,199,207,209,211,136,138]
pack(a4,a5,0.4); pack(a4,a6,0.35)
pack(a5,csheet,0.3); pack(a4,csheet,0.25)
pack(a1,sheetout,0.3); pack(a3,sheetout,0.25); pack(a1,a3,0.3)
pack(sheetin,csheet2,0.2); pack(sheetin,a5+a6,0.2)
pack([121,123,124],sheetin+a1+a3,0.2)
# generic fill: any hydrophobic pair with |i-j|>=12
for i in range(1,L+1):
    for j in range(i+12,L+1):
        if aa(i) in HYD and aa(j) in HYD: add(i,j,0.12)
# termini (1-11, 87-95, 149-155) likely disordered: down-weight
dis=set(list(range(1,12))+list(range(87,96))+list(range(148,156)))
for k in list(score):
    if k[0] in dis or k[1] in dis: score[k]*=0.5
ranked=sorted(score.items(),key=lambda x:-x[1])[:N]
mx=ranked[0][1]
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_116a9d_contacts.txt')
with open(out,'w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s/mx:.3f}\n")
print(len(ranked))
