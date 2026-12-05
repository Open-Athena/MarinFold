# Heuristic contact prediction for protein_bc2093 from sequence-pattern analysis only.
seq=("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKYPENCVV"
     "KELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVKLKRNEPCLTREEFLKKVEECRK")
L=len(seq); N=323
hyd=dict(zip("ACDEFGHIKLMNPQRSTVWY",[1.8,2.5,-3.5,-3.5,2.8,-0.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-0.8,-0.7,4.2,-0.9,-1.3]))
size=dict(zip("ACDEFGHIKLMNPQRSTVWY",[.3,.5,.5,.8,1,0,.8,.9,.9,.9,.9,.6,.4,.8,1,.3,.4,.8,1,1]))
def aa(i): return seq[i-1]
scores={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    if aa(i)=='G' or aa(j)=='G': s*=0.3
    s*=0.6+0.4*(size[aa(i)]*size[aa(j)])**0.5
    scores[(i,j)]=max(scores.get((i,j),0),s)
# antiparallel hairpins/ladders: (start_i, end_j, pair-sum, n pairs, base score)
ladders=[(10,25,35,6,0.80),   # b1(10-15)/b2(20-25)
         (20,35,55,8,0.95),   # b2/b3
         (28,43,71,8,0.95),   # b3/b4
         (98,115,213,8,0.95), # b6/b7
         (109,127,236,8,0.92),# b7/b8
         (123,137,260,6,0.88),# b8/b9
         (133,146,279,6,0.85),# b9/b10
         (78,82,180,5,0.45),  # b5/b6 (speculative)
         (37,43,120,5,0.30),  # b4/b5 (speculative)
        ]
for a,b,ssum,n,base in ladders:
    for i in range(a,a+n+3):
        j=ssum-i
        if j<=i: continue
        add(i,j,base)
        # diagonal neighbours (i,j+-2) same face, weaker
        add(i,j+2,base*0.45); add(i,j-2,base*0.45)
# helix packing onto sheets (heuristic, hydrophobic faces)
h2=[156,158,161,162,165,168,169]
sheetC=[100,102,111,113,123,125,127,133,135,144,147,149,146]
h1=[49,53,56,57,60]
sheetN=[12,21,23,25,30,32,39,41,43,66,69]
def hp(i,j): return (hyd[aa(i)]+hyd[aa(j)]+9)/18
for H,S,b in [(h2,sheetC,0.40),(h1,sheetN,0.38)]:
    for i in H:
        for j in S: add(i,j,b*hp(i,j))
# sandwich between faces / domain interface (low)
faceA=[99,101,103,110,122,126,134,136,143,145]
faceN=[11,13,22,24,31,33,38,40,20]
for i in faceA:
    for j in faceN: add(i,j,0.25*hp(i,j))
# beta5 and 64-70 segment with sheets
for i in [79,80,81,65,66,69]:
    for j in [12,13,22,24,31,40,41,100,102,113,147,149,144]:
        add(i,j,0.22*hp(i,j))
# generic fallback: hydrophobic pairs far in sequence
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if hyd[aa(i)]>1.5 and hyd[aa(j)]>1.5:
            add(i,j,0.10*hp(i,j))
ranked=sorted(scores.items(),key=lambda x:-x[1])[:N]
import os
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),"protein_bc2093_contacts.txt")
with open(out,"w") as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked))
