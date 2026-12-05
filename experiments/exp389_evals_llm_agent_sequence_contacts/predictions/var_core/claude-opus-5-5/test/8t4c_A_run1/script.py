# Heuristic contact prediction for protein_fccd57 (TlpA/ResA-like thioredoxin fold, CPSC motif)
seq='GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKISVYAINSIDNANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL'
L=len(seq); N=279
big=set('FWYLIMVKREQ'); 
def rw(i):
    a=seq[i-1]
    if a=='G': return 0.2
    if a in 'AST': return 0.6
    if a in 'P': return 0.5
    if a in 'CHDN': return 0.8
    return 1.0
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    S[(i,j)]=max(S.get((i,j),0),s)
def anti(r1,r2,tot,s,side=0.55):
    for i in range(r1[0],r1[1]+1):
        j=tot-i
        if r2[0]<=j<=r2[1]:
            add(i,j,s*rw(i)*rw(j))
            add(i,j+1,s*side*rw(i)*rw(j+1)); add(i,j-1,s*side*rw(i)*rw(j-1))
def par(r1,off,s,side=0.5):
    for i in range(r1[0],r1[1]+1):
        add(i,i+off,s*rw(i)*rw(i+off))
        add(i,i+off+2,s*side*rw(i)*rw(i+off+2)); add(i,i+off-2,s*side*0.8*rw(i)*rw(i+off-2))
# beta sheet: S1 18-23, S2 28-33, S3 39-46 (CxxC strand), S4 70-76, S6 116-122 (cis-Pro), S7 125-132
anti((115,122),(125,133),247,1.0)       # S6-S7 hairpin
anti((39,46),(116,124),163,0.95)        # S3 anti S6
par((39,46),30,0.9)                     # S3 parallel S4
anti((27,34),(68,77),103,0.6)           # S2 anti S4 (Trx beta1-like position)
anti((17,24),(27,34),51,0.65)           # N-terminal hairpin S1-S2
# active site: CxxC with cis-Pro loop
for a,b,s in [(49,116,0.8),(49,115,0.6),(52,116,0.5),(46,116,0.5),(45,116,0.55),(52,118,0.4),(49,118,0.45),(51,116,0.35)]:
    add(a,b,s)
H1=[53,56,59,60,63]; H4=[136,139,140,143,146,147]; H2=[83,84,87,90,91]; H3=[103,106,110,113]
fB=[40,42,44,70,72,74,117,119,121,126,128,130,30,32]   # face toward H1/H4
fA=[41,43,45,71,73,75,118,120,125,131,29,31,33]          # face toward H2/H3
import itertools
def grp(A,B,s):
    for i in A:
        for j in B:
            add(i,j,s*rw(i)*rw(j)*(1.0 if seq[i-1] in big and seq[j-1] in big else 0.8))
grp(H1,H4,0.42)
grp(H1,[42,44,70,72,74,32,30],0.36)
grp(H4,[117,119,121,126,128,130,42,44],0.38)
grp(H2,[41,43,45,71,73,75,29,31],0.34)
grp(H3,[118,120,125,131,41,43],0.32)
grp(H2,H3,0.3)
grp([20,22],[83,87,91,103],0.2)
grp([96,98,99],[103,110,113,87,91],0.22)
grp([5,13],[30,32,139],0.1)
# generic hydrophobic filler
hyd='FWYLIMV'
for i in range(18,L+1):
    for j in range(i+12,L+1):
        if seq[i-1] in hyd and seq[j-1] in hyd: add(i,j,0.08)
r=sorted(S.items(),key=lambda x:-x[1])[:N]
assert len(r)==N
with open('protein_fccd57/protein_fccd57_contacts.txt','w') as f:
    for (i,j),s in r: f.write(f"{i} {j} {s:.3f}\n")
