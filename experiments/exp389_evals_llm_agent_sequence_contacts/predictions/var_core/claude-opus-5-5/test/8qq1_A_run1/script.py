# Heuristic contact prediction for protein_7469ad (FNR-like reductase: FAD barrel + NAD Rossmann-like domain)
import itertools
seq=('QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFESAPHPFSISGGHGQTLYFTVKTSGDHTKNIYDNLQAGSKVTLDRAYGHMIIEEGRENQVWIAGGIGITPFISYIREHPILDKQVHFYYSFRGDENAVYLDLLRNYAQKNPNFELHLIDSTKDGYLNFEQKEVPEHATVYMCGPISMMKALAKQIKKQNPKTELIYEGWKFK')
L=len(seq); N=420
aa=lambda i: seq[i-1]
prop={'G':0.1,'A':0.45,'S':0.5,'T':0.6,'P':0.45,'C':0.8,'D':0.65,'N':0.65,'E':0.8,'Q':0.8,'K':0.8,'R':0.85,'H':0.8,
      'V':0.9,'I':1.0,'L':1.0,'M':0.95,'F':1.0,'Y':0.95,'W':1.0}
S={}
def add(i,j,w):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s=w*(prop[aa(i)]*prop[aa(j)])**0.5
    S[(i,j)]=max(S.get((i,j),0),s)+0.05*min(S.get((i,j),0),s)

def anti(a,b,ssum,w):  # antiparallel strands a=(s,e), b=(s,e), pairing i+j=ssum
    for i in range(a[0],a[1]+1):
        j=ssum-i
        if b[0]<=j<=b[1]:
            add(i,j,w); add(i,j+2,0.55*w); add(i,j-2,0.55*w)
def para(a,b,off,w):     # parallel: i pairs with i+off
    for i in range(a[0],a[1]+1):
        j=i+off
        if b[0]<=j<=b[1]:
            add(i,j,w); add(i,j+2,0.5*w); add(i,j-2,0.35*w)

# ---- FAD-binding barrel (6 antiparallel strands + N-terminal extension)
A=(2,8); B=(10,17); C=(22,29); D=(38,45); E=(53,59); F=(64,71); G=(88,95); H=(98,102)
anti(B,C,39,1.0)     # beta1-beta2 hairpin
anti(E,F,124,1.0)    # beta4-beta5 hairpin (RxYS strand)
anti(C,D,68,0.75)
anti(D,E,99,0.6)
anti(F,G,158,0.6)
anti(G,B,105,0.5)    # barrel closure
anti(A,B,18,0.45)    # N-terminal extension hairpin
anti(A,G,100,0.35)
anti(G,H,0,0)        # placeholder
# ---- NAD-binding domain, parallel sheet order 3-2-1-4-5
b1=(108,113); b2=(133,139); b3=(161,167); b4=(186,191); b5=(211,216)
para(b1,b2,25,1.0)
para(b2,b3,28,0.9)
para(b1,b4,79,0.95)
para(b4,b5,25,0.9)
para(b1,b3,53,0.3)   # alternative order 2-1-3-4-5
# helices packing on the sheet
def pack(hel,strres,w):
    for i in hel:
        for j in strres: add(i,j,w)
aA=[120,121,124,125]; aB=[147,148,151,152,155]; aC=[194,197,198,201,204,205]
H1=[77,80,81,84]
pack(aA,[109,111,134,136],0.5)
pack(aB,[134,136,138,162,164,166],0.45)
pack(aC,[110,112,188,190,213,215],0.45)
pack(aC,[109,111,189,214],0.3)
pack(H1,[66,68,70,90,92,94,15,13],0.35)
pack(aA,aB,0.25)
# catalytic / cofactor cluster: RxYS Ser57, CGP Cys191, C-terminal aromatic F220/W218, GxGxxP
for (i,j,w) in [(57,191,0.7),(57,220,0.7),(191,220,0.7),(56,220,0.6),(54,218,0.5),(56,218,0.5),
                (191,216,0.5),(118,191,0.5),(118,57,0.4),(54,71,0.4),(54,111,0.3),(216,220,0.0),
                (110,218,0.35),(213,218,0.3),(215,220,0.4),(43,56,0.35),(58,220,0.35),(189,215,0.3)]:
    add(i,j,w)
# C-terminal tail continues beta5 region, packs on FAD side
pack([218,220],[56,58,66,68,113],0.3)
# filler: hydrophobic pairs within the same domain, weighted by sequence distance
hyd=set('VILMFYW')
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if aa(i) in hyd and aa(j) in hyd:
            same=(i<106)==(j<106)
            add(i,j,0.12 if same else 0.06)
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
with open('protein_7469ad/protein_7469ad_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:44])
