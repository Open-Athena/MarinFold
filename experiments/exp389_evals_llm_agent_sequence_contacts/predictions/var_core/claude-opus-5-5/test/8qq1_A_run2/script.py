# Contact prediction for protein_7469ad (FNR-like / siderophore-interacting-protein-type
# FAD-binding barrel + NAD(P)-binding Rossmann-like domain). Ranks are heuristic, not probabilities.
import itertools
seq=("QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFESAPHPFSISGGHGQTLYFTVKTSGDHTKNIYDNLQAGSKVTLDRAYGHMIIEEGRENQVWIAGGIGITPFISYIREHPILDKQVHFYYSFRGDENAVYLDLLRNYAQKNPNFELHLIDSTKDGYLNFEQKEVPEHATVYMCGPISMMKALAKQIKKQNPKTELIYEGWKFK")
L=len(seq); N=420
aaw={'G':0.1,'A':0.5,'S':0.5,'T':0.6,'C':0.8,'P':0.4,'D':0.6,'N':0.6,'E':0.8,'Q':0.8,'K':0.8,'R':0.9,'H':0.8,
     'V':0.95,'I':1.0,'L':1.0,'M':1.0,'F':1.0,'Y':0.95,'W':1.0}
hyd=set('VILMFYWC')
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    w=s*(aaw[seq[i-1]]*aaw[seq[j-1]])**0.5
    S[(i,j)]=max(S.get((i,j),0),w)
def anti(a,b,c,d,tot,base):
    # strands a..b and c..d antiparallel with i+j=tot
    for i in range(a,b+1):
        j=tot-i
        if c<=j<=d:
            add(i,j,base)
            for dj in (-2,2): 
                if c<=j+dj<=d: add(i,j+dj,base*0.45)
def par(a,b,c,d,off,base):
    for i in range(a,b+1):
        j=i+off
        if c<=j<=d:
            add(i,j,base)
            add(i,j+2,base*0.4); add(i,j-2,base*0.4)
# ---- FAD-binding six-stranded barrel (meander-like) ----
anti(10,17,22,29,39,10)    # b1-b2 hairpin
anti(22,29,38,45,68,8.5)   # b2-b3
anti(39,45,53,59,100,8.5)  # b3-b4 (RxYS-like strand 'PFSIS')
anti(53,59,65,71,124,10)   # b4-b5 hairpin (GGHGQ turn)
anti(65,71,88,96,160,7)    # b5-b6
anti(9,15,89,96,105,4.5)   # barrel closure b1-b6 (uncertain)
anti(2,8,10,17,17,2.5)     # N-terminal segment folding back (speculative)
# helix 77-85 packing onto barrel
for h in (80,81,84):
    for t in (66,68,70,90,92,42,44): add(h,t,3.0)
# ---- NAD(P)-binding domain: parallel sheet order 3-2-1-4-5 ----
par(107,112,132,139,25,9)    # b1-b2
par(107,112,186,191,79,9)    # b1-b4
par(186,191,211,216,25,8.5)  # b4-b5
par(132,139,162,168,30,7)    # b2-b3
# helices packing on the sheet
hA=[120,121,124,125]; hB=[146,147,150,151,154]; hC=[194,197,198,201,204,205]
for h in hA:
    for t in (109,111,134,136,138): add(h,t,4.5)
for h in hB:
    for t in (134,136,138,164,166): add(h,t,4.0)
for h in hC:
    for t in (109,111,188,190,213,215): add(h,t,4.5)
for a,b in itertools.product(hA,hC): add(a,b,2.5)
# catalytic/FAD-site cluster: Ser of RxYS (S57), Cys of CGP (C191), Glu before C-term W (E216), W218
for a,b,s in [(57,191,6),(57,216,5),(191,216,6),(56,218,4),(59,218,3.5),(58,216,3),(114,191,2.5),(55,191,3)]:
    add(a,b,s)
# interdomain: b6/linker (96-106) against NAD domain helix C / b5
for a in (99,100,101):
    for b in (211,213,215,198,201): add(a,b,2.0)
# ---- filler: hydrophobic pairs within predicted strands/helices of same domain ----
ss=set()
for a,b in [(2,8),(10,17),(22,29),(38,45),(53,59),(65,71),(77,85),(88,96),(98,102),(107,112),(119,128),(132,140),(143,158),(162,168),(186,191),(193,207),(211,218)]:
    ss.update(range(a,b+1))
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if i in ss and j in ss and seq[i-1] in hyd and seq[j-1] in hyd:
            same=(i<=104)==(j<=104)
            sep=j-i
            s=(1.2 if same else 0.6)*(1.0 if sep<60 else 0.7)
            add(i,j,s)
# fallback filler for remaining
for i in range(1,L+1):
    for j in range(i+6,min(L,i+12)+1):
        add(i,j,0.2)
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
with open('protein_7469ad/protein_7469ad_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:45])
