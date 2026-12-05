# Contact prediction for protein_7469ad: FNR-like (ferredoxin reductase family) FAD-binding barrel + NAD(P) Rossmann domain.
# Heuristic ranks from assumed secondary structure / topology; scores are not probabilities.
import itertools
S='QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFESAPHPFSISGGHGQTLYFTVKTSGDHTKNIYDNLQAGSKVTLDRAYGHMIIEEGRENQVWIAGGIGITPFISYIREHPILDKQVHFYYSFRGDENAVYLDLLRNYAQKNPNFELHLIDSTKDGYLNFEQKEVPEHATVYMCGPISMMKALAKQIKKQNPKTELIYEGWKFK'
L=len(S); N=420
aa=lambda i:S[i-1]
fac={**{c:1.0 for c in 'FWYLIMV'},**{c:0.85 for c in 'KREQHC'},**{c:0.7 for c in 'DN'},
     **{c:0.55 for c in 'AT'},'S':0.45,'P':0.35,'G':0.08}
hyd=set('FWYLIMVC')
def pf(i,j):
    f=fac[aa(i)]*fac[aa(j)]
    if aa(i) in hyd and aa(j) in hyd: f*=1.25
    if {aa(i),aa(j)} in ({'K','E'},{'K','D'},{'R','E'},{'R','D'}): f*=1.15
    return f
sc={}
def add(i,j,w):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=sc.get((i,j),0)+w*pf(i,j)
# strands
st={'b1':(10,17),'b2':(22,29),'b3':(38,45),'b4':(54,59),'b5':(64,71),'b6':(88,94),
    'bA':(107,113),'bB':(133,139),'bC':(161,167),'bD':(186,191),'bE':(211,216)}
def inS(k,i): a,b=st[k]; return a-1<=i<=b+1
def anti(k1,k2,ssum,w):
    a,b=st[k1]
    for i in range(a-1,b+2):
        for d,ww in ((0,1.0),(2,0.35),(-2,0.35)):
            j=ssum-i+d
            if inS(k2,j): add(i,j,w*ww)
def par(k1,k2,off,w):
    a,b=st[k1]
    for i in range(a-1,b+2):
        for d,ww in ((0,1.0),(2,0.4),(-2,0.4)):
            j=i+off+d
            if inS(k2,j): add(i,j,w*ww)
# FAD barrel (antiparallel, mostly meander hairpins + closure)
anti('b1','b2',39,3.0)
anti('b2','b3',67,2.4)
anti('b3','b4',100,2.0)
anti('b4','b5',123,2.8)
anti('b5','b6',159,1.4)
anti('b1','b6',105,1.3)
# NAD Rossmann sheet order B-A-C-D-E, parallel
par('bA','bB',26,2.6)
par('bA','bC',54,2.6)
par('bC','bD',25,2.3)
par('bD','bE',25,2.0)
# helices
hel={'aA':(119,129),'aB':(143,157),'aC':(194,207),'hF':(75,85)}
def helix_face(h):
    a,b=hel[h]
    return [i for i in range(a,b+1) if aa(i) in hyd or aa(i) in 'A']
def pack(h,k,w):
    for i in helix_face(h):
        for j in range(st[k][0],st[k][1]+1):
            if aa(j) in hyd: add(i,j,w)
pack('aA','bA',0.55); pack('aA','bB',0.45); pack('aA','bC',0.3)
pack('aB','bB',0.45); pack('aB','bA',0.35); pack('aB','bC',0.3)
pack('aC','bD',0.5); pack('aC','bE',0.45); pack('aC','bC',0.3)
pack('hF','b5',0.35); pack('hF','b6',0.35); pack('hF','b1',0.25)
# helix-helix aA/aB? (same side guesses) and aB-aC
for i in helix_face('aB'):
    for j in helix_face('aC'): add(i,j,0.2)
# N-terminal segment 3-8 packing against barrel
for i in (3,5,7,8):
    for k in ('b1','b6','b2'):
        for j in range(*st[k]):
            if aa(j) in hyd: add(i,j,0.25)
# FAD site: RxYS-like motif (54-59), GxxS/T loop 72-79, C-terminal F220/W218 stacking on flavin,
# NAD P-loop 113-119 and GP motif 192-193 near the flavin
fad=[54,56,58,59,74,76,78,218,220,96,99,115,117,191]
for i,j in itertools.combinations(fad,2): add(i,j,0.35)
for i in (56,58,54):
    for j in (216,218,220): add(i,j,0.6)
# interdomain: FAD-domain last strand/linker (95-104) packs on NAD domain
for i in (96,99,100,101):
    for j in (109,111,137,139,163,165,189,213,215): add(i,j,0.25)
# generic fallback: hydrophobic pairs within sheets of same domain
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if aa(i) in hyd and aa(j) in hyd: add(i,j,0.02)
r=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_7469ad/protein_7469ad_contacts.txt','w') as f:
    for (i,j),s in r: f.write(f"{i} {j} {s:.3f}\n")
print(len(r)); print(r[:40])
