# Heuristic contact prediction for protein_36765b (sequence-only, beta-rich fold assumed)
s='PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN'
L=len(s); N=266
big=set('FWYLIMVKREQH'); hyd=set('FWYLIMVC')
def rw(a):  # residue weight
    c=s[a-1]
    if c=='G': return 0.1
    if c in 'AST': return 0.5
    if c in hyd: return 1.0
    if c in 'PDN': return 0.6
    return 0.8
# strands (1-based)
S={1:(12,19),2:(24,30),3:(33,38),4:(41,46),5:(49,55),6:(72,80),7:(85,91),8:(92,96),
   9:(112,121),10:(124,129),11:(131,137)}
# antiparallel pairings: (strandA, strandB, i+j sum, base weight)
pairs=[(1,2,43,1.0),(2,3,63,0.8),(3,4,79,0.8),(4,5,94,0.9),(6,7,165,1.0),
       (9,10,245,1.0),(10,11,261,1.0),
       (1,11,150,0.7),(5,6,128,0.6),(7,9,205,0.6),(2,11,165-0,0.0)]
sc={}
def add(i,j,v):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
for a,b,tot,w in pairs:
    if w==0: continue
    (a0,a1),(b0,b1)=S[a],S[b]
    for i in range(a0,a1+1):
        j=tot-i
        if b0-1<=j<=b1+1:
            v=w*rw(i)*rw(j)
            if s[i-1] in hyd and s[j-1] in hyd: v*=1.3
            add(i,j,v)
            add(i,j+2,0.45*w*rw(i)*rw(j+2) if j+2<=L else 0)
            add(i,j-2,0.45*w*rw(i)*rw(j-2))
# cross-sheet hydrophobic core filler: hydrophobic strand residues far apart
core=[i for k,(a,b) in S.items() for i in range(a,b+1) if s[i-1] in hyd]
for x in core:
    for y in core:
        if y-x>=12: add(x,y,0.25*rw(x)*rw(y)*(1.0 if y-x>24 else 0.8))
# polar/charged fill between strand residues
strres=[i for k,(a,b) in S.items() for i in range(a,b+1)]
for x in strres:
    for y in strres:
        if y-x>=12 and ((s[x-1] in 'KR' and s[y-1] in 'DE') or (s[x-1] in 'DE' and s[y-1] in 'KR')):
            add(x,y,0.15)
ranked=sorted(sc.items(),key=lambda t:-t[1])[:N]
assert len(ranked)==N
with open('protein_36765b/protein_36765b_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
