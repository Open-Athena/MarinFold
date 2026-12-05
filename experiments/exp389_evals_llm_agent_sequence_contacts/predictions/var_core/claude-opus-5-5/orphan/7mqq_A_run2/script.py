# Heuristic contact prediction for protein_91ecfe from sequence pattern only.
# Assumed fold: antiparallel meander sheet S1..S6 + C-terminal helix packed on one face.
s='GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR'
L=len(s); N=215
size={'G':0.1,'A':0.45,'S':0.45,'T':0.6,'C':0.7,'P':0.5,'D':0.65,'N':0.65,'V':0.85,'I':1,'L':1,'M':1,'F':1.05,'Y':1.0,'W':1.05,
      'H':0.85,'K':0.8,'R':0.9,'E':0.8,'Q':0.8}
hyd=set('VILMFYWC')
def r(i): return s[i-1]
def pf(i,j):
    a,b=r(i),r(j)
    f=size[a]*size[b]
    if a in hyd and b in hyd: f*=1.25
    if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'): f*=1.2
    return f
C={}
def add(i,j,w):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    C[(i,j)]=C.get((i,j),0)+w*pf(i,j)
# strands (inclusive) and antiparallel register sums (i+j const)
strands={'S1':(15,21),'S2':(48,55),'S3':(60,66),'S4':(71,76),'S5':(80,86),'S6':(89,95)}
ladders=[('S2','S3',116,1.0),('S3','S4',137,1.0),('S4','S5',156,1.0),('S5','S6',175,1.0),('S1','S2',70,0.45)]
for a,b,sm,w in ladders:
    a0,a1=strands[a]; b0,b1=strands[b]
    for i in range(a0,a1+1):
        j=sm-i
        if b0<=j<=b1:
            add(i,j,w)
            for d in (-2,2):
                if b0<=j+d<=b1: add(i,j+d,0.3*w)
# buried face (packs against helix 97-112)
core_sheet=[50,54,62,64,73,75,81,83,85,90,94,92]
helix_face=[97,101,104,105,108,100]
# rough geometric mapping: helix N-term near S5/S6, C-term toward S2/S3
hmap={97:[85,90,94,83],100:[83,92,81],101:[81,92,75,94],104:[75,81,73,64],105:[73,62,83],108:[62,64,54,73],111:[50,54,62],112:[54,50]}
for h,ts in hmap.items():
    for k,t in enumerate(ts): add(h,t,0.55-0.08*k)
# other face covered by N-terminal segment (7-20) and loop residues 25,36,40
nface=[49,51,63,65,74,89,91,93]
for n,ts in {7:[63,74,91],8:[65,51,89],12:[63,74,49,91],17:[51,65,49],19:[49,63,51],20:[93,74],25:[65,89],36:[74,63,91],40:[91,93]}.items():
    for k,t in enumerate(ts): add(n,t,0.28-0.05*k)
# extra surface salt bridges / polar
for i,j,w in [(80,95,0.3),(82,93,0.3),(52,66,0.3),(53,61,0.3),(87,97,0.2),(84,91,0.3),(55,60,0.3),(106,110,0)]:
    add(i,j,w)
# fill: any hydrophobic pairs with |i-j|>=6 among core sets get small score
allcore=sorted(set(core_sheet+nface+[7,8,12,17,19,20,97,104,107,108,103]))
for i in allcore:
    for j in allcore:
        if i<j: add(i,j,0.02)
ranked=sorted(C.items(),key=lambda x:-x[1])
out=[(i,j,v) for (i,j),v in ranked if j-i>=6][:N]
assert len(out)==N
mx=out[0][2]
with open('protein_91ecfe/protein_91ecfe_contacts.txt','w') as f:
    for i,j,v in out: f.write(f"{i} {j} {v/mx:.3f}\n")
print(out[:25])
