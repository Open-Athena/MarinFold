# Heuristic contact prediction for protein_731470 from sequence-derived secondary structure.
s='GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSKLFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQKLSALK'
L=len(s); N=353
size={'G':0,'A':.3,'S':.35,'T':.5,'C':.7,'P':.4,'D':.55,'N':.55,'E':.7,'Q':.7,'K':.7,'R':.8,'H':.75,
      'V':.85,'I':1,'L':1,'M':.95,'F':1,'Y':.95,'W':1}
hyd=set('VILMFYWC')
def rw(i,j):
    a,b=s[i-1],s[j-1]; w=size[a]*size[b]
    if a in hyd and b in hyd: w*=1.3
    if (a in 'KR' and b in 'DE') or (b in 'KR' and a in 'DE'): w*=1.2
    return w
sc={}
def add(i,j,w):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),w)+0.1*min(sc.get((i,j),0),w)
# strands (start,end) and antiparallel pairings: (strandA, strandB, i+j register sum, confidence)
st={1:(5,12),2:(23,28),3:(34,41),4:(53,59),5:(65,70),6:(73,78),7:(84,89),8:(102,107),
    9:(138,142),10:(151,156),11:(163,168),12:(170,175)}
pairs=[(2,3,62,1.0),(4,5,124,1.0),(5,6,143,0.9),(11,12,338,0.95),(3,4,94,0.8),
       (1,2,35,0.7),(6,7,162,0.7),(7,8,191,0.65),(9,10,293,0.6),(10,11,319,0.6),
       (8,9,245,0.45),(1,12,182,0.4),(12,1,180,0.0)]
for a,b,S,c in pairs:
    if c==0: continue
    a0,a1=st[a]; b0,b1=st[b]
    for i in range(a0,a1+1):
        j=S-i
        if b0-1<=j<=b1+1:
            add(i,j,c*(0.6+rw(i,j)))
            for d in (-2,2):
                add(i,j+d,0.35*c*(0.5+rw(i,j+d)))
# helices: 109-117, 119-131, 177-186 ; i,i+7 type packing weak
for h0,h1 in [(109,131),(177,186)]:
    for i in range(h0,h1+1):
        for d in (7,):
            j=i+d
            if j<=h1 and s[i-1] in hyd and s[j-1] in hyd: add(i,j,0.35*(0.5+rw(i,j)))
# helix 109-131 hydrophobic face onto sheet central strands (low confidence)
hface=[i for i in range(109,132) if s[i-1] in hyd]
core=[i for k in (3,4,5,7,8) for i in range(st[k][0],st[k][1]+1) if s[i-1] in hyd]
for i in hface:
    for j in core:
        add(i,j,0.12*rw(i,j))
# generic long-range hydrophobic core pairs between strands of neighbouring hairpins
for a in st:
    for b in st:
        if b<=a: continue
        for i in range(st[a][0],st[a][1]+1):
            for j in range(st[b][0],st[b][1]+1):
                if s[i-1] in hyd and s[j-1] in hyd: add(i,j,0.1*rw(i,j))
# fill
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if (i,j) not in sc and s[i-1] in hyd and s[j-1] in hyd: sc[(i,j)]=0.01*rw(i,j)
r=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_731470/protein_731470_contacts.txt','w') as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
print(len(r)); print(r[:20])
