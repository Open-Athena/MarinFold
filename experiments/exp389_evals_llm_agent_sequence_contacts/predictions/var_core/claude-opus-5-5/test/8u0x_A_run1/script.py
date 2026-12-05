# Heuristic contact prediction for protein_731470 from sequence only.
s='GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSKLFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQKLSALK'
L=len(s); N=353
aa=lambda i:s[i-1]
size={'G':0.1,'A':0.4,'S':0.5,'T':0.6,'C':0.8,'P':0.4,'D':0.7,'N':0.7,'V':0.9,'I':1.0,'L':1.0,'M':1.0,'F':1.0,'Y':1.0,'W':1.0,'H':0.9,'K':0.85,'R':0.9,'E':0.85,'Q':0.85}
hyd=set('VILMFYWC')
strands={'b1':(5,12),'b2':(19,28),'b3':(34,42),'b4':(53,59),'b5':(65,70),'b6':(74,78),
         'b7':(85,90),'b8':(102,108),'b9':(138,146),'b10':(151,157),'b11':(164,169),'b12':(171,176)}
# antiparallel pairings: (strandA, strandB, i+j sum, confidence)
pairs=[('b1','b2',31,1.0),('b2','b3',62,1.0),('b4','b5',124,1.0),('b5','b6',144,0.85),
       ('b9','b10',297,1.0),('b11','b12',340,0.9),('b10','b11',321,0.7),('b3','b4',95,0.55),
       ('b6','b7',163,0.6),('b7','b8',192,0.5),('b8','b9',246,0.35),('b1','b8',113,0.3)]
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
for a,b,S,c in pairs:
    A=range(strands[a][0],strands[a][1]+1); B=range(strands[b][0],strands[b][1]+1)
    for i in A:
        for d in (0,):
            j=S-i+d
            if j in B:
                v=c*size[aa(i)]*size[aa(j)]
                if aa(i) in hyd and aa(j) in hyd: v*=1.3
                elif aa(i) in 'KR' and aa(j) in 'DE' or aa(i) in 'DE' and aa(j) in 'KR': v*=1.2
                add(i,j,v)
        for d in (-2,2):  # diagonal neighbours on same face (weaker)
            j=S-i+d
            if j in B: add(i,j,0.35*c*size[aa(i)]*size[aa(j)])
# helices: a1 109-118, a2 120-132, a3 177-186; antiparallel helical hairpin a1/a2
for i in range(109,119):
    for j in range(120,133):
        if abs((i+j)-240)<=1 and aa(i) in hyd and aa(j) in hyd: add(i,j,0.6)
        elif abs((i+j)-240)<=4 and aa(i) in hyd and aa(j) in hyd: add(i,j,0.35)
# i,i+7 helix intra contacts (hydrophobic)
for h in [(109,118),(120,132),(177,186)]:
    for i in range(h[0],h[1]+1):
        j=i+7
        if j<=h[1] and aa(i) in hyd and aa(j) in hyd: add(i,j,0.3)
# helix faces packing on sheet: generic hydrophobic long-range filler
helix_h=[i for i in list(range(109,133))+list(range(177,187)) if aa(i) in hyd]
strand_in=[]
for a,(x,y) in strands.items():
    for i in range(x,y+1):
        if aa(i) in hyd: strand_in.append(i)
for i in helix_h:
    for j in strand_in:
        add(i,j,0.12*size[aa(i)]*size[aa(j)])
for i in strand_in:
    for j in strand_in:
        if j-i>=6: add(i,j,0.08)
ranked=sorted(sc.items(),key=lambda x:-x[1])
# pad if needed with sequence-local hydrophobic pairs
k=0
while len(ranked)<N:
    k+=1
    for i in range(1,L+1):
        j=i+5+k
        if j<=L and (i,j) not in sc: ranked.append(((i,j),0.01)); sc[(i,j)]=0.01
        if len(ranked)>=N: break
with open('protein_731470/protein_731470_contacts.txt','w') as f:
    for (i,j),v in ranked[:N]: f.write(f"{i} {j} {v:.3f}\n")
