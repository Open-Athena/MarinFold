# Heuristic contact prediction: assumed beta-meander (b2..b7) plus weak N-terminal strand pairings.
seq="GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L=len(seq); N=215
w={'W':1.0,'F':1.0,'Y':.95,'L':.95,'I':.95,'M':.9,'V':.85,'R':.75,'K':.7,'E':.65,'Q':.65,'H':.7,
   'C':.8,'N':.5,'D':.5,'T':.45,'S':.3,'A':.35,'P':.3,'G':.05}
sc={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6:return
    v=s*(w[seq[i-1]]*w[seq[j-1]])**.5
    sc[(i,j)]=max(sc.get((i,j),0),v)
# (start_i, start_j, length, ladder confidence): antiparallel pairs i+k, j-k
ladders=[(49,66,7,1.0),(62,76,5,0.9),(72,83,4,0.8),(79,94,7,0.95),(90,107,6,0.9),
         (16,54,5,0.5),(16,107,5,0.35),(7,20,0,0)]
for a,b,n,c in ladders:
    for k in range(n):
        add(a+k,b-k,c)
        # diagonal neighbours (weaker)
        add(a+k,b-k-2,c*0.35); add(a+k,b-k+2,c*0.35)
# cross-strand i,i+2 same-face packing (strands two apart in meander)
strands=[list(range(49,56)),list(range(60,67)),list(range(72,77)),list(range(79,86)),list(range(88,96)),list(range(102,108))]
faceA={49,51,53,62,64,66,74,76,81,83,85,88,90,92,94,103,105,107}
for x in range(len(strands)):
    for y in range(x+2,len(strands)):
        for i in strands[x]:
            for j in strands[y]:
                if (i in faceA)==(j in faceA):
                    add(i,j,0.4/(y-x-0.5))
# N-terminal hydrophobics (7,8,12,17,19,20,25,36,40) vs sheet core, weak
for i in [7,8,12,17,19,20,25,36,40]:
    for j in [50,54,63,65,73,75,89,91,93,104]:
        add(i,j,0.15)
r=sorted(sc.items(),key=lambda t:-t[1])[:N]
with open('protein_91ecfe/protein_91ecfe_contacts.txt','w') as f:
    for (i,j),s in r: f.write(f"{i} {j} {s:.3f}\n")
print(L,len(r))
