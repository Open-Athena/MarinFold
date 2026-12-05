# Heuristic sequence-only contact prediction for protein_8dd5eb (no tools/databases).
seq="GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFFNDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS"
L=len(seq); N=266
hyd=dict(zip("ACDEFGHIKLMNPQRSTVWY",[1.8,2.5,-3.5,-3.5,2.8,-0.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-0.8,-0.7,4.2,-0.9,-1.3]))
size=dict(zip("ACDEFGHIKLMNPQRSTVWY",[.3,.5,.5,.8,1,0,.8,.9,.9,.9,.9,.6,.4,.8,1,.3,.4,.8,1,1]))
strands={'b1':(12,16),'b2':(23,28),'b3':(32,38),'b4':(49,55),'b5':(63,69),'b6':(74,81),
         'b7':(97,101),'b8':(109,115),'b9':(118,124),'b10':(131,136)}
helix=(84,93)
# antiparallel ladders: (strandA, strandB, i+j sum, weight)
ladders=[('b2','b3',61,3.0),('b8','b9',233,3.0),('b9','b10',255,2.8),('b5','b6',144,2.6),
         ('b1','b2',39,2.2),('b3','b4',87,2.0),('b7','b8',211,2.0),('b6','b7',179,1.6),
         ('b1','b10',149,1.4),('b4','b5',119,1.2)]
def ss(i):
    for k,(a,b) in strands.items():
        if a<=i<=b: return k
    return None
def pairq(i,j):
    a,b=seq[i-1],seq[j-1]
    s=size[a]*size[b]
    if hyd[a]>1.5 and hyd[b]>1.5: s+=0.6
    if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'): s+=0.5
    if 'G' in (a,b): s*=0.1
    return s
sc={}
def add(i,j,v):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
for A,B,S,w in ladders:
    a0,a1=strands[A]; b0,b1=strands[B]
    for i in range(a0-1,a1+2):
        j=S-i
        if b0-1<=j<=b1+1:
            add(i,j,w*(0.5+pairq(i,j)))
            add(i,j+2,0.35*w*pairq(i,j+2)); add(i,j-2,0.35*w*pairq(i,j-2))
# long-range hydrophobic core (sheet packing), weaker
hp=[i for i in range(1,L+1) if seq[i-1] in 'FILMVWY' and ss(i)]
for x in hp:
    for y in hp:
        if y-x>=12 and ss(x)!=ss(y):
            add(x,y,0.5*pairq(x,y))
# helix 84-93 amphipathic face packs on sheet
for h in range(helix[0],helix[1]+1):
    if seq[h-1] in 'ILMF':
        for y in hp:
            if abs(y-h)>=10: add(h,y,0.4*pairq(h,y))
ranked=sorted(sc.items(),key=lambda t:-t[1])[:N]
with open('protein_8dd5eb/protein_8dd5eb_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
print(len(ranked)); print(ranked[:30])
