# Heuristic contact prediction for protein_36765b (sequence only; beta-sandwich assumption)
s='PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN'
L=len(s); N=266
strands={'b1':(12,19),'b2':(24,30),'b3':(40,45),'b4':(51,55),'b5':(74,80),
         'b6':(84,91),'b7':(98,103),'b8':(112,122),'b9':(128,137)}
size={'G':0,'A':0.3,'S':0.35,'T':0.45,'C':0.6,'P':0.3,'D':0.55,'N':0.55,'H':0.75,
      'V':0.85,'I':1,'L':1,'M':0.95,'F':1,'Y':0.95,'W':1,'K':0.8,'R':0.85,'E':0.8,'Q':0.8}
hyd=set('VILMFYWC')
# (strandA, strandB, register sum i+j, weight)  antiparallel pairings
pairings=[('b1','b2',43,1.0),('b1','b2',45,0.5),('b3','b4',96,0.8),('b5','b6',164,0.95),
          ('b6','b7',189,0.75),('b7','b8',215,0.7),('b8','b9',250,0.95),('b8','b9',248,0.5),
          ('b1','b9',149,0.6),('b4','b5',130,0.55),('b3','b6',131,0.45),('b2','b8',142,0.4)]
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
for a,b,S,w in pairings:
    a0,a1=strands[a]; b0,b1=strands[b]
    for i in range(a0,a1+1):
        j=S-i
        if b0<=j<=b1:
            f=size[s[i-1]]*size[s[j-1]]
            bonus=0.25 if (s[i-1] in hyd and s[j-1] in hyd) else 0
            add(i,j,w*(0.5+0.5*f)+bonus)
            # diagonal neighbours (i, j+-2) weaker, same face
            for d in (-2,2):
                jj=j+d
                if b0<=jj<=b1:
                    add(i,jj,0.35*w*(0.5+0.5*size[s[i-1]]*size[s[jj-1]]))
# generic hydrophobic core filler between strand residues
instrand=set()
for a0,a1 in strands.values(): instrand.update(range(a0,a1+1))
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if i in instrand and j in instrand and s[i-1] in hyd and s[j-1] in hyd:
            add(i,j,0.2+0.1*min(1,(j-i)/40))
        elif s[i-1] in 'KR' and s[j-1] in 'DE' or s[i-1] in 'DE' and s[j-1] in 'KR':
            if i in instrand and j in instrand: add(i,j,0.15)
ranked=sorted(sc.items(),key=lambda x:-x[1])
# pad if needed
if len(ranked)<N:
    have=set(sc)
    extra=[((i,j),0.05*size[s[i-1]]*size[s[j-1]]) for i in range(1,L+1) for j in range(i+6,L+1) if (i,j) not in have]
    extra.sort(key=lambda x:-x[1]); ranked+=extra
ranked=ranked[:N]
with open('protein_36765b/protein_36765b_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
