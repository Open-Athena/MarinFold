# Heuristic contact prediction for protein_025123 from sequence only.
# Assumed fold: two alpha/beta (Rossmann/flavodoxin-like) parallel-sheet domains.
import itertools
s=('MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDRPIPMKPKMDVLDFWTII'
   'RPELPGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGVPRTMNDGEGHGVAPTDALSMFADLVPNRGAILIP'
   'TRDGEQGRFEFKCERGATYGMTQLLYSDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAV'
   'AAEQEFVRRLAGLEPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG')
L=len(s); N=570
hyd={'I':1.0,'L':1.0,'V':0.9,'F':1.0,'M':0.8,'W':0.9,'Y':0.7,'C':0.6,'A':0.4,'T':0.25,
     'H':0.3,'P':0.1,'G':0.0,'S':0.1,'K':0.15,'R':0.2,'E':0.15,'Q':0.15,'D':0.05,'N':0.05}
size={'G':0,'A':.3,'S':.3,'T':.4,'C':.5,'P':.4,'D':.5,'N':.5,'V':.7,'I':.9,'L':.9,'M':.9,
      'F':1,'Y':1,'W':1,'H':.7,'K':.8,'R':.9,'E':.8,'Q':.8}
strands={'b1':(4,11),'b2':(44,50),'b3':(70,77),'b4':(86,92),'b5':(114,120),
         'b6':(149,154),'b7':(162,167),'b8':(200,208),'b9':(268,274)}
helices={'a1':(22,39),'a2':(97,110),'a3':(135,145),'a4':(175,194),'a5':(210,222),
         'a6':(228,242),'a7':(246,261),'a8':(282,296)}
# sheet orders (parallel): domain1 2-1-3-4-5, domain2 7-6-8-9
sheet_pairs=[('b2','b1'),('b1','b3'),('b3','b4'),('b4','b5'),('b7','b6'),('b6','b8'),('b8','b9')]
# helix packing on sheet: helix -> strands it covers
helix_on=[('a1',['b1','b2']),('a2',['b3','b4','b5']),('a3',['b5','b6']),('a4',['b6','b7','b8']),
          ('a5',['b8','b9']),('a7',['b8','b9']),('a8',['b9','b6'])]
helix_helix=[('a5','a6'),('a6','a7'),('a7','a8'),('a1','a2'),('a3','a4'),('a4','a5')]
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    a,b=s[i-1],s[j-1]
    if 'G' in (a,b): v*=0.25
    sc[(i,j)]=sc.get((i,j),0)+v
def h(i): return hyd[s[i-1]]
def rng(x): return range(x[0],x[1]+1)
# strand pairing
for A,B in sheet_pairs:
    a,b=strands[A],strands[B]
    best=None
    for off in range(-4,5):
        base=(b[0]+b[1])/2-(a[0]+a[1])/2
        o=int(round(base))+off
        tot=sum(h(i)*h(i+o) for i in rng(a) if b[0]<=i+o<=b[1])
        if best is None or tot>best[0]: best=(tot,o)
    o=best[1]
    for i in rng(a):
        j=i+o
        if b[0]<=j<=b[1]:
            add(i,j,3.0+1.5*h(i)*h(j))
            for d in (-2,2):
                if b[0]<=j+d<=b[1]: add(i,j+d,0.6*h(i)*h(j+d))
# helix-sheet packing: hydrophobic helix residues vs hydrophobic strand residues
for H,S in helix_on:
    hr=[i for i in rng(helices[H]) if h(i)>=0.7]
    for St in S:
        for i in hr:
            for j in rng(strands[St]):
                if h(j)>=0.7: add(i,j,1.0*h(i)*h(j))
# helix-helix antiparallel sequential
for A,B in helix_helix:
    a,b=helices[A],helices[B]
    best=None
    for c in range(a[0]+b[0],a[1]+b[1]+1):
        tot=sum(h(i)*h(c-i) for i in rng(a) if b[0]<=c-i<=b[1])
        if best is None or tot>best[0]: best=(tot,c)
    c=best[1]
    for i in rng(a):
        for d in (-1,0,1,3,-3,4,-4):
            j=c-i+d
            if b[0]<=j<=b[1]:
                w=1.6 if d==0 else (1.0 if abs(d)==1 else 0.6)
                add(i,j,w*(0.3+h(i)*h(j)))
# polar/salt bridges between charged residues in packed helix pairs
chg={'K':1,'R':1,'E':-1,'D':-1}
for A,B in helix_helix:
    for i in rng(helices[A]):
        for j in rng(helices[B]):
            if chg.get(s[i-1],0)*chg.get(s[j-1],0)==-1: add(i,j,0.35)
# generic background: hydrophobic pairs, mid-range preference
for i in range(1,L+1):
    for j in range(i+6,L+1):
        v=0.15*h(i)*h(j)*size[s[i-1]]*size[s[j-1]]
        if j-i<=12: v*=1.5
        add(i,j,v)
pairs=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_025123/protein_025123_contacts.txt','w') as f:
    for (i,j),v in pairs: f.write(f"{i} {j} {v:.3f}\n")
print(len(pairs)); print(pairs[:30])
