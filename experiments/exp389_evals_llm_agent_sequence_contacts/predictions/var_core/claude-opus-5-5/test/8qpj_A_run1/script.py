# Heuristic sequence-only contact prediction for protein_025123 (alpha/beta, parallel sheet assumed)
import itertools
s='MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDRPIPMKPKMDVLDFWTIIRPELPGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGVPRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQGRFEFKCERGATYGMTQLLYSDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRLAGLEPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG'
L=len(s); N=570
hyd={'I':1.0,'L':1.0,'V':0.9,'F':1.0,'M':0.85,'W':0.9,'Y':0.7,'C':0.7,'A':0.45,'T':0.3,'H':0.35,'P':0.2,'G':0.05,
     'S':0.15,'K':0.25,'R':0.3,'E':0.25,'Q':0.25,'D':0.15,'N':0.15}
size={'G':0.1,'A':0.5,'S':0.5,'T':0.6,'C':0.7,'P':0.5}
def sz(a): return size.get(a,1.0)
def h(i): return hyd[s[i-1]]
# secondary structure (1-based inclusive)
E={'b1':(3,11),'b2':(46,50),'b3':(87,95),'b4':(114,120),'b5':(150,154),'b6':(163,168),'b7':(200,205),'b8':(269,275)}
H={'a1':(22,39),'a2':(69,78),'a3':(99,110),'a4':(136,145),'a5':(175,195),'a6':(210,223),'a7':(229,241),'a8':(247,261),'a9':(283,296)}
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    if s[i-1]=='G' or s[j-1]=='G': v*=0.2
    v*=0.5+0.5*min(sz(s[i-1]),sz(s[j-1]))
    sc[(i,j)]=sc.get((i,j),0)+v
def pairstrands(a,b,par=True,w=1.0):
    (a0,a1),(b0,b1)=E[a],E[b]
    best=None
    for off in range(-8,9):
        tot=0;n=0
        for i in range(a0,a1+1):
            j=b0+(i-a0)+off
            if not par: j=b1-(i-a0)+off
            if b0<=j<=b1: tot+=h(i)*h(j); n+=1
        if n>=3:
            val=tot+0.3*n
            if best is None or val>best[0]: best=(val,off)
    off=best[1]
    for i in range(a0,a1+1):
        j=b0+(i-a0)+off if par else b1-(i-a0)+off
        if b0<=j<=b1:
            add(i,j,w*(0.6+h(i)*h(j)))
            for d in (-2,2):
                k=j+d if par else j-d
                if b0<=k<=b1: add(i,k,w*0.25*h(i)*h(k))
# assumed parallel sheet order: b2-b1-b3-b4-b7-b8, b5/b6 hairpin next to b4
for a,b in [('b1','b2'),('b1','b3'),('b3','b4'),('b4','b7'),('b7','b8')]:
    pairstrands(a,b,True,1.0)
pairstrands('b5','b6',False,0.9)
pairstrands('b4','b5',True,0.5)
def helixface(x0,x1):
    # pick heptad phase maximizing hydrophobicity
    best=max(range(7),key=lambda p:sum(h(i) for i in range(x0,x1+1) if (i-x0-p)%7 in (0,3,4)))
    return [i for i in range(x0,x1+1) if (i-x0-best)%7 in (0,3,4)]
def helix_strand(hn,en,w):
    x0,x1=H[hn]; y0,y1=E[en]
    face=helixface(x0,x1)
    for i in face:
        for j in range(y0,y1+1):
            # map relative positions: helix runs antiparallel to strand in beta-alpha-beta
            fi=(i-x0)/max(1,x1-x0); fj=1-(j-y0)/max(1,y1-y0)
            if abs(fi-fj)<0.35:
                add(i,j,w*h(i)*h(j)*(1-abs(fi-fj)))
def helix_helix(an,bn,w,anti=True):
    x0,x1=H[an]; y0,y1=H[bn]
    fa=helixface(x0,x1); fb=helixface(y0,y1)
    for i in fa:
        for j in fb:
            fi=(i-x0)/max(1,x1-x0); fj=(j-y0)/max(1,y1-y0)
            if anti: fj=1-fj
            if abs(fi-fj)<0.25: add(i,j,w*h(i)*h(j)*(1-2*abs(fi-fj)))
# beta-alpha-beta crossover helices pack on flanking strands
for hn,es in [('a1',['b1','b2']),('a2',['b2','b3']),('a3',['b3','b4']),('a4',['b4','b5']),
              ('a5',['b6','b7']),('a6',['b7']),('a8',['b8']),('a9',['b8','b1'])]:
    for e in es: helix_strand(hn,e,0.8)
for a,b in [('a6','a7'),('a7','a8'),('a1','a9'),('a3','a4'),('a5','a6'),('a2','a3')]:
    helix_helix(a,b,0.7)
# local hairpin/loop contacts and generic hydrophobic background
for i in range(1,L+1):
    for j in range(i+6,min(L,i+60)+1):
        v=0.05*h(i)*h(j)*sz(s[i-1])*sz(s[j-1])*(1.0 if j-i<12 else 0.5)
        sc[(i,j)]=sc.get((i,j),0)+v
# salt bridges between helices adjacent in sequence (i,i+? in helix-loop-helix)
pos='KR';neg='DE'
for i,j in list(sc):
    if (s[i-1] in pos and s[j-1] in neg) or (s[i-1] in neg and s[j-1] in pos):
        if sc[(i,j)]>0.1: sc[(i,j)]+=0.15
r=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_025123/protein_025123_contacts.txt','w') as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
print(len(r)); print(r[:30])
