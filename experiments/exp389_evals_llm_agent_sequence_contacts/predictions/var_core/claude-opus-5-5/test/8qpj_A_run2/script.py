# Heuristic contact prediction for protein_025123 (sequence only).
# Assumed fold: (beta/alpha) TIM-barrel-like, 8 parallel strands in sequence order, barrel closed S8-S1.
import math
seq=('MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDRPIPMKPKMDVLDFWTIIRPELPGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGVPRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQGRFEFKCERGATYGMTQLLYSDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRLAGLEPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG')
L=len(seq); N=570
KD={'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
size={'G':0,'A':0.3,'S':0.35,'T':0.5,'C':0.6,'P':0.5,'D':0.7,'N':0.7,'V':0.8,'E':0.9,'Q':0.9,'H':0.9,'I':1,'L':1,'M':1,'K':0.9,'R':1,'F':1,'Y':1,'W':1}
strands=[(3,10),(44,50),(69,77),(114,119),(150,155),(162,168),(200,207),(268,275)]
helices={0:[(22,38)],2:[(86,95),(98,110)],3:[(134,145)],5:[(176,193)],6:[(210,222),(228,243),(246,261)],7:[(283,296)]}
def r(i): return seq[i-1]
def hyd(i): return (KD[r(i)]+4.5)/9.0
def pairw(i,j):
    a,b=r(i),r(j)
    w=size[a]*size[b]
    hp=hyd(i)*hyd(j)
    chg={'K':1,'R':1,'D':-1,'E':-1}
    sb=1 if chg.get(a,0)*chg.get(b,0)<0 else 0
    return w*(0.4+0.6*hp)+0.35*sb*w
sc={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    if r(i)=='G' or r(j)=='G': s*=0.15
    sc[(i,j)]=sc.get((i,j),0)+s
# inward-facing parity of each strand by hydrophobicity
def inward(st):
    a,b=st
    e=[hyd(k) for k in range(a,b+1,2)]; o=[hyd(k) for k in range(a+1,b+1,2)]
    return a if sum(e)/len(e)>=sum(o)/len(o) else a+1
ns=len(strands)
for k in range(ns):
    s1=strands[k]; s2=strands[(k+1)%ns]
    # align C-terminal ends (active-site end aligned in TIM barrels)
    off=s2[1]-s1[1]
    for i in range(s1[0],s1[1]+1):
        for d,w in [(0,1.0),(-1,0.45),(1,0.45),(-2,0.35),(2,0.35)]:
            j=i+off+d
            if s2[0]-1<=j<=s2[1]+1:
                add(i,j,2.2*w*pairw(i,j))
    # i,i+2 strand neighbours across barrel (k,k+2) weak
for k in range(ns):
    s1=strands[k]; s2=strands[(k+2)%ns]
    off=s2[1]-s1[1]; p1=inward(s1); p2=inward(s2)
    for i in range(p1,s1[1]+1,2):
        for j in range(p2,s2[1]+1,2):
            if abs(j-(i+off))<=2: add(i,j,0.5*pairw(i,j))
# helix-strand packing: helix after strand k packs on strands k and k+1 (outward faces)
def hface(h):
    a,b=h; best=None
    for ph in range(7):
        idx=[k for k in range(a,b+1) if ((k-a)*100+ph*100/7*7)%360<0]  # placeholder
    # use hydrophobic moment phase
    bestv=-1;bp=0
    for ph in range(0,360,20):
        v=sum(hyd(k)*math.cos(math.radians(100*(k-a)+ph)) for k in range(a,b+1))
        if v>bestv: bestv=v;bp=ph
    return [k for k in range(a,b+1) if math.cos(math.radians(100*(k-a)+bp))>0.3]
for k,hl in helices.items():
    for h in hl:
        face=hface(h)
        for sk in (k,(k+1)%ns):
            st=strands[sk]; p=inward(st)
            outs=[i for i in range(st[0],st[1]+1) if (i-p)%2==1]
            for hi in face:
                f=(hi-h[0])/max(1,h[1]-h[0])
                for si in outs:
                    g=(si-st[0])/max(1,st[1]-st[0])
                    dist=abs((1-f)-g)
                    if dist<0.35:
                        add(hi,si,1.1*(1-dist/0.35)*pairw(hi,si))
# helix-helix: consecutive helices (outer layer neighbours) and helices within multi-helix segment
hl_all=[(k,h) for k,hl in sorted(helices.items()) for h in hl]
for x in range(len(hl_all)):
    for y in range(x+1,len(hl_all)):
        (k1,h1),(k2,h2)=hl_all[x],hl_all[y]
        adj = (k2-k1) in (0,1,2) or (k1==0 and k2==7)
        if not adj: continue
        f1=hface(h1); f2=hface(h2)
        wt=0.7 if k1==k2 else 0.45
        for i in f1:
            fi=(i-h1[0])/max(1,h1[1]-h1[0])
            for j in f2:
                fj=(j-h2[0])/max(1,h2[1]-h2[0])
                d=abs(fi-(1-fj)) if True else 0
                if d<0.3: add(i,j,wt*(1-d/0.3)*pairw(i,j))
# active site: polar residues at C-terminal ends of strands / following loop
cat=[10,47,72,74,119,121,122,155,156,166,168,201,204,208,273,275]
for a in range(len(cat)):
    for b in range(a+1,len(cat)):
        i,j=cat[a],cat[b]
        if r(i) in 'DEHKRCNQYW' and r(j) in 'DEHKRCNQYW': add(i,j,0.35)
# local helix i,i+7 not counted much; short loops hairpin-like (S5-S6 162-168 vs 150-155 antiparallel?)
for i in range(150,156):
    j=318-i
    if 162<=j<=168: add(i,j,0.6*pairw(i,j))
ranked=sorted(sc.items(),key=lambda x:-x[1])[:N]
mx=ranked[0][1]
with open('protein_025123/protein_025123_contacts.txt','w') as fo:
    for (i,j),s in ranked: fo.write(f"{i} {j} {s/mx:.3f}\n")
print(len(ranked)); print(ranked[:30])
