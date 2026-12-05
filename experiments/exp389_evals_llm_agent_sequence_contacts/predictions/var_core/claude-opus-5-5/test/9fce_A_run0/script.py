# Heuristic contact prediction for protein_3c5cb5 (class I SAM-dependent methyltransferase fold,
# Rossmann-like 7-strand sheet, order 3-2-1-4-5-7-6, beta7 antiparallel). Scores are heuristic ranks.
import math
seq=("GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELPDSEVVLVDRSELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREALRPGGVFVNVEQVQGPLPHLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFRSVDCLAKDFRFATYAGWVS")
L=len(seq); N=435
def aa(i): return seq[i-1]
W={}
for c in "FWYLIMV": W[c]=1.0
for c in "KREQ": W[c]=0.7
for c in "HND": W[c]=0.6
W['C']=0.85; W['A']=0.5; W['T']=0.5; W['S']=0.4; W['G']=0.1; W['P']=0.35
def w(i): return W[aa(i)]
S={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    S[(i,j)]=S.get((i,j),0)+s
# ---- sheet: parallel strands, register as (start_a,start_b,length)
par=[(51,75,5,'b1b2'),(51,115,5,'b1b4'),(74,97,5,'b2b3'),(114,146,5,'b4b5')]
# fix registers: b1 51-55 <-> b2 74-78 shifted so 52<->75
par=[(50,73,6),(50,113,6),(73,96,6),(113,145,7)]
for a,b,n in par:
    for k in range(n):
        i,j=a+k,b+k
        add(i,j,1.0*math.sqrt(w(i)*w(j))+0.3)
        add(i,j+1,0.35*math.sqrt(w(i)*w(j+1)))
        add(i+1,j,0.35*math.sqrt(w(i+1)*w(j)))
# antiparallel: b5 146-151 vs b7 219-224 (i+j=370); b6 211-216 vs b7 (i+j=435)
for tot,rng in [(370,range(145,153)),(435,range(210,217))]:
    for i in rng:
        j=tot-i
        add(i,j,0.9*math.sqrt(w(i)*w(j))+0.25)
        add(i,j+2,0.25*math.sqrt(w(i)*w(j+2)))
        add(i,j-2,0.25*math.sqrt(w(i)*w(j-2)))
# ---- coarse geometry: element -> (residues, x lateral, face, height(N), height(C))
# strands: height 0 at N(bottom) to 1 at C(top, SAM edge)
E={
 'b3':(range(96,102),0,0,0,1),'b2':(range(73,79),1,0,0,1),'b1':(range(50,56),2,0,0,1),
 'b4':(range(113,119),3,0,0,1),'b5':(range(145,152),4,0,0,1),'b7':(range(219,225),5,0,1,0),
 'b6':(range(210,217),6,0,0,1),
 'aA':(range(59,70),1.4,1,1,0),'aB':(range(80,92),0.3,1,1,0),'aZ':(range(29,46),3.2,1,1.1,-0.1),
 'a0':(range(17,28),4.3,1,0.2,1.0),
 'aD0':(range(119,127),3.0,-1,1.1,0.8),'aD':(range(129,143),3.7,-1,1.0,0.0),
 'aE':(range(197,210),5.3,-1,1.0,0.0),
 'ins1':(range(159,177),5.0,-1,1.6,1.2),'ins2':(range(179,191),4.0,-1,1.5,1.3),
}
def height(el,i):
    r,x,f,h0,h1=E[el]; r=list(r); t=(i-r[0])/max(1,len(r)-1); return h0+(h1-h0)*t
# strand face parity (face A = +1 side, buried toward aA/aB): assumed from register
faceA={52,54,75,77,115,117,147,149,98,100,220,222,212,214}
def sface(i): return 1 if i in faceA else -1
helices=[k for k in E if E[k][2]!=0]; strands=[k for k in E if E[k][2]==0]
# helix buried positions by hydrophobic moment
def buried(el):
    r=list(E[el][0]); best=None
    for ph in range(0,360,10):
        m=sum(w(i)*math.cos(math.radians(100*(i-r[0])+ph)) for i in r)
        if best is None or m>best[0]: best=(m,ph)
    ph=best[1]
    return {i:max(0,math.cos(math.radians(100*(i-r[0])+ph))) for i in r}
B={h:buried(h) for h in helices}
conf={'aA':1,'aB':1,'aD':1,'aE':1,'aD0':0.7,'aZ':0.55,'a0':0.4,'ins1':0.35,'ins2':0.3}
for h in helices:
    for s in strands:
        dx=abs(E[h][1]-E[s][1])
        if dx>1.6: continue
        for i in E[h][0]:
            for j in E[s][0]:
                dh=abs(height(h,i)-height(s,j))
                fs=1.0 if sface(j)==E[h][2] else 0.35
                sc=0.75*conf[h]*B[h][i]*fs*math.exp(-(dh/0.18)**2)*math.exp(-(dx/0.9)**2)*w(i)*w(j)
                add(i,j,sc)
for a in helices:
    for b in helices:
        if a>=b or E[a][2]!=E[b][2]: continue
        dx=abs(E[a][1]-E[b][1])
        if dx>2.0: continue
        for i in E[a][0]:
            for j in E[b][0]:
                dh=abs(height(a,i)-height(b,j))
                sc=0.6*math.sqrt(conf[a]*conf[b])*B[a][i]*B[b][j]*math.exp(-(dh/0.15)**2)*math.exp(-(dx/1.2)**2)*w(i)*w(j)
                add(i,j,sc)
# a0-aZ kinked helix pair / insert helices pair
for i in B['a0']:
    for j in B['aZ']:
        if 8<=j-i<=20: add(i,j,0.25*B['a0'][i]*B['aZ'][j]*w(i)*w(j))
for i in B['ins1']:
    for j in B['ins2']:
        add(i,j,0.2*B['ins1'][i]*B['ins2'][j]*w(i)*w(j)*math.exp(-(((i-159)/17-(190-j)/11)/0.3)**2))
# extra strand 191-196 next to b6 edge (antiparallel guess, low)
for i in range(190,197):
    j=403-i  # pairs 191<->212 ...
    add(i,j,0.3*math.sqrt(w(i)*w(j)))
# active-site / SAM-site polar cluster (motif I loop, acidic D78, D103, motif II D114, E151 region)
for i,j,s in [(53,78,0.4),(78,103,0.3),(55,103,0.25),(53,114,0.35),(78,114,0.25),(57,124,0.25),(103,123,0.2),(114,123,0.25),(151,219,0.3)]:
    add(i,j,s)
items=sorted(S.items(),key=lambda kv:-kv[1])
# fallback filler: sequence-distant hydrophobic pairs
if len(items)<N:
    have=set(S)
    extra=[((i,j),0.01*w(i)*w(j)) for i in range(1,L+1) for j in range(i+6,L+1) if (i,j) not in have]
    extra.sort(key=lambda kv:-kv[1]); items+=extra
items=items[:N]
mx=items[0][1]
with open('protein_3c5cb5/protein_3c5cb5_contacts.txt','w') as f:
    for (i,j),s in items: f.write(f"{i} {j} {s/mx:.3f}\n")
print(len(items)); print(items[:40])
