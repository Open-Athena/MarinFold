# Coarse 3D model of a flavodoxin-like (3-layer a/b/a, parallel sheet order 2-1-3-4-5)
# fold built from sequence-derived SS assignment; contacts scored from pseudo side-chain
# centroid distances x residue-size weights. Scores are heuristic ranks.
import numpy as np, math
seq='SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQVVLLGSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPKIIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL'
L=len(seq); N=327
W={'G':0.05,'A':0.45,'S':0.45,'T':0.55,'C':0.7,'P':0.45,'D':0.65,'N':0.65,'H':0.85,
   'E':0.8,'Q':0.8,'K':0.8,'R':0.85,'V':0.95,'I':1.1,'L':1.1,'M':1.05,'F':1.15,'Y':1.05,'W':1.1}
# strands: (start,end,ref residue, x position); ref residues are in register (parallel)
strands={'b1':(10,16,14,4.8),'b2':(34,40,38,0.0),'b3':(69,74,72,9.6),'b4':(102,108,105,14.4),'b5':(129,135,133,19.2)}
# face A (+z) = residues with same parity as ref -> alpha2/3/4 side ; face B (-z) = alpha1/alpha5 side
pos={}; dirv={}
for k,(s,e,r,x) in strands.items():
    for i in range(s,e+1):
        y=3.3*(i-r)
        sgn=1 if (i-r)%2==0 else -1
        pos[i]=np.array([x,y,0.0]); dirv[i]=np.array([0,0,sgn])
# helices: (start,end, x, z, ystart, key buried residue)
helices=[(17,32,2.4,-10,6,24),(53,67,3.0,10,6,60),(86,99,11.0,10,6,93),
         (121,128,20.0,9.5,3,124),(137,147,16.5,-10,6,144)]
for (s,e,x,z,y0,key) in helices:
    ax=np.array([x,0,z])
    # phase so key residue points to sheet (z->0)
    tow=np.array([0,0,-np.sign(z)])
    for i in range(s,e+1):
        ang=math.radians(100*(i-key))
        # rotate in x-z plane around helix axis (axis along y)
        d=np.array([math.sin(ang),0,math.cos(ang)*tow[2]])
        d=d/np.linalg.norm(d)
        pos[i]=ax+np.array([0,y0-1.5*(i-s),0])+2.3*d
        dirv[i]=d
cent={i:pos[i]+2.4*dirv[i] for i in pos}
ss={}
for k,(s,e,r,x) in strands.items():
    for i in range(s,e+1): ss[i]='E'
for h in helices:
    for i in range(h[0],h[1]+1): ss[i]='H'
sc={}
res=sorted(cent)
for a in range(len(res)):
    for b in range(a+1,len(res)):
        i,j=res[a],res[b]
        if j-i<6: continue
        d=np.linalg.norm(cent[i]-cent[j])
        s=W[seq[i-1]]*W[seq[j-1]]/(1+math.exp((d-6.5)/0.9))
        if ss[i]=='E' and ss[j]=='E': s*=1.3
        elif ss[i]=='H' and ss[j]=='H': s*=0.75
        else: s*=0.85
        sc[(i,j)]=s
# extra heuristic pairs: loop 41-52 hydrophobics (L44,F45,I46) near beta2 C-term / alpha2;
# C-terminal tail 148-172 modelled as a beta hairpin packing on alpha5 (speculative)
extra=[(44,60,0.25),(45,56,0.25),(46,36,0.2),(44,38,0.2),(45,64,0.2),(46,57,0.15),
       (118,124,0.15),(119,103,0.15),(118,131,0.12),
       (149,162,0.18),(151,160,0.18),(147,164,0.12),(152,140,0.12),(151,144,0.12),
       (162,139,0.1),(160,143,0.1),(166,147,0.08),(170,21,0.08),(167,25,0.08)]
for i,j,s in extra:
    i,j=min(i,j),max(i,j); sc[(i,j)]=max(sc.get((i,j),0),s)
# filler: weak sequence-local i,i+6..8 pairs in helices / generic hydrophobic pairs
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if (i,j) in sc: continue
        sc[(i,j)]=1e-3*W[seq[i-1]]*W[seq[j-1]]/(1+abs(j-i-7))
ranked=sorted(sc.items(),key=lambda t:-t[1])[:N]
with open('protein_2afe93/protein_2afe93_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.4f}\n")
