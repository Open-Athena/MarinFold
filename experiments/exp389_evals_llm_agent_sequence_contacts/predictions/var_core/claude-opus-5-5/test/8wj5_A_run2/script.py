"""Toy-geometry contact predictor for protein_8dd5eb (sequence-only heuristics).
Assumed: beta sandwich. Sheet S1 = meander b1-b6, sheet S2 = meander b7-b10,
helix 83-94 packing on S1 next to S2. Registers chosen so hydrophobic faces point inward."""
import numpy as np
seq="GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFFNDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS"
L=len(seq)
strands={1:(12,17),2:(23,29),3:(33,39),4:(49,55),5:(63,69),6:(74,81),
         7:(97,102),8:(109,115),9:(118,124),10:(131,136)}
# antiparallel pair sums (i+j const) for adjacent strands
pairs={(1,2):41,(2,3):61,(3,4):88,(4,5):120,(5,6):144,(7,8):211,(8,9):233,(9,10):254}
inward={13,15,24,26,28,33,35,37,51,53,55,65,67,69,75,77,79,81,
        99,101,110,112,114,119,121,123,133,135}
# build y-coordinate of each strand residue through registers
y={}
def place(chain):
    k0=chain[0]; a,b=strands[k0]
    for i in range(a,b+1): y[i]=3.4*(i-(a+b)/2)
    for k1,k2 in zip(chain,chain[1:]):
        s=pairs[(k1,k2)]; a,b=strands[k2]
        for j in range(a,b+1):
            i=s-j
            if i in y: y[j]=y[i]
            else:
                # extrapolate from strand anchor
                ref=[jj for jj in range(a,b+1) if s-jj in y][0]
                y[j]=y[s-ref]-3.4*(j-ref)
place([1,2,3,4,5,6]); place([7,8,9,10])
# centre S2 along y on S1 centre
s1=[y[i] for k in range(1,7) for i in range(strands[k][0],strands[k][1]+1)]
s2=[y[i] for k in range(7,11) for i in range(strands[k][0],strands[k][1]+1)]
off=np.mean(s1)-np.mean(s2)
pos={}
xs1={k:4.8*(k-1) for k in range(1,7)}          # b1..b6 along x
xs2={7:4.8*5,8:4.8*4,9:4.8*3,10:4.8*2}          # b7 over b6 ... b10 over b3
for k in range(1,11):
    a,b=strands[k]
    for i in range(a,b+1):
        if k<=6:
            z=0+(1.6 if i in inward else -1.6); pos[i]=np.array([xs1[k],y[i],z])
        else:
            z=10-(1.6 if i in inward else -1.6); pos[i]=np.array([xs2[k],y[i]+off,z])
# helix 83-94 over b1-b2 at z=10, axis along y
hface={84,87,88,91,92}
for n,i in enumerate(range(83,95)):
    ang=np.deg2rad(100*n); 
    yy=1.5*(n-5.5)
    if i in hface: pos[i]=np.array([2.4,yy,10-2.5+0.0])
    else: pos[i]=np.array([2.4+2.3*np.cos(ang),yy,10+2.3*abs(np.sin(ang))+1])
big={'F':1.0,'W':1.0,'Y':0.95,'L':1.0,'I':1.0,'M':0.9,'V':0.9,'K':0.7,'R':0.75,'E':0.65,
     'Q':0.65,'H':0.6,'C':0.7,'N':0.5,'D':0.5,'T':0.45,'S':0.35,'A':0.35,'P':0.3,'G':0.05}
hyd=set('FWYLIMVC')
res=[]
idx=sorted(pos)
for a in range(len(idx)):
    for b in range(a+1,len(idx)):
        i,j=idx[a],idx[b]
        if j-i<6: continue
        d=np.linalg.norm(pos[i]-pos[j])
        if d>9: continue
        s=np.exp(-(d/5.5)**2)*big[seq[i-1]]*big[seq[j-1]]
        if seq[i-1] in hyd and seq[j-1] in hyd: s*=1.3
        if {seq[i-1],seq[j-1]} in ({'K','E'},{'K','D'},{'R','E'},{'R','D'}): s*=1.3
        # boost directly H-bond-paired ladder positions
        for (k1,k2),sm in pairs.items():
            if i+j==sm and strands[k1][0]<=i<=strands[k1][1] and strands[k2][0]<=j<=strands[k2][1]:
                s*=1.5
        res.append((s,i,j))
res.sort(reverse=True)
N=266
out=res[:N]
have={(i,j) for _,i,j in out}
# pad with near-sequence hydrophobic pairs if short
if len(out)<N:
    extra=[]
    for i in range(12,L+1):
        for j in range(i+6,min(L,i+12)+1):
            if (i,j) not in have:
                extra.append((0.01*big[seq[i-1]]*big[seq[j-1]],i,j))
    extra.sort(reverse=True); out+=extra[:N-len(out)]
with open('protein_8dd5eb/protein_8dd5eb_contacts.txt','w') as f:
    for s,i,j in out: f.write(f"{i} {j} {s:.4f}\n")
print(len(out)); print(out[:30])
