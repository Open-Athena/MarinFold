# Coarse beta-sandwich model for protein_d37529 (CBM4/9-like jelly-roll beta-sandwich guess).
# Strand registers from hairpin turns + hydrophobic alternation; Cb positions on an idealised
# two-sheet lattice; contacts scored heuristically (ranks, not probabilities).
import math
seq='DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKTITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQYDEISIFLDFAGFTAGDFYIDDIEQN'
L=len(seq); N=314
# strand: (start,end, sheet, x, yfunc, inward parity)
S={
 'C':(21,27,1,-14.4,lambda i:3.3*(i-22),1),
 'B':(11,17,1,-9.6, lambda i:3.3*(15-i),0),
 'A':(1,8,1,-4.8,   lambda i:3.3*(i-5),0),
 'M':(156,165,1,0.0,lambda i:3.3*(160-i),1),
 'L':(139,149,1,4.8,lambda i:3.3*(i-146),1),
 'K':(132,136,1,9.6,lambda i:3.3*(129-i),0),
 'D':(39,46,2,-12.0,lambda i:3.3*(i-42),0),
 'E':(50,58,2,-7.2, lambda i:3.3*(54-i),0),
 'F':(69,77,2,-2.4, lambda i:3.3*(i-73),1),
 'G':(79,88,2,2.4,  lambda i:3.3*(83-i),1),
 'I':(108,116,2,7.2,lambda i:3.3*(i-115),1),
 'H':(97,103,2,12.0,lambda i:3.3*(97-i),1),
}
hairpins={frozenset('AB'),frozenset('BC'),frozenset('DE'),frozenset('EF'),frozenset('FG'),
          frozenset('GI'),frozenset('HI'),frozenset('LM'),frozenset('KL'),frozenset('AM')}
tight={frozenset('AB'),frozenset('DE'),frozenset('FG'),frozenset('HI'),frozenset('LM'),frozenset('KL')}
pos={}
for k,(a,b,sh,x,yf,par) in S.items():
    zs=5.0 if sh==1 else -5.0
    for i in range(a,b+1):
        inward=(i%2==par)
        dz=(-1.6 if sh==1 else 1.6)*(1 if inward else -1)
        pos[i]=(k,sh,inward,(x,yf(i),zs+dz))
size={'G':0.0,'A':0.35,'S':0.4,'T':0.55,'P':0.45,'C':0.8,'N':0.7,'D':0.7,'V':0.9,'I':1.0,'L':1.0,
      'M':1.0,'F':1.05,'Y':1.0,'W':1.05,'K':0.85,'R':0.9,'E':0.85,'Q':0.85,'H':0.85}
hyd=set('VILMFYWC')
def pairw(a,b):
    w=size[a]*size[b]
    if a in hyd and b in hyd: w*=1.25
    if (a in 'KR' and b in 'DE') or (b in 'KR' and a in 'DE'): w*=1.2
    return w
sc={}
for i in pos:
    for j in pos:
        if j-i<6: continue
        ki,shi,ini,pi=pos[i]; kj,shj,inj,pj=pos[j]
        d=math.dist(pi,pj)
        if shi==shj:
            if ini!=inj or d>7.0: continue
            base=math.exp(-((d-4.8)/2.2)**2)
            pr=frozenset((ki,kj))
            if pr in tight: base*=1.3
            elif pr in hairpins: base*=1.0
            if not ini: base*=0.75   # solvent-face cross-strand pair
        else:
            if not(ini and inj) or d>8.5: continue
            base=0.55*math.exp(-((d-6.0)/2.0)**2)
        s=base*pairw(seq[i-1],seq[j-1])
        if s>0: sc[(i,j)]=s
ranked=sorted(sc.items(),key=lambda t:-t[1])
out=[(i,j,s) for (i,j),s in ranked]
# pad if needed with generic hydrophobic long-range pairs among strand residues
if len(out)<N:
    have={(i,j) for i,j,_ in out}
    extra=[]
    for i in pos:
        for j in pos:
            if j-i>=6 and (i,j) not in have and pos[i][2] and pos[j][2]:
                d=math.dist(pos[i][3],pos[j][3])
                extra.append((i,j,0.05*pairw(seq[i-1],seq[j-1])/(1+d/10)))
    extra.sort(key=lambda t:-t[2]); out+=extra[:N-len(out)]
out=out[:N]
with open('protein_d37529_contacts.txt','w') as f:
    for i,j,s in out: f.write(f"{i} {j} {s:.4f}\n")
print(len(out)); print(out[:40])
