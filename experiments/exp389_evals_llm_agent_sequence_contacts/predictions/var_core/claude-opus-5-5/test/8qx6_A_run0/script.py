# Heuristic contact prediction for protein_d37529 assuming a CBM-like jelly-roll beta-sandwich.
s='DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKTITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQYDEISIFLDFAGFTAGDFYIDDIEQN'
L=len(s); N=314
hyd={'F':1.0,'W':1.0,'Y':0.8,'L':1.0,'I':1.0,'V':0.9,'M':0.9,'A':0.4,'C':0.7,'T':0.2,'S':0.0,'G':-0.3,'P':0.0,
     'K':0.1,'R':0.2,'E':0.0,'Q':0.1,'D':-0.2,'N':-0.1,'H':0.3}
size={'G':0,'A':.3,'S':.3,'T':.5,'P':.4,'C':.6,'D':.6,'N':.6,'V':.8,'I':1,'L':1,'M':1,'F':1,'Y':1,'W':1,'K':.9,'R':1,'E':.9,'Q':.9,'H':.8}
S={1:(2,8),2:(11,16),3:(21,27),4:(34,37),5:(39,46),6:(50,59),7:(69,77),8:(80,88),
   9:(97,103),10:(107,116),11:(120,124),12:(133,137),13:(140,149),14:(156,163)}
def aa(i): return s[i-1]
# antiparallel pairings (strand a, strand b, weight)
# jelly roll B..I = strands 1,3,6,7,8,10,13,14; sheet1 B-I-D-G (1-14-6-10), sheet2 C-H-E-F (3-13-7-8)
pairs=[(7,8,1.0),(9,10,0.8),(5,6,0.5),(1,2,0.5),(2,3,0.45),(11,12,0.5),
       (1,14,0.9),(14,6,0.9),(6,10,0.85),(3,13,0.85),(13,7,0.9),(4,5,0.35),(8,12,0.3)]
contacts={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    v*=0.4+0.6*min(size[aa(i)],size[aa(j)])
    if 'G' in (aa(i),aa(j)): v*=0.2
    contacts[(i,j)]=max(contacts.get((i,j),0),v)+0.1*min(contacts.get((i,j),0),v)
def best_register(a,b):
    (a0,a1),(b0,b1)=S[a],S[b]
    best=None
    for t in range(a0+b0,a1+b1+1):
        sc=0;n=0
        for i in range(a0,a1+1):
            j=t-i
            if b0<=j<=b1 and abs(i-j)>=3:
                n+=1; sc+=hyd[aa(i)]*hyd[aa(j)]
        if n<3: continue
        sc+=0.15*n
        if best is None or sc>best[0]: best=(sc,t)
    return best[1]
inward={}
for a,b,w in pairs:
    t=best_register(a,b)
    (a0,a1),(b0,b1)=S[a],S[b]
    for i in range(a0-1,a1+2):
        j=t-i
        if b0-1<=j<=b1+1:
            hh=(hyd[aa(i)]+hyd[aa(j)])/2
            add(i,j,w*(0.75+0.35*hh))
            # diagonal i, j+-2 weaker
            add(i,j+2,w*0.3*(0.5+hh)); add(i,j-2,w*0.3*(0.5+hh))
    print('pair',a,b,'sum',t)
# cross-sheet core contacts: sheet A (1,14,6,10) vs sheet B (3,13,7,8); stacking guesses
stack=[(14,13,0.45),(6,7,0.45),(6,13,0.4),(1,3,0.4),(10,8,0.4),(10,7,0.35),(14,3,0.35)]
for a,b,w in stack:
    (a0,a1),(b0,b1)=S[a],S[b]
    for i in range(a0,a1+1):
        for j in range(b0,b1+1):
            if hyd[aa(i)]>=0.8 and hyd[aa(j)]>=0.8:
                # prefer positions near strand centres
                ca=abs(i-(a0+a1)/2)/((a1-a0)/2+1); cb=abs(j-(b0+b1)/2)/((b1-b0)/2+1)
                add(i,j,w*(1-0.5*(ca+cb))*hyd[aa(i)]*hyd[aa(j)])
ranked=sorted(contacts.items(),key=lambda x:-x[1])
# fill if short with generic hydrophobic pairs
if len(ranked)<N:
    have=set(k for k,_ in ranked)
    extra=[]
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in have and hyd[aa(i)]>=0.8 and hyd[aa(j)]>=0.8:
                extra.append(((i,j),0.05*hyd[aa(i)]*hyd[aa(j)]))
    extra.sort(key=lambda x:-x[1]); ranked+=extra
ranked=ranked[:N]
with open('protein_d37529_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
print(len(ranked))
