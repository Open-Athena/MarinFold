# Heuristic contact prediction for protein_21209f (YqeY/GatB-tail-like all-alpha protein)
seq="GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA"
L=len(seq); N=291
H={'A':(7,29),'B':(31,50),'C':(53,76),'D':(79,96),'E':(101,116),'F':(120,132),'G':(137,152)}
hyd={'I':1.0,'L':1.0,'V':0.85,'F':1.0,'M':0.9,'Y':0.7,'W':0.9,'A':0.35,'C':0.6,'T':0.2,'K':0.15,'R':0.2,'Q':0.1,'E':0.1,'D':0.0,'N':0.0,'S':0.05,'H':0.3,'P':0.0,'G':0.0}
size={'G':0,'A':0.3,'S':0.3,'T':0.5,'P':0.4}
def r(i): return seq[i-1]
def pairscore(i,j):
    a,b=r(i),r(j)
    s=hyd[a]*hyd[b]
    if (a in 'KR' and b in 'DE') or (b in 'KR' and a in 'DE'): s=max(s,0.35)
    return s*min(size.get(a,1),size.get(b,1))
# helix pairs: (h1,h2,orientation,weight)
packs=[('A','B',-1,1.0),('B','C',-1,1.0),('C','D',-1,1.0),('D','E',-1,1.0),
       ('A','C',1,0.75),('A','D',-1,0.7),('B','D',1,0.6),('C','E',1,0.6),('E','F',-1,0.7),
       ('F','G',-1,0.8),('E','G',1,0.5),('D','G',1,0.4),('A','E',1,0.4)]
cand={}
for h1,h2,o,w in packs:
    s1,e1=H[h1]; s2,e2=H[h2]
    best=None
    rng=range(s1+s2-10,e1+e2+10) if o<0 else range(s2-e1-10,e2-s1+10)
    for c in rng:
        tot=0; pl=[]
        for i in range(s1,e1+1):
            for d in (-1,0,1):
                j=(c-i if o<0 else i+c)+d
                if s2<=j<=e2 and j-i>=6:
                    ps=pairscore(i,j)*(1.0 if d==0 else 0.6)
                    tot+=ps; pl.append((i,j,ps))
        if best is None or tot>best[0]: best=(tot,c,pl)
    for i,j,ps in best[2]:
        cand[(i,j)]=max(cand.get((i,j),0),ps*w)
# short-range i,i+7 within helices are rarely side-chain contacts at >=6 except i/i+7 occasionally
for h,(s,e) in H.items():
    for i in range(s,e-6):
        j=i+7
        if j<=e: cand[(i,j)]=max(cand.get((i,j),0),0.25*pairscore(i,j))
lst=sorted(cand.items(),key=lambda x:-x[1])
out=[]; seen=set()
for (i,j),s in lst:
    if j-i>=6 and (i,j) not in seen: out.append((i,j,s)); seen.add((i,j))
# fill
k=0
while len(out)<N:
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in seen and len(out)<N:
                out.append((i,j,0.001)); seen.add((i,j))
    break
out=out[:N]
with open('protein_21209f/protein_21209f_contacts.txt','w') as f:
    for i,j,s in out: f.write(f"{i} {j} {s:.4f}\n")
print(len(out)); print(out[:40])
