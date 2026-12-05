# Heuristic contact prediction for protein_3e3875 (profilin fold, from memory + sequence pattern)
seq="SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSNPNSFLEGGIHLGGEKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNNVVEKLGDYLKANNY"
L=len(seq); N=255
big=set("FWYLIMVKREQCH"); 
w={c:1.0 for c in seq}
for c in "FWYLIMV": w[c]=1.3
for c in "KREQHC": w[c]=1.0
for c in "ATSNDP": w[c]=0.7
w['G']=0.15
S={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6: return
    s=s*w[seq[i-1]]*w[seq[j-1]]**0.5*w[seq[j-1]]**0.5
    S[(i,j)]=max(S.get((i,j),0),s)
# strand pairings (antiparallel), (start_i, end_i, sum)
ladders=[((20,27),58,1.0),   # b1/b2 hairpin
         ((19,27),130,0.9),  # b1/b7
         ((93,101),203,1.0), # b6/b7
         ((83,90),183,0.85), # b5/b6
         ((74,82),165,0.85), # b4/b5
         ((63,72),145,0.75)] # b3/b4
for (a,b),sm,base in ladders:
    for i in range(a,b+1):
        j=sm-i
        add(i,j,base)
        add(i,j-2,base*0.45); add(i,j+2,base*0.45)
# helix-helix a1(5-15)/a3(116-134) antiparallel, aromatic polyPro cluster
hh=[(6,134,1.2),(9,134,1.0),(6,131,0.8),(9,131,0.8),(10,129,0.9),(9,128,1.0),(6,128,0.8),
    (13,125,0.8),(14,125,0.9),(14,122,0.9),(10,125,0.7),(17,121,0.6),(14,118,0.7),(17,118,0.6),
    (6,34,1.1),(9,34,0.8),(34,128,0.9),(34,134,0.8),(34,129,0.7),(13,129,0.6),(10,130,0.5)]
# helices onto sheet face A (L22,V24,W34,L95,I97,A99,V86,I79,I77,A106,A108,L104,V110)
ha=[(10,24,0.8),(14,22,0.8),(14,24,0.7),(10,22,0.6),(17,22,0.5),(18,22,0.6),(18,104,0.5),
    (118,106,0.7),(121,104,0.6),(122,106,0.8),(122,95,0.6),(125,97,0.7),(125,108,0.7),(129,108,0.6),
    (118,22,0.6),(121,22,0.7),(122,24,0.7),(125,24,0.6),(129,24,0.5),(118,110,0.6),(114,104,0.4),
    (113,104,0.5),(113,22,0.4),(10,34,0.6),(13,36,0.4),(121,95,0.5),(118,97,0.4),(125,79,0.4),(129,79,0.4),(122,97,0.6)]
# helix a2 (44-59) onto sheet face B (I25,V33,F37,L105,A107,V98,C96,L85,Y76,C78,I69,L71,F64,L65)
hb=[(45,37,0.6),(49,37,0.4),(50,98,0.6),(53,96,0.6),(50,105,0.6),(53,85,0.5),(57,76,0.6),
    (54,98,0.5),(57,85,0.5),(46,105,0.4),(45,107,0.4),(49,107,0.4),(53,78,0.5),(50,96,0.5),
    (41,37,0.5),(41,25,0.5),(45,25,0.5),(41,105,0.4),(57,64,0.5),(53,64,0.4),(57,69,0.5),
    (64,76,0.6),(64,78,0.5),(65,76,0.5),(71,85,0.4),(69,87,0.3),(37,105,0.6),(25,105,0.7),
    (33,25,0.5),(98,85,0.5),(96,85,0.5),(85,76,0.4),(78,96,0.5),(110,113,0.0),
    (49,52,0)]
# polar surface/salt bridges guesses
pol=[(36,104,0.4),(39,101,0.3),(87,98,0.4),(89,94,0.4),(80,75,0),(19,110,0.4),(11,124,0.4),
     (7,130,0.4),(12,127,0.3),(66,79,0.3),(124,11,0.3),(123,15,0.3),(29,18,0.3),(58,64,0.3)]
for lst in (hh,ha,hb,pol):
    for i,j,s in lst: add(i,j,s)
pairs=sorted(S.items(),key=lambda x:-x[1])
pairs=[p for p in pairs if p[1]>0]
# fill with generic sequence-separation hydrophobic pairs if short
if len(pairs)<N:
    hyd=[i for i in range(1,L+1) if seq[i-1] in "FWYLIMV"]
    extra=[]
    for a in hyd:
        for b in hyd:
            if b-a>=6 and (a,b) not in S: extra.append(((a,b),0.05/(1+abs(b-a)/50)))
    extra.sort(key=lambda x:-x[1]); pairs+=extra[:N-len(pairs)]
pairs=pairs[:N]
with open("protein_3e3875/protein_3e3875_contacts.txt","w") as f:
    for (i,j),s in pairs: f.write(f"{i} {j} {s:.3f}\n")
print(L,len(pairs)); print(pairs[:20])
