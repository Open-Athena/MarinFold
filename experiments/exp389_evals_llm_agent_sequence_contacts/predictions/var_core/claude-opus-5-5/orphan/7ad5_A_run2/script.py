# Heuristic contact prediction for protein_578de4 (sequence-only, beta-meander model)
seq="HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK"
L=len(seq); N=230
big=set("FWYLIMVKREQHC")
hyd=set("FWYLIMVC")
sc={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    a,b=seq[i-1],seq[j-1]
    if 'G' in (a+b): s*=0.3
    if a in hyd and b in hyd: s*=1.15
    elif a in big and b in big: s*=1.0
    else: s*=0.8
    sc[(i,j)]=max(sc.get((i,j),0),s)
# strands (i_range, j_range, register sum, weight)
ladders=[((44,51),(54,61),105,1.0),   # A-B hairpin
         ((72,81),(88,96),169,1.0),   # C-D hairpin
         ((106,113),(116,121),229,0.85),# E-F hairpin
         ((55,61),(74,81),136,0.75),  # B-C
         ((89,96),(107,113),203,0.75),# D-E
         ((3,9),(11,17),20,0.55),     # N-terminal hairpin
         ((3,9),(114,121),122,0.45)]  # N-term strand vs C-term strand
for (a0,a1),(b0,b1),S,w in ladders:
    for i in range(a0,a1+1):
        j=S-i
        if b0<=j<=b1:
            add(i,j,w)
            add(i,j-2,w*0.35); add(i,j+2,w*0.35)
# disulfide guesses
for i,j,s in [(3,119,0.7),(22,71,0.6),(26,69,0.6)]: add(i,j,s)
# hydrophobic sheet face (one side) cross-strand i->i+2 strands
faceA=[45,49,56,60,76,78,80,89,91,93,95,108,110,112,117,119]
faceB=[57,73,77,81,111,6,8,12,14,41,42,48,84,102]
for f,w in [(faceA,0.3),(faceB,0.25)]:
    for x in f:
        for y in f:
            if x<y and seq[x-1] in hyd|set("RK") and seq[y-1] in hyd|set("RK"):
                add(x,y,w)
# helix 29-38 packing on face B
for h in [29,33,37]:
    for y in faceB: add(h,y,0.2)
ranked=sorted(sc.items(),key=lambda t:-t[1])
seen=set(); out=[]
for (i,j),s in ranked:
    out.append((i,j,s))
# pad
k=0
while len(out)<N:
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in sc and len(out)<N and seq[i-1] in hyd and seq[j-1] in hyd:
                sc[(i,j)]=0.01; out.append((i,j,0.01))
    break
out=out[:N]
with open("protein_578de4/protein_578de4_contacts.txt","w") as f:
    for i,j,s in out: f.write(f"{i} {j} {s:.3f}\n")
print(len(out)); print(out[:25])
