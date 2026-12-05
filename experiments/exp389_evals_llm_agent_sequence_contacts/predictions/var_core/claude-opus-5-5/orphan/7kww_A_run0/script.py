# Heuristic contact prediction for protein_542cc3 from sequence pattern only.
# Assumed: 5-strand antiparallel meander + C-terminal helix packing on one sheet face.
seq="NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L=len(seq); N=118
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6: return
    S[(i,j)]=max(S.get((i,j),0),s)
big=set("FWYLIMVKREQH")
def w(i,j):
    a,b=seq[i-1],seq[j-1]
    f=1.0
    if 'G' in (a,b): f*=0.3
    elif a in 'AST' or b in 'AST': f*=0.7
    if a in "FILMVWY" and b in "FILMVWY": f*=1.15
    return f
# hairpin registers (i+j = const), with buried-face bonus
ladders=[(range(5,12),28,0.80),(range(17,25),51,0.90),(range(27,35),71,0.75),(range(40,45),91,0.80)]
core=set([6,8,10,18,20,22,24,27,29,31,40,42,44,47,49,51,54,57,58,61])
for rng,sm,base in ladders:
    for i in rng:
        j=sm-i
        b=base*(1.1 if i in core else 0.85)
        add(i,j,b*w(i,j))
        # diagonal neighbours (same face i, j+-2)
        for d in (-2,2):
            add(i,j+d,0.5*base*w(i,j+d)*(1.1 if i in core else 0.8))
# alternative register for beta1-beta2
for i in range(5,12): add(i,27-i,0.35*w(i,27-i))
# alternative register beta3-beta4
for i in range(27,34): add(i,69-i,0.3*w(i,69-i))
# helix (52-62) onto buried sheet face
hel={54:[47,49,42,44,40],57:[40,42,49,29,31,47],58:[31,20,29,22],61:[31,20,29,18,22,10],62:[20,18],55:[49,47]}
for h,ts in hel.items():
    for k,t in enumerate(ts):
        add(h,t,(0.6-0.06*k)*w(h,t))
# other face (partly buried) + salt bridges
for i,j,s in [(21,28,0.45),(23,43,0.3),(9,21,0.35),(9,23,0.3),(34,23,0.3),(5,23,0.25),(32,35,0.0),(28,43,0.4),(32,39,0.2),(16,11,0.0),(41,48,0.3),(37,32,0.0)]:
    add(i,j,s)
ranked=sorted(S.items(),key=lambda x:-x[1])
# filler: pairs of big residues within strands far apart
if len(ranked)<N:
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in S and seq[i-1] in big and seq[j-1] in big:
                S[(i,j)]=0.05*w(i,j)
    ranked=sorted(S.items(),key=lambda x:-x[1])
with open("protein_542cc3/protein_542cc3_contacts.txt","w") as f:
    for (i,j),s in ranked[:N]:
        f.write(f"{i} {j} {s:.3f}\n")
