# Heuristic contact ranking for protein_542cc3 (sequence-only, hand-built topology model)
seq="NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L=len(seq); N=118
# Assumed SS: b1 5-11, b2 17-24, b3 27-34, b4 37-44, (b5 46-50 weak), helix 53-62
# Antiparallel meander: b1/b2 i+j=30, b2/b3 i+j=51, b3/b4 i+j=71
big=set("FWYLIMVKREQH"); mid=set("NDCP"); small=set("ASTG")
def rw(a):
    c=seq[a-1]; return 0.0 if c=='G' else (1.0 if c in big else (0.6 if c in mid else 0.45))
S={}
def add(i,j,w):
    i,j=min(i,j),max(i,j)
    if j-i<6 or i<1 or j>L: return
    S[(i,j)]=max(S.get((i,j),0),w*(0.5+0.5*rw(i)*rw(j)))
def ladder(a1,a2,b_end,sumij,w):
    for i in range(a1,a2+1):
        j=sumij-i
        add(i,j,w)          # directly opposite
        add(i,j+2,w*0.55); add(i,j-2,w*0.55)  # diagonal same face
ladder(5,11,24,30,1.0)
ladder(17,24,34,51,1.0)
ladder(27,34,44,71,0.95)
# core face: F8 F10 Y20 A22 I24 V27 I29 I31 F40 I44 ; helix V54 I57 A60 M61
helix=[54,57,58,61,50]
sheet_core=[8,10,20,22,24,27,29,31,40,42,44]
hw={54:0.6,57:0.75,61:0.65,58:0.35,50:0.3}
# helix assumed lying diagonally over strands 2-3-4 (N-term of helix near b4/b3, C-term near b2/b1)
pref={54:[44,40,42,27,29],57:[29,40,31,42,27,22],61:[20,22,31,10,24,8],58:[20,31,33],50:[8,10,44]}
for h,lst in pref.items():
    for k,s in enumerate(lst):
        add(h,s,hw[h]*(1-0.08*k))
# loop 45-52 hydrophobics I47 I49 over b1/b4 edge
for a,b,w in [(47,10,0.45),(49,8,0.4),(47,44,0.35),(49,6,0.3),(47,40,0.3),(49,57,0.3),(47,54,0.3)]:
    add(a,b,w)
# other face (L9, F23, R21, E28): possible hydrophobic/salt contacts
for a,b,w in [(9,23,0.55),(21,28,0.5),(23,28,0.55),(5,25,0.3),(28,43,0.5),(32,39,0.2),(18,33,0.45),(38,33,0.45),(2,9,0.25)]:
    add(a,b,w)
# helix internal i,i+? not >=6 except 54-61, 55-61
add(54,61,0.3); add(55,62,0.2)
ranked=sorted(S.items(),key=lambda x:-x[1])
# pad if needed with generic nearby pairs
if len(ranked)<N:
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in S: ranked.append(((i,j),0.01*rw(i)*rw(j)/(1+abs(j-i-10)/10)))
    ranked=sorted(ranked,key=lambda x:-x[1])
with open("protein_542cc3/protein_542cc3_contacts.txt","w") as f:
    for (i,j),s in ranked[:N]: f.write(f"{i} {j} {s:.3f}\n")
