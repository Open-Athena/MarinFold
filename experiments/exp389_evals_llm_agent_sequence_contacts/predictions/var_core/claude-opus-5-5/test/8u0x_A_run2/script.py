# Heuristic contact prediction for protein_731470 from sequence pattern only.
seq="GPMKASLTFSLSGIYAPCSISRDIYLEYGDKKAECLYGTIRLPQYGPGCTPGKIVHCVLDDSLPFCSIVVPSKLFGFMPTQPTMDFCYFEPILDNVVPVLDSVTFLINEQLYSKLMDLPQEMQQIQFLHYKYNINSMETVVHSRDILTSGLCQILNCSPFPQGLVDFTETQLILVNDTEQKLSALK"
L=len(seq); N=353
big=set("FWYLIMVKREQHC")
hyd=set("FWYLIMVC")
def w(a,b):
    x,y=seq[a-1],seq[b-1]
    if 'G' in (x,y): return 0.2
    s=1.0
    s*= 1.2 if x in hyd else (1.0 if x in big else 0.7)
    s*= 1.2 if y in hyd else (1.0 if y in big else 0.7)
    return s
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
# antiparallel ladders: (range1, range2 aligned with sum constant, base confidence)
ladders=[((6,12),31,3.0),((20,28),61,3.0),((53,60),124,3.0),((64,70),144,2.6),
         ((73,78),162,2.6),((35,41),94,2.0),((137,143),313,1.8),((84,90),193,1.4),
         ((102,108),220,1.2),((5,11),117,1.0)]
for (a,b),s,c in ladders:
    for i in range(a,b+1):
        j=s-i
        add(i,j,c*w(i,j))
        add(i,j+2,0.45*c*w(i,j+2)); add(i,j-2,0.45*c*w(i,j-2))
# helix 109-132 amphipathic face packing on sheet hydrophobics
hel=[111,112,115,118,122,125,128,129]
sheet=[7,9,11,22,24,26,36,38,40,55,57,59,66,68,70,74,76,86,88,104,106]
for h in hel:
    for s_ in sheet:
        add(h,s_,0.5*w(h,s_))
# helix-helix: 147-158 vs 178-186, and 109-118 vs 120-132
for a in [150,151,154,155,158]:
    for b in [179,182,183,186]: add(a,b,0.6*w(a,b))
for a in [111,112,115,118]:
    for b in [122,125,126,129]: add(a,b,0.7*w(a,b))
for a in [140,142]:
    for b in [150,154,172,174]: add(a,b,0.6*w(a,b))
# generic filler: hydrophobic pairs at long range, weak
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if seq[i-1] in hyd and seq[j-1] in hyd:
            add(i,j,0.15*w(i,j)/(1+abs(j-i)/80))
r=sorted(sc.items(),key=lambda t:-t[1])[:N]
with open("protein_731470/protein_731470_contacts.txt","w") as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
