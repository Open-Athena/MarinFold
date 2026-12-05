# Heuristic contact prediction for protein_542cc3 (sequence-only reasoning).
# Assumed: b1 5-12, b2 16-24, b3 27-33, b4 36-44, b5 46-50, helix 52-62.
# Antiparallel meander sheet b1-b2-b3-b4(-b5), helix packs on the
# hydrophobic face (Y18,Y20,A22,I24,V27,I29,I31,F8,F10,...).
seq="NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L=len(seq); N=118
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    if seq[i-1]=='G' or seq[j-1]=='G': s*=0.3
    S[(i,j)]=max(S.get((i,j),0),s)
big=set("FWYLIMVKREQH")
def ladder(a,b,ssum,base,lo,hi):
    for i in range(a,b+1):
        j=ssum-i
        if lo<=j<=hi:
            s=base
            if seq[i-1] in big and seq[j-1] in big: s+=0.15
            add(i,j,s)
            # diagonal neighbours (i, j+-2) on same face weaker
            add(i,j-2,base*0.45); add(i,j+2,base*0.45)
ladder(5,12,28,0.9,16,24)    # b1-b2 hairpin
ladder(18,24,51,0.95,27,33)  # b2-b3 hairpin (NG turn)
ladder(27,33,70,0.75,36,44)  # b3-b4
ladder(27,33,71,0.5,36,44)   # alternative register
ladder(40,44,91,0.5,46,51)   # b4-b5 hairpin
ladder(5,11,57,0.35,46,51)   # possible b1-b5 pairing
# helix face onto sheet core face
hel=[53,54,57,58,61]
core=[8,10,18,20,22,24,27,29,31,37,40,43,44,47,49]
for h in hel:
    for c in core:
        w={54:1.0,57:1.0,61:0.9,58:0.6,53:0.5}[h]
        # helix N-term near b4/b5 side, C-term near b1/b2 side (guess)
        pos=(h-52)/10.0
        cpos={8:1,10:1,18:0.85,20:0.8,22:0.75,24:0.7,27:0.6,29:0.55,31:0.5,
              37:0.35,40:0.3,43:0.25,44:0.2,47:0.1,49:0.05}[c]
        d=abs(pos-cpos)
        add(h,c,0.6*w*max(0,1-1.6*d))
# cross-sheet surface face salt bridges / polar
for i,j,s in [(21,28,0.5),(28,21,0.5),(32,38,0.4),(11,16,0.35),(9,19,0.3),(23,28,0.3),(55,59,0.0)]:
    add(i,j,s)
r=sorted(S.items(),key=lambda x:-x[1])[:N]
with open("protein_542cc3/protein_542cc3_contacts.txt","w") as f:
    for (i,j),s in r: f.write(f"{i} {j} {s:.3f}\n")
print(len(r)); print(r[:25])
