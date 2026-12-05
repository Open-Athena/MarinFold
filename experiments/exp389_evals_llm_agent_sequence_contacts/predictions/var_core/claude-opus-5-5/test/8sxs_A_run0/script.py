# Heuristic contact prediction for protein_417273 (Nudix-hydrolase-like fold assumed).
seq='GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGDIVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS'
L=len(seq); N=239
big=set('FWYLIMVKREQHC'); hyd=set('FWYLIMVC')
S={}
def add(i,j,s):
    i,j=min(i,j),max(i,j)
    if j-i<6 or seq[i-1]=='G' or seq[j-1]=='G': return
    w=s
    if seq[i-1] in 'AST' : w-=0.08
    if seq[j-1] in 'AST' : w-=0.08
    if seq[i-1] in hyd and seq[j-1] in hyd: w+=0.05
    S[(i,j)]=max(S.get((i,j),0),w)
def anti(a0,a1,sumij,s,diag=0.0):
    for i in range(a0,a1+1):
        j=sumij-i
        add(i,j,s)
        if diag: add(i,j-2,s-diag); add(i,j+2,s-diag)
def par(a0,a1,off,s,diag=0.0):
    for i in range(a0,a1+1):
        add(i,i+off,s)
        if diag: add(i,i+off+2,s-diag); add(i,i+off-2,s-diag)
# strands: b1 4-10, b2 15-21, b3 26-29, b4 56-66, b5 69-78, b6 95-99, b6' 104-108
anti(4,10,25,0.90,0.35)        # b1-b2 hairpin
anti(56,66,135,0.92,0.35)      # b4-b5 hairpin
par(4,10,54,0.70,0.30)         # b1 || b4 (assumed), primary register
par(4,10,56,0.45,0.25)         # alternative register
anti(95,99,203,0.65,0.30)      # b6 hairpin
# b6 against b5 edge (antiparallel, guessed register)
anti(69,78,172,0.40)
# b3 against b1 N-term / b2 (guess, antiparallel)
anti(26,29,37,0.35)
# Faces
faceA=[5,7,9,16,18,20,57,59,61,63,65,70,72,76,78]
faceB=[4,8,10,15,17,19,60,62,66,69,71,73,75,77]
a1=[41,44,45,48,49,52,55]       # Nudix helix sheet/active-site face
a2=[108,112,115,116,119,122,123] # C-terminal helix
core3=[26,27,28,33,35]
for h in a1:
    for r in faceB+core3:
        if seq[r-1] in hyd and seq[h-1] in hyd|set('A'): add(h,r,0.50)
        elif seq[r-1] in big: add(h,r,0.30)
    for r in faceA:
        if seq[r-1] in hyd and seq[h-1] in hyd: add(h,r,0.32)
for h in a2:
    for r in faceA+[96,98,105]:
        if seq[r-1] in hyd and seq[h-1] in hyd|set('A'): add(h,r,0.48)
        elif seq[r-1] in big: add(h,r,0.28)
    for r in faceB:
        if seq[r-1] in hyd and seq[h-1] in hyd: add(h,r,0.30)
# active-site / metal / salt bridges (Nudix box glutamates, loop L5 Glu86)
for p,s in [((48,86),0.55),((52,86),0.50),((47,37),0.45),((47,40),0.40),((50,42),0.0),
            ((46,61),0.35),((73,61),0.40),((4,15),0.35),((79,84),0.0),((90,86),0.0),
            ((94,81),0.3),((124,117),0.0),((110,117),0.3),((102,100),0),((47,86),0.4),
            ((27,45),0.5),((26,41),0.5),((28,10),0.45),((26,8),0.4),((33,41),0.4)]:
    add(p[0],p[1],s)
# helix-helix within a2 i,i+7 none; fill with generic hydrophobic pairs by sequence-separation prior
core=[i for i in range(1,L+1) if seq[i-1] in hyd]
for a in core:
    for b in core:
        if b-a>=6: add(a,b,0.10)
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
with open('protein_417273/protein_417273_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:50])
