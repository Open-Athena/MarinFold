# Heuristic contact prediction for protein_417273 (Nudix-fold guess), sequence-only.
seq="GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGDIVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS"
L=len(seq); N=239
size={'G':0.1,'A':0.5,'S':0.5,'T':0.6,'C':0.8,'P':0.6,'D':0.7,'N':0.7,'E':0.85,'Q':0.85,'H':0.85,
      'K':0.85,'R':0.9,'V':0.9,'I':1,'L':1,'M':1,'F':1,'Y':1,'W':1}
sc={}
def add(i,j,w):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s=w*size[seq[i-1]]*size[seq[j-1]]
    sc[(i,j)]=max(sc.get((i,j),0),s)
def ladder(a0,a1,b_sum,w,par=False,b_off=0):
    # antiparallel: i pairs with b_sum-i ; parallel: i pairs with i+b_off
    for i in range(a0,a1+1):
        j=(i+b_off) if par else (b_sum-i)
        add(i,j,w)
        for d in (-2,2): add(i,j+d,w*0.35)   # same-face diagonal neighbours
# beta hairpins (most confident)
ladder(55,64,131,3.0)        # b4-b5 hairpin, turn 64-67
ladder(4,10,25,2.8)          # b1-b2 hairpin, turn 11-14
ladder(4,10,24,1.2)          # alt register
ladder(16,20,46,2.2)         # b2-b3, loop 21-25
ladder(5,10,79,1.8)          # b1-b5 (central, antiparallel) assumed
ladder(15,20,89,0.9)         # alternative: b2-b5
ladder(94,99,153,1.2)        # b6 - b4 edge (speculative)
ladder(33,36,131,0.7)        # short strand 33-36 vs b6 (speculative)
# helix alpha1 (41-53) core face packing on sheet face Y/P
h1=[41,44,45,48,49,52]; faceY=[5,7,9,16,18,60,62,69,71,20]
for a in h1:
    for b in faceY: add(a,b,0.9 if a in (41,44,45) else 0.5)
for b in [26,27,28,33,35,55,57]: 
    for a in (41,44,45,48): add(a,b,0.8)
# C-terminal helix (110-124) packing on face X/Q
h2=[112,115,116,119,122,123]; faceX=[8,10,17,19,57,63,70,72,76,96,98]
for a in h2:
    for b in faceX: add(a,b,1.0 if a in (115,116,119) else 0.6)
for a in (104,105,108):
    for b in [96,98,10,8,63,57,115,116,119]: add(a,b,0.9)
# salt bridges / Nudix active site cluster (E48,E51,E52,R47,R50, E61, E86)
for a,b in [(47,61),(48,86),(52,86),(46,42-0),(50,61),(23,47),(22,51),(73,86),(79,84),(88,117),(110,117),(102,100+0)]:
    add(a,b,0.8)
ranked=sorted(sc.items(),key=lambda x:-x[1])
# fill with generic hydrophobic pairs if needed
hyd="VILMFWYC"
if len(ranked)<N:
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in sc and seq[i-1] in hyd and seq[j-1] in hyd:
                sc[(i,j)]=0.05*size[seq[i-1]]*size[seq[j-1]]/(1+abs(j-i)/50)
    ranked=sorted(sc.items(),key=lambda x:-x[1])
with open("protein_417273/protein_417273_contacts.txt","w") as f:
    for (i,j),s in ranked[:N]: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked[:N])); print(ranked[:15])
