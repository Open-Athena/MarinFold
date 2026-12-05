# Heuristic contact prediction for protein_2afe93 (TIR-like / flavodoxin-like a/b fold assumed)
seq='SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQVVLLGSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPKIIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL'
L=len(seq); N=327
hyd=dict(zip('ACDEFGHIKLMNPQRSTVWY',[0.6,0.8,0.1,0.15,1.0,0.0,0.4,1.0,0.35,1.0,0.9,0.2,0.1,0.3,0.4,0.2,0.3,0.9,1.0,0.8]))
size=dict(zip('ACDEFGHIKLMNPQRSTVWY',[.3,.5,.5,.7,1,0,.7,.9,.8,.9,.9,.5,.4,.7,.9,.3,.4,.8,1,1]))
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or seq[i-1]=='G' or seq[j-1]=='G': return
    S[(i,j)]=max(S.get((i,j),0),s)
# --- strand pairings (parallel sheet, order 2-1-3-4-5) ---
pairs=[((10,15),(34,39),24),((10,15),(69,74),59),((69,74),(102,107),33),((102,106),(130,134),28)]
for (a,b),_,off in pairs:
    for i in range(a,b+1):
        j=i+off
        add(i,j,10+2*hyd[seq[i-1]]+2*hyd[seq[j-1]])
        for d in (-2,2):
            add(i,j+d,5+hyd[seq[i-1]]+hyd[seq[j+d-1]])
# --- helix faces vs sheet residues ---
def packs(hres,sres,base):
    for h in hres:
        for s in sres:
            add(h,s,base+2*hyd[seq[h-1]]*hyd[seq[s-1]]+size[seq[h-1]]*size[seq[s-1]])
a1=[18,21,22,25,28,29]; a2=[56,57,60,63,64,67]; a3=[88,89,92,93,96,97,100]; a4=[139,140,143,144,147]
packs(a1,[12,14,34,36,38],5)
packs(a2,[11,13,15,70,72,45,46],5)
packs(a3,[71,73,103,105,60,64],5)
packs(a4,[103,105,131,133,135,21,25,28],5)
packs([44,45,46],[36,38,56,60],4)
packs([114,118,119,123,124],[89,93,96,104,106,129,131],3.5)
# C-terminal tail: putative hairpin 149-153 / 159-163 packing on a4/a1
for i,j in [(149,163),(151,161),(153,159),(150,162),(152,160)]: add(i,j,6)
packs([151,152,160,162,166,167,170],[139,143,147,24,28,131,133],3)
# --- generic fill: hydrophobic pairs at long range ---
for i in range(5,L+1):
    for j in range(i+6,L+1):
        if (i,j) in S: continue
        s=hyd[seq[i-1]]*hyd[seq[j-1]]*(1.5 if j-i>=24 else 1.0)
        add(i,j,s)
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
with open('protein_2afe93/protein_2afe93_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
