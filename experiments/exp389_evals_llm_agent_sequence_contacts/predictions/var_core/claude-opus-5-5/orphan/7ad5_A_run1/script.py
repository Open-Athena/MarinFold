# Heuristic contact prediction for protein_578de4 (sequence-only, hand-assigned topology)
s='HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK'
L=len(s); N=230
sc={}
def add(i,j,w):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),w)
# disulfides (guessed pairing)
add(3,119,10.0); add(22,69,8.0); add(26,71,8.0); add(22,71,5.0); add(26,69,5.0)
# beta ladders: (start_i, start_j, length, antiparallel?)
def ladder(i0,j0,n,anti,w):
    for k in range(n):
        i=i0+k; j=j0-k if anti else j0+k
        add(i,j,w)
        # diagonal neighbours weaker
        add(i,j+(1 if anti else -1),w*0.45); add(i,j-(1 if anti else -1),w*0.45)
ladder(44,61,7,True,6.0)      # S3/S4 hairpin (turn 51-54)
ladder(55,89,7,False,5.0)     # S4 || S5 (beta-alpha-beta crossover)
ladder(89,115,7,True,5.5)     # S5/S6 antiparallel
ladder(108,121,6,True,6.0)    # S6/S7 hairpin (turn 114-115)
ladder(3,121,7,True,5.5)      # S1/S7 antiparallel, consistent with C3-C119
ladder(4,17,5,True,4.0)       # S1/S2 hairpin
# helix H2 (70-85) hydrophobic face packing onto sheet buried face
hface=[73,76,77,80,81,84]; sheet=[56,58,60,89,91,93,95,108,110,112,117,120,45,49]
hyd=dict(zip('ACDEFGHIKLMNPQRSTVWY',[1.8,2.5,-3.5,-3.5,2.8,-0.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-0.8,-0.7,4.2,-0.9,-1.3]))
big=set('FWYLIMVKREQH')
for a in hface:
    for b in sheet:
        w=2.5+0.15*(hyd[s[a-1]]+hyd[s[b-1]])/2
        # helix 70-85 sits over the S4/S5 parallel pair centre
        if 55<=b<=61 or 89<=b<=95: w+=0.8
        add(a,b,w)
# helix H1 (27-38) face (29,33,36,37) onto sheet
for a in [29,33,37,30]:
    for b in [6,8,13,15,45,47,49,108,110,117]:
        add(a,b,1.6+0.1*(hyd[s[a-1]]+hyd[s[b-1]])/2)
# generic background: hydrophobic/large pairs
for i in range(1,L+1):
    for j in range(i+6,L+1):
        a,b=s[i-1],s[j-1]
        if a=='G' or b=='G': continue
        w=0.05*(hyd[a]+hyd[b])+ (0.3 if a in big and b in big else 0)
        if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'): w+=0.3
        add(i,j,0.2+0.1*w if w>0 else 0.01)
pairs=sorted(sc.items(),key=lambda x:-x[1])[:N]
import os
os.makedirs('protein_578de4',exist_ok=True)
with open('protein_578de4/protein_578de4_contacts.txt','w') as f:
    for (i,j),w in pairs: f.write(f"{i} {j} {w:.3f}\n")
print(len(pairs)); print(pairs[:25])
