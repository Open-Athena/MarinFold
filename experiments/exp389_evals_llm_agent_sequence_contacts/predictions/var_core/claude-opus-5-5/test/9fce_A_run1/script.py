# Contact prediction for protein_3c5cb5: class I SAM-dependent methyltransferase (Rossmann-like) model.
# Heuristic ranks only (not probabilities).
import os
seq=("GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELPDSEVVLVDRSELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREALRPGGVFVNVEQVQGPLPHLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFRSVDCLAKDFRFATYAGWVS")
L=len(seq); N=435
aa=lambda i: seq[i-1]
size={'G':0.1,'A':0.45,'S':0.45,'T':0.55,'C':0.7,'P':0.5,'D':0.6,'N':0.65,'E':0.8,'Q':0.8,'K':0.8,'R':0.9,
      'H':0.85,'V':0.9,'I':1.0,'L':1.0,'M':1.0,'F':1.0,'Y':0.95,'W':1.0}
S={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s=s*(0.5+0.5*size[aa(i)]*size[aa(j)])
    S[(i,j)]=max(S.get((i,j),0),s)

# strands: b1 50-55, b2 73-78, b3 96-101, b4 112-118, b5 145-151, b6 210-216, b7 219-225
def par(a,b,off,n,s):   # parallel: a..a+n-1 pairs with a+off
    for k in range(n):
        i=a+k; add(i,i+off,s); add(i,i+off+2,s*0.55); add(i,i+off-2,s*0.55)
def anti(a,b,tot,s):   # antiparallel, i+j=tot
    for i in range(a,b+1):
        add(i,tot-i,s); add(i,tot-i+2,s*0.5); add(i,tot-i-2,s*0.5)
par(50,0,23,6,10)      # b1-b2
par(73,0,23,6,9.5)     # b2-b3
par(50,0,63,6,9.5)     # b1-b4
par(112,0,34,7,9)      # b4-b5 (113-147 ... )
par(112,0,33,7,6)
anti(210,216,435,9.5)  # b6-b7 hairpin
anti(145,151,370,8)    # b5-b7
anti(145,151,371,5)
# helix-sheet packing (face1: aA 59-69, aB 80-91 ; face2: aD 128-142, aE 197-208)
def hs(hel,strs,s):
    for h in hel:
        for t in strs: add(h,t,s)
hs([60,61,64],[52,54,76,77],7); hs([65,68,69],[50,51,52,74,75],7)
hs([61,65],[53,75],5)
hs([83,84,87],[76,78,99,101],7); hs([87,88,91],[74,97,75,99],6.5)
hs([133,134,137],[116,117,118,149,150,151],7); hs([137,140,141],[113,114,115,146,147,148],7)
hs([197,201,204],[148,150,212,214,221,223],6); hs([204,208,205],[146,210,212,225,223],5.5)
hs([201,204,208],[114,116,52,54],4)
# helix-helix
for a,b,s in [(61,84,6),(65,87,5.5),(65,88,5),(68,91,5),(69,91,4.5),(64,84,5),(61,83,4.5),
              (133,201,5.5),(137,204,5.5),(137,201,4.5),(140,204,5),(141,208,5),(134,201,4.5),(141,205,4.5),(130,197,4)]:
    add(a,b,s)
# post-b4 loop (L120,I122,L125,H123) into pocket near b4/b5 C-term, aD, lid
hs([120,122],[147,149,133,137,54,52],4.5); hs([125],[133,170,173,163],3.5)
# N-terminal helices aY 13-27, aZ 30-45 hairpin and packing
for a,b,s in [(22,34,5),(19,38,4.5),(18,41,4),(22,33,4),(26,30,3),(23,30,4),(15,41,3.5),(19,34,4),(26,33,3.5),(14,45,3)]:
    add(a,b,s)
hs([30,33,34,37,38,41],[60,61,64,65,68],3); hs([41,45,38],[50,51,52,74],3.5)
hs([37,41,34],[163,164,167,170],2.5)
# insertion lid helices 158-176, 179-190, strand-ish 191-196
for a,b,s in [(163,189,4),(164,182,4),(167,186,3.5),(170,182,4),(160,189,3),(171,179,3),(173,182,3.5),(167,183,3.5)]:
    add(a,b,s)
hs([191,193,195],[150,148,212,214,201,204],3.5)
hs([160,163,164,167],[120,122,125,149,151],2.5)
# SAM site: D78 (ribose), D103 (adenine), D114/S118 motif II, G55-57 loop, E151 region
for a,b,s in [(53,78,5),(55,103,3),(78,103,4),(54,118,4),(57,119,3),(104,115,3.5),(104,116,3),(101,120,3)]:
    add(a,b,s)
# local helical i,i+7 and loop packing
for a,b in [(61,68),(19,26),(30,37),(34,41),(133,140),(134,141),(160,167),(163,170),(164,171),(197,204),(201,208),(82,89),(84,91),(130,137)]:
    add(a,b,2)
# filler: buried-propensity weighted pairs between segments assumed adjacent
segs={'Y':(13,27),'Z':(30,45),'b1':(50,55),'A':(59,69),'b2':(73,78),'B':(80,91),'b3':(96,101),'L3':(102,111),
      'b4':(112,118),'L4':(119,127),'D':(128,142),'b5':(145,151),'H1':(157,176),'H2':(178,190),'s8':(191,196),
      'E':(197,208),'b6':(210,216),'b7':(219,228)}
adj={('b1','b2'):1,('b1','b4'):1,('b2','b3'):1,('b4','b5'):1,('b5','b7'):1,('b6','b7'):1,('A','b1'):.9,('A','b2'):.9,
     ('B','b2'):.9,('B','b3'):.9,('A','B'):.7,('D','b4'):.9,('D','b5'):.9,('E','b5'):.7,('E','b6'):.7,('E','b7'):.6,('D','E'):.6,
     ('Y','Z'):.6,('Z','A'):.35,('Z','b1'):.35,('H1','H2'):.5,('L4','D'):.4,('L4','b5'):.4,('H1','L4'):.3,('s8','E'):.4,
     ('b3','L3'):.4,('L3','b4'):.3,('Z','H1'):.25,('b1','D'):.3,('b1','E'):.3,('L3','b2'):.3}
hyd=set('VILMFYWCA')
for (p,q),w in adj.items():
    a0,a1=segs[p]; b0,b1=segs[q]
    for i in range(a0,a1+1):
        for j in range(b0,b1+1):
            f=(1.0 if aa(i) in hyd else 0.45)*(1.0 if aa(j) in hyd else 0.45)
            add(i,j,1.5*w*f)
pairs=sorted(S.items(),key=lambda x:-x[1])[:N]
assert len(pairs)==N
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_3c5cb5_contacts.txt')
with open(out,'w') as fh:
    for (i,j),s in pairs: fh.write(f"{i} {j} {s:.3f}\n")
print(len(S),pairs[:10])
