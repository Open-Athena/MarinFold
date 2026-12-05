# Heuristic contact prediction for protein_a1a09b (class III periplasmic
# substrate-binding protein, FhuD/FeuA-like fold; two Rossmann-like domains
# joined by a long backbone helix). Scores are heuristic ranks.
import math, os
S=('SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPILAKTVKKAKQVAATDLEAITTLKPDLIVVGSTEENIKQLAEIAPVISIEARKRDYLQVLSDFGRIFNKEGKAKKWLKDWKTKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRGGEIIHQAFHYDAPEKVKTEVFKQGYLSLSQEVLPDYIGDYVVIAAEDDKTGSALYESKLWQSIPAVKKHHVIKVNANVFYFTDPLSLEYQLETLREAILSSEN')
L=len(S); N=538
aa=lambda i:S[i-1]
prop={**{c:1.0 for c in 'FWYLIMV'},'C':0.9,**{c:0.7 for c in 'KREQ'},'H':0.65,'D':0.55,'N':0.55,
      'T':0.5,'S':0.4,'A':0.5,'P':0.35,'G':0.08}
# secondary structure elements: (start,end,type,facing residues for helices)
E={
 'b1':(29,33,'E',None),'a1':(36,45,'H',[37,40,41,44]),'b2':(47,52,'E',None),
 'a2a':(59,67,'H',[60,61,64,65]),'a2':(69,82,'H',[72,73,76,79,80,83]),
 'b3':(85,89,'E',None),'a3':(91,103,'H',[95,96,99,100,102,103]),
 'b4':(104,108,'E',None),'a4':(110,128,'H',[111,115,116,118,119,122,123,125,126]),
 'a5':(130,154,'H',[132,135,136,139,140,143,146,147,150,153,154]),
 'b6':(157,163,'E',None),'b7':(169,173,'E',None),
 'a6':(180,190,'H',[183,184,187,188]),'a7':(194,206,'H',[196,197,200,201,204,205]),
 'a7b':(207,213,'H',[208,209,212,213]),
 'b8':(216,224,'E',None),'a8':(230,243,'H',[233,234,235,238,239,240,242,243]),
 'b9':(250,255,'E',None),'b10':(257,262,'E',None),
 'a9':(264,281,'H',[265,268,269,271,272,275,276,278,279]),
}
sc={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s*=prop[aa(i)]*prop[aa(j)]
    sc[(i,j)]=sc.get((i,j),0)+s
# 1) strand pairings with explicit register: (A,B,offset or sum,parallel,weight)
def par(a0,a1,b0,w):   # residue a pairs with a-a0+b0
    for i in range(a0,a1+1):
        j=i-a0+b0
        add(i,j,w)
        add(i,j+2,0.25*w); add(i,j-2,0.25*w)
        add(i,j+1,0.12*w); add(i,j-1,0.12*w)
def anti(a0,a1,ssum,w):
    for i in range(a0,a1+1):
        j=ssum-i
        add(i,j,w); add(i,j+2,0.2*w); add(i,j-2,0.2*w)
par(29,33,85,1.0)         # b1-b3 (central pair, N domain)
par(29,33,47,0.75); par(29,33,48,0.35)  # b1-b2
par(85,89,104,0.8); par(85,89,105,0.3)  # b3-b4
par(158,163,219,0.8); par(158,163,218,0.35)  # b6-b8
par(219,224,250,0.75); par(219,224,251,0.3)  # b8-b9
anti(250,256,512,0.7); anti(250,256,511,0.35)  # b9-b10 hairpin
anti(157,165,332,0.6); anti(157,165,333,0.3)   # b6-b7 hairpin
# 2) element packing with fuzzy linear register
def pack(A,B,w,anti_=True,sig=None):
    a0,a1,ta,fa=E[A]; b0,b1,tb,fb=E[B]
    ca=(a0+a1)/2; cb=(b0+b1)/2
    rise={'H':1.5,'E':3.3}
    sig=sig or 6.0  # Angstrom
    for i in range(a0,a1+1):
        fi=1.0 if (fa is None or i in fa) else 0.25
        for j in range(b0,b1+1):
            fj=1.0 if (fb is None or j in fb) else 0.25
            xa=(i-ca)*rise[ta]; xb=(j-cb)*rise[tb]
            d=xa+xb if anti_ else xa-xb
            g=math.exp(-(d/sig)**2)
            add(i,j,w*fi*fj*g)
packs=[('a1','b1',.55),('a1','b2',.5),('a2','b1',.45),('a2','b3',.45),('a2','b2',.3),
 ('a2a','b2',.3),('a2a','a2',.3),('a3','b3',.55),('a3','b4',.5),('a3','a2',.4),
 ('a4','b4',.45),('a4','b3',.35),('a4','b1',.3),('a4','a1',.35),('a5','a4',.55),('a5','a1',.2),
 ('a6','b6',.4),('a6','b7',.4),('a6','b8',.3),('a7','b8',.35),('a7','b6',.3),('a7','a6',.4),
 ('a7b','b8',.3),('a8','b8',.5),('a8','b9',.5),('a8','a9',.3),('a8','a7',.25),
 ('a9','b9',.4),('a9','b10',.4),('a9','b6',.3),('a5','b6',.25),('a5','a9',.3),('a5','a6',.25)]
for A,B,w in packs: pack(A,B,w)
# helical hairpin a4/a5 (loop 128-130): i+j ~ 258-261
for i in range(110,129):
    for j in range(130,155):
        for s0 in (258,261):
            if abs(i+j-s0)<=1: add(i,j,0.35*(1 if i in E['a4'][3] else .3)*(1 if j in E['a5'][3] else .3))
# a6/a7 and a8 / a9 sequential helices, a2a/a2
# 3) surface polar pairs: i,i+4 not allowed (<6); add cross-strand charge pairs already via strands.
for (i,j) in list(sc):
    a,b=aa(i),aa(j)
    if (a in 'KR' and b in 'DE') or (b in 'KR' and a in 'DE'): sc[(i,j)]*=1.25
# 4) greedy rerank: penalise residues already used many times
items=sorted(sc.items(),key=lambda x:-x[1])
cnt={}; out=[]
pool=dict(items)
while len(out)<N and pool:
    best=max(pool,key=lambda p:pool[p]/(1+0.25*max(0,cnt.get(p[0],0)-3)+0.25*max(0,cnt.get(p[1],0)-3)))
    s=pool.pop(best); out.append((best,s))
    for r in best: cnt[r]=cnt.get(r,0)+1
# fill if short
k=1
while len(out)<N:
    for i in range(1,L-5):
        p=(i,i+6+k)
        if p[1]<=L and p not in dict(out): out.append((p,1e-4))
        if len(out)>=N: break
    k+=1
d=os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d,'protein_a1a09b_contacts.txt'),'w') as f:
    for n,((i,j),s) in enumerate(out[:N]):
        f.write(f"{i} {j} {max(s,1e-4)*(1-n*1e-6):.4f}\n")
print(len(out[:N]))
