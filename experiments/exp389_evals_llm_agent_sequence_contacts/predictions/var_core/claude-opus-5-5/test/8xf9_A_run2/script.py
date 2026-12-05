# Heuristic contact prediction for protein_a1a09b (class III periplasmic binding protein,
# FhuD/FecB-like iron-siderophore/B12 binding fold, two alpha/beta domains + linking helix).
seq=('SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPILAKTVKKAKQVAATDLEAITTLKPDLIVVG'
     'STEENIKQLAEIAPVISIEARKRDYLQVLSDFGRIFNKEGKAKKWLKDWKTKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRGG'
     'EIIHQAFHYDAPEKVKTEVFKQGYLSLSQEVLPDYIGDYVVIAAEDDKTGSALYESKLWQSIPAVKKHHVIKVNANVFYFTDPLSLEYQLETLREAILSSEN')
L=len(seq); N=538
prop={**{c:1.0 for c in 'FWYLIMVKREQ'},**{c:0.8 for c in 'HDNPC'},**{c:0.55 for c in 'AST'},'G':0.05}
hyd=set('FWYLIMVCA')
def w(i,j):
    return (prop[seq[i-1]]*prop[seq[j-1]])**0.5
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s*=w(i,j)
    S[(i,j)]=max(S.get((i,j),0),s)+0.1*min(S.get((i,j),0),s)
# strands
st={'b1':(29,33),'b2':(47,52),'b3':(85,90),'b4':(104,108),
    'c1':(158,163),'ch':(170,174),'c2':(196,201),'c3':(219,224),'c4':(250,255),'c5':(257,262)}
# parallel pairings: (strandA, strandB, offset j=i+off, base)
par=[('b1','b2',18,1.0),('b1','b3',56,1.0),('b3','b4',19,0.9),
     ('c1','c3',61,1.0),('c3','c4',31,0.95),('ch','c2',27,0.55)]
for a,b,off,base in par:
    for i in range(st[a][0]-1,st[a][1]+2):
        for d,f in ((0,1.0),(2,0.55),(-2,0.55),(1,0.3),(-1,0.3)):
            add(i,i+off+d,base*f)
# antiparallel: (strandA,strandB, i+j sum, base)
anti=[('c1','ch',333,0.6),('c4','c5',512,0.5)]
for a,b,sm,base in anti:
    for i in range(st[a][0],st[a][1]+1):
        j=sm-i
        add(i,j,base); add(i,j+2,base*0.35); add(i,j-2,base*0.35)
# helices
hx={'a1':(35,45),'a1b':(59,71),'a2':(74,82),'a3':(92,103),'a4':(113,128),'a5':(130,155),
    'a6':(180,191),'a7':(202,213),'a8':(232,243),'a9':(264,280)}
def hres(h):
    a,b=hx[h]; return [k for k in range(a,b+1) if seq[k-1] in hyd or seq[k-1] in 'KRQE' and False]
# helix -> strands it packs on
pack={'a1':['b1','b2'],'a1b':['b2','b1'],'a2':['b1','b3'],'a3':['b3','b4'],'a4':['b4','b3'],
      'a6':['ch','c2','c1'],'a7':['c1','c3'],'a8':['c3','c4'],'a9':['c4','c3']}
for h,sl in pack.items():
    for k,sn in enumerate(sl):
        for r in hres(h):
            for s in range(st[sn][0],st[sn][1]+1):
                if seq[s-1] in hyd:
                    add(r,s,0.42-0.08*k)
# helix-helix packing pairs (sequentially adjacent helices on same face)
hh=[('a1','a1b',0.35),('a1b','a2',0.3),('a2','a3',0.3),('a3','a4',0.3),('a1','a3',0.2),('a4','a5',0.33),
    ('a1','a5',0.2),('a6','a7',0.33),('a7','a8',0.25),('a8','a9',0.33),('a6','a9',0.2),('a5','a6',0.25),('a5','a9',0.2)]
for a,b,base in hh:
    ra,rb=hres(a),hres(b)
    for i in ra:
        for j in rb:
            add(i,j,base)
# hydrophobic strand-strand next-nearest (b2-b3 through b1 not contact) skip; loops near strand ends
# polar cross-strand pairs already included via propensity weighting.
out=sorted(S.items(),key=lambda x:-x[1])
pairs=[p for p in out][:N]
# fill if short with generic hydrophobic pairs
if len(pairs)<N:
    have=set(p for p,_ in pairs)
    extra=[]
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) in have: continue
            if seq[i-1] in hyd and seq[j-1] in hyd:
                extra.append(((i,j),0.05*w(i,j)/(1+abs(j-i-30)/60)))
    extra.sort(key=lambda x:-x[1]); pairs+=extra[:N-len(pairs)]
with open('protein_a1a09b_contacts.txt','w') as f:
    for (i,j),s in pairs: f.write(f"{i} {j} {s:.3f}\n")
print(len(pairs)); print(pairs[:30])
