# Heuristic contact prediction for protein_21209f (YqeY/GatB-tail-like all-helical protein)
s='GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA'
L=len(s); N=291
hyd={'L':1.0,'I':1.0,'V':0.9,'M':0.95,'F':1.0,'Y':0.8,'W':0.9,'A':0.45,'C':0.6,'T':0.3,'S':0.15,
     'K':0.35,'R':0.4,'E':0.3,'Q':0.35,'D':0.2,'N':0.2,'H':0.4,'P':0.15,'G':0.0}
# helices (1-based inclusive)
H={'H1':(7,29),'H2':(31,46),'H3':(55,76),'H4':(79,96),'H5':(101,116),'H6':(120,132),'H7':(137,152)}
# buried positions from heptad analysis
core=set([9,10,13,17,20,21,24,27,28,32,34,35,36,39,43,44,48,50,55,56,58,59,62,63,66,69,70,73,74,
          81,84,85,88,89,91,92,95,96,100,105,106,108,109,112,113,116,121,124,127,128,131,135,
          141,144,147,148,151,152])
# helix pairs: (A,B, sum constant for antiparallel, weight)
pairs=[('H1','H2',61,1.0),('H3','H4',154.5,1.0),('H6','H7',268,1.0),('H4','H5',197.5,0.85),
       ('H5','H6',237,0.85),('H2','H3',101,0.8),('H1','H4',105.5,0.75),('H5','H7',253,0.55),
       ('H2','H5',150,0.4),('H3','H7',205,0.35),('H1','H3',None,0.0)]
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or s[i-1]=='G' or s[j-1]=='G':return
    sc[(i,j)]=max(sc.get((i,j),0),v)
for A,B,c,w in pairs:
    if c is None:continue
    a1,a2=H[A];b1,b2=H[B]
    for i in range(a1-2,a2+3):
        for j in range(b1-2,min(b2+3,L+1)):
            d=abs(i+j-c)
            if d>3.5:continue
            f=w*(1.0-0.22*d)
            bi=1.0 if i in core else 0.35; bj=1.0 if j in core else 0.35
            v=f*bi*bj*(0.4+0.6*hyd[s[i-1]]*hyd[s[j-1]])
            add(i,j,v)
# salt bridges between adjacent antiparallel helices (surface)
for A,B,c,w in pairs[:7]:
    a1,a2=H[A];b1,b2=H[B]
    for i in range(a1,a2+1):
        for j in range(b1,b2+1):
            if abs(i+j-c)<=2.5 and ((s[i-1] in 'KR' and s[j-1] in 'DE') or (s[i-1] in 'DE' and s[j-1] in 'KR')):
                add(i,j,0.25*w)
# loop 47-54 packing onto H1 / H3
for i in (48,50):
    for j in (9,10,13,55,58,59,62,32,36):
        add(i,j,0.3*hyd[s[j-1]])
r=sorted(sc.items(),key=lambda x:-x[1])
# fill if needed with generic core-core long range
if len(r)<N:
    ex=set(k for k,_ in r)
    extra=[]
    cl=sorted(core)
    for a in cl:
        for b in cl:
            if b-a>=6 and (a,b) not in ex and s[a-1]!='G' and s[b-1]!='G':
                extra.append(((a,b),0.05*hyd[s[a-1]]*hyd[s[b-1]]/(1+abs(b-a)/50)))
    extra.sort(key=lambda x:-x[1]); r+=extra
r=r[:N]
with open('protein_21209f/protein_21209f_contacts.txt','w') as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
print(len(r)); print(r[:30])
