# Heuristic contact prediction for protein_578de4 (ML/MD-2-like lipid-recognition domain guess,
# Ig-like/E-set beta sandwich). Scores are heuristic ranks, not probabilities.
s='HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK'
L=len(s); N=230
big=set('FWYLIMVKREQHC'); hyd=set('FWYLIMVC')
def rw(i,j):
    a,b=s[i-1],s[j-1]
    if 'G' in (a,b): return 0.3
    w=1.0
    w*= 1.15 if a in big else (0.8 if a in 'AST' else 0.95)
    w*= 1.15 if b in big else (0.8 if b in 'AST' else 0.95)
    if a in hyd and b in hyd: w*=1.1
    return w
sc={}
def add(i,j,v):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)  # keep best evidence
    # small bonus for multiple support
def anti(r1,r2,tot,base):
    for i in range(r1[0],r1[1]+1):
        j=tot-i
        if r2[0]<=j<=r2[1]:
            add(i,j,base*rw(i,j))
            for d in (-2,2):
                if r2[0]<=j+d<=r2[1]: add(i,j+d,0.45*base*rw(i,j+d))
def para(r1,r2,off,base):
    for i in range(r1[0],r1[1]+1):
        j=i+off
        if r2[0]<=j<=r2[1]: add(i,j,base*rw(i,j))
# disulfide (Der p 2 / NPC2-like N-term Cys to C-term Cys)
add(3,119,3.0)
# hairpins
anti((3,9),(11,18),20,1.6); anti((3,9),(11,18),21,1.0)
anti((44,52),(55,63),107,1.8)
anti((72,84),(90,97),175,1.6); anti((72,84),(90,97),173,0.9)
anti((107,113),(116,121),229,1.7)
# inter-hairpin sheet pairings (Ig-like mapping A=4-9,B=11-17,C=41-52,C'=55-61,E=72-84,F=91-96,G=107-121)
anti((41,52),(90,97),140,1.2); anti((41,52),(90,97),142,0.8)
anti((90,97),(106,113),203,1.2); anti((90,97),(106,113),201,0.7)
anti((10,18),(72,84),92,1.0); anti((10,18),(72,84),94,0.7)
anti((1,9),(115,121),122,1.0); para((1,9),(115,121),116,0.7)
anti((20,28),(55,63),82,0.5)
# cross-sheet core packing
s1=[6,8,12,14,76,78,80,84,25]
s2=[42,45,49,51,56,58,60,91,93,95,108,110,112,117,120]
for a in s1:
    for b in s2:
        add(a,b,0.55*rw(a,b))
core=[29,37,41,42,89,102,73,77,81]
for a in core:
    for b in s1+s2:
        add(a,b,0.35*rw(a,b))
ranked=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_578de4_contacts.txt','w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
print(len(ranked)); print(ranked[:30])
