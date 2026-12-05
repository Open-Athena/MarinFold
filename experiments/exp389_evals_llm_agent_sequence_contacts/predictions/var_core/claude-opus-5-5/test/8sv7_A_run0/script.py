# Heuristic contact prediction for protein_000550 (TANGO2/DUF833 family, Ntn-hydrolase-like guess)
s='MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKLAALTNYLQPQLDWQARGRGELVTHFLTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTPGTYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNEEAQLPDPAIEDQGGEYVQPMLSKYAAVCVRCPGYGTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS'
L=len(s); N=524
aa=lambda i:s[i-1]
hyd={'I':1.0,'L':1.0,'V':0.9,'F':1.0,'M':0.8,'W':0.9,'Y':0.7,'C':0.7,'A':0.4,'T':0.3,'H':0.4,'K':0.35,'R':0.4,'E':0.3,'Q':0.3,'D':0.2,'N':0.2,'S':0.15,'P':0.1,'G':0.0}
size={'G':0,'A':.3,'S':.3,'T':.4,'P':.3,'C':.6,'D':.5,'N':.5}
def w(i,j):
    a,b=aa(i),aa(j)
    v=hyd[a]*hyd[b]
    pol={'K','R','E','D','Q','N','H','Y','S','T'}
    if (a in 'KR' and b in 'DE') or (b in 'KR' and a in 'DE'): v=max(v,0.6)
    elif a in pol and b in pol: v=max(v,0.3)
    if 'G' in (a,b): v*=0.2
    return v
# strands
S={'S1':(2,8),'S2':(17,24),'S4':(60,66),'S5':(68,75),'S6':(90,97),'S7':(114,122),
   'S8':(131,137),'S11':(221,229),'S12':(237,245),'S13':(249,255),'S14':(266,274)}
# pairings: (strandA, strandB, type, register constant, prior)
P=[('S1','S2','anti',26,1.0),('S4','S5','anti',135,1.0),('S7','S8','anti',253,0.95),
   ('S11','S12','anti',466,1.0),('S12','S13','anti',494,1.0),('S13','S14','anti',521,0.8),
   ('S2','S4','anti',85,0.5),('S5','S1','par',68-2,0.45),('S8','S11','anti',360,0.45),
   ('S6','S7','anti',212,0.4),('S1','S6','anti',99,0.3)]
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
for a,b,t,c,pr in P:
    a0,a1=S[a];b0,b1=S[b]
    for i in range(a0,a1+1):
        if t=='anti': js=[c-i]
        else: js=[i+c]
        for j in js:
            if b0-1<=j<=b1+1:
                add(i,j,pr*(0.5+w(i,j)))
                for d in (-2,2):
                    add(i,j+d,pr*0.5*(0.3+w(i,j+d)))
# helices
H={'H1':(100,112),'H2':(162,180),'H3':(183,200)}
for h,(h0,h1) in H.items():
    for i in range(h0,h1+1):
        for d in (7,):
            if i+d<=h1: add(i,i+d,0.25*(0.3+w(i,i+d)))
# H2-H3 antiparallel helical hairpin
for i in range(162,181):
    for j in range(183,201):
        if abs((i+j)-364)<=1 or abs((i+j)-368)<=1:
            if hyd[aa(i)]>=0.7 and hyd[aa(j)]>=0.7: add(i,j,0.55*(0.4+w(i,j)))
# hydrophobic core: buried strand residues vs helix hydrophobics (low confidence)
hel_h=[i for h0,h1 in H.values() for i in range(h0,h1+1) if aa(i) in 'ILVFMWY']
str_h=[i for a0,a1 in S.values() for i in range(a0,a1+1) if aa(i) in 'ILVFMWYC']
import itertools
for i in hel_h:
    for j in str_h:
        add(i,j,0.12*w(i,j))
# generic: all hydrophobic pairs, tiny weight, prefer medium separation
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if (i,j) not in sc and aa(i) in 'ILVFMWYC' and aa(j) in 'ILVFMWYC':
            sc[(i,j)]=0.05*w(i,j)/(1+abs(j-i)/100)
r=sorted(sc.items(),key=lambda x:-x[1])[:N]
import os
os.makedirs('protein_000550',exist_ok=True)
with open('protein_000550/protein_000550_contacts.txt','w') as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
print(len(r)); print(r[:30])
