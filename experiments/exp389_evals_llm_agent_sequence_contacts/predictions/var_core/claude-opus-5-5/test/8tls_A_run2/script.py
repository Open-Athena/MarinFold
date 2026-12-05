# Contact prediction for protein_fba9bc: group-I truncated hemoglobin (2-on-2 globin fold), heuristic.
import math
seq="SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTGKSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA"
L=len(seq); N=220
bur={'F':1.0,'W':1.0,'I':1.0,'L':1.0,'M':0.95,'V':0.9,'Y':0.85,'C':0.8,'A':0.55,'H':0.6,'T':0.4,
     'K':0.35,'R':0.4,'Q':0.35,'E':0.3,'S':0.25,'D':0.2,'N':0.25,'P':0.2,'G':0.05}
def b(i): return bur[seq[i-1]]
# helices (1-based): A 2-6, B 9-24, C 27-33, E 37-51, F 62-70, G 72-91, H 96-114
H={'A':(2,6),'B':(9,24),'C':(27,33),'E':(37,51),'F':(62,70),'G':(72,91),'H':(96,114)}
# helix pairs: (h1,h2,mode,const,weight)  anti: i+j~const ; par: j-i~const
pairs=[('G','H','anti',191,1.0),('B','E','par',25,0.8),('B','G','anti',99,0.75),
       ('A','H','anti',117,0.6),('F','H','anti',170,0.45),('C','E','par',13,0.4),
       ('E','G','anti',125,0.35),('A','B','par',9,0.35),('C','G','anti',112,0.3)]
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6: return
    S[(i,j)]=max(S.get((i,j),0),s)
for h1,h2,mode,c,w in pairs:
    a1,e1=H[h1];a2,e2=H[h2]
    for i in range(a1,e1+1):
        for j in range(a2,e2+1):
            d=(i+j-c) if mode=='anti' else (j-i-c)
            s=w*b(i)*b(j)*math.exp(-(d/2.5)**2)
            add(i,j,s)
# manual pocket / knowledge-based pairs (heme pocket: B10=F20, CD1=Y33, E7=I42, E11=T46, F8=H68, G8=L79)
manual=[(20,33,1.5),(20,42,1.3),(20,45,1.2),(33,42,1.2),(33,45,1.0),(20,79,1.2),(19,82,1.0),(16,42,0.9),
        (15,85,0.9),(12,86,0.8),(89,102,1.3),(86,105,1.3),(82,109,1.3),(79,113,1.1),(85,106,1.0),(78,113,0.9),
        (86,102,0.9),(82,105,1.0),(79,109,1.0),(6,113,0.8),(3,113,0.8),(2,114,0.7),(6,109,0.7),(6,12,0.7),(2,12,0.6),
        (48,71,0.7),(48,64,0.6),(45,68,0.6),(49,73,0.6),(29,44,0.6),(33,48,0.6),(64,105,0.5),(71,102,0.6),(73,102,0.5),
        (44,79,0.7),(41,82,0.5),(48,79,0.5),(23,33,0.6),(19,33,0.7),(12,113,0.5),(4,110,0.4),(9,110,0.3)]
for i,j,s in manual: add(i,j,s+S.get((min(i,j),max(i,j)),0))
# generic weak fill: hydrophobic pairs far in sequence
for i in range(1,L+1):
    for j in range(i+6,L+1):
        add(i,j,0.05*b(i)*b(j))
r=sorted(S.items(),key=lambda x:-x[1])[:N]
with open('protein_fba9bc/protein_fba9bc_contacts.txt','w') as f:
    for (i,j),s in r: f.write(f"{i} {j} {s:.3f}\n")
