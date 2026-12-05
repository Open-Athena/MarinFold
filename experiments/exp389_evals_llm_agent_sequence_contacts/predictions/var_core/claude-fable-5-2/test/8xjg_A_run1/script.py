#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_21209f (GatB/YqeY-like, all-alpha).
Sequence only: helices assigned from amphipathic periodicity, then idealised helix-pair
geometry (interface wheel angle + register) gives a pseudo side-chain-centroid distance.
Scores are heuristic ranks, not probabilities."""
import math, os
seq = "GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA"
L = len(seq); N = 291
# helices: name -> (first, last); wheel angle of residue i = 100*(i-first)
H = {1:(7,24), 2:(27,44), 3:(55,76), 4:(78,96), 5:(101,116), 6:(121,131), 7:(139,152)}
rad = dict(G=2.3,A=3.2,S=3.5,T=3.8,P=3.6,C=3.8,V=3.9,D=4.2,N=4.2,I=4.5,L=4.6,E=4.8,Q=4.8,
           M=4.9,H=4.8,F=5.1,K=5.4,R=5.8,Y=5.5,W=5.4)
prop = dict(G=0.03,A=0.45,S=0.45,T=0.6,P=0.5,C=1,V=0.9,D=0.55,N=0.6,I=1.05,L=1.05,E=0.68,Q=0.7,
            M=1.0,H=0.9,F=1.15,K=0.62,R=0.72,Y=1.15,W=1.15)
Dax = 9.6
# (helixA, helixB, 'a'nti/'p'arallel, register (i+j for anti, j-i for par), phiA, phiB, weight)
IF = [
 (1,2,'a',51.0,250, 20,1.00),   # H1-H2 hairpin, H2 face 27/31/34/38
 (1,2,'a',53.0,250,150,0.30),   # alternative: H2 face 29/32/36/39 on H1
 (2,3,'a',97.0,130, 60,0.85),   # H2-H3
 (2,3,'a',97.0, 15, 20,0.20),   # alternative face
 (3,4,'a',153.5,330,260,0.70),  # H3-H4 hairpin (4-helix bundle model)
 (1,4,'a',106.5,340,350,0.40),  # H1-H4 closing the 4-helix bundle
 (1,3,'p',46.5,310,340,0.40),   # H1-H3 (3-helix alternative / diagonal)
 (5,6,'a',235.0, 90,320,0.60),  # domain 2, handedness A
 (6,7,'a',272.0,255,130,0.60),
 (5,7,'p',37.5, 30,190,0.50),
 (5,6,'a',235.5, 30,250,0.50),  # domain 2, handedness B
 (6,7,'a',272.0,320,190,0.50),
 (5,7,'p',37.5, 90,130,0.45),
 (4,5,'a',197.0, 10, 20,0.20),  # linker helix on domain 2
]
def pos(h, i, phi):
    a = math.radians(100*(i-H[h][0]) - phi)
    r = rad[seq[i-1]]
    return r*math.cos(a), r*math.sin(a)
sc = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6: sc[(i,j)] = sc.get((i,j),0) + s
def chg(a,b):
    pos_, neg = "KR", "DE"
    if (a in pos_ and b in pos_) or (a in neg and b in neg): return 0.35
    if (a in pos_ and b in neg) or (a in neg and b in pos_): return 1.15
    return 1.0
for hA,hB,o,reg,pA,pB,w in IF:
    for i in range(H[hA][0]-1, H[hA][1]+2):
        for j in range(H[hB][0]-1, H[hB][1]+2):
            xa,ya = pos(hA,i,pA); xb,yb = pos(hB,j,pB)
            if o == 'a':
                dz = 1.5*(i + j - reg); X = (Dax-xb)-xa; Y = yb-ya
            else:
                dz = 1.5*(j - i - reg); X = (Dax-xb)-xa; Y = -yb-ya
            d = math.sqrt(max(X,0.0)**2 + Y*Y + dz*dz) if X>0 else math.sqrt(Y*Y+dz*dz)
            c = 1/(1+math.exp((d-5.3)/1.0))
            a,b = seq[i-1], seq[j-1]
            add(i,j, w*c*prop[a]*prop[b]*chg(a,b))
# manual additions: loops packing on the bundle ends, helix-turn neighbours, linker
manual = [(21,27,.45),(20,27,.30),(73,81,.45),(113,121,.40),(131,141,.35),(50,56,.30),
 (44,55,.22),(48,56,.22),(48,10,.22),(50,10,.25),(48,39,.20),(50,59,.18),(50,95,.22),(48,95,.18),
 (50,96,.15),(7,50,.15),(9,48,.15),(44,56,.15),(40,48,.10),
 (96,105,.25),(95,105,.22),(92,105,.20),(92,108,.20),(96,108,.15),(89,108,.15),(100,108,.12),
 (128,135,.20),(135,141,.18),(135,144,.18),(124,135,.12),(108,135,.12),(105,135,.15),(100,135,.10),
 (100,144,.10),(100,131,.10),(66,17,.2),(13,35,.15),(19,84,.12),(19,81,.10),(9,95,.12),
 (36,91,.08),(29,87,.06),(91,127,.06),(87,130,.05),(92,131,.06)]
for i,j,s in manual: add(i,j,s)
# weak filler: same-face i,i+7 pairs of long residues inside helices
for h,(s,e) in H.items():
    for i in range(s,e-6):
        a,b = seq[i-1],seq[i+6]
        add(i,i+7, 0.04*prop[a]*prop[b]*chg(a,b))
items = sorted(sc.items(), key=lambda kv:-kv[1])[:N]
mx = items[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_21209f_contacts.txt")
with open(out,"w") as f:
    for (i,j),s in items:
        f.write(f"{i} {j} {s/mx:.4f}\n")
if __name__ == "__main__":
    for k,((i,j),s) in enumerate(items[:90]):
        print(k+1, f"{seq[i-1]}{i}-{seq[j-1]}{j}", round(s/mx,3), end=" | ")
        if k%5==4: print()
    print("\nwritten", len(items))
