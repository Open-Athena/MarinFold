#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_2afe93 (sequence only).
Assumed fold: TIR-like / flavodoxin-like 3-layer a/b/a sandwich,
parallel sheet order b2-b1-b3-b4-b5, aA+aE on one face, aB+aC(+aD) on the other.
A crude 3D pseudo-centroid model is built from that topology; scores are
heuristic ranks (not probabilities)."""
import math, os
seq = ("SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQVVLLGSGNTKRKGSDGVSF"
       "LAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPKIIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL")
L = len(seq); N = 327
aa = lambda i: seq[i-1]
W = dict(G=0.0,A=0.45,S=0.5,T=0.65,P=0.5,C=0.8,D=0.6,N=0.6,E=0.8,Q=0.8,K=0.8,R=0.9,H=0.8,
         V=1.0,I=1.1,L=1.1,M=1.1,F=1.2,Y=1.15,W=1.2)
SZ = dict(G=0,A=0.7,S=0.9,T=1.2,P=1.2,C=1.3,D=1.6,N=1.6,V=1.4,E=2.3,Q=2.3,I=2.0,L=2.1,M=2.4,
          H=2.3,K=2.8,R=3.2,F=2.7,Y=3.0,W=3.1)
pos = {}
# ---- strands: x = lateral position, y along strand (C-term ends aligned at y=0), z = side
strands = {  # name: (x, first, last, residue at y=0, residues pointing +z (aA/aE face))
 'b2': ( 4.8, 34, 39, 39, {34,36,38}),
 'b1': ( 0.0, 10, 15, 15, {10,12,14}),
 'b3': (-4.8, 69, 73, 73, {70,72}),
 'b4': (-9.6,101,107,106, {101,103,105,107}),
 'b5': (-14.4,129,135,134, {129,131,133,135}),
}
for nm,(x,a,b,top,up) in strands.items():
    for r in range(a,b+1):
        s = 1 if r in up else -1
        pos[r] = (x, 3.3*(r-top), s*(1.2+SZ[aa(r)]))
# ---- helices: axis (x_top,x_bottom,z), first,last, residue at y=0, theta0 (deg), antiparallel to strands
helices = {
 'aA': ( 2.0,  2.0,  9.8, 17, 31, 18, 19,  40),
 'aE': (-9.5, -9.5,  9.8,138,148,138,139,-130),
 'aB': ( 3.0, -2.5, -9.8, 53, 67, 54, 56,  30),
 'aC': (-7.0, -7.5, -9.8, 86,100, 86, 86, -50),
}
for nm,(xt,xb,z0,a,b,top,ref,th0) in helices.items():
    for r in range(a,b+1):
        f = (r-a)/(b-a); x0 = xt+(xb-xt)*f
        phi = math.radians(100*(r-ref)-th0)      # phi=0 -> +z, 90 -> -x
        rad = 2.3+0.8+0.6*SZ[aa(r)]
        pos[r] = (x0-rad*math.sin(phi), -1.5*(r-top), z0+rad*math.cos(phi))
score = {}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or aa(i)=='G' or aa(j)=='G': return
    score[(i,j)] = max(score.get((i,j),0), s)
# model-derived scores
ks = sorted(pos)
for a in ks:
    for b in ks:
        if b-a<6: continue
        d = math.dist(pos[a],pos[b])
        s = math.exp(-((max(d-4.5,0))/3.0)**2)*math.sqrt(W[aa(a)]*W[aa(b)])
        if s>0.02: add(a,b,0.75*s)
# ---- sheet ladder pairs (parallel, same-side lateral neighbours), top tier
ladders = [('b1','b3',58,1.00),('b3','b4',33,0.97),('b1','b2',24,0.90),('b4','b5',28,0.86)]
for s1,s2,off,conf in ladders:
    _,a,b,_,_ = strands[s1]; _,c,d,_,_ = strands[s2]
    for r in range(a,b+1):
        j = r+off
        if c<=j<=d:
            add(r,j, conf*(0.55+0.95*math.sqrt(W[aa(r)]*W[aa(j)])))
        for dj,f in ((2,0.42),(-2,0.38)):
            j2=r+off+dj
            if c<=j2<=d: add(r,j2, conf*f*math.sqrt(W[aa(r)]*W[aa(j2)]))
# ---- manual additions (heuristic) ----
man = [
 # aA / sheet (+z face) and aA-aE
 (25,12,1.25),(21,14,1.25),(25,36,1.22),(28,34,1.2),(21,38,1.2),(28,36,1.1),(24,12,1.0),(24,70,0.85),
 (21,72,0.8),(28,10,0.6),(25,38,0.8),(25,14,0.8),(24,144,1.0),(21,140,0.95),(24,140,0.8),(28,144,0.8),
 (25,144,0.7),(28,147,0.7),(21,144,0.6),(24,72,0.75),(22,14,0.5),(19,14,0.5),(22,38,0.55),(19,38,0.4),
 # aE / sheet
 (139,133,1.15),(139,135,1.0),(143,133,0.9),(143,131,0.9),(147,131,1.0),(147,129,0.9),(139,105,1.1),
 (143,105,0.85),(143,103,0.8),(140,105,0.95),(140,72,0.9),(144,103,0.95),(144,72,0.9),(144,70,0.9),
 (147,103,0.8),(140,107,0.5),(142,133,0.5),(142,135,0.5),(146,131,0.4),(147,101,0.55),(144,101,0.5),
 # aB / sheet (-z face), b2-aB loop
 (56,39,1.0),(60,13,0.75),(60,15,0.7),(64,11,1.0),(60,11,0.75),(56,15,0.6),(64,13,0.55),(67,11,0.55),
 (60,39,0.7),(60,37,0.55),(64,71,0.7),(64,69,0.6),(63,11,0.5),(59,37,0.5),(59,35,0.45),(63,35,0.4),
 (45,56,0.75),(44,56,0.6),(46,56,0.55),(45,39,0.6),(44,39,0.5),(46,60,0.45),(45,59,0.45),(45,60,0.5),
 (46,39,0.45),(45,52,0.35),(44,37,0.35),(46,37,0.35),
 # aC / sheet and aB-aC
 (89,73,1.1),(93,71,1.1),(93,104,1.0),(96,71,0.95),(96,104,0.9),(89,106,0.7),(86,73,0.75),(90,106,0.6),
 (97,104,0.85),(93,73,0.7),(96,69,0.6),(97,102,0.6),(89,71,0.6),(96,13,0.6),(93,13,0.5),(100,102,0.3),
 (89,15,0.45),(92,73,0.4),(86,106,0.5),(90,104,0.5),(97,69,0.4),
 (64,95,0.85),(64,99,0.8),(60,88,0.7),(60,95,0.65),(61,92,0.6),(60,92,0.55),(67,99,0.6),(57,88,0.5),
 (61,95,0.5),(64,96,0.55),(63,99,0.4),(57,92,0.45),(65,99,0.4),(65,98,0.35),(61,88,0.4),(56,88,0.5),
 (60,96,0.5),(67,96,0.45),
 # b4-b5 crossover region (short aD ~121-127, F118/I119) on -z face
 (123,97,0.75),(124,97,0.55),(123,104,0.6),(119,90,0.6),(119,86,0.55),(118,86,0.45),(119,106,0.6),
 (123,132,0.5),(124,130,0.5),(123,93,0.45),(119,97,0.5),(123,100,0.45),(119,132,0.45),(119,134,0.5),
 (118,90,0.4),(124,132,0.4),(120,134,0.35),(124,100,0.4),(114,106,0.35),(114,134,0.35),(108,134,0.3),
 (118,134,0.35),(123,130,0.4),(127,101,0.3),(119,94,0.3),(118,87,0.3),(108,119,0.4),(108,90,0.35),
 (108,86,0.4),(114,90,0.3),
 # active-site / loop polar cluster at C-terminal edge of the sheet
 (16,40,0.5),(18,42,0.45),(17,42,0.4),(16,75,0.3),(15,40,0.35),(40,56,0.35),(18,43,0.3),(73,107,0.5),
 (75,107,0.3),(107,135,0.5),(73,88,0.45),(15,88,0.4),(16,88,0.35),(42,88,0.3),(16,92,0.35),(40,53,0.3),
 (86,107,0.35),(109,135,0.3),(107,136,0.3),
 # bottom-edge polar / salt-bridge guesses
 (9,33,0.4),(9,68,0.35),(11,67,0.4),(31,34,0.0),(29,147,0.4),(26,144,0.35),(32,10,0.3),(68,100,0.35),
 (69,100,0.45),(68,101,0.3),(127,147,0.3),(128,147,0.35),(101,129,0.6),(129,146,0.3),(69,101,0.4),
 (10,31,0.35),(28,33,0.3),(7,31,0.25),(6,28,0.3),(6,34,0.3),(4,28,0.25),(8,67,0.25),
 # C-terminal tail: assumed b-hairpin 158-162/165-169 packing on aA/aE face (low confidence)
 (160,167,0.55),(159,168,0.4),(160,169,0.3),(158,167,0.0),(161,167,0.0),(152,160,0.35),(151,162,0.3),
 (152,162,0.3),(151,160,0.3),(149,144,0.0),(152,144,0.3),(151,144,0.3),(152,28,0.35),(151,28,0.3),
 (152,24,0.25),(160,28,0.3),(162,25,0.25),(160,24,0.25),(151,147,0.0),(152,141,0.25),(161,152,0.3),
 (166,152,0.25),(167,151,0.25),(170,160,0.3),(172,160,0.2),(170,152,0.2),(166,160,0.3),(161,170,0.25),
 (149,129,0.3),(151,129,0.3),(148,129,0.3),(152,131,0.2),
 # alternative-topology hedges (other face / shifted register), kept low
 (12,34,0.42),(14,36,0.5),(13,36,0.3),(15,38,0.3),(103,129,0.5),(105,131,0.5),(107,133,0.4),
 (104,131,0.3),(106,133,0.3),(71,103,0.3),(72,104,0.3),(73,105,0.3),(12,71,0.25),(13,70,0.25),
 (14,71,0.25),(93,70,0.3),(96,103,0.3),(89,72,0.3),(93,103,0.25),(25,13,0.3),(21,15,0.3),(64,12,0.3),
 (60,14,0.3),(139,134,0.25),(143,132,0.25),
]
for i,j,s in man:
    if s>0: add(i,j,s)
ranked = sorted(score.items(), key=lambda kv:-kv[1])
# pad if needed with generic hydrophobic pairs
if len(ranked)<N:
    extra=[]
    for i in range(1,L+1):
        for j in range(i+24,L+1):
            if (i,j) not in score and aa(i)!='G' and aa(j)!='G':
                extra.append(((i,j),0.01*W[aa(i)]*W[aa(j)]))
    extra.sort(key=lambda kv:-kv[1]); ranked += extra[:N-len(ranked)]
ranked = ranked[:N]
mx = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_2afe93_contacts.txt')
with open(out,'w') as f:
    for (i,j),s in ranked:
        f.write(f"{i} {j} {s/mx:.4f}\n")
print(L, len(score), len(ranked))
for (i,j),s in ranked[:90]:
    print(i,aa(i),j,aa(j),round(s/mx,3))
