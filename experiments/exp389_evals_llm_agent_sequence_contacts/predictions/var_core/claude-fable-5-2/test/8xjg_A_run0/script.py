#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_21209f (YqeY / GatB-C-terminal-like, all-alpha).
Coarse 3D model: ideal helices placed in an up-down 4-helix bundle (N-domain, H1-H4) and a
3-helix bundle (C-domain, H5-H7); helix rotation set by hydrophobic moment towards the bundle axis;
pairs ranked by side-chain pseudo-centroid distance x residue size x confidence in the helix pairing.
Scores are heuristic ranks, not probabilities."""
import math, itertools, os
seq = "GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA"
L = len(seq); N = 291
hyd = dict(A=0.5,R=-1.0,N=-1.2,D=-1.5,C=1.0,Q=-0.8,E=-1.2,G=-0.2,H=-0.3,I=1.8,L=1.8,K=-1.2,M=1.4,F=1.8,P=-0.5,S=-0.4,T=-0.2,W=1.2,Y=0.8,V=1.5)
rad = dict(G=2.3,A=3.3,S=3.5,T=3.8,C=3.8,P=3.5,V=4.0,D=4.2,N=4.2,I=4.6,L=4.8,M=5.0,E=5.0,Q=5.0,K=5.6,R=5.8,F=5.3,Y=5.6,W=5.6,H=5.0)
size = dict(G=0.0,A=0.45,S=0.45,T=0.55,C=0.8,P=0.5,V=0.85,D=0.6,N=0.6,I=1.0,L=1.0,M=1.0,E=0.8,Q=0.8,K=0.8,R=0.85,F=1.1,Y=1.1,W=1.1,H=0.9)
TW = math.radians(102.86)   # effective twist per residue in a left-handed supercoiled bundle
RISE = 1.5

# helix: name, start, end, axis (x,y), direction, z of start residue, bundle centre
D = 9.8
def tri(k, r=5.8): a = math.radians(90+120*k); return (40+r*math.cos(a), r*math.sin(a))
def build(zs34=0.0):
    H = [
     ("H1",  7, 28, (0,0),  +1, -3.0, (D/2,D/2)),
     ("H2", 31, 43, (D,0),  -1, 28.5, (D/2,D/2)),
     ("H3", 53, 76, (D,D),  +1, 0.0+zs34, (D/2,D/2)),
     ("H4", 78, 96, (0,D),  -1, 34.5+zs34, (D/2,D/2)),
     ("H5",100,116, tri(0), +1, 0.0, (40,0)),
     ("H6",121,131, tri(1), -1, 22.0, (40,0)),
     ("H7",138,152, tri(2), +1, 3.0, (40,0)),
    ]
    pos = {}; hel = {}
    for name,s,e,(ax,ay),d,z0,(cx,cy) in H:
        tgt = math.atan2(cy-ay, cx-ax)
        # choose phase maximising hydrophobic moment towards bundle centre
        best = None
        for ph in range(0,360,5):
            p = math.radians(ph); m = 0
            for r in range(s,e+1):
                ang = p + d*TW*(r-s)
                m += hyd[seq[r-1]]*math.cos(ang-tgt)
            if best is None or m > best[0]: best = (m,p)
        p = best[1]
        for r in range(s,e+1):
            ang = p + d*TW*(r-s); R = rad[seq[r-1]]
            pos[r] = (ax+R*math.cos(ang), ay+R*math.sin(ang), z0 + d*RISE*(r-s) - d*0.6)
            hel[r] = name
    return pos, hel
def dist(a,b): return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def burial(pos, hel):
    t = 0
    for i,j in itertools.combinations(sorted(pos),2):
        if hel[i]==hel[j] or hel[i][1] in "567" or hel[j][1] in "567": continue
        if hyd[seq[i-1]]>0.7 and hyd[seq[j-1]]>0.7 and dist(pos[i],pos[j])<6.5: t += 1
    return t
# z register of the H3/H4 hairpin relative to the H1/H2 hairpin: pick the best hydrophobic match
zs = max([x*0.75 for x in range(-8,9)], key=lambda z: burial(*build(z)) - 0.05*abs(z))
pos, hel = build(zs)

# confidence in each helix-helix pairing
W = {("H1","H2"):1.0,("H3","H4"):1.0,("H2","H3"):0.65,("H1","H4"):0.7,("H1","H3"):0.5,("H2","H4"):0.5,
     ("H5","H6"):0.95,("H6","H7"):0.9,("H5","H7"):1.0}
sc = {}
for i,j in itertools.combinations(sorted(pos),2):
    if j-i < 6 or hel[i]==hel[j]: continue
    w = W.get((hel[i],hel[j]))
    if w is None: continue
    a,b = seq[i-1],seq[j-1]
    d = dist(pos[i],pos[j])
    s = w*size[a]*size[b]*math.exp(-(d/6.0)**2)
    # mild bonus for hydrophobic-hydrophobic and opposite-charge pairs
    if hyd[a]>0.7 and hyd[b]>0.7: s *= 1.3
    if (a in "KR" and b in "DE") or (a in "DE" and b in "KR"): s *= 1.15
    if (a in "KR" and b in "KR") or (a in "DE" and b in "DE"): s *= 0.5
    sc[(i,j)] = s
mx = max(sc.values())
for k in sc: sc[k] = 0.95*sc[k]/mx
# hand-placed lower-confidence pairs: loop 44-52 capping the bundle, helix N-caps, domain interface
extra = {(48,56):0.30,(44,55):0.28,(48,55):0.26,(10,48):0.25,(13,48):0.22,(9,50):0.22,(44,56):0.2,
         (10,50):0.2,(48,95):0.2,(50,96):0.18,(40,48):0.15,(39,48):0.18,(43,50):0.14,
         (95,101):0.2,(92,105):0.15,(96,105):0.15,(96,109):0.13,(92,108):0.12,(95,108):0.12,
         (131,141):0.25,(124,135):0.15,(128,135):0.22,(135,141):0.2,(113,121):0.2,(109,121):0.12,
         (9,96):0.2,(21,29):0.1,(29,36):0.2,(29,35):0.15,(100,135):0.12,(131,138):0.12,(127,135):0.12}
# hairpin-consensus pairs (register fixed by the tight turns 29/30, 77, 117-120, 132-137; H6/H7 Gly faces
# 125/129 vs 142/146) and the alternative H2-H3 register (i+j ~ 95), blended in by max()
hand = {(70,84):0.60,(66,85):0.36,(73,84):0.33,(69,85):0.25,(70,81):0.30,(63,91):0.33,(66,89):0.25,(59,92):0.3,
        (20,39):0.36,(23,36):0.36,(24,36):0.31,(21,39):0.30,(17,39):0.24,(17,43):0.2,(24,35):0.2,(21,36):0.22,
        (27,34):0.2,(13,43):0.17,(20,36):0.2,
        (39,56):0.27,(36,59):0.30,(32,63):0.27,(39,55):0.2,(35,59):0.17,(36,63):0.24,(43,55):0.15,(32,66):0.18,
        (108,144):0.33,(112,148):0.31,(116,152):0.27,(105,128):0.31,(109,145):0.24,(108,128):0.24,
        (124,145):0.3,(127,141):0.24,(121,149):0.22,(124,144):0.2,(105,144):0.2,(108,131):0.22}
extra.update({k:max(v,extra.get(k,0)) for k,v in hand.items()})
for k,v in extra.items(): sc[k] = max(sc.get(k,0), v)
rank = sorted(sc.items(), key=lambda kv: -kv[1])[:N]
assert len(rank)==N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_21209f_contacts.txt")
with open(out,"w") as f:
    for (i,j),s in rank: f.write(f"{i} {j} {s:.4f}\n")
if __name__=="__main__":
    print("L",L,"zshift",zs,"npairs",len(sc))
    for (i,j),s in rank[:90]: print(i,seq[i-1],j,seq[j-1],hel.get(i,'-'),hel.get(j,'-'),round(s,3))
