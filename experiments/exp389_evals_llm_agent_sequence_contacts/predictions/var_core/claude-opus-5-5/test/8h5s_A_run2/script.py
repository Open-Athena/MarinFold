# Contact prediction for protein_4c435d: HAD superfamily (subfamily IA-like, C1 cap) phosphatase.
# Model built by hand from memory of the HAD Rossmannoid fold + sequence periodicity.
# Scores are heuristic ranks, not probabilities.
import os
seq=("MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGEKFVPFDPAADYHTYVDGKKREDGVRSFLSSRAIEIPDGSPDDPGAAETVYGLGNRKNDMLLKLMRDDGAQVFDGSRRYLEAVTAAGLGVAVVSSSANTRDVLATTGLDRFVQQRVDGVTLREEHIAGKPAPDSFMRAAEMLGVTPDAAAVFEDALSGVAAGRAGNFAVVVGINRTGRAAQAAQLRRHGADVVVTDLAELL")
L=len(seq); N=494
aa=lambda i: seq[i-1]
size={'G':0.0,'A':0.45,'S':0.5,'T':0.6,'C':0.7,'P':0.5,'D':0.65,'N':0.65,'V':0.85,'I':1,'L':1,'M':1,'F':1,'Y':0.95,'W':1,
      'H':0.8,'K':0.8,'R':0.85,'E':0.8,'Q':0.8}
hyd=set('VILMFYWCA')
S={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    f=0.6+0.4*min(size[aa(i)],size[aa(j)])
    if aa(i)=='G' or aa(j)=='G': f=0.15
    v=s*f
    S[(i,j)]=max(S.get((i,j),0),v) + 0.05*min(S.get((i,j),0),v)
# --- core parallel sheet, order S3-S2-S1-S4-S5-S6; registers aligned on C-terminal (active-site) ends
S1=range(20,28); S2=range(147,155); S3=range(167,175); S4=range(205,214); S5=range(224,232); S6=range(249,255)
pairs=[(S1,S2,153-27),(S2,S3,173-153),(S1,S4,213-27),(S4,S5,230-211),(S5,S6,253-230)]
for A,B,off in pairs:
    for i in A:
        j=i+off
        if j in B:
            add(i,j,1.0)
            if j+2 in B: add(i,j+2,0.55)
            if j-2 in B: add(i,j-2,0.55)
# --- active site (Mg/phosphate): motif I D27,D29; motif II S153/S154; motif III K188; motif IV E212/D213
act=[(27,213,1.0),(27,188,0.8),(188,213,0.75),(153,188,0.8),(27,153,0.7),(29,213,0.6),(154,188,0.6),(29,188,0.5),(212,27,0.55),(29,153,0.45)]
for i,j,s in act: add(i,j,s)
# --- helices
def hpos(rng,keep): return [i for i in rng if aa(i) in keep]
H=dict(a1=range(35,58),hs=range(67,76),a2=range(78,96),a3=range(115,128),Ha=range(134,147),Hb=range(156,166),
       Hc=range(191,203),Hd=range(213,224),He=range(237,248),Hct=range(255,261))
core={'a1':[38,42,43,46,47,50,51,54],'hs':[68,71,74,75],'a2':[84,87,88,91,92,95],'a3':[116,119,120,121,123,124,127],
      'Ha':[138,139,141,142,145],'Hb':[157,158,161,162,165],'Hc':[194,195,198,201,202],'Hd':[215,218,219,222],
      'He':[238,241,242,244,245],'Hct':[256,259,260]}
def helpair(h1,h2,mode,c,tol,w):
    for i in core[h1]:
        for j in core[h2]:
            d=abs((i+j if mode=='anti' else j-i)-c)
            if d<=tol: add(i,j,w*(1-0.18*d))
# cap: a1 antiparallel to a2 and a3, a2 parallel to a3
helpair('a1','a2','anti',135.5,3,0.85)
helpair('a1','a3','anti',162,3,0.75)
helpair('a2','a3','par',32,3,0.7)
helpair('hs','a1','anti',121,4,0.45)
helpair('hs','a2','anti',158,5,0.4)
# core helices
helpair('Ha','Hb','par',21,3,0.55)
helpair('Hc','Hd','par',21,3,0.55)
helpair('Hd','He','par',25,3,0.55)
helpair('Ha','Hct','anti',398,4,0.35)
# --- helix-on-sheet packing (face parity uncertain, both parities given)
hs_map={'Ha':[S1,S2],'Hb':[S2,S3],'Hc':[S1,S2,S3],'Hd':[S4,S5],'He':[S5,S6],'Hct':[S4,S5,S6]}
for h,strs in hs_map.items():
    hl=list(H[h]); 
    for st in strs:
        sl=list(st)
        for i in core[h]:
            # helix runs antiparallel to the strand it follows (top->bottom); map positions linearly
            fi=(i-hl[0])/max(1,len(hl)-1)
            for j in sl:
                if aa(j) not in hyd: continue
                fj=(sl[-1]-j)/max(1,len(sl)-1)
                d=abs(fi-fj)
                if d<0.3: add(i,j,0.5*(1-d))
# --- linker/hinge residues anchoring the cap to the core
for i,j,s in [(32,26,0.4),(32,132,0.45),(31,139,0.35),(132,24,0.4),(132,149,0.4),(131,47,0.35),(38,132,0.35),
              (180,170,0.35),(185,194,0.35),(178,152,0.3),(62,51,0.35),(65,88,0.35),(110,120,0.35),(112,123,0.35),(109,92,0.3),
              (17,251,0.25),(15,253,0.2),(160,169,0.3),(140,136,0.0)]:
    add(i,j,s)
# salt bridges plausible between helix neighbours (i,i+?)-low
for i,j in [(54,81),(57,78),(44,48+40),(122,94),(125,91),(196,222),(199,219),(245,258),(136,26),(159,172)]:
    add(i,j,0.3)
# --- filler: hydrophobic pairs within same domain, weighted by sequence separation
dom=lambda i: 'cap' if 34<=i<=130 else ('tag' if i<19 else 'core')
for i in range(19,L+1):
    for j in range(i+6,L+1):
        if (i,j) in S: continue
        if aa(i) in hyd and aa(j) in hyd and aa(i)!='A' and aa(j)!='A' and dom(i)==dom(j):
            S[(i,j)]=0.12+0.05*(1/(1+abs(j-i)/30))
ranked=sorted(S.items(),key=lambda x:-x[1])
ranked=[r for r in ranked if r[1]>0][:N]
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_4c435d_contacts.txt')
with open(out,'w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked))
