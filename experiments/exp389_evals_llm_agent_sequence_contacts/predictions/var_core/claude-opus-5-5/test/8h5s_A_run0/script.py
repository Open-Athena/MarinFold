# Heuristic contact prediction for protein_4c435d (HAD superfamily, subfamily IA-like phosphatase).
# Template-from-memory of the HAD Rossmannoid core (strand order S3-S2-S1-S4-S5-S6, all parallel)
# plus a helical C1 cap inserted between motif I and motif II. Scores are heuristic ranks.
import itertools, os
seq=("MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGEKFVPFDPAADYHTYVDGKKREDGVRSFLSSRA"
     "IEIPDGSPDDPGAAETVYGLGNRKNDMLLKLMRDDGAQVFDGSRRYLEAVTAAGLGVAVVSSSANTRDVLATTGLDRFVQQRVDGVTLREEH"
     "IAGKPAPDSFMRAAEMLGVTPDAAAVFEDALSGVAAGRAGNFAVVVGINRTGRAAQAAQLRRHGADVVVTDLAELL")
L=len(seq); N=494
aa=lambda i: seq[i-1]
size={'G':0.1,'A':0.5,'S':0.55,'T':0.65,'P':0.45,'C':0.8,'D':0.75,'N':0.75}
def rf(i): return size.get(aa(i),1.0)
hyd=set('AVILMFWYC')
S={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6 or i<18: return
    s*=(rf(i)*rf(j))**0.5
    if aa(i) in hyd and aa(j) in hyd: s*=1.15
    S[(i,j)]=max(S.get((i,j),0),s)+0.05*min(S.get((i,j),0),s)

# strands: (start,end,x position in sheet); end residues aligned at the active-site edge
strands={'S3':(171,176,0),'S2':(148,153,1),'S1':(21,27,2),'S4':(207,212,3),'S5':(226,231,4),'S6':(250,254,5)}
conf={'S1':1,'S2':1,'S4':1,'S5':0.85,'S6':0.7,'S3':0.55}
for a,b in itertools.combinations(strands,2):
    sa,ea,xa=strands[a]; sb,eb,xb=strands[b]
    if abs(xa-xb)!=1: continue
    c=min(conf[a],conf[b])
    for i in range(sa,ea+1):
        for j in range(sb,eb+1):
            dz=(i-ea)-(j-eb)
            if dz==0: add(i,j,1.0*c)
            elif abs(dz)==1: add(i,j,0.35*c)   # register uncertainty
            elif abs(dz)==2: add(i,j,0.3*c)
# helices: (start,end,side,x,face residues, conf); all core helices run antiparallel to strands
helices={
 'a4':(134,146,'A',1.5,[135,138,139,142,145,146],0.7),
 'a5':(156,167,'A',0.5,[157,161,162,164,165,167],0.6),
 'a6':(192,203,'B',1.5,[194,195,197,198,201,202],0.6),
 'a7':(214,224,'B',3.5,[215,218,219,222],0.6),
 'a8':(236,247,'B',4.5,[238,239,241,242,244,245],0.45),
 'a9':(255,260,'A',3.5,[256,259,260],0.4),
}
for h,(hs,he,side,hx,face,c) in helices.items():
    for k,(ss,se,sx) in strands.items():
        if abs(hx-sx)>1.0: continue
        for r in face:
            zh=-5.0*(r-hs)/(he-hs)   # top (active-site edge, z=0) at helix N-term
            for s in range(ss,se+1):
                zs=s-se
                d=abs(zh-zs)
                if d<=1.6: add(r,s,c*conf[k]*(0.8 if abs(hx-sx)<=0.5 else 0.65)*(1-0.25*d))
# helix-helix on same side of sheet (antiparallel neighbours none; both run "down" -> parallel)
def hh(f1,f2,shift,c,anti=False,tol=1):
    for r1 in f1:
        for r2 in f2:
            v=(r1+r2) if anti else (r2-r1)
            if abs(v-shift)<=tol: add(r1,r2,c*(1-0.3*abs(v-shift)))
hh(helices['a4'][4],helices['a5'][4],22,0.4,tol=2)
hh(helices['a6'][4],helices['a7'][4],22,0.35,tol=2)
hh(helices['a7'][4],helices['a8'][4],22,0.35,tol=2)
# cap domain four-helix-like bundle
c1=[38,39,42,43,45,46,47,49,50,51,53,54]
c2=[81,84,85,87,88,91,92,95]
c3=[109,110,112,116,119,120,121,123,124]
hh(c1,c2,133,0.55,anti=True,tol=2)
hh(c2,c3,203,0.5,anti=True,tol=2)
hh(c1,c3,72,0.4,tol=2)
# loop 59-77 aromatics packing onto cap helices
for r in [62,63,65,71,74,75]:
    for t in [43,46,47,50,51,84,87,88]:
        if abs(r-t)>=8: add(r,t,0.25)
# active site (Mg / phosphoryl site): motif I D27,D29; motif II S153,S154; motif III K188; motif IV E212,D213
act=[(27,188,0.95),(27,213,0.95),(29,213,0.85),(27,153,0.9),(153,188,0.85),(27,212,0.6),(29,212,0.6),
     (188,213,0.6),(154,188,0.5),(27,154,0.5),(29,188,0.4),(153,213,0.5),(25,211,0.7),(33,153,0.3),(34,188,0.3)]
for i,j,s in act: add(i,j,s*1.3)
# cap-core hinge: end of motif I loop (L32,T33) and alpha1 start near motif II/IV
for i,j,s in [(32,157,0.3),(32,215,0.3),(38,215,0.25),(31,211,0.3),(31,152,0.3)]: add(i,j,s)
# filler: hydrophobic pairs within buried segments, weak
core=[i for i in range(19,L+1) if aa(i) in 'VILMFWY']
for i,j in itertools.combinations(core,2):
    if j-i>=6 and (i,j) not in S: add(i,j,0.08)
ranked=sorted(S.items(),key=lambda kv:-kv[1])[:N]
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_4c435d_contacts.txt')
with open(out,'w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked))
