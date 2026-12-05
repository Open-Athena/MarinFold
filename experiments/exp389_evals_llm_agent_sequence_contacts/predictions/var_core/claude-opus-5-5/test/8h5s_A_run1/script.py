# Heuristic contact prediction for protein_4c435d (HAD-superfamily phosphatase, C1 cap)
# Built from an assumed SS/topology (memory of the HAD Rossmannoid fold) + sequence periodicity.
import os
seq=('MGSSHHHHHHSQASLGLPEKVRACLFDLDGVLTDTASLHTKAWKAMFDAYLAERAERTGEKFVPFDPAADYHTYVDGKKREDGVRSFLSSRAIEIPDGSPDDPGAAETVYGLGNRKNDMLLKLMRDDGAQVFDGSRRYLEAVTAAGLGVAVVSSSANTRDVLATTGLDRFVQQRVDGVTLREEHIAGKPAPDSFMRAAEMLGVTPDAAAVFEDALSGVAAGRAGNFAVVVGINRTGRAAQAAQLRRHGADVVVTDLAELL')
L=len(seq); N=494
aa=lambda i: seq[i-1]
prop={'F':1.0,'W':1.0,'Y':0.9,'L':1.0,'I':1.0,'M':0.95,'V':0.9,'C':0.8,'K':0.6,'R':0.65,'E':0.55,'Q':0.55,'H':0.6,'D':0.45,'N':0.45,'T':0.45,'S':0.35,'A':0.5,'P':0.4,'G':0.05}
S={}
def add(i,j,w):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc=w*(prop[aa(i)]*prop[aa(j)])**0.5
    S[(i,j)]=max(S.get((i,j),0),sc)+0.05*min(S.get((i,j),0),sc)

# --- strands (central parallel sheet, order S6-S5-S4-S1-S2-S3) ---
S1=range(21,28); S2=range(148,154); S3=range(170,176); S4=range(206,213); S5=range(225,232); S6=range(249,255)
pairs=[(S1,S2,126,3.0),(S1,S4,185,3.0),(S4,S5,19,2.8),(S5,S6,23,2.4),(S2,S3,22,1.8)]
for A,B,off,w in pairs:
    for i in A:
        j=i+off
        if j in B:
            add(i,j,w)
            for d in (-1,1): 
                if j+d in B: add(i,j+d,w*0.45)
            if j+2 in B: add(i,j+2,w*0.3)
# --- active site (Mg / phosphoryl site): motif I D27,D29, motif II S153/S154, motif III K188, motif IV E212/D213
act=[27,29,154,188,212,213,31]
for a in act:
    for b in act: 
        if a<b: add(a,b,2.6 if a!=31 and b!=31 else 1.2)
# --- helices and their buried faces ---
H={'a1':[39,40,43,46,47,50,51,54],'a2':[62,63,65,68,71,72,75],'a3':[84,87,88,91,92,95],
   'a4a':[105,108,109,112],'a4b':[116,119,120,123,124,127],'a5':[135,138,139,142,145,146],
   'a6':[158,161,162,165],'a7':[194,195,197,198,201],'a8':[215,218,219,222],
   'a9':[237,238,241,244,245],'a10':[256,259,260]}
def hh(A,B,a0,b0,anti,w):
    for i in H[A]:
        j0=b0-(i-a0) if anti else b0+(i-a0)
        for j in H[B]:
            d=abs(j-j0)
            if d<=4: add(i,j,w*(1.0 if d<=1 else 0.65 if d<=2 else 0.4))
# cap bundle
hh('a1','a4b',47,121,True,1.6)
hh('a1','a3',47,89,True,1.3)
hh('a3','a4b',89,121,False,1.1)
hh('a2','a1',68,44,True,0.9)
hh('a2','a3',68,88,True,0.8)
hh('a4a','a4b',108,122,True,0.7)
# core helices: side A (a5,a6) and side B (a7,a8,a9)
hh('a5','a6',140,161,True,1.3)
hh('a7','a8',197,218,True,1.3)
hh('a8','a9',218,241,True,1.1)
hh('a9','a10',241,258,True,0.8)
hh('a7','a9',197,241,False,0.6)
# helix over strands: helix N-term sits above strand C-term
def hs(Hn,strands,w):
    hl=H[Hn]; h0,h1=min(hl),max(hl)
    for st in strands:
        s0,s1=min(st),max(st)
        for i in hl:
            f=(i-h0)/max(1,h1-h0)
            jt=s1-f*(s1-s0)
            for j in st:
                d=abs(j-jt)
                if d<=2.5 and prop[aa(j)]>=0.5: add(i,j,w*(1.0 if d<=1.2 else 0.6))
hs('a5',[S1,S2],1.5)
hs('a6',[S2,S3],1.4)
hs('a7',[S1,S4],1.3)
hs('a8',[S4,S5],1.4)
hs('a9',[S5,S6],1.3)
hs('a10',[S6],0.8)
hs('a1',[S1],0.6)
# linker 129-133 and flap 28-35 packing
for i in (131,132):
    for j in (25,138,139,142,24,26,149): add(i,j,0.9)
for i in (32,33,35,38):
    for j in (116,120,119,123,47,43,154,188): add(i,j,0.7)
# cap closing over active site
for i in (43,47,50,40):
    for j in (29,31,32): add(i,j,0.6)
# polar/salt bridge guesses between adjacent helices / surface
for i,j,w in [(44,118,0.9),(41,122,0.8),(53,85,0.8),(54,94,0.8),(57,91,0.6),(136,160,0.8),(140,159,0.7),
              (196,222,0.8),(199,237,0.7),(222,240,0.6),(245,258,0.6),(22,206,1.0),(22,149,0.8),
              (169,153,0.6),(174,188,0.8),(176,188,0.8),(181,199,0.5),(183,212,0.5),(160,174,0.6)]:
    add(i,j,w)
# generic fallback: hydrophobic pairs at long range with burial weighting (very low)
hyd='FWYLIMVC'
core=set(list(S1)+list(S2)+list(S3)+list(S4)+list(S5)+list(S6))
for i in range(15,L+1):
    for j in range(i+6,L+1):
        if aa(i) in hyd and aa(j) in hyd and (i,j) not in S:
            w=0.15+(0.1 if (i in core or j in core) else 0)
            S[(i,j)]=w*0.5
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
os.makedirs(os.path.dirname(os.path.abspath(__file__)),exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_4c435d_contacts.txt'),'w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:60])
