# Heuristic contact prediction for protein_fef4d8 (ANH / PAPS-reductase-like fold, from sequence + fold memory)
import os
S='GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRKLPDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYSCSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT'
L=len(S); N=384
aa=lambda i:S[i-1]
w={'F':1.0,'W':1.0,'Y':0.9,'L':1.0,'I':1.0,'M':0.9,'V':0.85,'C':0.7,'K':0.5,'R':0.55,'E':0.45,'Q':0.45,'H':0.55,
   'D':0.3,'N':0.3,'T':0.35,'S':0.25,'A':0.4,'P':0.25,'G':0.02}
hyd=set('FWYLIMVC')
sc={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    f=w[aa(i)]*w[aa(j)]
    if aa(i) in hyd and aa(j) in hyd: f*=1.3
    if (aa(i) in 'KR' and aa(j) in 'DE') or (aa(i) in 'DE' and aa(j) in 'KR'): f*=1.6
    v=s*(0.35+f)
    sc[(i,j)]=max(sc.get((i,j),0),v)+0.15*min(sc.get((i,j),0),v)

# parallel strand pairings (start_a, start_b, length), register guesses; ANH order b3-b2-b1-b4-b5
pairs=[((47,79,7),3.0),((47,130,7),2.8),((79,106,7),2.4),((130,158,7),2.3)]
for (a,b,n),s in pairs:
    for k in range(n):
        add(a+k,b+k,s)
        add(a+k,b+k+1,0.55*s); add(a+k+1,b+k,0.55*s)
        add(a+k,b+k+2,0.35*s); add(a+k+2,b+k,0.35*s)
# next-nearest strands (b2-b4 through b1, b1-b5) weak
for k in range(6):
    add(80+k,131+k,0.5)
    add(48+k,159+k,0.45); add(81+k,108+k,0.3)

# helix-on-sheet packing: helix residues on hydrophobic face vs strand residues (antiparallel mapping)
def helix_sheet(h0,h1,strands,s,direction=-1):
    for h in range(h0,h1+1):
        k=h-h0
        for (st0,st1) in strands:
            n=st1-st0
            pos = st1-0.45*k if direction<0 else st0+0.45*k
            for t in range(st0,st1+1):
                d=abs(t-pos)
                if d<=1.6: add(h,t,s*(1-d/2.2))
# aA (57-72) after b1: runs from top (C-term of b1/b2) down
helix_sheet(57,72,[(47,52),(79,85)],1.6)
# aB (92-106) between b2 and b3: packs on b2/b3
helix_sheet(92,106,[(80,86),(107,112)],1.4)
# aC (115-128) crosses from b3 to b4 -> packs over b1/b4 other face
helix_sheet(115,128,[(47,52),(130,135)],1.2)
# C-terminal helix (168-182) after b5: packs on b4/b5
helix_sheet(168,182,[(130,135),(159,164)],1.4)
# N-terminal helices pack on b4/b5/b1 face
helix_sheet(26,45,[(130,135),(159,164)],0.8,direction=1)

# helix-helix packing (i,i+3/4 faces): list helices, pair hydrophobic face residues
H={'h0':(7,20),'h1':(25,45),'aA':(57,72),'aB':(92,106),'aC':(115,127),'aE':(168,183)}
def hh(a,b,s,anti=True):
    a0,a1=H[a]; b0,b1=H[b]
    na=a1-a0; nb=b1-b0
    for i in range(a0,a1+1):
        if aa(i) not in hyd and aa(i) not in 'AKR': continue
        fr=(i-a0)/na
        c = b1-fr*nb if anti else b0+fr*nb
        for j in range(b0,b1+1):
            if aa(j) not in hyd and aa(j) not in 'AKRE': continue
            d=abs(j-c)
            if d<=3: add(i,j,s*(1-d/4))
hh('aA','aB',0.9,anti=False)   # adjacent helices on the same face
hh('h0','h1',1.0)
hh('h1','aE',0.9)
hh('h1','aC',0.6)
hh('aC','aE',0.5,anti=False)
hh('h0','aE',0.5)
# lid/C-term motifs: Cys cluster (C145,C148 and C186) and ATP-site P-loop
for i,j,s in [(145,186,1.2),(148,186,1.2),(49,186,0.6),(58,186,0.5),(52,162,0.8),(56,140,0.9),(57,139,0.8),
              (84,110,0.8),(56,111,0.6),(171,189,0.9),(175,185,0.9),(178,188,0.8),(182,187,0.7),(161,185,0.9),(163,187,0.9),
              (150,160,0.7),(147,157,0.6),(143,160,0.6),(150,169,0.6),(157,175,0.6)]:
    add(i,j,s)
# C-terminal tail 184-191 (YCILY) treated as extra edge strand beside b5
for k in range(6):
    add(159+k,184+k,0.9)

# generic hydrophobic-burial background
core=[i for i in range(1,L+1) if aa(i) in hyd]
for i in core:
    for j in core:
        if j-i>=24: add(i,j,0.12)
ranked=sorted(sc.items(),key=lambda x:-x[1])[:N]
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_fef4d8_contacts.txt')
with open(out,'w') as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v:.3f}\n")
print(len(ranked)); print(ranked[:40])
