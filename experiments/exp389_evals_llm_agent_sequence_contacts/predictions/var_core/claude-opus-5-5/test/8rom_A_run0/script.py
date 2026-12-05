# Heuristic contact prediction for protein_fef4d8 (PAPS-reductase-like / ANH alpha-beta fold)
seq='GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRKLPDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYSCSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT'
L=len(seq); aa=lambda i: seq[i-1]
size={'G':0,'A':.4,'S':.4,'T':.55,'C':.6,'P':.5,'D':.6,'N':.6,'V':.85,'I':1,'L':1,'M':1,'F':1,'Y':.95,'W':1,'K':.8,'R':.85,'E':.75,'Q':.8,'H':.8}
sc={}
def add(i,j,w):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    w*= (0.5+0.5*min(size[aa(i)],size[aa(j)]))
    if size[aa(i)]==0 or size[aa(j)]==0: w*=0.2
    sc[(i,j)]=max(sc.get((i,j),0),w)+0.05*sc.get((i,j),0)
# strands
b1=range(47,53); b2=range(80,87); b3=range(107,114); b4=range(130,137); b5=range(159,166); b6=range(185,190)
def par(s1,s2,off,w):
    for i in s1:
        j=i+off
        if j in s2:
            add(i,j,w)
            for d in(-1,1):
                if j+d in s2: add(i,j+d,w*0.45)
par(b1,b2,34,10); par(b2,b3,27,9); par(b1,b4,84,9.5); par(b4,b5,29,8.5)
def anti(s1,s2,sm,w):
    for i in s1:
        j=sm-i
        if j in s2: add(i,j,w); add(i,j+2,w*0.3); add(i,j-2,w*0.3)
anti(b5,b6,349,5)
# buried helix faces
H={'h0':[8,11,15,18,19],'h0b':[25,29,32,33,36,40,43],'a1':[61,62,64,65,68,69,72],
   'a2':[94,97,98,101,102,105],'a3':[116,119,120,123,124,127],'a4':[171,174,175,177,178,181,182]}
S={'b1':[48,50,52,49],'b2':[81,82,83,84,85],'b3':[108,109,110,111,112],'b4':[131,132,133,134,135],'b5':[160,161,162,163],'b6':[185,186,187,188]}
def pack(hs,ss,w):
    hr=H[hs]; sr=S[ss]
    for a,i in enumerate(hr):
        for b,j in enumerate(sr):
            # match position along element roughly (helix runs antiparallel-ish to strand direction after crossover)
            fa=a/(len(hr)-1); fb=b/(len(sr)-1)
            d=abs(fa-(1-fb)) if hs in('a1','a2','a3','a4') and False else abs(fa-fb)
            add(i,j,w*(1.0-0.7*d)*(1 if aa(i) in 'LIVFMYWCA' else .6)*(1 if aa(j) in 'LIVFMYWC' else .6))
pack('a1','b1',5);pack('a1','b2',5);pack('a2','b2',4.5);pack('a2','b3',5)
pack('a3','b3',4);pack('a3','b1',4);pack('a3','b4',3.5);pack('a4','b4',4.5);pack('a4','b5',5)
pack('a4','b6',3);pack('h0b','b3',2.5);pack('h0b','b2',2)
def hh(h1,h2,w,anti=True):
    A=H[h1];B=H[h2]
    for a,i in enumerate(A):
        for b,j in enumerate(B):
            fa=a/(len(A)-1); fb=b/(len(B)-1)
            d=abs(fa-(1-fb)) if anti else abs(fa-fb)
            add(i,j,w*max(0.1,1-1.3*d))
hh('a1','a2',4.5);hh('a3','a4',4.5);hh('h0','h0b',4);hh('h0b','a2',3);hh('h0b','a3',2.5);hh('h0','a1',2);hh('a2','a3',1.5)
# local strand-loop-helix contacts and misc
for (i,j,w) in [(52,58,3),(50,61,3),(48,65,2.5),(82,94,2.5),(84,97,2.5),(109,116,2.5),(111,120,2.5),
                (133,145,1.5),(148,186,2.0),(145,186,1.5),(145,148,0),(150,175,2),(157,171,2),(157,175,2),
                (143,160,1.5),(163,171,2.5),(165,170,2),(167,174,2.5),(167,178,2),(52,136,3),(56,138,2.5),(57,139,2.5),
                (86,104,1.5),(70,79,1.5),(64,83,2),(17,37,1.5),(20,26,1.5),(71,93,2),(57,72,1),(113,123,2),(129,160,1.5)]:
    if w>0: add(i,j,w)
ranked=sorted(sc.items(),key=lambda x:-x[1])
N=384
assert len(ranked)>=N, len(ranked)
with open('protein_fef4d8_contacts.txt','w') as f:
    for (i,j),s in ranked[:N]: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:40])
