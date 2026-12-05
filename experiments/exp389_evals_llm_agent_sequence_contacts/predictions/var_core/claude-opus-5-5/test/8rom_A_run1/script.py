# Heuristic contact prediction for protein_fef4d8 (FAD-synthetase / PAPS-reductase-like
# ATP-pyrophosphatase (adenine nucleotide alpha hydrolase) fold, 5-stranded parallel sheet 3-2-1-4-5).
seq='GSHMPNAVEQASEAVYKLAESGSSLGKKVAGALQTIETSLAQYSLTQLCVGFNGGKDCTALLHLFHAAVQRKLPDVPNPLQILYIRSISPFPELEQFLQDTIKRYNLQMLEAEGSMKQALGELQARHPQLEAVLMGTRRTDPYSCSLCPFSPTDPGWPAFMRINPLLDWTYRDIWDFLRQLFVPYCILYDRGYTSLGSRENT'
L=len(seq); N=384
def aa(i): return seq[i-1]
size={'G':0.05,'A':0.5,'S':0.45,'T':0.55,'C':0.8,'P':0.4,'D':0.6,'N':0.6}
def w(i): return size.get(aa(i),1.0)
hyd=set('AVILMFWYC')
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s*=(w(i)*w(j))**0.5
    if aa(i) in hyd and aa(j) in hyd: s*=1.15
    S[(i,j)]=max(S.get((i,j),0),s)
# strands
b1=range(47,53); b2=range(80,87); b3=range(107,113); b4=range(129,136); b5=range(158,164)
def par(A,off,base):
    for i in A:
        add(i,i+off,base)
        add(i,i+off+2,base*0.55); add(i,i+off-2,base*0.55)
        add(i,i+off+1,base*0.35); add(i,i+off-1,base*0.35)
par(b1,33,1.0)   # b1-b2
par(b1,83,0.95)  # b1-b4
par(b2,27,0.8)   # b2-b3
par(range(129,136),29,0.7); par(range(129,136),28,0.55)  # b4-b5 (register uncertain)
# helix buried faces (manual from i,i+3,i+4,i+7 periodicity)
aA=[58,61,62,64,65,68,69,72]; aB=[94,97,98,101,102,105]; aC=[116,119,120,123,124,127]
aE=[171,174,175,178,181,182]; a0b=[29,33,36,37,40,43,44]; a0a=[8,11,12,15,16,18,19]
cterm=[185,187,188,189,193,196]
def helix_on_strands(H,hs,he,strands,base):
    # helix runs antiparallel to strands it follows: N-term of helix near strand C-term
    for h in H:
        f=(h-hs)/(he-hs)
        for st in strands:
            a,b=st[0],st[-1]
            pos=b-f*(b-a)
            for k in st:
                d=abs(k-pos)
                if d<=1.5: add(h,k,base*(1-0.3*d))
helix_on_strands(aA,57,72,[list(b1),list(b2)],0.6)
helix_on_strands(aB,92,106,[list(b2),list(b3)],0.55)
helix_on_strands(aC,115,127,[list(b1),list(b4)],0.45)
helix_on_strands(aE,170,182,[list(b5),list(b4)],0.5)
helix_on_strands(a0b,25,45,[list(b4),list(b5)],0.35)
def hh(H1,s1,e1,H2,s2,e2,anti,base):
    for a in H1:
        fa=(a-s1)/(e1-s1)
        for b in H2:
            fb=(b-s2)/(e2-s2)
            if anti: fb=1-fb
            d=abs(fa-fb)*15
            if d<=4: add(a,b,base*(1-d/5))
hh(a0a,7,20,a0b,25,45,True,0.75)   # N-terminal helical hairpin
hh(aA,57,72,aB,92,106,False,0.45)
hh(aA,57,72,aE,170,182,False,0.4)
hh(aC,115,127,a0b,25,45,True,0.35)
hh(aE,170,182,cterm,183,196,True,0.4)
# loops: P-loop / active-site proximity
for a,b,s in [(52,135,0.6),(53,137,0.4),(56,139,0.45),(57,138,0.4),(57,86,0.35),(145,186,0.3),(148,186,0.3),
              (138,162,0.35),(139,169,0.3),(164,169,0.0),(84,110,0.5),(86,112,0.4),(165,175,0.4),(166,178,0.4),
              (169,174,0.0),(160,182,0.4),(163,178,0.4),(150,160,0.3),(143,189,0.3),(130,43,0.3)]:
    if s>0: add(a,b,s)
# fallback filler: hydrophobic pairs ranked by combined hydrophobicity, separation 24-80
kd={'I':4.5,'V':4.2,'L':3.8,'F':2.8,'C':2.5,'M':1.9,'A':1.8,'W':-0.9,'Y':-1.3}
for i in range(7,L+1):
    for j in range(i+24,min(L,i+90)+1):
        if (i,j) not in S and aa(i) in kd and aa(j) in kd:
            S[(i,j)]=0.02*(kd[aa(i)]+kd[aa(j)])/9
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
with open('protein_fef4d8_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:40])
