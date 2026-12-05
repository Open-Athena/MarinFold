"""Coarse 3-layer alpha/beta/alpha (flavodoxin-like / nucleoside-deoxyribosyltransferase-like)
model for protein_2afe93, built from sequence pattern + fold memory. Scores are heuristic ranks."""
import numpy as np, math, os
seq="SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQVVLLGSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPKIIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL"
L=len(seq); N=327
aa=lambda i: seq[i-1]
KD={'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,
    'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
# side-chain reach (A) beyond CB
REACH={'G':0,'A':0.3,'S':0.8,'C':1.0,'T':1.0,'P':0.8,'V':1.2,'D':1.5,'N':1.5,'I':1.8,'L':1.8,'M':2.2,
       'E':2.2,'Q':2.2,'H':2.2,'K':2.8,'R':3.2,'F':2.6,'Y':3.0,'W':3.2}
PROP={'G':0.1,'A':0.45,'S':0.45,'T':0.55,'P':0.4,'C':0.9,'D':0.7,'N':0.7,'V':0.9,'I':1.0,'L':1.0,'M':1.0,
      'F':1.0,'Y':1.0,'W':1.0,'E':0.85,'Q':0.85,'K':0.85,'R':0.9,'H':0.85}
CA={}; DIR={}
# --- strands: order b2-b1-b3-b4-b5, all parallel, in plane z=0; face A (+z) toward aA/aE
strands={'b2':(33,40,36,0.0),'b1':(10,16,12,4.8),'b3':(68,73,69,9.6),'b4':(101,107,103,14.4),'b5':(129,135,131,19.2)}
for nm,(s,e,ref,x) in strands.items():
    for r in range(s,e+1):
        CA[r]=np.array([x,3.3*(r-ref),0.0])
        DIR[r]=np.array([0,0,1.0 if (r-ref)%2==0 else -1.0])
# --- helices: (start,end,x,z,ytop); run top->bottom (antiparallel to strands)
helices={'aA':(17,31,2.5,10.0,13.0),'aB':(53,66,5.0,-10.0,13.0),'aC':(86,99,13.5,-10.0,13.0),
         'aD':(121,128,21.5,-9.0,10.0),'aE':(137,149,15.5,10.0,12.0)}
for nm,(s,e,x,z,yt) in helices.items():
    best=None
    for ph in np.arange(0,360,5):
        m=0
        for r in range(s,e+1):
            th=math.radians(ph+100*(r-s)); d=np.array([math.cos(th),0,math.sin(th)])
            m+=KD[aa(r)]*np.dot(d,np.array([0,0,-np.sign(z)]))
        if best is None or m>best[0]: best=(m,ph)
    ph=best[1]
    for r in range(s,e+1):
        th=math.radians(ph+100*(r-s)); d=np.array([math.cos(th),0,math.sin(th)])
        CA[r]=np.array([x,yt-1.5*(r-s),z])+2.3*d; DIR[r]=d
ss={}
for nm,(s,e,*_ ) in strands.items():
    for r in range(s,e+1): ss[r]=nm
for nm,(s,e,*_ ) in helices.items():
    for r in range(s,e+1): ss[r]=nm
def cen(r): return CA[r]+DIR[r]*(1.5+REACH[aa(r)])
scores={}
res=sorted(CA)
for a in res:
    for b in res:
        if b-a<6: continue
        if aa(a)=='G' or aa(b)=='G': continue
        d=np.linalg.norm(cen(a)-cen(b))
        cb=np.linalg.norm(CA[a]+1.5*DIR[a]-CA[b]-1.5*DIR[b])
        if cb>10: continue
        s=math.exp(-((max(d-4.5,0))/2.5)**2)*PROP[aa(a)]*PROP[aa(b)]
        # burial bonus for hydrophobic pairs
        s*=1+0.08*(max(KD[aa(a)],0)+max(KD[aa(b)],0))/2
        sa,sb=ss[a],ss[b]
        if sa[0]=='b' and sb[0]=='b':
            nb={('b1','b2'),('b1','b3'),('b3','b4'),('b4','b5')}
            if (sa,sb) in nb or (sb,sa) in nb:
                if np.dot(DIR[a],DIR[b])>0 and abs(CA[a][1]-CA[b][1])<0.1: s=s*1.6+0.6
                else: s*=0.5
            else: s*=0.3
        elif sa[0]=='a' and sb[0]=='a':
            s*=0.6 if sa!=sb else 0
        if s>0.02: scores[(a,b)]=scores.get((a,b),0)+s
# --- extra heuristic pairs (lower confidence): C-terminal hairpin 158-170, loop helix 41-48 on aA side,
extra={}
for i,j,w in [(160,167,0.35),(162,165,0.0),(158,169,0.3),(161,166,0.0),(159,168,0.2),
              (151,140,0.25),(152,144,0.25),(151,147,0.2),(162,133,0.2),(160,131,0.2),
              (44,14,0.25),(45,24,0.25),(44,21,0.2),(46,38,0.2),(48,40,0.15),
              (118,105,0.2),(119,133,0.2),(123,104,0.25),(124,96,0.2),(123,99,0.2),
              (9,40,0.15),(16,73,0.15),(73,107,0.12),(107,135,0.12),(39,58,0.15),(15,57,0.15),
              (88,72,0.2),(89,104,0.2),(97,106,0.2),(26,142,0.15),(29,139,0.15),(25,146,0.12)]:
    if w<=0 or abs(i-j)<6: continue
    a,b=min(i,j),max(i,j); scores[(a,b)]=scores.get((a,b),0)+w
# fill remaining with weak generic local-window hydrophobic pairs
pairs=sorted(scores.items(),key=lambda t:-t[1])
have={p for p,_ in pairs}
if len(pairs)<N:
    fill=[]
    for a in range(1,L+1):
        for b in range(a+6,min(a+14,L)+1):
            if (a,b) in have or 'G' in (aa(a),aa(b)): continue
            fill.append(((a,b),0.01*PROP[aa(a)]*PROP[aa(b)]*(1+0.1*(KD[aa(a)]+KD[aa(b)]))))
    fill.sort(key=lambda t:-t[1]); pairs+=fill
pairs=pairs[:N]
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'protein_2afe93_contacts.txt')
with open(out,'w') as f:
    for (a,b),s in pairs: f.write(f"{a} {b} {s:.4f}\n")
print(len(pairs))
for (a,b),s in pairs[:60]: print(a,aa(a),b,aa(b),round(s,3),ss.get(a),ss.get(b))
