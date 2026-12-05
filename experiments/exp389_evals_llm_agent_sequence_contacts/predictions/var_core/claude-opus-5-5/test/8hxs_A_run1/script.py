# Coarse Ig V-domain sandwich model -> ranked side-chain contacts (heuristic scores)
import math
seq="QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE"
L=len(seq); N=190
S=4.8; R=3.3
# strand: (start,end, sheet z, lateral x, height fn, inward set)
strands={
 "A'":(1,6,-5,2.5,lambda i:1-i,{3,5}),
 "B":(10,18,5,0.5,lambda i:i-15,{11,13,15,17}),
 "E":(60,68,5,-0.5,lambda i:63-i,{61,63,65,67}),
 "D":(50,57,5,-1.5,lambda i:i-56,{52,54,56}),
 "G":(89,100,-5,1.5,lambda i:94-i,{92,94,96,98,100}),
 "F":(75,84,-5,0.5,lambda i:i-80,{76,78,80,82,84}),
 "C":(22,28,-5,-0.5,lambda i:25-i,{23,25,27}),
 "C'":(34,41,-5,-1.5,lambda i:i-37,{35,37,39,41}),
}
pos={}
tw=math.radians(-20)
for k,(a,b,z,x,hf,inw) in strands.items():
    for i in range(a,b+1):
        X,Y=x*S,hf(i)*R
        if z<0: X,Y=X*math.cos(tw)-Y*math.sin(tw),X*math.sin(tw)+Y*math.cos(tw)
        inward=i in inw
        zc=(z-3*math.copysign(1,z)) if inward else (z+3*math.copysign(1,z))
        pos[i]=(X,Y,zc,inward,z)
pos[70]=(0.0,-6*R,1.0,True,5)  # F70 caps bottom of core (VL L78-like)
size={'G':0.0,'A':0.45,'S':0.5,'T':0.6,'C':0.8,'P':0.5,'N':0.75,'D':0.8,'H':0.95,
      'W':1.15,'F':1.15,'Y':1.1,'L':1.1,'I':1.1,'M':1.05,'V':1.0}
def sz(c): return size.get(c,0.95)
sc={}
for i in pos:
    for j in pos:
        if j-i<6: continue
        pi,pj=pos[i],pos[j]
        if pi[3]!=pj[3]: continue
        if not pi[3] and pi[4]!=pj[4]: continue
        d=math.dist(pi[:3],pj[:3])
        p=1/(1+math.exp((d-6.5)/0.9))
        if not pi[3]: p*=0.6   # solvent-face cross-strand pairs
        s=p*sz(seq[i-1])*sz(seq[j-1])
        if s>0.02: sc[(i,j)]=s
manual={(15,80):3.0,(25,80):1.6,(15,25):1.5,(25,63):1.3,(53,74):1.0,(27,74):0.7,
        (27,35):0.6,(25,37):1.2,(13,78):1.1,(70,11):0.6,(70,67):0.7,(70,78):0.5,(70,76):0.4,
        (5,98):0.6,(3,96):0.5,(26,36):0.6,(26,79):0.6,(79,90):0.5,(81,88):0.35,(24,81):0.4,
        (17,25):0.7,(23,82):0.6,(18,23):0.3,(37,54):0.6,(39,54):0.4,(65,25):0.8,(65,27):0.6,
        (84,90):0.35,(82,92):0.4,(10,99):0.25,(4,97):0.25,(6,99):0.2,(73,10):0.2,(86,95):0.2}
for (i,j),v in manual.items():
    i,j=min(i,j),max(i,j)
    sc[(i,j)]=max(sc.get((i,j),0),0)+v
pairs=sorted(sc.items(),key=lambda t:-t[1])
pairs=[(p,s) for p,s in pairs if p[1]-p[0]>=6 and seq[p[0]-1]!='G' and seq[p[1]-1]!='G']
# filler: sequence-distant hydrophobic pairs not yet listed, low score
have={p for p,_ in pairs}
hyd=set("VILMFWYC")
extra=[]
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if (i,j) in have: continue
        if seq[i-1] in hyd and seq[j-1] in hyd and i in pos and j in pos and pos[i][3] and pos[j][3]:
            extra.append(((i,j),0.01/(1+math.dist(pos[i][:3],pos[j][:3]))))
extra.sort(key=lambda t:-t[1])
pairs+=extra
pairs=pairs[:N]
with open("protein_b7fb7f_contacts.txt","w") as f:
    for (i,j),s in pairs: f.write(f"{i} {j} {s:.3f}\n")
print(len(pairs))
