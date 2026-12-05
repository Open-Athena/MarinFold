import math
s='GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA'
L=len(s); N=291
# helices (predicted from sequence; YqeY/GatB-tail-like all-alpha fold)
H={'H1':(7,29),'H2':(31,48),'H3':(54,76),'H4':(78,96),'H5':(100,116),'H6':(121,132),'H7':(139,152)}
# buried core positions from heptad periodicity
core={9,10,13,17,19,20,21,23,27,29, 32,35,36,39,43,44,47,48,50, 55,56,59,62,63,66,70,73, 81,84,85,88,89,91,92,95,96, 100,105,108,109,112,113, 121,124,127,128,130,131,135, 141,144,147,148,151,152}
hyd=dict(zip('FWYLIMVCAKREQHDNSTGP',[1,1,.9,1,1,.95,.9,.8,.45,.5,.55,.45,.45,.5,.3,.3,.3,.35,.05,.1]))
def bur(i):
    a=s[i-1]; b=hyd[a]
    return b*(1.0 if i in core else 0.35)
# helix pair geometry: ('anti',C) => i+j~C ; ('par',d) => j-i~d ; weight
pairs=[('H1','H2','anti',63,1.0),('H2','H3','anti',102.5,1.0),('H3','H4','anti',154,1.0),
       ('H4','H5','anti',197,0.9),('H5','H6','anti',236.5,0.7),('H6','H7','anti',272,0.75),
       ('H1','H3','par',39.5,0.6),('H2','H4','par',52,0.5),('H3','H5','par',43,0.45),
       ('H1','H4','anti',115,0.35),('H4','H6','par',36,0.3),('H5','H7','par',36,0.3),('H1','H5','anti',118,0.25)]
sc={}
def inh(i,h): return H[h][0]-1<=i<=H[h][1]+1
for a,b,t,c,w in pairs:
    for i in range(H[a][0]-1,H[a][1]+2):
        for j in range(H[b][0]-1,H[b][1]+2):
            if j-i<6: continue
            dev=(i+j-c) if t=='anti' else (j-i-c)
            g=math.exp(-dev**2/(2*1.6**2))
            v=w*g*bur(i)*bur(j)
            # salt bridge bonus
            if {s[i-1],s[j-1]} in ({'K','E'},{'K','D'},{'R','E'},{'R','D'}): v+=0.15*w*g
            sc[(i,j)]=max(sc.get((i,j),0),v)
out=sorted(sc.items(),key=lambda x:-x[1])
# limit per-residue multiplicity in ranking to diversify
cnt={}; res=[]; rest=[]
for (i,j),v in out:
    if cnt.get(i,0)<5 and cnt.get(j,0)<5:
        res.append((i,j,v)); cnt[i]=cnt.get(i,0)+1; cnt[j]=cnt.get(j,0)+1
    else: rest.append((i,j,v*0.5))
res+=sorted(rest,key=lambda x:-x[2])
res=res[:N]
with open('protein_21209f/protein_21209f_contacts.txt','w') as f:
    for i,j,v in res: f.write(f"{i} {j} {v:.4f}\n")
print(len(res))
for i,j,v in res[:40]: print(i,s[i-1],j,s[j-1],round(v,3))
