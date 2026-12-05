import math
seq="SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTGKSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA"
L=len(seq); N=220
# 2/2 (truncated) hemoglobin, group I (trHbN-like) fold
helix={'A':(1,6),'B':(9,25),'C':(27,34),'E':(36,51),'F':(58,70),'G':(72,90),'H':(96,114)}
kd={'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
prop={**{c:1.0 for c in 'FWYLIMV'},'C':0.8,'A':0.45,'G':0.05,'P':0.2,'S':0.3,'T':0.3,
      **{c:0.4 for c in 'KREQH'},'D':0.3,'N':0.3}
def res(i): return seq[i-1]
# burial factor from helical hydrophobic moment of each helix
bur={i:0.6 for i in range(1,L+1)}
for h,(a,b) in helix.items():
    mx=sum(kd[res(i)]*math.cos(math.radians(100*i)) for i in range(a,b+1))
    my=sum(kd[res(i)]*math.sin(math.radians(100*i)) for i in range(a,b+1))
    ph=math.atan2(my,mx)
    for i in range(a,b+1):
        bur[i]=0.35+0.65*(0.5+0.5*math.cos(math.radians(100*i)-ph))
# helix pair packing: (h1,h2,mode,const,weight,sigma)
pairs=[('G','H','anti',191,1.0,3.0),('B','E','anti',61,0.9,3.0),('B','G','anti',101,0.75,3.5),
       ('E','F','anti',109,0.6,3.5),('F','H','anti',170,0.5,3.5),('E','H','anti',150,0.4,4.0),
       ('A','H','anti',116,0.3,4.0),('C','E','anti',75,0.35,3.0),('B','C','anti',53,0.3,3.0)]
S={}
def add(i,j,s):
    if i>j: i,j=j,i
    if j-i<6: return
    S[(i,j)]=max(S.get((i,j),0),s)
for h1,h2,mode,c,w,sg in pairs:
    a1,b1=helix[h1];a2,b2=helix[h2]
    for i in range(a1,b1+1):
        for j in range(a2,b2+1):
            d=(i+j-c) if mode=='anti' else (j-i-c)
            s=w*math.exp(-d*d/(2*sg*sg))*prop[res(i)]*prop[res(j)]*bur[i]*bur[j]
            add(i,j,s)
# manual pairs from globin heme-pocket knowledge (B10=F20, CD1=Y33, E7=V41, E11=V45, F8=H68)
manual={(20,45):1.2,(20,41):1.1,(16,42):1.1,(20,33):1.0,(33,41):0.9,(33,45):0.8,(19,42):0.9,
        (89,102):1.1,(86,105):1.1,(82,109):1.05,(85,106):1.0,(79,113):0.9,(85,109):0.9,(82,105):0.9,
        (15,45):0.85,(12,49):0.8,(16,45):0.8,(20,81):0.8,(24,78):0.75,(16,85):0.75,(12,89):0.6,(19,82):0.7,
        (48,59):0.75,(49,59):0.6,(45,64):0.55,(64,105):0.6,(68,102):0.5,(64,102):0.5,(59,105):0.45,
        (45,81):0.5,(49,78):0.45,(41,81)  :0.4,(3,49):0.35,(6,113):0.4,(2,109):0.35,(3,113):0.35,(6,109):0.35,
        (29,20):0.45,(23,29):0.35,(33,24):0.5,(78,113):0.7,(75,113):0.45,(86,102):0.75,(89,105):0.7}
for (i,j),s in manual.items(): add(i,j,s+0.5)
# filler: generic sequence-local helix contacts i,i+7/8? not used; long-range hydrophobic fill
ranked=sorted(S.items(),key=lambda x:-x[1])
if len(ranked)<N:
    hyd=[i for i in range(1,L+1) if res(i) in 'FWYLIMV']
    for i in hyd:
        for j in hyd:
            if j-i>=6 and (i,j) not in S: S[(i,j)]=0.001*bur[i]*bur[j]
    ranked=sorted(S.items(),key=lambda x:-x[1])
with open('protein_fba9bc_contacts.txt','w') as f:
    for (i,j),s in ranked[:N]: f.write(f"{i} {j} {s:.3f}\n")
