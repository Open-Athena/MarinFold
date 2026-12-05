# Heuristic contact prediction for protein_000550 (TANGO2/DUF833-like, putative Ntn-hydrolase alpha-beta-beta-alpha fold)
seq=("MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKLAALTNYLQPQLDWQARGRGELVTHFLTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTPGTYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNEEAQLPDPAIEDQGGEYVQPMLSKYAAVCVRCPGYGTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS")
L=len(seq); N=524
hyd=set("FWYLIMVC"); big=set("FWYLIMVKREQHC")
def w(a,b):
    A,B=seq[a-1],seq[b-1]
    if 'G' in (A,B): return 0.2
    s=0.5
    if A in hyd and B in hyd: s=1.0
    elif (A in "KR" and B in "DE") or (B in "KR" and A in "DE"): s=0.8
    elif A in big and B in big: s=0.65
    if A in "AST" or B in "AST": s*=0.7
    return s
sc={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),s)
# strand pairings: (range1, range2, anti?, anchor i, anchor j, confidence)
pairs=[((2,8),(19,26),True,5,23,1.0),
       ((60,65),(69,76),True,63,73,0.9),
       ((131,138),(143,149),True,136,145,0.9),
       ((114,126),(131,138),True,122,135,0.8),
       ((236,246),(248,255),True,242,251,0.9),
       ((225,231),(236,246),True,229,238,0.85),
       ((248,255),(265,275),True,252,268,0.75),
       ((2,8),(69,76),True,4,74,0.5),
       ((114,126),(265,275),True,118,271,0.45),
       ((19,26),(225,231),False,21,227,0.4)]
for (a,b),(c,d),anti,i0,j0,conf in pairs:
    for i in range(a,b+1):
        j=(i0+j0-i) if anti else (j0+i-i0)
        if c<=j<=d:
            add(i,j,conf*w(i,j))
            for dj in(-1,1):  # diagonal neighbours, weaker
                if c<=j+dj<=d: add(i,j+dj,0.45*conf*w(i,j+dj))
            # i,j+-2 cross-strand same face
            for dj in(-2,2):
                if c<=j+dj<=d: add(i,j+dj,0.3*conf*w(i,j+dj))
# helices packing on sheets: hydrophobic residues of helix vs hydrophobic of nearby strands
helices=[(101,112),(164,181),(186,199),(36,48),(206,222)]
strands=[(2,8),(19,26),(60,65),(69,76),(90,98),(114,126),(131,138),(143,149),(225,231),(236,246),(248,255),(265,275)]
pack={(101,112):[(90,98),(114,126),(69,76)],(164,181):[(143,149),(131,138),(225,231)],(186,199):[(225,231),(236,246),(164,181)],
      (36,48):[(2,8),(19,26),(60,65)],(206,222):[(186,199),(225,231)]}
for h,ss in pack.items():
    for s in ss:
        for i in range(*h):
            for j in range(s[0],s[1]+1):
                if seq[i-1] in hyd and seq[j-1] in hyd:
                    add(i,j,0.25*w(i,j)*(1-abs(((i-h[0])/(h[1]-h[0]))-((j-s[0])/(s[1]-s[0])))*0.5))
# helix i,i+7 / helix-helix generic fill
for i in range(1,L+1):
    for j in range(i+6,min(L,i+12)+1):
        if seq[i-1] in hyd and seq[j-1] in hyd: add(i,j,0.12*w(i,j))
ranked=sorted(sc.items(),key=lambda x:-x[1])
# generic fill if short
if len(ranked)<N:
    for i in range(1,L+1):
        for j in range(i+6,L+1):
            if (i,j) not in sc: ranked.append(((i,j),0.01*w(i,j)/(1+abs(j-i-30)/50)))
    ranked=ranked[:len(sc)]+sorted(ranked[len(sc):],key=lambda x:-x[1])
with open("protein_000550/protein_000550_contacts.txt","w") as f:
    for (i,j),s in ranked[:N]: f.write(f"{i} {j} {s:.3f}\n")
print(L,len(sc))
