# Heuristic contact prediction for protein_000550 (TANGO2/DUF833/NRDE family, Ntn-hydrolase-like guess)
seq=("MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKLAALTNYLQPQLDWQARGRGELVTHFLTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTPGTYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNEEAQLPDPAIEDQGGEYVQPMLSKYAAVCVRCPGYGTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS")
L=len(seq); N=round(1.9*L)
big=set("FWYLIMVKREQHC"); hyd=set("FWYLIMVC")
def w(i,j):
    a,b=seq[i-1],seq[j-1]
    if 'G' in (a,b): return 0.3
    s=1.0
    if a in hyd and b in hyd: s+=0.3
    if a in "AST": s-=0.25
    if b in "AST": s-=0.25
    return s
S={}
def add(i,j,sc):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    v=sc*w(i,j); S[(i,j)]=max(S.get((i,j),0),v)
# strands and antiparallel pairings: (start1,end1,start2,end2,i+j,conf)
anti=[(59,65,68,75,133,1.0),(117,126,131,139,257,0.95),(238,246,249,256,494,0.95),
      (225,232,238,246,470,0.8),(2,8,19,25,28,0.8),(131,138,145,149,283,0.65),
      (43,48,59,63,107,0.55),(68,75,117,122,192,0.5),(249,256,268,275,524,0.55),
      (2,8,268,275,277,0.5)]
for a1,b1,a2,b2,t,c in anti:
    for i in range(a1,b1+1):
        j=t-i
        if a2<=j<=b2:
            add(i,j,c)
            add(i,j+2,c*0.45); add(i,j-2,c*0.45)
# helix hairpin H1(165-181)/H2(187-199)
for i,j in [(178,189),(175,193),(174,190),(171,197),(167,197),(174,194),(178,190),(175,189),(171,193),(168,197),(181,186)]:
    add(i,j,0.6)
# H3(88-98)/H4(101-110)
for i,j in [(94,105),(95,108),(91,108),(98,101),(91,109),(94,108),(97,104)]:
    add(i,j,0.45)
# helix-on-sheet packing: hydrophobic helix face vs hydrophobic strand residues (speculative)
helix_sheet=[((167,168,171,174,175,178),(20,22,4,6,272,270)),
             ((189,190,193,194,197),(229,227,240,242,253,255)),
             ((91,94,95,98,105,108,109),(61,63,70,72,120,122)),
             ((261,262,265,266),(3,5,251,253)),
             ((32,36,39,40),(135,137,147,124))]
for hs,ss in helix_sheet:
    for i in hs:
        for j in ss:
            if seq[i-1] in hyd and seq[j-1] in hyd: add(i,j,0.32)
            elif seq[i-1] in big and seq[j-1] in big: add(i,j,0.18)
# sheet-sheet sandwich core (Ntn-like): inward faces
coreA=[3,5,20,22,229,231,240,242,251,253,270,272]
coreB=[61,63,70,72,120,122,124,133,135,137,147]
for i in coreA:
    for j in coreB:
        if seq[i-1] in hyd and seq[j-1] in hyd: add(i,j,0.2)
# fill: generic hydrophobic pairs at long range, weak
import itertools
for i,j in itertools.combinations(range(1,L+1),2):
    if j-i>=6 and (i,j) not in S and seq[i-1] in hyd and seq[j-1] in hyd:
        S[(i,j)]=0.05+0.02*(1.0/(1+abs(j-i)/50))
r=sorted(S.items(),key=lambda x:-x[1])[:N]
with open("protein_000550/protein_000550_contacts.txt","w") as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
print(L,N,len(r))
