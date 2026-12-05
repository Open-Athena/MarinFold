# Heuristic contact prediction for protein_36765b from sequence only.
# Assumed: all-beta, meander of hairpins forming a beta-sandwich; buried faces
# chosen from hydrophobic periodicity. Scores are heuristic ranks.
s='PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN'
L=len(s); N=266
hyd=set('FWYLIMV'); big=set('FWYLIMVKREQH')
def pw(a,b):
    a,b=s[a-1],s[b-1]
    if 'G' in (a,b): return 0.1
    v=0.5
    if a in hyd and b in hyd: v=1.0
    elif a in hyd or b in hyd: v=0.7
    if {a,b}<= set('KRDE') and ({a,b}&set('KR')) and ({a,b}&set('DE')): v=0.9
    if a in 'AST' or b in 'AST': v*=0.75
    return v
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)
# hairpin ladders: (start, end of first-strand span, register sum, confidence)
ladders=[(12,19,43,1.0),(24,31,65,0.6),(40,45,95,0.75),(49,55,113,0.6),
         (73,80,165,1.0),(85,92,190,0.75),(85,92,189,0.5),(97,103,215,0.5),
         (112,121,249,1.0)]
for a,b,S,c in ladders:
    for i in range(a,b+1):
        j=S-i
        add(i,j,c*pw(i,j))
        for d in (-2,2):   # diagonal i, j+-2 on same face
            add(i,j+d,0.45*c*pw(i,j+d))
# buried faces (assumed core residues)
core={'b1':[13,15,17,19],'b2':[24,26,28],'b3':[35,42,44],'b4':[51,53],
      'b6':[75,77,79],'b7':[86,88,90],'b8':[98,100,102],'b9':[115,117,119,121],
      'b10':[128,132,134],'x':[71,107,125]}
# assumed inter-strand pairings beyond hairpins (sandwich): b1-b10 parallel/anti, b4-b6, b2-b9, etc.
pairs_sheet={('b1','b10'):0.55,('b2','b9'):0.45,('b4','b6'):0.4,('b1','b9'):0.35,
             ('b2','b7'):0.35,('b1','b6'):0.35,('b4','b9'):0.3,('b3','b8'):0.3,
             ('b8','b9'):0.35,('b6','b10'):0.3,('b7','b10'):0.3}
keys=list(core)
for x in range(len(keys)):
    for y in range(x+1,len(keys)):
        k=(keys[x],keys[y]); w=pairs_sheet.get(k,0.18)
        for i in core[keys[x]]:
            for j in core[keys[y]]:
                add(i,j,w*pw(i,j))
# antiparallel b1-b10 register guess: 13+134 = 147
for i in range(12,20): add(i,147-i,0.6*pw(i,147-i))
# fill: generic hydrophobic pairs |i-j|>=6
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if s[i-1] in hyd and s[j-1] in hyd: add(i,j,0.05*pw(i,j)+0.02*min(1,(j-i)/24))
        else: add(i,j,0.005*pw(i,j)/(1+abs(j-i-10)/10))
r=sorted(sc.items(),key=lambda t:-t[1])[:N]
with open('protein_36765b_contacts.txt','w') as f:
    for (i,j),v in r: f.write(f"{i} {j} {v:.3f}\n")
