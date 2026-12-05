# Heuristic contact prediction for protein_d37529 (putative CBM-like beta-sandwich).
s='DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFSGSNKTITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDANNGQPFVPTGQYDEISIFLDFAGFTAGDFYIDDIEQN'
L=len(s); N=314
size={'G':0.1,'A':0.4,'S':0.45,'T':0.6,'C':0.7,'P':0.5,'D':0.65,'N':0.65,'V':0.85,'I':1,'L':1,'M':1,'F':1,'Y':1,'W':1,
      'E':0.8,'Q':0.8,'K':0.8,'R':0.85,'H':0.8}
hyd=set('VILMFYWC')
def f(i,j):
    a,b=s[i-1],s[j-1]
    x=size[a]*size[b]
    if a in hyd and b in hyd: x*=1.25
    if (a in 'KR' and b in 'DE') or (b in 'KR' and a in 'DE'): x*=1.2
    return x
# antiparallel pairings: (start1,end1,start2,end2, i+j register sum, weight)
pairs=[
 (39,45,50,56,95,1.0),     # b4-b5 hairpin (NQGG turn)
 (69,76,79,86,155,1.0),    # b6-b7 hairpin
 (97,102,108,113,210,0.95),# b8-b9 hairpin
 (143,149,156,162,305,0.9),# b11-b12 hairpin
 (11,15,20,24,35,0.8),     # b2-b3 hairpin
 (111,115,120,124,235,0.75),# b9-b10
 (2,8,11,17,19,0.6),       # b1-b2
 (2,8,156,163,166,0.55),   # b1-b12 (N/C strands adjacent) speculative
 (80,88,139,147,227,0.5),  # b7-b11 speculative
 (50,58,20,27,78,0.45),    # b3-b5 speculative
 (21,27,108,115,136,0.4),  # b3-b9 speculative
]
sc={}
def add(i,j,v):
    if i>j:i,j=j,i
    if j-i<6 or i<1 or j>L: return
    sc[(i,j)]=max(sc.get((i,j),0),v)+0.05*min(sc.get((i,j),0),v)
for a1,e1,a2,e2,S,w in pairs:
    for i in range(a1,e1+1):
        j=S-i
        if a2<=j<=e2:
            add(i,j,w*f(i,j))
            for d in (-2,2):
                if a2<=j+d<=e2: add(i,j+d,0.45*w*f(i,j+d))
# cross-sheet core packing between hydrophobic residues on distant strands (low weight)
strands=[(2,8),(11,15),(20,27),(39,45),(50,58),(69,77),(79,88),(97,102),(108,115),(120,124),(139,149),(156,162)]
sheetA=[0,1,11,10,6,5]; sheetB=[2,9,8,7,3,4]
for a in sheetA:
    for b in sheetB:
        for i in range(*strands[a]):
            for j in range(*strands[b]):
                if s[i-1] in hyd and s[j-1] in hyd and abs(i-j)>=6:
                    add(i,j,0.22*f(i,j))
# generic fill: hydrophobic pairs anywhere
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if s[i-1] in hyd and s[j-1] in hyd: add(i,j,0.05*f(i,j))
r=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_d37529_contacts.txt','w') as fh:
    for (i,j),v in r: fh.write(f"{i} {j} {v:.3f}\n")
print(len(r)); print(r[:35])
