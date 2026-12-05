# Heuristic contact prediction for protein_91ecfe (sequence-only, beta-rich fold assumed)
seq="GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L=len(seq); N=215
w={c:0.5 for c in "ACDEFGHIKLMNPQRSTVWY"}
for c in "FWYLIMV": w[c]=1.0
for c in "KREQH": w[c]=0.75
for c in "ATSNDC": w[c]=0.45
w['G']=0.05; w['P']=0.3
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6: return
    s*=w[seq[i-1]]*w[seq[j-1]]**1.0
    S[(i,j)]=max(S.get((i,j),0),s)
# antiparallel ladders: (start,end of strand A, sum i+j, base score)
ladders=[((48,55),115,1.0),   # b3-b4 hairpin
         ((60,66),138,0.85),  # b4-b5
         ((72,76),155,0.95),  # b5-b6 hairpin
         ((79,85),173,1.0),   # b6-b7 hairpin
         ((5,10),27,0.8),     # b1-b2 hairpin
         ((88,95),191,0.5),   # b7 - C-term segment 96-103? (weak)
        ]
for (a,b),sm,base in ladders:
    for i in range(a,b+1):
        j=sm-i
        add(i,j,base)
        add(i,j+2,base*0.45); add(i,j-2,base*0.45)
# speculative long-range: b2-b3 sheet edge, b1 with C-term strand, barrel closure b3-b7
for i in range(16,22):
    j=i+33; add(i,j,0.45)          # b2 parallel-ish to b3 (guess)
for i in range(5,11):
    j=112-i; add(i,j,0.4)          # b1 anti C-term 102-108
for i in range(48,56):
    j=i+41; add(i,j,0.35)          # b3 parallel b7 closure
# generic core: hydrophobic residues in strands
core=[7,8,17,19,20,36,40,49,50,51,54,62,63,64,65,73,74,75,81,83,85,89,90,91,93,94,97,103,104,107]
for a in core:
    for b in core:
        if b-a>=6 and (a,b) not in S:
            sep=b-a
            add(a,b,0.22 if sep<40 else 0.18)
# fill
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if (i,j) not in S: add(i,j,0.01*w[seq[i-1]]*w[seq[j-1]])
r=sorted(S.items(),key=lambda x:-x[1])[:N]
with open("protein_91ecfe/protein_91ecfe_contacts.txt","w") as f:
    for (i,j),s in r: f.write(f"{i} {j} {s:.3f}\n")
