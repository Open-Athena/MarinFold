# Heuristic contact prediction for protein_417273 (Nudix hydrolase fold, from sequence + fold memory)
seq = "GPMRCGVVPFHGTSEVWMVPSKESGWILPKGGLDVQDGGDWETCVRREAREEGGFTLGPVEYLGTFGDIVWYKGTVTHKSDPTDPEVKARGPAKHFTISDARGYLTGYGKKKDAMLEALNAATRGS"
L = len(seq); N = 239
aa = lambda i: seq[i-1]
size = {'G':0.15,'A':0.55,'S':0.6,'T':0.7,'P':0.6,'C':0.85,'N':0.8,'D':0.8}
def rf(i): return size.get(aa(i),1.0)
hyd = set("VILMFWYC")
pol_pair = lambda a,b: ({a,b} & set("KR")) and ({a,b} & set("DE"))
S = {}
def add(i,j,w):
    if i>j: i,j=j,i
    if j-i<6 or i<1 or j>L: return
    s = w*rf(i)*rf(j)
    a,b = aa(i),aa(j)
    if a in hyd and b in hyd: s*=1.15
    elif pol_pair(a,b): s*=1.1
    S[(i,j)] = max(S.get((i,j),0), s) + 0.05*min(S.get((i,j),0), s)

def anti(r1, r2, tot, w, diag=0.0):
    for i in range(r1[0], r1[1]+1):
        j = tot-i
        if r2[0] <= j <= r2[1]:
            add(i,j,w)
            if diag:
                add(i,j+2,diag); add(i,j-2,diag)
def par(r1, off, r2, w):
    for i in range(r1[0], r1[1]+1):
        j=i+off
        if r2[0]<=j<=r2[1]: add(i,j,w)

# Secondary structure (assumed)
# b1 4-10, b2 14-20, b3 25-29, Nudix loop 30-40, a1 41-53, b4 55-66, b5 68-79,
# loop 80-93, b6 94-99, loop 100-108, a2 110-123
# --- hairpins (highest confidence)
anti((55,66),(68,79),134,1.0,diag=0.25)   # b4-b5 long hairpin
anti((55,66),(68,79),136,0.55)
anti((3,11),(13,21),24,0.9,diag=0.2)      # b1-b2 hairpin
anti((3,11),(13,21),25,0.6)
anti((14,21),(24,30),45,0.75,diag=0.15)   # b2-b3 meander
anti((14,21),(24,30),46,0.45)
# --- b1 parallel to b4 (crossover via Nudix helix)
par((4,11),52,(55,66),0.5)
par((4,11),50,(55,66),0.3)
# --- alternative b1||b3 (2-1-3 order)
par((4,10),20,(24,30),0.25)
# --- b6 pairing with b5 edge (antiparallel, uncertain register)
anti((68,79),(93,100),170,0.35)
anti((68,79),(93,100),168,0.25)
# --- helix a1 face (W41,C44,V45,R48?) on sheet face P (b1 odd, b2 odd, b3 W26/L28, b4/b5 face B)
a1 = [41,44,45,48,52,33,35]
faceP = [7,9,17,19,26,28,63,69,71,61]
for h in a1:
    for s in faceP:
        w = 0.32 if (aa(h) in hyd and aa(s) in hyd) else 0.15
        add(h,s,w)
# --- helix a2 face (M115,L116,L119,A122,K112) + linker aromatics on sheet face Q
a2 = [112,115,116,119,122,123,104,105,108]
faceQ = [8,10,16,18,27,60,62,70,72,96,98]
for h in a2:
    for s in faceQ:
        w = 0.30 if (aa(h) in hyd and aa(s) in hyd) else 0.13
        add(h,s,w)
# --- b6 / C-terminal region packing
for i in [96,98]:
    for j in [104,105,108,115,116,119]:
        add(i,j,0.28)
# --- Nudix-box specific: conserved salt bridge Arg47 with acidic in loop; catalytic Glu cluster
add(37,47,0.3); add(40,47,0.3); add(34,46,0.2)
for e in [48,51,52]:
    for x in [87,100,113,117,84]:
        add(e,x,0.12)
# Nudix loop / beta3 GxW packing against helix
add(26,41,0.4); add(28,45,0.35); add(26,45,0.3); add(33,45,0.3); add(35,41,0.25)
# background: hydrophobic-pair fill
for i in range(1,L+1):
    for j in range(i+6,L+1):
        if aa(i) in hyd and aa(j) in hyd: add(i,j,0.05)
ranked = sorted(S.items(), key=lambda x:-x[1])[:N]
with open("protein_417273_contacts.txt","w") as f:
    for (i,j),s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:30])
