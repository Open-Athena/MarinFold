# Contact prediction for protein_3c5cb5 assuming a class I (Rossmann-like) SAM-dependent
# methyltransferase fold (motif I 'VLDLGAGTG' at 51-59, acidic end of beta2 D78, etc.).
# Scores are heuristic ranks, not probabilities.
import itertools
seq=("GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELPDSEVVLVDRSELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREALRPGGVFVNVEQVQGPLPHLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFRSVDCLAKDFRFATYAGWVS")
L=len(seq); N=435
sc={}
def add(i,j,s):
    i,j=min(i,j),max(i,j)
    if j-i<6 or i<1 or j>L: return
    a,b=seq[i-1],seq[j-1]
    if a=='G' or b=='G': s*=0.3
    elif a in 'AST' or b in 'AST': s*=0.75
    sc[(i,j)]=max(sc.get((i,j),0),s)
size={c:1.0 for c in 'FWYLIMVKREQHC'}; size.update({c:0.85 for c in 'DNP'})
def sz(i): return size.get(seq[i-1],0.6)
# ---- strand pairing (register maps) ----
def par(a0,b0,n,s):   # parallel: a0+k <-> b0+k
    for k in range(n):
        add(a0+k,b0+k,s); add(a0+k,b0+k+1,s*0.55); add(a0+k,b0+k-1,s*0.55)
def anti(a0,b0,n,s):  # antiparallel: a0+k <-> b0-k
    for k in range(n):
        add(a0+k,b0-k,s); add(a0+k,b0-k+2,s*0.45); add(a0+k,b0-k-2,s*0.45)
par(50,73,6,1.0)     # b1-b2
par(50,114,6,1.0)    # b1-b4
par(113,145,6,0.95)  # b4-b5
par(73,97,6,0.85)    # b2-b3
anti(146,225,6,0.6)  # b5-b7 (antiparallel)
anti(210,225,7,0.6)  # b6-b7 hairpin
anti(190,216,6,0.35) # extra strand 190-196 vs b6 (speculative)
# ---- helix-on-sheet packing ----
def hel(h0,h1,buried,strands,s):
    for hres in buried:
        f=(hres-h0)/(h1-h0)
        for (t0,t1,rev) in strands:
            pos=t0+(1-f if rev else f)*(t1-t0)
            for t in range(t0,t1+1):
                d=abs(t-pos)
                if d<=2.0: add(hres,t,s*(1-0.3*d)*sz(hres)*sz(t))
HA=[60,61,64,65,68,69]; HB=[82,83,84,87,91]
HD=[130,133,134,137,138,141]; LP=[120,122,125]
HE=[160,163,164,167,170,171,172,173,174]; HE2=[182,183,186,189]
H0a=[19,22,23,26]; H0b=[30,33,34,37,38,41,44,45]; H2=[197,200,201,204,205]
hel(59,69,HA,[(50,55,True),(73,78,True)],0.75)
hel(80,91,HB,[(73,78,True),(97,102,True)],0.7)
hel(130,142,HD,[(113,118,True),(145,150,True),(50,55,True)],0.7)
hel(119,127,LP,[(113,118,True),(50,55,True)],0.45)
hel(158,176,HE,[(145,151,True),(219,226,False)],0.6)
hel(197,208,H2,[(210,216,False),(219,226,True)],0.4)
# ---- helix-helix ----
def hh(A,B,s):
    for a in A:
        for b in B: add(a,b,s*sz(a)*sz(b)*0.8)
def hpair(A0,A1,B0,B1,s,anti_=True,width=2.5):
    for a in range(A0,A1+1):
        for b in range(B0,B1+1):
            fa=(a-A0)/(A1-A0); fb=(b-B0)/(B1-B0)
            if anti_: fb=1-fb
            if abs(fa-fb)*min(A1-A0,B1-B0)<=width: add(a,b,s*sz(a)*sz(b)*(0.6 if seq[a-1] in 'DEKRNQSTGH' else 1)*(0.6 if seq[b-1] in 'DEKRNQSTGH' else 1))
hpair(17,27,29,45,0.55)      # N-terminal helical hairpin
hpair(59,69,80,90,0.5,anti_=False)   # aA-aB neighbours
hpair(130,142,158,176,0.45,anti_=False)
hpair(158,176,179,189,0.45)
# intra-helix i,i+7 (and i+6/i+8 rarely) for buried faces
for H,(a,b) in [(H0b,(29,45)),(HE,(158,176)),(HD,(130,142))]:
    for x in H:
        for y in H:
            if y-x in (7,): add(x,y,0.35)
# N-terminal helix 29-45 packing against aA/aE side (guess)
hh([30,33,34,37,41],[60,64,65,68],0.35)
hh([33,37,41,44],[163,167,170,182,186],0.25)
# SAM-site cluster: b1 end/glycine loop, b2 acid, b4 end, post-b4 loop
for a,b,s in [(53,78,0.6),(78,103,0.5),(118,120,0.3),(52,117,0.6),(54,118,0.6),(118,146,0.5)]:
    add(a,b,s)
# salt bridges / polar guesses in helices
for a,b,s in [(131,138,0.3),(135,142,0.3),(174,181,0.25),(186,193,0.2),(23,30,0.25)]:
    add(a,b,s)
# ---- filler: buried-ish residue pairs at moderate separations, low score ----
hyd=set(i for i in range(1,L+1) if seq[i-1] in 'FWYLIMVC')
for i,j in itertools.combinations(sorted(hyd),2):
    if j-i>=6 and (i,j) not in sc and i>14: add(i,j,0.05*(1.0/(1+abs(j-i)/60)))
ranked=sorted(sc.items(),key=lambda x:-x[1])[:N]
with open('protein_3c5cb5/protein_3c5cb5_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked)); print(ranked[:50])
