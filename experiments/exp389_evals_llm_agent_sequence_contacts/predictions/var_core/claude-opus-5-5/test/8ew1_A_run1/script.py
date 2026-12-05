# Contact prediction for protein_4da4f5 (GH16 laminarinase-like beta-jellyroll), sequence-only heuristics.
seq=('MGSSHHHHHHGSIDFSNAPKRLNNKYPLSDQKNEGGWVLNKKASDEFKGKKLNEERWFPNNPKWKGRQPTFFAKENTTFEDGCCVMRTYKPEAGSLPEGYTHTAGFLVSKELFLYGYFEARLRPNDSPWVFGFWMSNNERNWWTLIDICENCPGNPANRHDLNSNVHVFKAPADKGDIKKHINFPAKYYIPFELQKDFHVWGLDWSKEYIRLYIDGVLYREIENKYWHQPLRINLNNESNKWFGALPDDNNMDSEYLIDYVRVWYKK')
L=len(seq); N=507
big=set('FWYLIMVKREQH'); hyd=set('FWYLIMVC')
def rf(a,b):
    f=1.0
    for x in (seq[a-1],seq[b-1]):
        if x=='G': f*=0.3
        elif x in 'AST': f*=0.7
        elif x in 'PND': f*=0.8
        elif x in big: f*=1.05
    if seq[a-1] in hyd and seq[b-1] in hyd: f*=1.1
    return f
S={}
def add(i,j,s):
    if i>j:i,j=j,i
    if j-i<6 or i<13: return
    s*=rf(i,j)
    S[(i,j)]=max(S.get((i,j),0),s)
def anti(i0,j0,n,base,diag=True):
    # antiparallel ladder: i0 pairs j0, i0-k pairs j0+k
    for k in range(n):
        add(i0-k,j0+k,base*(1-0.02*k))
        if diag:
            add(i0-k,j0+k+2,base*0.45); add(i0-k,j0+k-2,base*0.45)
# Tier 1: tight beta hairpins / meanders
anti(109,112,9,1.0)    # S8(101-110)/S9(112-123), turn K110-E111
anti(205,208,8,1.0)    # S15(197-205)/S16(208-215), turn S206-K207
anti(214,217,6,0.95)   # S16/S17(217-222), turn D215-G216
anti(80,83,6,0.85)     # S5(76-80)/S6(83-89), turn D81-G82
anti(74,77,5,0.8)      # S4(69-74)/S5, turn E75-N76
# Tier 2: longer-loop sequential pairings
anti(135,142,7,0.55)   # S10(128-136)/S11(141-150)
anti(122,129,7,0.5)    # S9/S10
anti(41,44,5,0.4)      # S1(37-41)/S2(44-48)
anti(170,178,6,0.4)    # S12(164-170)/S13(178-184)
anti(182,188,5,0.35)   # S13/S14(187-192)
anti(222,229,6,0.35)   # S17/S18(229-236)
anti(192,197,6,0.3)    # S14/S15
anti(235,242,5,0.3)    # S18/S19(241-245)
anti(48,53,5,0.25)     # S2/S3(53-58)
# Tier 3: N/C-terminal strands adjacent (GH16 termini pair, cf. circular permutants)
anti(41,259,6,0.5)
anti(89,99,5,0.2)      # S6/S7
# possible disulfides / Cys cluster
for a,b in [(84,149),(83,152),(83,149),(84,152)]: add(a,b,0.3)
# Tier 4: generic long-range hydrophobic core packing among strand residues (low weight)
strands=[(37,41),(44,48),(53,58),(69,74),(77,80),(83,89),(99,110),(112,123),(128,136),(141,150),(164,170),(178,184),(187,192),(197,205),(208,215),(217,222),(229,236),(241,245),(255,266)]
inS=set(r for a,b in strands for r in range(a,b+1))
core=[r for r in inS if seq[r-1] in 'FWYLIMVC']
for a in core:
    for b in core:
        if b-a>=12:
            add(a,b,0.08+0.02*(seq[a-1] in 'FWYLI')+0.02*(seq[b-1] in 'FWYLI'))
ranked=sorted(S.items(),key=lambda x:-x[1])[:N]
assert len(ranked)==N
with open('protein_4da4f5_contacts.txt','w') as f:
    for (i,j),s in ranked: f.write(f"{i} {j} {s:.3f}\n")
print(len(S)); print(ranked[:10])
