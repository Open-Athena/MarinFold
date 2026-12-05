#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_91ecfe (sequence only).
Model: up-and-down antiparallel meander (PH-like), 7 strands + C-terminal helix.
Scores are heuristic ranks, not probabilities."""
from collections import defaultdict
seq = "GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR"
L = len(seq); N = 215
size = dict(G=0.0, A=0.5, S=0.5, P=0.5, T=0.7, D=0.7, N=0.7, C=0.8, H=0.85,
            K=0.9, E=0.9, Q=0.9, R=0.9, V=0.95, I=1, L=1, M=1, F=1, Y=1, W=1)
aa = lambda i: seq[i-1]
strands = {1:(4,12), 2:(16,25), 3:(47,55), 4:(60,68), 5:(71,76), 6:(79,85), 7:(88,95)}
core = {1:(5,12), 2:(16,22), 3:(48,55), 4:(60,66), 5:(72,76), 6:(79,85), 7:(88,95)}
# (strand a, strand b, P(pairing), {register sum i+j: weight})
pairings = [
 (1,2,0.90,{29:.65,28:.12,30:.12,27:.05,31:.05}),   # hairpin, G14-S15 turn
 (3,4,0.90,{116:.48,115:.38,117:.07,114:.07}),      # hairpin, NSSG loop
 (5,6,0.85,{156:.55,155:.30,157:.10,154:.05}),      # hairpin, PHE loop
 (6,7,0.90,{174:.50,173:.40,172:.05,175:.05}),      # hairpin, SRK loop
 (1,7,0.55,{101:.45,102:.15,100:.15,99:.10,103:.10}),  # barrel closure
 (2,3,0.50,{70:.45,68:.20,72:.15,69:.10,71:.10}),   # across long 21-47 loop
 (4,5,0.45,{138:.45,137:.20,139:.20,136:.07,140:.07}), # sheet corner
]
S = defaultdict(float)
def add(i,j,v):
    if i>j: i,j=j,i
    if j-i>=6 and 1<=i and j<=L: S[(i,j)] += v*size[aa(i)]*size[aa(j)]
for a,b,P,regs in pairings:
    (a0,a1),(b0,b1) = strands[a],strands[b]
    for s,w in regs.items():
        for i in range(a0,a1+1):
            for d,f in ((0,1.0),(2,0.3),(-2,0.3)):   # direct + same-face diagonals
                j = s-i+d
                if b0<=j<=b1:
                    pos = 1.0 if (core[a][0]<=i<=core[a][1] and core[b][0]<=j<=core[b][1]) else 0.5
                    add(i,j,P*w*f*pos)
# C-terminal helix (96-111, hydrophobic face F97,V103,F104,F107,A108) packing
helix = {(97,91):.20,(97,90):.18,(97,7):.16,(97,8):.14,(104,94):.22,(104,7):.22,(104,8):.18,
 (104,90):.15,(104,20):.15,(104,91):.12,(107,7):.18,(107,20):.16,(107,90):.14,(107,94):.12,
 (103,7):.14,(103,5):.10,(104,50):.12,(107,50):.12,(100,94):.08,(101,94):.08,(108,7):.08,
 (104,19):.10,(107,22):.08,(103,94):.10,(107,54):.08,(104,65):.08,(100,5):.08,(96,5):.08}
for (i,j),v in helix.items(): add(i,j,v/ (size[aa(i)]*size[aa(j)] or 1))
# cross-sheet core (inner faces of sheet A: b1-b4 against sheet B: b5-b7)
A = [8,10,12,17,19,49,51,63,65,62,64]
B = [73,75,81,83,85,89,91,93]
pref = {(19,83):.14,(17,85):.14,(12,85):.14,(51,81):.13,(51,83):.12,(49,73):.12,(51,75):.12,
        (19,91):.12,(17,89):.10,(12,83):.10,(63,75):.10,(65,73):.10,(62,75):.09,(64,73):.09,
        (10,83):.09,(19,81):.09,(49,81):.09,(8,81):.08,(17,83):.09,(12,75):.08,(63,81):.08}
for i in A:
    for j in B: add(i,j,pref.get((i,j),0.04))
# long 21-47 insert: weak guesses
for (i,j),v in {(25,36):.07,(20,36):.06,(25,40):.06,(36,50):.06,(40,54):.05,(25,49):.06,(36,20):.0}.items(): add(i,j,v)
ranked = sorted(S.items(), key=lambda kv:-kv[1])[:N]
assert len(ranked)==N
mx = ranked[0][1]
with open("protein_91ecfe/protein_91ecfe_contacts.txt","w") as f:
    for (i,j),v in ranked: f.write(f"{i} {j} {v/mx:.4f}\n")
