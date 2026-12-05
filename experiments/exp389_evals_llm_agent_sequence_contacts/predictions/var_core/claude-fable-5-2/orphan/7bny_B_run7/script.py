#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_36765b (sequence only).
Model: TNF/C1q-like jelly-roll sandwich with compact loops, built from strand
pairings (antiparallel registers given as i+j = S).  Scores are heuristic ranks."""
import os
seq = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSMDATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETHYAGYFSDLLIHDVETN")
L = len(seq); N = 266
f = dict(W=1,F=1,Y=1,L=1,I=1,M=1,V=.9,R=.85,H=.85,K=.8,E=.8,Q=.8,C=.8,
         T=.65,N=.65,D=.65,P=.6,S=.55,A=.5,G=.05)
cand = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s *= f[seq[i-1]] * f[seq[j-1]]
    cand[(i, j)] = 1 - (1 - cand.get((i, j), 0)) * (1 - s)   # combine evidence
def ladder(r1, r2, S, w, diag=0.35):
    """antiparallel pairing of strand r1=(a,b) with r2=(c,d), register i+j=S"""
    for i in range(r1[0], r1[1] + 1):
        for d, ww in ((0, w), (-2, w * diag), (2, w * diag)):
            j = S - i + d
            if r2[0] <= j <= r2[1]: add(i, j, ww)

# ---- local hairpins (most confident) ----
ladder((85, 92), (98, 104), 190, 1.00)     # D-E hairpin
ladder((40, 45), (49, 55), 95, 0.95)       # Y-B' hairpin (turn SKT)
ladder((12, 19), (24, 31), 43, 0.90)       # A-X hairpin (turn NHRG)
ladder((24, 30), (33, 39), 63, 0.85)       # X-A' hairpin (turn HG)
ladder((71, 81), (85, 96), 167, 0.70)      # C-D (hairpin / inter-sheet arc)
ladder((49, 54), (58, 64), 113, 0.65)      # B'-B hairpin (turn NG)
# last two strands 114-121 / 125-135: register 246 or 247 (hairpin or arc)
for i, j, w in [(118,128,.85),(114,132,.7),(118,129,.7),(115,132,.65),(120,126,.6),
                (119,128,.6),(117,129,.6),(114,133,.6),(117,130,.45),(115,131,.35),
                (116,130,.3),(120,128,.3),(118,126,.3),(116,132,.3),(114,130,.3),
                (115,130,.25),(117,128,.25),(119,126,.25),(115,134,.25),(113,133,.3),
                (117,132,.25),(119,130,.2),(114,134,.25),(116,131,.2)]:
    add(i, j, w)
# core face of C-D arc (odd C residues vs even D residues)
for i, j, w in [(79,86,.45),(77,88,.45),(75,90,.4),(79,88,.2),(77,90,.2),(75,92,.2),(73,92,.3)]:
    add(i, j, w)
# alternative hairpin registers
ladder((12, 19), (24, 31), 44, 0.28, 0)
ladder((24, 30), (33, 39), 62, 0.28, 0)
ladder((40, 45), (49, 55), 96, 0.25, 0)
ladder((40, 45), (49, 55), 94, 0.20, 0)
ladder((85, 92), (98, 104), 191, 0.2, 0)
ladder((49, 54), (58, 64), 112, 0.25, 0)
ladder((71, 81), (85, 96), 166, 0.2, 0)

# ---- long range, jelly-roll model M1: inner A'XAHCF, outer YB'BGDE ----
ladder((71, 80), (125, 135), 205, 0.34)    # C-H lateral
ladder((85, 92), (114, 121), 206, 0.34)    # D-G lateral
ladder((12, 19), (125, 135), 145, 0.24, .3)  # A-H lateral
ladder((12, 19), (125, 135), 147, 0.20, 0)
ladder((58, 68), (114, 121), 182, 0.18, .3)  # B-G lateral
ladder((58, 68), (114, 121), 180, 0.15, 0)
ladder((71, 80), (104, 112), 184, 0.22, .3)  # C-F lateral
for i, j, w in [(77,107,.4),(75,107,.35),(79,107,.3),(100,107,.45),(98,107,.4),(73,107,.2),
                (86,126,.3),(88,128,.3),(90,130,.25),(92,132,.25),(86,128,.2),(88,126,.2),  # H x D core
                (79,120,.3),(77,118,.3),(75,118,.25),(73,114,.25),(79,118,.2),(75,116,.15), # C x G core
                (73,98,.25),(75,100,.3),(77,102,.25),(71,98,.3),(75,98,.2),(75,102,.2),(77,100,.2),
                (35,43,.35),(34,44,.3),(36,42,.25),(33,45,.2),                               # A'-Y arc
                (13,62,.25),(15,62,.25),(17,62,.2),(15,64,.2),(17,60,.2),(13,64,.15),(19,59,.2),(13,68,.2), # A x B core
                (28,51,.2),(28,53,.2),(26,53,.15),(24,53,.15),(29,51,.15),                    # X x B' stack
                (6,17,.3),(4,19,.3),(7,16,.25),(5,18,.2),(8,15,.25),(10,129,.15),(6,133,.15),
                (17,34,.2),(16,35,.25),(15,36,.2),(13,38,.15),(14,37,.15),                    # A-A' direct alt
                (107,118,.2),(107,116,.15),(100,115,.2),(102,117,.2),(98,115,.2)]:
    add(i, j, w)
# ---- alternative M2: 114-121 = F (next to C), 125-135 = G (next to D) ----
ladder((71, 80), (114, 121), 194, 0.2, 0)
ladder((85, 92), (125, 135), 217, 0.2, 0)

ranked = sorted(cand.items(), key=lambda kv: -kv[1])
# filler if needed: hydrophobic pairs between central strands
if len(ranked) < N:
    core = [i for i in range(12, 136) if seq[i-1] in "FWYLIMV"]
    extra = [((i, j), 0.001 * f[seq[i-1]] * f[seq[j-1]]) for a, i in enumerate(core)
             for j in core[a+1:] if j - i >= 24 and (i, j) not in cand]
    ranked += sorted(extra, key=lambda kv: -kv[1])
ranked = ranked[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(len(cand), "candidates;", len(ranked), "written")
