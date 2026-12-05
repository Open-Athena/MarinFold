#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_bc2093 from sequence only.
Scores are heuristic ranks (not calibrated probabilities).
Model: N-terminal 4-strand antiparallel meander + 2 helices; C-terminal 6-strand
meander (barrel-like) + C-terminal helix. Hairpin registers are weighted guesses."""
import os, math
from collections import defaultdict

SEQ = ("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKYPENCVV"
       "KELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVKLKRNEPCLTREEFLKKVEECRK")
L = len(SEQ); N = 323
aa = lambda i: SEQ[i-1]

# side-chain contact propensity by residue type
F = dict(G=0.05, A=0.45, S=0.5, T=0.6, P=0.4, D=0.55, N=0.6, C=0.8, H=0.85, K=0.8, R=0.9,
         E=0.8, Q=0.85, V=0.95, I=1.0, L=1.0, M=1.0, F=1.05, Y=1.05, W=1.05)
# hydrophobicity (for tertiary packing guesses)
H = dict(F=1, I=1, L=1, M=1, V=0.9, W=1, Y=0.9, C=0.7, A=0.4, T=0.3, K=0.2, R=0.25,
         H=0.3, E=0.12, Q=0.15, P=0.15, S=0.1, D=0.05, N=0.05, G=0.0)

# secondary structure elements (1-based inclusive)
SSE = {
 'b0': (11, 14), 'bA': (19, 26), 'bB': (29, 34), 'bC': (37, 43),
 'a1': (46, 58), 'a2': (63, 74),
 'b1': (78, 83), 'aL': (86, 93), 'b2': (99, 104), 'b3': (109, 116), 'b4': (120, 127),
 'b5': (132, 137), 'b6': (141, 149), 'aC': (155, 169),
}
# buried helix positions (others on helices get reduced tertiary weight)
HELIX_BURIED = {46, 48, 49, 52, 53, 56, 57, 65, 66, 69, 70, 73, 74,
                86, 90, 93, 156, 158, 161, 162, 164, 165, 168}

score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        score[(i, j)] += s

# ---- 1. beta hairpins: (strand a, strand b, {i+j sum: weight}) ----
HAIRPINS = [
 ((18, 26), (29, 36), {55: 0.80, 54: 0.07, 56: 0.08}),                 # DG turn 27-28
 ((28, 34), (37, 44), {71: 0.80, 70: 0.07, 72: 0.08}),                 # DG turn 35-36
 ((10, 14), (19, 25), {33: 0.40, 35: 0.28, 34: 0.14, 32: 0.08}),       # loop KPRE
 ((98, 104), (108, 116), {213: 0.35, 214: 0.20, 215: 0.18, 211: 0.12, 212: 0.08}),
 ((108, 116), (119, 127), {235: 0.62, 236: 0.20, 234: 0.06, 237: 0.06}),  # NG turn 117-118
 ((120, 128), (132, 138), {259: 0.36, 260: 0.34, 261: 0.16, 258: 0.08}),  # loop DEPG
 ((131, 137), (141, 149), {279: 0.45, 277: 0.22, 281: 0.14, 278: 0.06, 280: 0.06}),  # GKGN
]
for (a0, a1), (b0, b1), regs in HAIRPINS:
    for s, w in regs.items():
        k = 0
        for i in range(a1, a0 - 1, -1):
            j = s - i
            if not (b0 <= j <= b1): continue
            k += 1
            decay = 1.0 if k <= 4 else 0.85 ** (k - 4)   # register less certain far from turn
            fij = F[aa(i)] * F[aa(j)]
            hyd = 1.0 + 0.25 * min(H[aa(i)], H[aa(j)])     # mutual hydrophobic bonus
            add(i, j, w * decay * fij * hyd)
            for dj in (-2, 2):                              # same-face diagonal neighbours
                jj = j + dj
                if b0 <= jj <= b1:
                    add(i, jj, 0.22 * w * decay * F[aa(i)] * F[aa(jj)])

# ---- 2. helix a1 / a2 antiparallel packing (specific guesses) ----
for i, j, s in [(56, 65, .30), (53, 69, .28), (56, 66, .26), (53, 65, .2), (56, 69, .22), (53, 66, .16),
                (52, 69, .14), (49, 73, .14), (48, 74, .16), (53, 73, .12), (46, 74, .1), (57, 65, .1),
                (52, 70, .1), (49, 70, .08), (56, 62, .1), (53, 62, .06)]:
    add(i, j, s)

# ---- 3. generic tertiary priors between SSE pairs ----
PRIOR = {
 ('bC', 'a1'): .10, ('bB', 'a1'): .09, ('bA', 'a1'): .09, ('b0', 'a1'): .06,
 ('bC', 'a2'): .08, ('bB', 'a2'): .09, ('bA', 'a2'): .10, ('b0', 'a2'): .08,
 ('bA', 'bC'): .05, ('b0', 'bB'): .04, ('b0', 'bC'): .04,
 ('b1', 'b2'): .13, ('b1', 'b6'): .11, ('b2', 'b6'): .13, ('b1', 'b3'): .05, ('b1', 'b5'): .05,
 ('b1', 'b4'): .04, ('b2', 'b4'): .06, ('b3', 'b5'): .06, ('b4', 'b6'): .06, ('b2', 'b5'): .05,
 ('b3', 'b6'): .05,
 ('b1', 'aC'): .08, ('b2', 'aC'): .10, ('b3', 'aC'): .07, ('b4', 'aC'): .07, ('b5', 'aC'): .08,
 ('b6', 'aC'): .10,
 ('aL', 'b1'): .0, ('aL', 'b2'): .07, ('aL', 'b3'): .05, ('aL', 'b6'): .06, ('aL', 'aC'): .07,
 ('aL', 'b4'): .04, ('aL', 'b5'): .04,
 ('bC', 'b1'): .06, ('bA', 'b1'): .04, ('bB', 'b1'): .04, ('b0', 'b1'): .05,
 ('a1', 'b1'): .05, ('a2', 'b1'): .06, ('a2', 'aL'): .04, ('a1', 'aC'): .05, ('a2', 'aC'): .05,
 ('bA', 'aC'): .05, ('bB', 'aC'): .05, ('bC', 'aC'): .05, ('b0', 'aC'): .04,
}
names = list(SSE)
for x in range(len(names)):
    for y in range(x + 1, len(names)):
        p = PRIOR.get((names[x], names[y]), 0.025)
        if p <= 0: continue
        for i in range(SSE[names[x]][0], SSE[names[x]][1] + 1):
            for j in range(SSE[names[y]][0], SSE[names[y]][1] + 1):
                hi, hj = H[aa(i)], H[aa(j)]
                for r, nm in ((i, names[x]), (j, names[y])):
                    if nm.startswith('a') and r not in HELIX_BURIED:
                        if r == i: hi *= 0.3
                        else: hj *= 0.3
                add(i, j, p * (0.15 + hi * hj) * F[aa(i)] * F[aa(j)])

# ---- 4. speculative Cys-Cys (possible metal site) pairs, low weight ----
cys = [i for i in range(1, L + 1) if aa(i) == 'C']
for x in range(len(cys)):
    for y in range(x + 1, len(cys)):
        add(cys[x], cys[y], 0.03)

# ---- 5. tiny background so that the list can always be filled ----
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        score[(i, j)] += 1e-4 * F[aa(i)] * F[aa(j)] * (0.2 + H[aa(i)] * H[aa(j)]) / (1 + abs(j - i) / 60)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_bc2093_contacts.txt')
with open(out, 'w') as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / top:.4f}\n")
print(L, len(ranked))
