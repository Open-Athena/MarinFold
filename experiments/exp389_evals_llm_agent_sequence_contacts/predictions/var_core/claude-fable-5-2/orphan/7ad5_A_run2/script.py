#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_578de4 (sequence only).
Scores are heuristic ranks, not probabilities.

Model: N-term beta hairpin A/A' (5-9, 12-15); helix 22-37 (CxxxC); antiparallel
meander C(44-51)-D(55-62)-E(69-84)-F(88-97)-G(108-113)-G'(117-121).
Cys-stabilised alpha/beta motif: C22-C69, C26-C71; third disulfide C3-C119.
"""
seq = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSDPKCSC"
       "TWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(seq); N = 230
aa = lambda i: seq[i-1]
SIZE = dict(G=0.1, A=0.6, S=0.6, T=0.72, P=0.5, C=0.85, D=0.7, N=0.75, H=0.9,
            E=0.9, Q=0.92, K=0.92, R=0.97, V=1.0, I=1.05, L=1.05, M=1.03,
            F=1.05, Y=1.03, W=1.08)
f = lambda i: SIZE[aa(i)]
S = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    S[(i, j)] = max(S.get((i, j), 0), s) + (0.03 if (i, j) in S else 0)

def ladder(total, lo, hi, base, diag=0.5, jlo=1, jhi=L):
    """antiparallel ladder: residue i pairs with total-i, for i in lo..hi."""
    for i in range(lo, hi + 1):
        j = total - i
        if not (jlo <= j <= jhi): continue
        add(i, j, base * f(i) * f(j))
        if diag:
            for d in (-2, 2):
                if jlo <= j + d <= jhi:
                    add(i, j + d, base * diag * f(i) * f(j + d))

# --- beta hairpins (most confident) ---
ladder(173, 75, 83, 0.92, jlo=89, jhi=98)          # E-F, 2-residue turn E86-N87
ladder(172, 76, 83, 0.28, diag=0, jlo=89, jhi=97)  # alt register
ladder(107, 45, 50, 0.88, jlo=55, jhi=63)          # C-D, turn G53-N54
ladder(106, 44, 50, 0.22, diag=0, jlo=55, jhi=63)
ladder(108, 45, 51, 0.22, diag=0, jlo=55, jhi=63)
# --- D-E antiparallel (6-res loop), buried faces: D even / E odd ---
ladder(131, 55, 62, 0.42, jlo=68, jhi=77)
ladder(133, 55, 62, 0.30, diag=0, jlo=69, jhi=78)
ladder(129, 55, 62, 0.28, diag=0, jlo=67, jhi=75)
ladder(132, 55, 62, 0.14, diag=0, jlo=69, jhi=78)
# --- C-terminal hairpin G-G' (two registers) ---
ladder(231, 109, 114, 0.46, diag=0.4, jlo=117, jhi=121)
ladder(230, 109, 113, 0.42, diag=0, jlo=117, jhi=121)
# --- F-G (meander neighbour or face-to-face packing) ---
ladder(203, 89, 97, 0.36, diag=0.6, jlo=106, jhi=114)
# --- N-terminal hairpin A/A' ---
ladder(21, 4, 8, 0.36, diag=0, jlo=12, jhi=17)
ladder(22, 4, 8, 0.14, diag=0, jlo=12, jhi=18)
# --- weak alternative: A next to C (cystatin-like) ---
ladder(57, 5, 12, 0.12, diag=0, jlo=44, jhi=51)

# --- disulfides ---
for i, j, s in [(22, 69, .84), (26, 71, .84), (3, 119, .78), (22, 71, .30),
                (26, 69, .30), (3, 22, .12), (26, 119, .10), (3, 69, .10),
                (3, 71, .10), (69, 119, .08), (71, 119, .08)]:
    add(i, j, s)
# --- helix (22-37) lying on E (69-77) and D ---
for i, j, s in [(29, 73, .46), (29, 71, .34), (26, 73, .36), (25, 71, .30),
                (25, 69, .30), (30, 73, .30), (33, 73, .30), (33, 75, .30),
                (37, 77, .36), (37, 75, .26), (33, 77, .26), (36, 77, .20),
                (30, 75, .20), (34, 77, .15), (37, 81, .16), (25, 60, .30),
                (29, 58, .25), (29, 60, .25), (25, 62, .20), (29, 56, .25),
                (33, 56, .25), (37, 56, .22), (36, 56, .15), (32, 56, .15),
                (21, 69, .2), (22, 67, .15), (23, 69, .15), (26, 60, .2),
                (22, 62, .15)]:
    add(i, j, s)
# --- I41/I42 linker over the C/D face and the helix ---
for i, j, s in [(42, 49, .30), (41, 49, .25), (42, 51, .25), (41, 58, .25),
                (42, 58, .20), (41, 56, .25), (42, 56, .25), (29, 42, .25),
                (25, 42, .20), (29, 41, .25), (33, 41, .20), (26, 41, .15),
                (33, 42, .15), (41, 60, .15), (42, 60, .15), (41, 73, .15),
                (42, 73, .15), (45, 73, .14), (49, 73, .16), (37, 45, .12)]:
    add(i, j, s)
# --- around the C3-C119 staple ---
for i, j, s in [(5, 117, .18), (6, 117, .2), (6, 120, .2), (4, 119, .15),
                (3, 117, .15), (3, 120, .15), (4, 118, .15), (1, 119, .12),
                (2, 120, .12), (6, 119, .15), (3, 112, .2), (3, 111, .15),
                (5, 112, .15), (3, 110, .12)]:
    add(i, j, s)
# --- second core: far face of E2/F (+I57,Y48) vs A, A', G, G' ---
s1 = {78: 1.2, 80: 1.1, 93: 1.2, 89: 1.0, 91: 1.1, 95: 1.1, 76: 1.0, 84: 1.0,
      82: 0.6, 57: 0.8, 48: 0.8, 97: 0.5}
s2 = {6: 1.0, 8: 1.0, 12: 0.9, 14: 1.0, 108: 1.1, 110: 1.1, 112: 1.1,
      117: 0.9, 120: 0.9}
for i, a in s1.items():
    for j, b in s2.items():
        add(i, j, 0.17 * a * b)
for i in (6, 8, 12, 14):                      # A hairpin vs G hairpin
    for j in (108, 110, 112, 117, 120):
        add(i, j, 0.16)

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))
assert len(ranked) >= N, len(ranked)
top = ranked[:N]
mx = top[0][1]
with open("protein_578de4_contacts.txt", "w") as fh:
    for (i, j), s in top:
        fh.write(f"{i} {j} {s / mx:.4f}\n")
print(len(ranked), "candidates;", N, "written")
