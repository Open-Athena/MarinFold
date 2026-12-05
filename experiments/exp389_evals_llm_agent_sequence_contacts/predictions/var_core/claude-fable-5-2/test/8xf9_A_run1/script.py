#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_a1a09b (sequence only).

Assumed fold (from memory of the family, not looked up): class III periplasmic
siderophore/haem/B12 substrate-binding protein (FhuD / BtuF / FeuA-like):
  N-domain  : Rossmann-like parallel sheet, order b3-b2-b1-b4-b5
  backbone  : one long helix (131-153) joining the two lobes
  C-domain  : mixed sheet, order c2-c1-c3-c4 (c2 antiparallel hairpin with c1)
Scores are heuristic ranks (rough plausibility x residue-size factor),
NOT calibrated probabilities.
"""
import math, os

SEQ = ("SNTASKSLSPMPQIAGVTYYGDIPKQPKRVVSLASTYTGYLKKLDMNLVGVTSYDKKNPILAKTVKKAKQVAATDLEAITTLKPDLIVVGS"
       "TEENIKQLAEIAPVISIEARKRDYLQVLSDFGRIFNKEGKAKKWLKDWKTKTAAYEKEVKAVTGDKATFTIMGLYEKDVYLFGKDWGRGG"
       "EIIHQAFHYDAPEKVKTEVFKQGYLSLSQEVLPDYIGDYVVIAAEDDKTGSALYESKLWQSIPAVKKHHVIKVNANVFYFTDPLSLEYQLE"
       "TLREAILSSEN")
L = len(SEQ)
NPAIRS = 538

W = dict(F=1, W=1, Y=1, L=1, I=1, M=1, V=.9, K=.75, R=.75, E=.75, Q=.75,
         H=.6, N=.6, D=.6, T=.55, P=.5, S=.4, A=.4, C=.8, G=.02)
aa = lambda i: SEQ[i - 1]
fac = lambda i, j: math.sqrt(W[aa(i)] * W[aa(j)])

S = {}
def add(i, j, base, raw=False):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s = base if raw else base * fac(i, j)
    S[(i, j)] = max(S.get((i, j), 0), s)       # keep best evidence

def parallel(r1, d, r2, p_main=.55, p_alt=.30, p_off=.10):
    """parallel strands: residue i (range r1) sits beside i+d (range r2)."""
    for i in range(r1[0], r1[1] + 1):
        for dd, p in ((0, p_main), (-2, p_alt), (2, p_alt), (-1, p_off), (1, p_off)):
            j = i + d + dd
            if r2[0] - 1 <= j <= r2[1] + 1: add(i, j, p)

def anti(r1, r2, sums):
    """antiparallel strands: i pairs with j when i+j == sum."""
    for i in range(r1[0], r1[1] + 1):
        for j in range(r2[0], r2[1] + 1):
            if i + j in sums: add(i, j, sums[i + j])

def hs_anti(sres, hres, c, base):
    """strand/helix (or helix/helix) packed antiparallel: i+j ~ c."""
    for s in sres:
        for h in hres:
            add(s, h, base * (0.45 + 0.55 * math.exp(-((s + h - c) / 5.0) ** 2)))

def hs_par(sres, hres, d, base):
    for s in sres:
        for h in hres:
            add(s, h, base * (0.45 + 0.55 * math.exp(-((h - s - d) / 5.0) ** 2)))

def block(r1, r2, base):
    for i in r1:
        for j in r2: add(i, j, base)

# ---------------- secondary structure (buried positions) ----------------
b0 = [14, 17, 19, 20, 23]
b1 = [29, 30, 31, 32, 33];            a1 = [37, 40, 41, 44, 46]
b2 = [48, 49, 51, 52];                a2 = [60, 61, 64, 65]
b3 = [70, 71, 73];                    a3 = [76, 79, 80, 82]
b4 = [86, 87, 88, 89];                a4 = [96, 99, 100, 102, 103]
b5 = [105, 106, 107, 108];            a5 = [115, 116, 118, 119, 122, 125, 126]
bbN = [132, 135, 136, 139, 142, 143]; bbC = [143, 146, 147, 150, 153]
c1 = [158, 159, 160, 161, 162, 163];  c2 = [170, 171, 172, 173]
ac1 = [177, 183, 184, 187, 188];      ac2 = [205, 206, 208, 209, 212, 213]
c3 = [220, 221, 222, 223, 224, 225];  ac3 = [234, 235, 239, 240, 243, 246]
c4 = [250, 251, 252, 253, 254];       c5 = [258, 259, 260, 261]
act = [265, 267, 270, 271, 274, 278]

# ---------------- 1. beta-sheet ladders (highest confidence) ----------------
# N-domain, parallel, order b3-b2-b1-b4-b5; registry chosen so that the
# large hydrophobics (31,33 | 49,51 | 71,73 | 87,89 | 106,108) share one face.
parallel((29, 33), 18, (47, 52))                 # b1-b2
parallel((29, 33), 56, (85, 90))                 # b1-b4 (R29-D85 salt bridge)
parallel((85, 89), 19, (104, 109))               # b4-b5
parallel((47, 52), 22, (69, 74), .40, .22, .08)  # b2-b3 (b3 less certain)
add(29, 85, .50, raw=True)
# C-domain: c1-c3 and c3-c4 parallel
parallel((158, 163), 61, (219, 225), .50, .28, .12)
parallel((220, 225), 29, (249, 255), .50, .28, .10)
# c1/c2 hairpin, three possible registers
anti((158, 165), (169, 174), {333: .44, 335: .42, 334: .36, 331: .15, 337: .12, 332: .10, 336: .10})
# N-terminal hairpin and possible c4/c5 hairpin
anti((13, 19), (22, 27), {41: .16, 42: .12, 43: .10})
anti((249, 254), (257, 262), {511: .16, 512: .10, 513: .12})

# ---------------- 2. helix on strand inside beta-alpha-beta units ----------------
B = .30
hs_anti(b1, a1, 72, B);   hs_anti(a1, b2, 91, B)
hs_anti(b2, a2, 112, .24); hs_anti(a2, b3, 135, .24)
hs_anti(a3, b4, 167, B);  hs_anti(b1, a3, 110, .18)
hs_anti(b4, a4, 186, B);  hs_anti(a4, b5, 206, B)
hs_anti(b5, a5, 226, .24); hs_anti(b4, a5, 207, .16)
hs_anti(c2, ac1, 357, .22); hs_par(c1, ac1, 24.5, .14)
hs_anti(ac2, c3, 432, .26); hs_anti(c1, ac2, 370, .10)
hs_anti(c3, ac3, 462, .26); hs_anti(ac3, c4, 495, .28)
hs_anti(c4, act, 522, .16); hs_anti(c3, act, 494, .12); hs_anti(c1, act, 430, .06)
hs_anti(bbC, c1, 310, .14)

# ---------------- 3. helix-helix packing ----------------
hs_anti(a5, bbN, 261, .30)          # helix hairpin a5 / start of backbone helix
hs_anti(a5, bbC, 261, .12)
block(a1, a2, .10); block(a1, a5, .08); block(a3, a4, .10); block(a2, a3, .05)
block(a4, bbN, .04); block(a1, bbN, .05)
block(ac1, ac2, .08); block(ac2, ac3, .06); block(ac1, ac3, .05)
block(ac2, act, .07); block(ac1, act, .05); block(bbC, act, .10); block(bbC, ac3, .07)
block(ac3, c5, .10); block(c5, act, .12); block(ac3, act, .05); block(bbC, ac2, .05)
block(b0, b2 + b3, .07); block(b0, a3, .06); block(b0, a2, .05); block(b0, a1, .04)
# ligand-cleft residues at the C-terminal strand ends
for i, j, p in ((37, 54, .16), (54, 74, .08), (37, 91, .06), (111, 113 + 0, 0), (54, 111, .05),
                (177, 201, .08), (201, 259, .08), (177, 260, .06), (240, 259, .14),
                (240, 252, .14), (240, 223, .10), (113, 177, .04), (37, 113, .05)):
    if p: add(i, j, p)

# ---------------- output ----------------
ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))
if len(ranked) < NPAIRS:                       # generic filler (should not trigger)
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            if (i, j) not in S: ranked.append(((i, j), 0.01 * fac(i, j) / (1 + abs(j - i) / 50)))
    ranked = sorted(ranked, key=lambda kv: (-kv[1], kv[0]))
ranked = ranked[:NPAIRS]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_a1a09b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print(L, len(S), len(ranked))
