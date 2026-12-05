#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_7469ad (sequence only).

Assumed fold (from memory of the family, not looked up): ferredoxin-NADP+
reductase-like / NOX-FRE type dehydrogenase module:
  FAD domain  : 6-stranded antiparallel barrel, strand order 1-2-5-4-3-6(-1), one helix
  NAD domain  : Rossmann-like parallel sheet, order 3-2-1-4-5 (C-A-B / A-D-E naming below)
Scores are heuristic ranks (noisy-OR of register hypotheses x residue-size weights),
NOT calibrated probabilities.
"""
import os
SEQ = ("QKISFPYLGKITHLKRLNHDTREIQIHLSRPFNYQSGQFAFLKIFQEGFESAPHPFSISGGHGQTLYFTVKTSGDHTKNIYDNLQAGSKVTLDRAYGHMIIEEGRENQVWIAGGIGITPFISYIREHPILDKQVHFYYSFRGDENAVYLDLLRNYAQKNPNFELHLIDSTKDGYLNFEQKEVPEHATVYMCGPISMMKALAKQIKKQNPKTELIYEGWKFK")
L = len(SEQ); N = 420
W = dict(G=0.03, A=0.45, S=0.45, T=0.6, P=0.4, D=0.5, N=0.5, C=0.7, H=0.75, K=0.7, R=0.8,
         E=0.7, Q=0.7, V=0.92, I=1, L=1, M=1, F=1, Y=1, W=1)
w = lambda i: W[SEQ[i-1]]
P = {}
def add(i, j, s, weight=True):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    if weight: s *= (w(i)*w(j))**0.75
    s = min(s, 0.97)
    P[(i, j)] = 1 - (1 - P.get((i, j), 0.0))*(1 - s)   # noisy-OR

def anti(lo, hi, jlo, jhi, regs, direct=0.8, diag=0.28):
    """antiparallel ladder: strand1 lo..hi, strand2 jlo..jhi, regs={i+j sum: prob}"""
    for S, p in regs.items():
        for i in range(lo, hi+1):
            j = S - i
            if jlo <= j <= jhi: add(i, j, p*direct)
            for d in (-2, 2):
                if jlo <= j+d <= jhi: add(i, j+d, p*diag)

def para(lo, hi, jlo, jhi, regs, direct=0.65, diag=0.28):
    """parallel ladder: regs={j-i offset: prob}"""
    for off, p in regs.items():
        for i in range(lo, hi+1):
            j = i + off
            if jlo <= j <= jhi: add(i, j, p*direct)
            for d in (-2, 2):
                if jlo <= j+d <= jhi: add(i, j+d, p*diag)

# ---------------- FAD-binding barrel ----------------
# b1 7-17, b2 22-29, b3 38-45, b4 54-59, b5 64-71, helix 74-85, b6 88-94
anti(8, 17, 21, 30, {39: 0.60, 38: 0.20, 40: 0.12})          # b1-b2 hairpin
anti(22, 29, 64, 71, {94: 0.45, 92: 0.25, 96: 0.25})         # b2-b5
anti(53, 59, 64, 72, {123: 0.60, 125: 0.22})                 # b4-b5 hairpin (F56/Y67 outward, FAD face)
anti(38, 46, 53, 59, {97: 0.33, 99: 0.33, 101: 0.15})        # b3-b4
anti(38, 45, 88, 95, {134: 0.40, 132: 0.28, 136: 0.18})      # b3-b6
anti(6, 14, 88, 96, {103: 0.33, 101: 0.30, 99: 0.15})        # b6-b1 (barrel closure)
core = [11, 13, 24, 26, 28, 40, 42, 44, 55, 57, 66, 68, 70, 90, 92]   # inward-facing
for a in core:
    for b in core:
        if a < b: add(a, b, 0.13)
# barrel-capping helix (I80,Y81,L84) on the b5/b6/b3/b2 end
for h, s in ((80, 0.20), (81, 0.13), (84, 0.20), (77, 0.08)):
    for b in (22, 24, 26, 44, 45, 46, 68, 70, 72, 88, 90, 92):
        add(h, b, s)
# outward aromatic cluster on FAD face + loop 46-53, N-term tail, C-term aromatic
for a, b, s in ((41, 49, .15), (45, 49, .1), (49, 56, .15), (39, 49, .1), (56, 220, .15), (56, 218, .15),
                (67, 220, .1), (67, 218, .1), (57, 191, .08), (3, 14, .12), (5, 14, .12), (5, 16, .1),
                (3, 12, .08), (5, 12, .08), (7, 96, .15), (54, 71, .15), (54, 77, .12), (71, 77, .12),
                (96, 99, 0), (99, 109, .1), (100, 134, .1), (101, 109, .1), (99, 111, .08)):
    add(a, b, s)

# ---------------- NAD-binding Rossmann-like domain ----------------
# bA 108-113, aA 119-127, bB 134-140, aB 146-158, bC 162-168, loop 170-186, bD 187-191, aD 193-206, bE 212-216
para(108, 113, 133, 141, {25: 0.45, 27: 0.25, 23: 0.12, 26: 0.08, 24: 0.08})   # A-B
para(134, 141, 161, 168, {28: 0.45, 26: 0.25, 30: 0.18, 27: 0.05, 29: 0.05})   # B-C
para(108, 113, 186, 192, {78: 0.40, 80: 0.25, 76: 0.12, 79: 0.15, 77: 0.05})   # A-D
para(186, 191, 211, 217, {25: 0.50, 27: 0.15, 23: 0.15, 24: 0.08, 26: 0.08})   # D-E
manual = [
 # aA on bA / bB  (face F: V109 I111 | V134 F136 Y138 F140)
 (111,120,.40),(111,121,.30),(109,124,.35),(111,124,.30),(109,121,.20),(109,127,.20),(109,129,.20),
 (109,130,.20),(111,117,.25),(109,117,.10),(111,123,.10),
 (120,138,.30),(121,138,.30),(124,136,.35),(121,136,.30),(120,136,.20),(124,134,.30),(124,138,.20),
 (127,134,.25),(121,140,.20),(120,140,.25),(117,138,.15),(117,140,.15),
 # aB on bB / bC  (F162 L164 L166)
 (140,147,.35),(140,148,.25),(138,151,.35),(138,148,.25),(138,147,.20),(136,151,.30),(136,155,.35),
 (136,152,.20),(138,152,.20),(134,155,.30),(140,151,.20),(134,158,.10),
 (147,166,.30),(151,166,.25),(151,164,.35),(152,164,.25),(148,166,.25),(155,162,.35),(155,164,.25),
 (152,162,.25),(151,162,.20),(148,164,.15),(156,162,.15),(149,166,.10),(148,168,.15),(147,168,.12),
 # aA - aB
 (124,151,.20),(120,147,.20),(121,147,.20),(124,155,.20),(120,151,.20),(123,151,.10),(127,155,.15),
 (121,151,.20),(123,147,.10),(123,148,.15),(129,155,.15),(130,155,.15),(130,158,.12),(124,148,.12),
 # aD on bD / bE / bA (face B: W110 A112 | V188 M190 | L213 Y215)
 (190,197,.35),(188,197,.20),(188,200,.30),(188,201,.25),(190,196,.15),(188,204,.25),(190,200,.15),
 (197,215,.30),(194,215,.30),(200,213,.35),(201,213,.25),(200,215,.25),(204,213,.30),(197,213,.20),
 (204,211,.20),(194,218,.20),(197,218,.20),
 (110,197,.20),(110,200,.25),(110,201,.20),(110,204,.15),(112,194,.15),(112,197,.20),
 # crossover loop 170-186 on face B over bC/bB/bA
 (137,174,.20),(137,175,.20),(137,177,.25),(167,174,.25),(167,175,.25),(167,177,.20),(165,177,.20),
 (165,175,.15),(135,177,.20),(110,177,.25),(110,175,.20),(110,174,.15),(110,182,.20),(135,182,.20),
 (137,182,.15),(139,174,.10),(163,171,.12),(165,174,.15),(177,204,.15),(182,204,.15),(182,201,.15),
 (182,200,.15),(177,201,.15),(177,200,.12),(175,182,.12),(174,182,.10),
]
for a, b, s in manual: add(a, b, s)

# weak generic fallback so that the list always reaches N lines
HYD = set("VILMFYW")
for i in range(1, L+1):
    for j in range(i+6, L+1):
        if (i, j) not in P and SEQ[i-1] in HYD and SEQ[j-1] in HYD:
            same = (i <= 104) == (j <= 104)
            P[(i, j)] = 0.004*(1.5 if same else 0.5) / (1 + abs(j-i)/60)

ranked = sorted(P.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_7469ad_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        assert i < j and j - i >= 6
        f.write(f"{i} {j} {s:.4f}\n")
print(L, len(ranked))
for (i, j), s in ranked[:60]:
    print(i, SEQ[i-1], j, SEQ[j-1], round(s, 3))
