#!/usr/bin/env python3
"""Heuristic side-chain contact ranking for protein_000550 (sequence only).

Recognised as TANGO2 / DUF833 "NRDE" family -> assumed Ntn-hydrolase-like
(penicillin-V-acylase-like) alpha/beta/beta/alpha sandwich.  Scores are
heuristic ranks (sum of hypothesis weights), NOT calibrated probabilities.
"""
import math, os
from collections import defaultdict

SEQ = ("MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKLAALTNY"
       "LQPQLDWQARGRGELVTHFLTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTPG"
       "TYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNEEAQLPDPAIEDQGGEYVQPMLSKYAA"
       "VCVRCPGYGTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS")
L = len(SEQ)
N_OUT = 524
aa = lambda i: SEQ[i - 1]

# residue-type propensity to make side-chain contacts
RF = dict(G=0.05, A=0.6, S=0.6, T=0.75, P=0.55, D=0.7, N=0.75, C=0.9, H=0.9,
          E=0.9, Q=0.9, K=0.9, R=1.0, V=1.05, M=1.1, I=1.15, L=1.15, F=1.2,
          Y=1.15, W=1.2)
HYD = set("FWYLIMVC")

score = defaultdict(float)
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i >= 6 and 1 <= i and j <= L:
        score[(i, j)] += s

P_DIRECT, P_DIAG = 0.65, 0.22

def ladder(a, b, regs):
    """antiparallel strand pair; a,b = residue ranges, regs = {i+j sum: weight}"""
    for i in range(a[0], a[1] + 1):
        for j in range(b[0], b[1] + 1):
            p = 0.0
            for s, w in regs.items():
                d = abs(i + j - s)
                if d == 0: p += w * P_DIRECT
                elif d == 2: p += w * P_DIAG
            if p:
                add(i, j, p * math.sqrt(RF[aa(i)] * RF[aa(j)]) if 'G' not in (aa(i), aa(j))
                    else p * 0.05)

# ---- secondary structure assumed -------------------------------------
# b1 2-8, b2 17-27, b3 36-40, b4 45-52, b5 60-66, b6 69-76, a1 90-98, a2 101-112,
# b7 119-126, b8 132-138, b9 145-149, b10 152-157, a3 163-184, a4 186-199,
# b11 224-230, b12 236-245, b13 249-256, b14 265-274
# ---- local hairpins (most confident) ----------------------------------
ladder((237, 246), (249, 257), {495: .60, 494: .30, 493: .07, 496: .03})   # b12-b13 (DG turn)
ladder((59, 66), (68, 76), {134: .50, 135: .30, 133: .20})                 # b5-b6 (TRG turn)
ladder((119, 128), (131, 140), {260: .50, 259: .25, 261: .20, 258: .05})   # b7-b8 (AKG turn)
ladder((2, 9), (17, 28), {25: .07, 26: .18, 27: .25, 28: .12, 29: .28, 30: .10})  # b1-b2
ladder((249, 257), (264, 274), {522: .30, 520: .13, 524: .10, 521: .06, 523: .06})  # b13-b14
ladder((223, 231), (235, 244), {466: .22, 467: .10, 465: .08, 464: .05, 468: .05})  # b11-b12
ladder((132, 138), (145, 150), {283: .22, 284: .13, 282: .12, 285: .08, 281: .05})  # b8-b9
ladder((35, 41), (44, 51), {85: .25, 86: .15, 84: .10})                    # b3-b4
# ---- non-local sheet pairings (Ntn-fold memory, lower confidence) -----
ladder((2, 8), (151, 157), {159: .25, 158: .08, 160: .08, 157: .05, 161: .04})  # b1-b10
ladder((152, 157), (224, 230), {382: .13, 380: .07, 384: .05, 381: .05, 383: .05})  # b10-b11
ladder((152, 157), (236, 242), {394: .04, 396: .03, 392: .02, 393: .015, 395: .015})  # alt b10-b12
ladder((45, 53), (59, 66), {112: .08, 111: .07, 113: .07, 110: .04, 114: .04})  # b4-b5
ladder((60, 66), (145, 150), {210: .05, 211: .05, 212: .05, 209: .025, 213: .025})  # b5-b9
ladder((19, 26), (35, 41), {61: .04, 60: .04, 62: .04, 59: .015, 63: .015})  # b2-b3
ladder((69, 76), (119, 126), {195: .03, 194: .03, 196: .03})               # alt b6-b7

# ---- active-site cluster (Cys2 nucleophile, NRDE, oxyanion Asn75/Asn157, Arg165)
for i, j, s in [(2, 75, .20), (2, 157, .10), (75, 157, .12), (2, 165, .12), (2, 27, .08),
                (2, 26, .08), (2, 25, .05), (27, 165, .06), (26, 75, .07), (25, 75, .05),
                (157, 165, .08), (75, 165, .08), (28, 165, .06), (27, 75, .05),
                (26, 157, .05), (2, 76, .06), (2, 61, .05), (27, 61, .04), (2, 153, .03)]:
    add(i, j, s)

# ---- helix hairpins ------------------------------------------------------
def helix_pair(h1, h2, s0, w, sig=2.5):
    for i in range(h1[0], h1[1] + 1):
        for j in range(h2[0], h2[1] + 1):
            f = math.exp(-((i + j - s0) ** 2) / (2 * sig * sig))
            hf = (1.0 if aa(i) in HYD else 0.45) * (1.0 if aa(j) in HYD else 0.45)
            add(i, j, w * f * hf * math.sqrt(RF[aa(i)] * RF[aa(j)]))
helix_pair((165, 184), (187, 199), 371, 0.13)   # a3-a4 antiparallel
helix_pair((90, 98), (101, 112), 199, 0.07)     # a1-a2

# ---- generic layer packing (weak) ----------------------------------------
def pack(A, B, w):
    for i in A:
        for j in B:
            if aa(i) in HYD and aa(j) in HYD:
                add(i, j, w * RF[aa(i)] * RF[aa(j)])
sheetI_in = [2, 4, 6, 8, 21, 23, 153, 155, 227, 229, 241, 243, 250, 252, 270, 272, 274]
sheetI_out = [3, 5, 18, 20, 22, 242, 244, 224, 228, 265]
sheetII = [61, 62, 64, 70, 73, 76, 119, 121, 122, 126, 133, 134, 135, 136, 137, 146, 147, 148,
           36, 39, 40, 46, 47, 50]
a12 = [91, 92, 95, 96, 100, 103, 105, 106, 109, 111, 115, 116]
a34 = [164, 167, 168, 169, 173, 174, 175, 178, 184, 188, 189, 190, 193, 194, 196, 197]
tail = [204, 209, 216, 217, 220, 221]
pack(sheetI_in, sheetII, 0.022)
pack(sheetI_out, a34, 0.026)
pack(sheetI_in, a34, 0.014)
pack(sheetII, a12, 0.026)
pack(tail, a34, 0.016)
pack(tail, sheetI_out, 0.012)
pack(a12, a34, 0.006)
# bottom-end proximity bonus: b6 C-term over b1/b2 start, b5 start likewise
for i in (4, 6, 21, 23, 22, 24):
    for j in (73, 76, 61, 62):
        add(i, j, 0.02)

# ---- output ---------------------------------------------------------------
ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
if len(ranked) < N_OUT:  # filler: any hydrophobic long-range pairs
    seen = set(score)
    for i in range(1, L + 1):
        for j in range(i + 24, L + 1):
            if (i, j) not in seen and aa(i) in HYD and aa(j) in HYD:
                ranked.append(((i, j), 1e-4 * RF[aa(i)] * RF[aa(j)]))
    ranked.sort(key=lambda kv: (-kv[1], kv[0]))
ranked = ranked[:N_OUT]
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_000550_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s / top:.4f}\n")
print(L, len(ranked), len(score))
