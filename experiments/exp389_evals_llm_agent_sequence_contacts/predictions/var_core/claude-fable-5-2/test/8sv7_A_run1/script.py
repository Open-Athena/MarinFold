#!/usr/bin/env python3
"""Heuristic contact prediction for protein_000550 (TANGO2-like, NRDE family, Ntn-hydrolase-like
alpha/beta/beta/alpha sandwich assumed).  Sequence-only: secondary structure and strand pairing
are assigned by hand from hydrophobic periodicity + remembered Ntn-hydrolase topology; every
strand pairing gets a distribution over registers, and pair scores are
P(pairing) * sum_r P(register r) * geometry(i+j-r) * side-chain-size factor.
Scores are heuristic ranks, not calibrated probabilities."""
from collections import defaultdict
import math, os

SEQ = ("MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKLAALTNYLQPQLDWQARGRGELVTHF"
       "LTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTPGTYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVL"
       "IASLLDVLNNEEAQLPDPAIEDQGGEYVQPMLSKYAAVCVRCPGYGTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS")
L = len(SEQ)
NPAIRS = 524
W = dict(F=1.0, W=1.0, Y=1.0, L=1.0, I=1.0, M=1.0, V=0.9, K=0.8, R=0.9, E=0.8, Q=0.8, H=0.85,
         C=0.75, T=0.6, N=0.6, D=0.6, P=0.45, S=0.45, A=0.5, G=0.05)
aa = lambda i: SEQ[i - 1]
size = lambda i, j: W[aa(i)] * W[aa(j)]
score = defaultdict(float)

def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    score[(i, j)] = 1 - (1 - score[(i, j)]) * (1 - min(s, 0.95))   # noisy-OR

def ladder(r1, r2, p, regs, diag=0.2):
    """antiparallel ladder; regs = {i+j sum: prob}"""
    for i in range(r1[0], r1[1] + 1):
        for j in range(r2[0], r2[1] + 1):
            g = 0.0
            for s, pr in regs.items():
                d = abs(i + j - s)
                g += pr * (1.0 if d == 0 else diag if d == 2 else 0.0)
            if g > 0: add(i, j, p * g * size(i, j))

# ---- sheet I (order: S8 - S1 - S2 - S9 - S10 - S11 - S12), all antiparallel
ladder((2, 9), (17, 27), 0.90, {27: .50, 26: .20, 28: .20, 25: .05, 29: .05})        # S1/S2 hairpin
ladder((2, 8), (151, 160), 0.75, {159: .40, 157: .20, 161: .15, 158: .10, 160: .15})  # S1/S8
ladder((17, 25), (223, 230), 0.60, {249: .25, 247: .20, 251: .15, 248: .20, 250: .20})# S2/S9
ladder((222, 230), (237, 245), 0.75, {467: .40, 468: .20, 466: .20, 469: .10, 465: .10})  # S9/S10
ladder((237, 244), (249, 256), 0.90, {494: .40, 493: .35, 495: .20, 492: .05})        # S10/S11
ladder((249, 257), (264, 274), 0.70, {522: .45, 520: .15, 524: .15, 521: .10, 523: .15})  # S11/S12
# ---- sheet II (order: S8a - S7 - S6 - S3 - S4 - S4' - S5, least certain part)
ladder((59, 65), (69, 76), 0.90, {134: .45, 135: .40, 133: .08, 136: .07})            # S4'/S5 hairpin
ladder((118, 127), (132, 141), 0.85, {260: .30, 261: .25, 259: .20, 258: .10, 257: .10, 262: .05})  # S6/S7
ladder((34, 40), (45, 51), 0.70, {85: .35, 86: .20, 84: .15, 83: .15, 87: .15})       # S3/S4 hairpin
ladder((132, 138), (144, 150), 0.55, {281: .25, 282: .25, 283: .25, 284: .15, 280: .10})  # S7/S8a
ladder((45, 50), (60, 65), 0.35, {110: .35, 111: .25, 109: .25, 112: .075, 108: .075})    # S4/S4' (alt A)
ladder((45, 50), (69, 75), 0.25, {118: .2, 119: .2, 120: .2, 121: .2, 117: .1, 122: .1})  # S4/S5 (alt B)
ladder((35, 40), (119, 126), 0.45, {160: .25, 161: .2, 159: .2, 158: .15, 162: .1, 157: .1})  # S3/S6
ladder((28, 32), (119, 126), 0.12, {150: .2, 151: .2, 152: .2, 149: .2, 153: .2})

# ---- active-site cluster (by analogy with Cys/Arg/Asp/Asn/Asn/Arg of choloylglycine hydrolases)
for i, j, s in [(2, 157, .15), (2, 75, .28), (2, 27, .22), (2, 26, .12), (2, 165, .12), (75, 157, .12),
                (27, 165, .06), (2, 164, .05), (26, 75, .05), (4, 73, .06), (3, 73, .04), (25, 157, .05)]:
    add(i, j, s)

# ---- helix hairpins
def hpin(h1, h2, centre, width, p):
    for i in h1:
        for j in h2:
            add(i, j, p * math.exp(-((i + j - centre) / width) ** 2) * size(i, j))
hpin([164, 167, 168, 171, 174, 175, 177, 178, 181, 182], [188, 189, 190, 193, 194, 196, 197], 368, 2.5, 0.22)  # H3/H4
hpin([91, 92, 95, 96, 98], [103, 105, 106, 109, 110], 200, 3.0, 0.16)                                         # H1/H2

# ---- helix / sheet packing (filler, low confidence)
def block(a, b, p):
    for i in a:
        for j in b: add(i, j, p * size(i, j))
block([164, 167, 168], [3, 5, 22, 24, 155], .05)
block([169, 171, 173, 174, 175], [5, 7, 20, 153], .05)
block([178, 181], [7, 18, 20], .05)
block([188, 189, 190], [18, 20, 229, 238], .05)
block([193, 194], [20, 22, 227, 229, 240, 242], .05)
block([196, 197], [22, 24, 225, 227, 242, 244], .05)
block([91, 92, 95, 96], [70, 73, 62, 64, 61, 46, 47, 50], .04)
block([103, 106, 109, 105, 111], [119, 121, 122, 126, 134, 136, 36, 39, 40, 46, 47], .04)
block([76, 77, 81, 83], [91, 92, 95, 96, 29, 30], .04)
block([29, 30], [36, 39, 40, 119, 121], .04)
block([204, 209, 216, 217, 220, 221], [190, 193, 194, 197, 227, 229, 241, 243], .03)
block([115, 116], [134, 136, 137, 103, 106], .04)
# sheet I inner face against sheet II
block([4, 6, 8, 21, 23, 228, 226, 224, 155, 153], [119, 121, 122, 123, 36, 39, 40, 70, 73, 134, 136], .03)

# ---- generic fallback so the list is always long enough
HYD = set("FWYLIMVC")
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) not in score and aa(i) in HYD and aa(j) in HYD:
            score[(i, j)] = 1e-4 * size(i, j) / (1 + abs(j - i) / 50.0)

ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
assert len(ranked) == NPAIRS
top = ranked[0][1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_000550_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s / top * 0.95:.4f}\n")
print(L, len(ranked))
