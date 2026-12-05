#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_000550 (sequence only).

Model: Ntn-hydrolase-like alpha/beta/beta/alpha sandwich (TANGO2 / "NRDE" family,
remembered as resembling choloylglycine hydrolases / proteasome subunits).
Strands are placed on two flat sheets; ladders (pairs of neighbouring strands)
are given a register (i + j = S for antiparallel pairs) and a confidence.
Scores are heuristic ranks, NOT probabilities.
"""
import math, os

SEQ = ("MCIIFFKFDPRPVSKNAYRLILAANRDEFYSRPSKLADFWGNNNEILSGLDMEEGKEGGTWLGISTRGKLAALTNY"
       "LQPQLDWQARGRGELVTHFLTTDVDSLSYLKKVSMEGHLYNGFNLIAADLSTAKGDVICYYGNRGEPDPIVLTPG"
       "TYGLSNALLETPWRKLCFGKQLFLEAVERSQALPKDVLIASLLDVLNNEEAQLPDPAIEDQGGEYVQPMLSKYAA"
       "VCVRCPGYGTRTNTIILVDADGHVTFTERSMMDKDLSHWETRTYEFTLQS")
L = len(SEQ)
NPAIRS = 524
aa = lambda i: SEQ[i - 1]

# residue-type propensity to make side-chain contacts
TYPE = dict(G=0.12, A=0.6, S=0.55, T=0.7, P=0.45, N=0.7, D=0.7, C=0.9, H=0.85)
tf = lambda i: TYPE.get(aa(i), 1.0)

scores = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    s *= tf(i) * tf(j)
    a, b = aa(i), aa(j)
    if (a in "DE" and b in "DE") or (a in "KR" and b in "KR"): s *= 0.4   # like charges
    if s > scores.get((i, j), 0): scores[(i, j)] = s

# ---- strands: name -> (first, last) -------------------------------------
STR = dict(A=(2, 8), B=(17, 30), C=(35, 40), D=(45, 52), E=(60, 66), F=(69, 75),
           G=(119, 125), H=(132, 137), I=(145, 149), J=(152, 157),
           K=(224, 231), Lc=(237, 245), M=(249, 257), N=(266, 274))

# ---- antiparallel ladders: (s1, s2, S=i+j, confidence) --------------------
LADDERS = [
    ("E", "F", 135, 0.95),   # tight RG hairpin, ends in oxyanion Asn75
    ("Lc", "M", 495, 0.90),  # DG hairpin
    ("A", "B", 26, 0.88),    # N-terminal nucleophile hairpin
    ("G", "H", 257, 0.85),
    ("K", "Lc", 468, 0.80),
    ("I", "J", 301, 0.80),   # PG turn
    ("C", "D", 86, 0.60),
    ("M", "N", 522, 0.58),
    ("J", "E", 217, 0.60),   # sheet II: G-H-I-J-E-F
    ("H", "I", 282, 0.58),
    ("B", "C", 65, 0.45),
    ("A", "K", 233, 0.45),   # sheet I: N-M-L-K-A-B-C-D
]
ALT = [("M", "N", 524, 0.38), ("K", "Lc", 467, 0.35), ("A", "B", 28, 0.40),
       ("Lc", "M", 494, 0.35), ("C", "D", 85, 0.25), ("B", "C", 64, 0.25),
       ("G", "H", 256, 0.25), ("G", "H", 258, 0.25)]

def ladder(s1, s2, S, conf, hedge=True):
    a1, b1 = STR[s1]; a2, b2 = STR[s2]
    for i in range(a1 - 1, b1 + 2):
        for j in range(a2 - 1, b2 + 2):
            k = abs(i + j - S)
            inside = (a1 <= i <= b1) and (a2 <= j <= b2)
            f = {0: 1.0, 2: 0.42, 1: 0.2}.get(k)
            if f is None or (k and not hedge): continue
            add(i, j, conf * f * (1.0 if inside else 0.6))

for l in LADDERS: ladder(*l)
for l in ALT: ladder(*l, hedge=False)

# ---- flat two-sheet coordinates (col*4.8 A, row*3.3 A), y=0 = active-site end
COL2 = dict(G=-3, H=-2, I=-1, J=0, E=1, F=2)                    # sheet II (z=+)
COL1 = dict(N=-3, M=-2, Lc=-1, K=0, A=1, B=2, C=3, D=4)         # sheet I  (z=-)
ROW = dict(J=lambda i: 157 - i, I=lambda i: i - 144, H=lambda i: 138 - i,
           G=lambda i: i - 119, E=lambda i: i - 60, F=lambda i: 75 - i,
           A=lambda i: i - 2, B=lambda i: 24 - i, K=lambda i: 231 - i,
           Lc=lambda i: i - 237, M=lambda i: 258 - i, N=lambda i: i - 264,
           C=lambda i: i - 41, D=lambda i: 45 - i)
pos1, pos2 = {}, {}
for s, (a, b) in STR.items():
    for i in range(a, b + 1):
        (pos1 if s in COL1 else pos2)[i] = ((COL1 if s in COL1 else COL2)[s], ROW[s](i))

# sandwich interior = even rows on both sheets (Cys2, Asn75, Asn157 face)
for i, (x1, y1) in pos1.items():
    if y1 % 2: continue
    for j, (x2, y2) in pos2.items():
        if y2 % 2: continue
        d2 = ((x1 - x2) * 4.8) ** 2 + ((y1 - y2) * 3.3) ** 2
        pol = 0.45 if (aa(i) in "DEKRNQ" or aa(j) in "DEKRNQ") else 1.0  # interior is apolar
        add(i, j, 0.40 * pol * math.exp(-d2 / 40.0))

# active-site cluster (catalytic residues share a site)
for i, j, s in [(2, 157, 0.75), (2, 75, 0.70), (2, 26, 0.65), (75, 157, 0.6),
                (26, 157, 0.35), (26, 75, 0.35), (2, 60, 0.4), (27, 60, 0.2),
                (2, 186, 0.25), (26, 186, 0.2), (2, 230, 0.3)]:
    scores[(i, j)] = max(scores.get((i, j), 0), s)

# ---- helices on the outer faces (odd rows of each sheet) -------------------
def helix_pack(helix, sheetpos, conf):
    for h, (hx, hy) in helix.items():
        for j, (x, y) in sheetpos.items():
            if y % 2 == 0: continue
            d2 = ((hx - x) * 4.8) ** 2 + ((hy - y) * 3.3) ** 2
            add(h, j, conf * math.exp(-d2 / 60.0))

HYD = set("AVILMFWYC")
a2 = {h: (-0.5, (h - 164) * 0.45) for h in range(164, 182) if aa(h) in HYD}
a3 = {h: (1.5, 7 - (h - 186) * 0.45) for h in range(186, 200) if aa(h) in HYD}
helix_pack(a2, pos1, 0.26); helix_pack(a3, pos1, 0.30)
h1 = {h: (2.2 - (h - 90) * 0.31, 3) for h in range(90, 100) if aa(h) in HYD}
h2 = {h: (-0.8 - (h - 101) * 0.31, 3) for h in range(101, 112) if aa(h) in HYD}
helix_pack(h1, pos2, 0.24); helix_pack(h2, pos2, 0.24)
# antiparallel alpha2/alpha3 pair
for i in a2:
    for j in a3:
        k = abs(i + j - 365.5)
        if k <= 2.6: add(i, j, 0.30 if k < 1 else 0.18)
# alpha1 / alpha1' elbow
for i, j in [(92, 103), (95, 103), (96, 103), (95, 106), (91, 100), (96, 106)]:
    add(i, j, 0.15)

# ---- low-rank filler so the list always reaches NPAIRS ---------------------
core = [i for i in range(1, L + 1) if aa(i) in "VILMFWYC"]
for a in core:
    for b in core:
        if b - a >= 24: add(a, b, 0.004 + 0.002 * math.exp(-abs(b - a - 60) / 80.0))

ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:NPAIRS]
assert len(ranked) == NPAIRS
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_000550_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write(f"{i} {j} {s:.4f}\n")
print("wrote", out, len(ranked))
