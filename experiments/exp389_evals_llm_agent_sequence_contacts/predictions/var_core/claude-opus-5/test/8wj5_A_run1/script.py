#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_8dd5eb (140 aa) from sequence alone.

Approach
--------
1. Burial / periodicity analysis (hydrophobic moment at 100 deg and 170 deg in a
   9-residue window) to split the chain into helices, strands and loops.
2. An assumed topology: an alpha+beta "cone" (NTF2 / SnoaL-like) -- a curved
   antiparallel beta-meander built from the C-terminal half, with the long
   N-terminal helix and two further helices packing on its concave face.
3. Explicit beta-ladder registers -> cross-strand side-chain pairs.
4. Helix-helix and helix-sheet packing from matched hydrophobic faces.
5. Generic filler: local hydrophobic pairs and surface salt bridges.

Scores are heuristic ranks, not calibrated probabilities.
"""
import math

SEQ = ("GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFF"
       "NDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS")
L = len(SEQ)
NPAIRS = 266
MINSEP = 6

def aa(i):            # 1-based
    return SEQ[i-1]

# ---------------------------------------------------------------- propensities
# how often a residue type makes a side-chain contact (heuristic)
TW = {'G':0.06,'A':0.40,'S':0.45,'T':0.55,'P':0.40,'C':0.95,'N':0.75,'D':0.80,
      'H':0.95,'V':1.00,'E':1.00,'Q':1.00,'K':1.05,'R':1.10,'M':1.10,'L':1.10,
      'I':1.10,'F':1.15,'Y':1.15,'W':1.20}
# hydrophobic / core-forming weight
HY = {'A':0.3,'R':0.2,'N':0.1,'D':0.0,'C':0.8,'Q':0.15,'E':0.0,'G':0.0,'H':0.4,
      'I':1.0,'L':1.0,'K':0.15,'M':0.9,'F':1.0,'P':0.2,'S':0.1,'T':0.2,'W':0.9,
      'Y':0.7,'V':0.95}
CHG = {'D':-1,'E':-1,'K':1,'R':1,'H':0.3}

# ---------------------------------------------------------------- SSE model
# name, start, end, type
SSE = [
    ('b1',  13, 18, 'E'),   # IVFYGH
    ('a1',  23, 40, 'H'),   # SVEIYLSEKNIIYKIIND   long N-terminal helix
    ('a2',  49, 61, 'H'),   # HFISIMVNNYRTH
    ('b2',  64, 70, 'E'),   # VVDINLN
    ('a3',  71, 82, 'H'),   # FFNDILYSVRLK
    ('b3',  88, 95, 'E'),   # ENMEFCAT
    ('b4',  97,103, 'E'),   # QRVYFSD
    ('b5', 109,115, 'E'),   # SYKIINY
    ('b6', 118,125, 'E'),   # YYDVDYYD
    ('b7', 131,139, 'E'),   # EVFDWIGKW
]
SEG = {n:(s,e,t) for n,s,e,t in SSE}

pairs = {}
def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < MINSEP or i < 1 or j > L:
        return
    s = s * TW[aa(i)] * TW[aa(j)]
    if s > pairs.get((i, j), 0.0):
        pairs[(i, j)] = s

# ---------------------------------------------------------------- beta ladders
# antiparallel ladder: i + j = const.  weight falls off away from the ladder
# centre and for off-register rungs (covers +-1 register uncertainty).
def ladder(sa, sb, const, w, nspan=2):
    a0, a1, _ = SEG[sa]
    b0, b1, _ = SEG[sb]
    for i in range(a0, a1 + 1):
        for j in range(b0, b1 + 1):
            off = (i + j) - const
            if abs(off) > nspan:
                continue
            # paired rungs alternate faces: |off| even -> same face as register
            base = w * math.exp(-(off ** 2) / 2.2)
            if off % 2 != 0:
                base *= 0.55
            core = 0.45 + 0.55 * (HY[aa(i)] + HY[aa(j)]) / 2.0
            add(i, j, base * core)

# registers chosen from hydrophobic complementarity (see summary)
ladder('b3', 'b4', 191, 1.00)   # 92-99, 90-101 hairpin
ladder('b4', 'b5', 213, 0.95)   # 103-110, 101-112, 99-114
ladder('b5', 'b6', 233, 1.00)   # 113-120, 111-122, 110-123 hairpin (turn G116)
ladder('b6', 'b7', 256, 0.98)   # 123-133, 121-135, 124-132
ladder('b2', 'b3', 159, 0.90)   # 67-92, 69-90
ladder('b2', 'b7', 202, 0.62)   # closure of the curved sheet: 67-135, 69-133

# ---------------------------------------------------------------- helix packing
# helix face = residues whose side chain points at the partner
def helix_face(seg, centre_angle, width=120.0):
    s, e, _ = SEG[seg]
    out = []
    for i in range(s, e + 1):
        ang = (100.0 * (i - s)) % 360.0
        d = abs(((ang - centre_angle + 180) % 360) - 180)
        if d <= width:
            out.append((i, math.cos(math.radians(d))))
    return out

def pack(sa, sb, const, w, fa=None, fb=None, span=4):
    """antiparallel helix-helix packing: i+j ~ const"""
    A = helix_face(sa, fa) if fa is not None else [(i, 1.0) for i in range(SEG[sa][0], SEG[sa][1]+1)]
    B = helix_face(sb, fb) if fb is not None else [(i, 1.0) for i in range(SEG[sb][0], SEG[sb][1]+1)]
    for i, wa in A:
        for j, wb in B:
            off = (i + j) - const
            if abs(off) > span:
                continue
            base = w * wa * wb * math.exp(-(off ** 2) / 10.0)
            core = 0.35 + 0.65 * (HY[aa(i)] + HY[aa(j)]) / 2.0
            add(i, j, base * core)

pack('a1', 'a2', 89, 0.80, fa=320.0, fb=140.0)
pack('a2', 'a3', 132, 0.70, fa=160.0, fb=160.0)
pack('a1', 'a3', 112, 0.40, fa=320.0, fb=20.0)

# --------------------------------------------------- helix -> buried sheet face
# Parity analysis of the four ladder registers puts these residues on the SAME
# (buried) face of the sheet; they are the ones the helices can touch:
#   65 67 69 | 88 90 92 94 | 97 99 101 103 | 110 112 114 | 121 123 125 | 131 133 135 137 139
FACE_A = [65,67,69,88,90,92,94,97,99,101,103,110,112,114,121,123,125,131,133,135,137,139]
# helix hydrophobic faces
FA1 = [26,27,30,33,34,37,38]      # long N-terminal helix
FA2 = [50,51,53,54,55,58]
FA3 = [71,72,75,76,79]

# a3 sits next to b2/b3/b4 (it is the connection b2 -> b3)
HS = []
for i, js, w in [(71,[94,95,92],0.62),(72,[92,90,94],0.72),(75,[90,92,101],0.78),
                 (76,[90,99,101],0.72),(79,[99,101,97],0.62),(75,[67],0.45),
                 (72,[69],0.40),(76,[103],0.35),(79,[103,112],0.30)]:
    for j in js:
        HS.append((i,j,w))
# a2 runs into b2; its far end looks at b4/b7
for i, js, w in [(58,[65,67],0.50),(55,[67,69],0.52),(54,[69,133],0.42),
                 (51,[133,135,99],0.40),(50,[135,139,101],0.42),(53,[101,99,135],0.40),
                 (57,[64,65],0.32),(61,[64],0.30)]:
    for j in js:
        HS.append((i,j,w))
# a1 is the long helix lying across the concave face of the sheet
for i, js, w in [(26,[135,139,133],0.42),(27,[135,133,123],0.46),(30,[123,121,133],0.44),
                 (33,[121,123,112],0.46),(34,[112,110,121],0.46),(37,[110,112,101],0.42),
                 (38,[99,101,110],0.40),(31,[114,123],0.28),(35,[114,112],0.30),
                 (24,[139],0.26),(23,[139],0.22)]:
    for j in js:
        HS.append((i,j,w))
for i, j, w in HS:
    core = 0.35 + 0.65 * (HY[aa(i)] + HY[aa(j)]) / 2.0
    add(i, j, w * core)

# ---------------------------------------------------------------- turns / loops
# tight turns and loop closures seen in the model
for i, j, w in [(41,48,.25),(42,49,.30),(43,50,.30),(44,51,.22),(45,49,.25),
                (83,90,.30),(84,91,.28),(85,92,.25),(86,93,.22),(82,89,.28),
                (104,110,.28),(105,111,.25),(106,112,.22),(103,109,.25),
                (126,132,.28),(127,133,.26),(128,134,.24),(129,135,.26),
                (125,131,.26),(130,136,.24),(19,26,.22),(20,27,.20),
                (56,63,.20),(57,64,.22),(58,65,.22),(59,66,.20),(60,67,.20),
                (61,68,.22),(62,69,.22),(96,103,.22),(95,102,.25),(116,123,.20),
                (117,124,.20)]:
    add(i, j, w)

# ---------------------------------------------------------------- generic terms
# (a) local hydrophobic pairs (i,i+6..i+11) -- helix caps, strand neighbours
for i in range(1, L + 1):
    for d in range(6, 12):
        j = i + d
        if j > L:
            continue
        h = HY[aa(i)] * HY[aa(j)]
        if h < 0.45:
            continue
        add(i, j, 0.105 * h * math.exp(-(d - 7) ** 2 / 24.0))

# (b) salt bridges / polar cross pairs anywhere in range
for i in range(1, L + 1):
    for j in range(i + MINSEP, L + 1):
        ci, cj = CHG.get(aa(i), 0), CHG.get(aa(j), 0)
        if ci * cj < 0:
            d = j - i
            sc = 0.10 if d < 25 else 0.07
            add(i, j, sc * math.exp(-((d - 9) ** 2) / 900.0))

# (c) global hydrophobic-core bonus for the two most buried clusters
CORE = [15,16,26,27,33,34,37,38,50,51,53,54,55,58,65,67,69,71,72,75,76,79,
        90,92,99,101,110,112,113,121,123,132,133,135,136,139]
for a in range(len(CORE)):
    for b in range(a + 1, len(CORE)):
        i, j = CORE[a], CORE[b]
        if j - i < MINSEP:
            continue
        add(i, j, 0.105 * HY[aa(i)] * HY[aa(j)] * math.exp(-((j - i) - 55) ** 2 / 9000.0))

# ---------------------------------------------------------------- output
ranked = sorted(pairs.items(), key=lambda kv: -kv[1])[:NPAIRS]
lines = ["%d %d %.4f" % (i, j, s) for (i, j), s in ranked]
with open("protein_8dd5eb_contacts.txt", "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(len(lines), "pairs written")
print("\n".join(lines[:25]))
