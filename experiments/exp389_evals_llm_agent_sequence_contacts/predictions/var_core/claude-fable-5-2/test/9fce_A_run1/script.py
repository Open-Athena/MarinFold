#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_3c5cb5 (sequence only).

Model: class I SAM-dependent methyltransferase (Rossmann-like) fold, recalled
from the family motifs (hhDhGxGxG motif I, acidic end of beta2, fDAvvs motif II,
LRPGG motif III).  Sheet order 3-2-1-4-5-7-6, beta7 antiparallel.
Scores are heuristic ranks (0-1), NOT calibrated probabilities.
"""
import os

SEQ = ("GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELPDSEVVLVD"
       "RSELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREALRPGGVFVNVEQVQGPL"
       "PHLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFRSVDCLAKDFRFATYAGWVS")
L = len(SEQ)
NPAIRS = 435
SIZE = dict(G=0.08, A=0.8, S=0.8, T=0.88, P=0.8, C=0.92, D=0.92, N=0.92)  # others 1.0

S = {}
def add(spec, score):
    """spec like 'V51-V74 L52-V75'; residue letters are checked against SEQ."""
    for tok in spec.split():
        a, b = tok.split('-')
        i, j = int(a[1:]), int(b[1:])
        assert SEQ[i-1] == a[0] and SEQ[j-1] == b[0], tok
        if i > j: i, j = j, i
        if j - i < 6: continue
        s = score * SIZE.get(SEQ[i-1], 1.0) * SIZE.get(SEQ[j-1], 1.0)
        S[(i, j)] = max(S.get((i, j), 0), s)

def r(i): return f"{SEQ[i-1]}{i}"

def ladder(pairs_fn, rng, direct, diag, alt):
    """parallel (offset) or antiparallel (sum) ladder with register hedges."""
    for i in rng:
        for dj, sc in ((0, direct), (2, diag), (-2, diag), (1, alt), (-1, alt)):
            j = pairs_fn(i) + dj
            if 1 <= j <= L and sc > 0:
                add(f"{r(i)}-{r(j)}", sc)

# ---------------- beta ladders (primary registers) ----------------
# b1 50-54 | b2 73-78 | b3 97-101 | b4 113-118 | b5 146-153 | b6 210-216 | b7 219-227
ladder(lambda i: i + 23, range(50, 55), 0.90, 0.30, 0.12)   # b1-b2 parallel
ladder(lambda i: i + 63, range(50, 56), 0.85, 0.28, 0.12)   # b1-b4 parallel
ladder(lambda i: i + 32, range(113, 119), 0.80, 0.28, 0.12) # b4-b5 parallel
ladder(lambda i: i + 23, range(74, 79), 0.75, 0.26, 0.14)   # b2-b3 parallel
ladder(lambda i: 435 - i, range(209, 215), 0.78, 0.30, 0.14)# b6-b7 hairpin
ladder(lambda i: 372 - i, range(146, 154), 0.55, 0.0, 0.14) # b5-b7 antiparallel (A)
ladder(lambda i: 370 - i, range(146, 152), 0.50, 0.0, 0.0)  # b5-b7 register (B)
ladder(lambda i: 374 - i, range(147, 154), 0.24, 0.0, 0.0)
add("F147-F221 N149-F219", 0.22)
add("V148-Y224", 0.62); add("V146-Y224", 0.55); add("E151-R220", 0.30)
S[(50, 73)] = 0.60; S[(50, 113)] = 0.45   # strand-start pairs: demote
add("F113-F147", 0.50); add("D213-R220", 0.40); add("F209-Y224", 0.42)

# ---------------- face A: alphaA (58-69), alphaB (80-91) ----------------
add("L61-L76 I65-V74", 0.70)
add("V51-I65", 0.66); add("I65-L76", 0.52); add("V51-A64", 0.55)
add("L69-V74", 0.0)  # sep 5, ignored
add("V51-L69", 0.36); add("D53-L61", 0.36); add("V51-L61", 0.30); add("A64-L76", 0.40)
add("L60-L76 L61-V74 L61-D78 D53-A64 D53-L60", 0.26)
add("L84-V99 F91-V97", 0.58); add("L76-L84", 0.52); add("M83-V99 A87-V99 A87-V97 V74-F91", 0.48)
add("L76-A87 L76-M83 V74-A87", 0.36); add("M83-T101 L84-T101 F91-V99 R88-V97", 0.27)
add("L69-F91", 0.42); add("L61-L84 I65-L84 I65-F91 I65-A87", 0.34)
add("I65-R88 E68-R88 L66-F91 E68-F91 L61-M83 L69-R88", 0.24)
add("M83-L104", 0.30); add("L82-L104 V77-L104", 0.24)
# parity hedge (if beta1/beta2 faces are swapped)
add("L54-L61 L52-I65 V75-I65 V77-L61", 0.26); add("V77-L84 L52-L61 V75-F91", 0.20)

# ---------------- face B: alphaD (130-142), post-b4 loop, alphaE (197-207) ----------------
add("F147-I137", 0.64); add("F147-L141 A115-I137 V117-L133 F113-L141", 0.56)
add("L52-I137", 0.46); add("L54-L133 L54-F134 V117-F134 V117-I137", 0.42)
add("F113-A140 A115-A140 F147-A140 N149-L133", 0.38)
add("F113-I137 L54-I137 N149-F134 F147-F134 A115-L141", 0.30)
add("L52-L141 A115-L133 L52-F134", 0.22)
add("L120-L133 I122-L133 I122-F134 L54-L120", 0.30)
add("L125-L133 L125-F134 L120-Q152 L120-V150 L54-I122", 0.24)
add("V116-L133 V116-I137 V148-I137 V146-L141", 0.24)  # parity hedge
add("L201-F221", 0.52); add("L204-V212", 0.48); add("L204-T223 L201-C214 L197-F219", 0.42)
add("L201-V212 L201-T223 L204-A225 L197-F221 L204-W227", 0.36)
add("L197-C214 L204-F221 F209-W227 W203-W227 F147-L204 F147-L201 F147-W203", 0.30)
add("L141-L204 L141-W203 L141-W227 I137-L201 I137-W203", 0.28)
add("L197-A216 A207-W227 A207-A225 F134-L201 F134-L197 F134-F219 A140-W227", 0.20)
# beta3-beta4 linker ("LP" motif) plugging face B of b1/b2 where alphaC is missing
add("V75-L108 V77-L108 L52-L108", 0.30); add("T98-L108 L54-L108 Q100-L108 L108-I137", 0.20)

# ---------------- alphaZ (29-45) on face A next to alphaA, over b4/b5 ----------------
add("Y34-V150 V38-V148 V38-V116 V41-V146", 0.34)
add("Y34-V116 A37-V116 V41-V148 V45-V146 V41-V51", 0.28)
add("Y34-S118 I33-V150 A37-V148 Y34-V148 V41-D114 Y34-L60 V41-Y224", 0.22)
add("F30-V150 F30-L120 A37-L60 V41-A64 V38-V51 V45-V51 F30-L60 V38-Y224 V45-Y224", 0.18)
add("V41-L52 V38-L54 V41-V75 V38-V77 Y34-L54 V45-V75", 0.14)   # alt: alphaZ on face B
add("L26-I33 I27-I33 F19-F30 L22-F30 L22-I33", 0.16)
# catalytic / possible metal site near top of b4, b5 and the insert
add("H124-N149 H123-E151 H124-E151 H124-H168 H124-H171 H123-H171 N149-Y164", 0.18)

# ---------------- insert 154-196 (low confidence) ----------------
add("L170-W182 I173-W182 L163-Y224 Y164-Y224 L160-V150 L170-L215 I173-L215", 0.17)
add("W182-L201 W182-L197 F191-L197 I195-L201 M189-L197 Y164-A222 L163-V148", 0.15)
add("I195-V212 V193-C214 I195-S211 V193-D213 F191-L215 L163-W182 L160-L197", 0.13)

# ---------------- filler: weak hydrophobic pairs between neighbouring core elements ----------
HYD = dict(F=1.0, W=1.0, Y=0.9, L=1.0, I=1.0, M=0.9, V=0.9, C=0.7, A=0.5, T=0.4,
           K=0.4, R=0.45, E=0.4, Q=0.4, H=0.4, P=0.3, N=0.3, D=0.3, S=0.25, G=0.0)
ELEM = dict(aZ=(29, 45), b1=(50, 54), aA=(58, 69), b2=(73, 78), aB=(80, 91), b3=(97, 101),
            b4=(113, 118), l4=(119, 128), aD=(130, 142), b5=(146, 153), aE=(197, 209),
            b6=(210, 216), b7=(219, 228))
NEIGH = [("b1", "b2"), ("b1", "b4"), ("b4", "b5"), ("b2", "b3"), ("b5", "b7"), ("b6", "b7"),
         ("b1", "aA"), ("aA", "b2"), ("b2", "aB"), ("aB", "b3"), ("aA", "aB"), ("b4", "aD"),
         ("aD", "b5"), ("b1", "aD"), ("aE", "b6"), ("aE", "b7"), ("aD", "aE"), ("b5", "aE"),
         ("aZ", "b4"), ("aZ", "b5"), ("aZ", "aA"), ("l4", "aD"), ("l4", "b5")]
for x, y in NEIGH:
    (a0, a1), (b0, b1_) = ELEM[x], ELEM[y]
    for i in range(a0, a1 + 1):
        for j in range(b0, b1_ + 1):
            if j - i >= 6 and (i, j) not in S:
                S[(i, j)] = 0.10 * HYD[SEQ[i-1]] * HYD[SEQ[j-1]] - 1e-5 * abs(j - i)

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))
ranked = [(p, s) for p, s in ranked if s > 0][:NPAIRS]
assert len(ranked) == NPAIRS, len(ranked)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_3c5cb5_contacts.txt")
with open(out, "w") as fh:
    for (i, j), s in ranked:
        assert i < j and j - i >= 6
        fh.write(f"{i} {j} {s:.4f}\n")
print("wrote", out, len(ranked))
