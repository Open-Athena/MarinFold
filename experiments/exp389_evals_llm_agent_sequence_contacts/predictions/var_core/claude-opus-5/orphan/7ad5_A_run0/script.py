#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_578de4 (121 aa) from sequence alone.

Method
------
1. Secondary structure from hydrophobic periodicity (beta moment at 160 deg,
   helix moment at 100 deg), turn-prone residues (G/P/N/D/S) and
   beta-propensity.  Result: ~9 beta strands + one charged surface helix.
2. Burial: for each strand the alternating face carrying the hydrophobic
   residues is taken as the buried face.
3. Topology: an up-down (meander) antiparallel beta barrel / sandwich,
   strand order b1-b2-b3-b4-b5-b6-b7-b8-b9 closing back onto b1
   (b9/b1 parallel, forced by the odd strand count).  The helix 30-40 caps
   one end.  Registers for every adjacent pair are chosen so that the two
   buried faces face each other (hydrophobic complementarity).
4. A "height" coordinate h is propagated through the registers, so residues
   on non-adjacent strands can be paired when they sit at the same height.
   Barrel-order separation 2, 3 and 4 give progressively weaker contacts
   (cross-core packing) - these supply the long-range (|i-j| >= 24) contacts.
5. Extra hand-added terms: candidate Cys cluster (22/26 with 69/71),
   C3-C119 barrel closure, helix-cap and long-loop contacts.

Scores are heuristic confidence ranks, NOT probabilities.
"""

SEQ = ("HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMSVKGNSIIARVQQSNSD"
       "PKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQQIGENPDWSLVISNPNVHCLK")
L = len(SEQ)
NWANT = 230
OUT = "protein_578de4_contacts.txt"


def aa(i):          # 1-based
    return SEQ[i - 1]


# ----------------------------------------------------------------- 1. SSEs
# name: (start, end, direction 'u'/'d', buried positions)
STRANDS = {
    "b1": (4, 9,   "u", {4, 6, 8}),
    "b2": (11, 16, "d", {12, 14, 16}),
    "b3": (23, 29, "u", {25, 27, 29}),
    "b4": (44, 52, "d", {45, 47, 49, 51}),
    "b5": (55, 61, "u", {56, 58, 60}),
    # long strand with a beta-bulge around 77/78 -> buried face changes parity
    "b6": (72, 84, "d", {73, 75, 77, 78, 80, 82, 84}),
    "b7": (89, 96, "u", {89, 91, 93, 95}),
    "b8": (108, 113, "d", {108, 110, 112}),
    "b9": (117, 121, "u", {117, 119, 121}),
}
ORDER = ["b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9"]
HELIX = (30, 40)

# antiparallel ladder registers:  i + j = SUM  ; confidence of that ladder
LADDER = {
    ("b1", "b2"): (20,  0.80),   # tight turn S9-R10-D11 ; V6-L14, V8-V12
    ("b2", "b3"): (41,  0.90),   # V12-I29, L14-A27, Q16-V25
    ("b3", "b4"): (74,  0.78),   # I29-L45, A27-R47, V25-M49
    ("b4", "b5"): (107, 1.00),   # G53-N54 tight turn ; V51-I56, M49-A58
    ("b5", "b6"): (133, 0.84),   # I56-I77, A58-A75, V60-W73
    ("b6", "b7"): (173, 0.86),   # W78-V95, V80-L93, K82-V91
    ("b7", "b8"): (203, 0.92),   # V95-W108, L93-L110, V91-I112
    ("b8", "b9"): (229, 0.93),   # L110-C119, I112-V117
}
# parallel closure b9 -> b1 (j = i + OFF)
PARALLEL = ("b9", "b1", 115, 0.45)     # H4-C119 buried/buried

# ------------------------------------------------- 2. height propagation
# h(i) linear per strand, fixed by the ladder sums above
H = {}
H["b1"] = lambda i: i                      # reference, 'up'
_chain = [("b1", "b2", 20), ("b2", "b3", 41), ("b3", "b4", 74),
          ("b4", "b5", 107), ("b5", "b6", 133), ("b6", "b7", 173),
          ("b7", "b8", 203), ("b8", "b9", 229)]
for a, b, s in _chain:
    fa = H[a]
    H[b] = (lambda f, S: (lambda j: f(S - j)))(fa, s)

height = {}
for nm, (st, en, d, bur) in STRANDS.items():
    for i in range(st, en + 1):
        height[i] = H[nm](i)

strand_of = {}
for nm, (st, en, d, bur) in STRANDS.items():
    for i in range(st, en + 1):
        strand_of[i] = nm

# ----------------------------------------------------- 3. residue weights
# propensity of a side chain to make a packing contact at all
W = {"W": 1.00, "Y": 1.00, "F": 1.00, "L": 1.00, "I": 1.00, "M": 1.00,
     "R": 0.95, "K": 0.90, "E": 0.90, "Q": 0.90, "H": 0.85, "N": 0.75,
     "D": 0.75, "V": 0.85, "C": 0.85, "T": 0.60, "S": 0.50, "A": 0.50,
     "P": 0.45, "G": 0.08}

HYD = set("AVLIMFWCY")


def pairw(i, j):
    return (W[aa(i)] * W[aa(j)]) ** 0.5


contacts = {}


def add(i, j, sc):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if sc > contacts.get((i, j), 0.0):
        contacts[(i, j)] = sc


# ------------------------------------------------ 4. adjacent-strand ladders
for (a, b), (S, conf) in LADDER.items():
    sa, ea, _, bura = STRANDS[a]
    sb, eb, _, burb = STRANDS[b]
    for i in range(sa - 2, ea + 3):          # allow 2-residue overhang
        j = S - i
        if not (sb - 2 <= j <= eb + 2):
            continue
        if i < 1 or j > L or j < 1 or i > L:
            continue
        ov = (0 if sa <= i <= ea else 1) + (0 if sb <= j <= eb else 1)
        both_bur = (i in bura) and (j in burb)
        both_exp = (i not in bura) and (j not in burb)
        if both_bur:
            base = 1.00
        elif both_exp:
            base = 0.62          # cross-ladder polar pairs on the solvent face
        else:
            continue             # opposite faces: side chains point apart
        sc = conf * base * pairw(i, j) * (0.75 ** ov)
        add(i, j, sc)

# parallel closure
a, b, off, conf = PARALLEL
sa, ea, _, bura = STRANDS[a]
sb, eb, _, burb = STRANDS[b]
for j in range(sb, eb + 1):
    i = j + off
    if not (sa <= i <= ea) or i > L:
        continue
    both_bur = (i in bura) and (j in burb)
    both_exp = (i not in bura) and (j not in burb)
    if both_bur:
        base = 1.0
    elif both_exp:
        base = 0.7
    else:
        continue
    add(i, j, conf * base * pairw(i, j))

# -------------------------------- 5. cross-barrel packing (separation 2,3,4)
SEPW = {2: 0.62, 3: 0.42, 4: 0.30}
for x in range(len(ORDER)):
    for sep, wsep in SEPW.items():
        y = x + sep
        wrap = 0
        if y >= len(ORDER):
            y -= len(ORDER)
            wrap = 1
        if y == x:
            continue
        a, b = ORDER[x], ORDER[y]
        sa, ea, _, bura = STRANDS[a]
        sb, eb, _, burb = STRANDS[b]
        for i in bura:
            for j in burb:
                dh = abs(height[i] - height[j])
                if dh > 2.5:
                    continue
                f = 1.0 if dh < 0.5 else (0.80 if dh < 1.5 else 0.60)
                # big side chains needed to bridge across the core
                big = 1.0 if (aa(i) in "WYFLIMRKEQ" and aa(j) in "WYFLIMRKEQ") \
                    else (0.85 if (aa(i) in "WYFLIMRKEQ" or aa(j) in "WYFLIMRKEQ")
                          else 0.70)
                sc = wsep * f * big * pairw(i, j) * (0.8 if wrap else 1.0)
                add(i, j, sc)

# ------------------------------------------- 6. hand-added structural terms
EXTRA = [
    # candidate Cys cluster / metal site: CxxxC (22,26) with CxC (69,71)
    (22, 69, 0.42), (26, 71, 0.40), (22, 71, 0.34), (26, 69, 0.34),
    # N-/C-terminal closure, possible C3-C119 disulfide
    (3, 119, 0.50), (3, 117, 0.26), (4, 119, 0.44), (6, 121, 0.30),
    (2, 117, 0.20), (5, 120, 0.22), (1, 118, 0.18),
    # helix 30-40 caps the b3/b4 end of the barrel; L37 is its only hydrophobe
    (37, 44, 0.33), (37, 45, 0.28), (33, 44, 0.24), (37, 29, 0.26),
    (36, 41, 0.22), (37, 41, 0.24), (40, 46, 0.20), (34, 28, 0.18),
    (31, 25, 0.16), (30, 23, 0.16), (41, 48, 0.22), (42, 47, 0.22),
    (41, 51, 0.20), (42, 72, 0.18),
    # long 97-107 loop packs back on the b7/b8 corner
    (102, 110, 0.30), (102, 108, 0.28), (100, 108, 0.22), (102, 112, 0.22),
    (101, 93, 0.20), (104, 111, 0.16), (108, 117, 0.24), (102, 91, 0.18),
    # 62-70 loop packs over the b5/b6 corner
    (62, 72, 0.22), (64, 73, 0.18), (68, 73, 0.20), (69, 78, 0.18),
    (61, 71, 0.20), (66, 74, 0.16),
    # 16-22 loop
    (17, 24, 0.20), (19, 23, 0.18), (18, 25, 0.16), (16, 23, 0.22),
    # surface salt bridges between neighbouring strands/loops
    (47, 59, 0.26), (48, 59, 0.30), (44, 61, 0.20), (52, 55, 0.0),
    (74, 86, 0.18), (79, 85, 0.20), (82, 86, 0.18), (10, 18, 0.16),
    (11, 17, 0.18), (31, 35, 0.0), (85, 90, 0.16), (104, 97, 0.16),
    (107, 118, 0.18), (113, 121, 0.20), (94, 107, 0.18), (97, 104, 0.16),
]
for i, j, sc in EXTRA:
    if sc > 0:
        add(i, j, sc)

# ------------------------------------------------------------- 7. ranking
ranked = sorted(contacts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))

# top up, if needed, with the next-best generic candidates
if len(ranked) < NWANT:
    extra = []
    have = set(contacts)
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            if (i, j) in have:
                continue
            if i not in height or j not in height:
                continue
            dh = abs(height[i] - height[j])
            if dh > 2.0:
                continue
            si, sj = ORDER.index(strand_of[i]), ORDER.index(strand_of[j])
            sep = min(abs(si - sj), len(ORDER) - abs(si - sj))
            if sep == 0:
                continue
            sc = 0.12 * pairw(i, j) / (1.0 + sep) / (1.0 + dh)
            extra.append(((i, j), sc))
    extra.sort(key=lambda kv: -kv[1])
    ranked += extra[: NWANT - len(ranked)]

ranked = ranked[:NWANT]

with open(OUT, "w") as fh:
    for (i, j), sc in ranked:
        fh.write("%d %d %.3f\n" % (i, j, sc))

print("wrote %d pairs to %s" % (len(ranked), OUT))
print("long-range fraction (|i-j|>=24): %.2f"
      % (sum(1 for (i, j), _ in ranked if j - i >= 24) / len(ranked)))
