#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_91ecfe (113 aa), from sequence alone.

MODEL (built by hand from hydrophobic periodicity + turn signatures):

  seq  GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDHPQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR
  1    .........10........20........30........40........50........60........70........80........90.......100.......110..

  GPM 1-3  = expression-tag remnant.

  Secondary structure
    b1  5-12   ARSLIKTDW   (R5 .. W12)
    b2  16-21  EYTILG                  hairpin loop 13-15 (S-G-S), 4:4 turn -> register 12<->17
    L1  22-48  long loop/insert (ANHYEEPNTGAAAQFPGTMAEDDGRSP), buried Y25/F36/M40
    b3  49-56  YIVRKLRN
    b4  60-66  KRFYVFT                 hairpin loop 57-59 (S-S-G)   -> register 54<->62
    b5  72-76  PIIWN                   loop 67-71 (D-H-P-Q-Q)       -> register 62<->76
    b6  79-86  EEIEIQFS                tight turn 77-78 (P-H)       -> register 76<->79
    a1  88-99  KYLIAVLTEFEA            amphipathic, face Y89/L90/V93/L94/F97
    a2  102-112 KVFTHFARRQH            amphipathic, face V103/F104/F107
    C-term tail 113 (+ basic 109-113)

  Topology: simple up-down (+1) antiparallel meander barrel/curved sandwich
    b1-b2-b3-b4-b5-b6 with closure b6<->b1 (register 12<->79).
    Register chain is self-consistent and defines a single buried face:
      face X (core)     = {8,10,12 | 17,19,21 | 50,52,54 | 62,64,66 | 72,74,76 | 79,81,83,85}
      face Y (exterior) = {7,9,11 | 16,18,20 | 49,51,53,55 | 61,63,65 | 73,75 | 80,82,84}
    face X is 12/18 large hydrophobic (I8,W12,Y17,I19,I50,L54,F62,V64,I74,I81,I83,F85) -> barrel interior.
    face Y carries the solvent-exposed charges (K9,D11,E16,T18,K53,R55,R61,E80,E82,Q84) plus a
    contiguous apolar patch on b3/b4/b5 (Y49,V51,Y63,F65,I73,W75) -> covered by the C-terminal
    helices a1/a2; the long loop L1 covers the b1/b2 exterior patch (L7,L20).

Scores are heuristic ranks (base confidence for the structural motif x per-residue
side-chain contact propensity), NOT calibrated probabilities.
"""

import os

SEQ = ("GPMARSLIKTDWSGSEYTILGANHYEEPNTGAAAQFPGTMAEDDGRSPYIVRKLRNSSGKRFYVFTDH"
       "PQQPIIWNPHEEIEIQFSRKYLIAVLTEFEADSKVFTHFARRQHR")
L = len(SEQ)
assert L == 113
NPAIR = 215
OUT = os.path.dirname(os.path.abspath(__file__))

def aa(i):          # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- propensity
# how often a residue type makes a side-chain contact (large/charged >> G,A,S,P)
W = {'W': 1.00, 'F': 1.00, 'Y': 1.00, 'L': 1.00, 'I': 1.00, 'M': 1.00,
     'R': 1.00, 'K': 0.95, 'E': 0.95, 'Q': 0.90, 'V': 0.90, 'H': 0.90,
     'C': 0.90, 'N': 0.70, 'D': 0.70, 'T': 0.70, 'S': 0.50, 'A': 0.50,
     'P': 0.50, 'G': 0.10}

POS, NEG = set("KR"), set("DE")

def chg(i, j):
    """like-charge pairs rarely touch; complementary ones often do (salt bridges)."""
    a, b = aa(i), aa(j)
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        return 0.55
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        return 1.15
    return 1.0

def w2(i, j):
    return W[aa(i)] * W[aa(j)] * chg(i, j)

# ---------------------------------------------------------------- the sheet
# each strand: (first, last, height function).  height parity: even = core face X
STRANDS = [
    ("b1", 5, 12, lambda i: i - 12),
    ("b2", 16, 21, lambda i: 17 - i),
    ("b3", 49, 56, lambda i: i - 54),
    ("b4", 60, 66, lambda i: 62 - i),
    ("b5", 72, 76, lambda i: i - 76),
    ("b6", 79, 86, lambda i: 79 - i),
]
NS = len(STRANDS)
H = {}                       # residue -> height (rungs of the ladder)
SID = {}                     # residue -> strand index
for s, (nm, a, b, f) in enumerate(STRANDS):
    for i in range(a, b + 1):
        H[i] = f(i)
        SID[i] = s

def res_of(s):
    nm, a, b, f = STRANDS[s]
    return list(range(a, b + 1))

# confidence in each adjacent-strand register (hairpin turns are safest,
# the b6/b1 barrel closure and the b2/b3 pairing across the 27-res loop less so)
PAIR_CONF = {(0, 1): 1.00,   # b1-b2  4:4 hairpin, S-G-S loop
             (1, 2): 0.88,   # b2-b3  across the long insert
             (2, 3): 0.97,   # b3-b4  S-S-G hairpin
             (3, 4): 1.00,   # b4-b5  DHPQQ loop
             (4, 5): 1.00,   # b5-b6  tight P-H turn
             (5, 0): 0.90}   # b6-b1  barrel closure

cand = {}                    # (i,j) -> [score, note]

def put(i, j, sc, note):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if (i, j) not in cand or cand[(i, j)][0] < sc:
        cand[(i, j)] = [sc, note]

# --- 1. H-bond-register cross-strand pairs between adjacent strands ---------
for (sa, sb), conf in PAIR_CONF.items():
    for i in res_of(sa):
        for j in res_of(sb):
            dh = H[i] - H[j]
            if dh == 0:
                core = (H[i] % 2 == 0)
                base = 1.00 if core else 0.80
                put(i, j, conf * base * w2(i, j),
                    "ladder %s-%s %s" % (STRANDS[sa][0], STRANDS[sb][0],
                                         "core" if core else "surf"))
            elif abs(dh) == 2:                       # same face, one rung off
                core = (H[i] % 2 == 0)
                base = 0.33 if core else 0.24
                put(i, j, conf * base * w2(i, j),
                    "diag %s-%s" % (STRANDS[sa][0], STRANDS[sb][0]))

# --- 2. across the barrel: interior faces of non-adjacent strands -----------
for sa in range(NS):
    for sb in range(sa + 1, NS):
        sep = min((sb - sa) % NS, (sa - sb) % NS)
        if sep < 2:
            continue
        base = 0.62 if sep == 2 else 0.45
        for i in res_of(sa):
            for j in res_of(sb):
                if H[i] % 2 or H[j] % 2:             # interior residues only
                    continue
                if H[i] == H[j]:
                    put(i, j, base * w2(i, j), "barrel sep%d" % sep)
                elif abs(H[i] - H[j]) == 2:
                    put(i, j, 0.45 * base * w2(i, j), "barrel sep%d off" % sep)

# --- 3. alternative registers (hedge: +-2 shifts of the less certain pairs) --
ALT = [(17, 52), (19, 50), (16, 53), (18, 51), (20, 49), (21, 48),
       (12, 81), (10, 83), (8, 85), (14, 79), (11, 82), (9, 84),
       (73, 81), (75, 83), (71, 81), (63, 73), (65, 75), (61, 73),
       (52, 62), (54, 64), (50, 64), (56, 62), (12, 19), (10, 21)]
for i, j in ALT:
    put(i, j, 0.36 * w2(i, j), "alt register")

# --- 4. C-terminal helices packing on the exposed b3/b4/b5 apolar patch -----
HELIX = [
    # a1 (88-99) runs from the foot of b6 across the outer face of b5 and b4
    (89, 75, 0.60), (89, 73, 0.54), (90, 73, 0.60), (90, 75, 0.55),
    (93, 65, 0.60), (93, 63, 0.55), (93, 73, 0.46), (94, 63, 0.60),
    (94, 65, 0.54), (94, 61, 0.38), (91, 75, 0.36), (91, 73, 0.32),
    (97, 63, 0.48), (97, 61, 0.42), (97, 51, 0.46), (97, 49, 0.46),
    (89, 84, 0.32), (90, 84, 0.30), (92, 75, 0.25), (96, 65, 0.25),
    # a2 (102-112) continues over b3
    (103, 51, 0.42), (104, 51, 0.42), (104, 49, 0.46), (107, 49, 0.42),
    (107, 51, 0.36), (103, 63, 0.30), (103, 49, 0.30), (107, 20, 0.28),
    (104, 20, 0.24), (100, 49, 0.22), (106, 51, 0.20), (108, 49, 0.18),
    # within-helix i,i+7 / i,i+11 on the apolar face
    (90, 97, 0.30), (89, 96, 0.22), (93, 100, 0.20), (94, 101, 0.18),
    (97, 104, 0.26), (100, 107, 0.20), (103, 110, 0.20), (104, 111, 0.20),
    (96, 103, 0.20), (91, 98, 0.18), (89, 97, 0.20), (93, 97, 0.22),
    # helix N-cap / b6 charge pairs
    (87, 79, 0.30), (88, 79, 0.26), (88, 82, 0.26), (87, 80, 0.24),
]
for i, j, b in HELIX:
    put(i, j, b * w2(i, j), "helix packing")

# --- 5. hedge: 89-94 as a strand hairpinned onto b6 (alternative to a1) -----
for i, j, b in [(81, 94, 0.44), (83, 92, 0.36), (84, 91, 0.38), (82, 93, 0.36),
                (80, 95, 0.26), (79, 96, 0.26), (85, 91, 0.24), (83, 90, 0.24)]:
    put(i, j, b * w2(i, j), "alt b6-b7 hairpin")

# --- 6. the long insert (22-48): Y25/F36/M40 onto the b1/b2 outer face & foot
LOOP = [(36, 7, 0.32), (36, 20, 0.32), (40, 7, 0.30), (40, 20, 0.30),
        (25, 7, 0.24), (25, 20, 0.22), (36, 85, 0.26), (40, 85, 0.24),
        (36, 49, 0.26), (40, 49, 0.24), (36, 5, 0.22), (25, 84, 0.20),
        (36, 83, 0.22), (24, 36, 0.20), (25, 36, 0.24), (26, 46, 0.26),
        (27, 46, 0.22), (35, 41, 0.20), (33, 43, 0.14), (30, 36, 0.14),
        (40, 51, 0.20), (12, 36, 0.20), (12, 40, 0.20), (17, 36, 0.16),
        (25, 49, 0.18), (22, 49, 0.20), (21, 49, 0.22), (28, 36, 0.14),
        (3, 83, 0.14), (3, 36, 0.12), (3, 12, 0.12), (5, 85, 0.18),
        (67, 49, 0.20), (68, 49, 0.20), (68, 72, 0.20), (67, 61, 0.24),
        (70, 84, 0.14), (55, 60, 0.18), (16, 56, 0.18), (66, 49, 0.20)]
for i, j, b in LOOP:
    put(i, j, b * w2(i, j), "loop")

# --- 7. filler: residual buried-residue pairs, long range, lowest confidence -
CORE = [8, 10, 12, 17, 19, 50, 52, 54, 62, 64, 66, 72, 74, 76, 81, 83, 85,
        7, 20, 49, 51, 63, 65, 73, 75, 89, 90, 93, 94, 97, 103, 104, 107,
        25, 36, 40]
for a_ in CORE:
    for b_ in CORE:
        if b_ - a_ < 10:
            continue
        put(a_, b_, 0.05 * w2(a_, b_) * (1.0 if abs(b_ - a_) > 20 else 0.8),
            "filler")

# ---------------------------------------------------------------- rank/write
ranked = sorted(cand.items(), key=lambda kv: (-kv[1][0], kv[0][0], kv[0][1]))
ranked = ranked[:NPAIR]
assert len(ranked) == NPAIR, len(ranked)

with open(os.path.join(OUT, "protein_91ecfe_contacts.txt"), "w") as fh:
    for (i, j), (sc, note) in ranked:
        fh.write("%d %d %.4f\n" % (i, j, sc))

# short report
print("pairs written:", len(ranked))
seps = [j - i for (i, j), _ in ranked]
print("median |i-j| =", sorted(seps)[len(seps) // 2],
      " frac >=24:", round(sum(s >= 24 for s in seps) / len(seps), 2))
for r, ((i, j), (sc, note)) in enumerate(ranked[:25], 1):
    print("%3d  %3d %-1s %3d %-1s  %.3f  %s" % (r, i, aa(i), j, aa(j), sc, note))
