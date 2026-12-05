#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_36765b (140 aa) from sequence alone.

Reasoning summary (see final report):
  * Composition / proline & glycine placement / 2-periodicity of the burial
    profile => an all-beta protein of ~10-12 short strands, no helices.
  * Length 140, three Trp spaced exactly 36 apart (W35, W71, W107), best
    ungapped self-similarity offsets 36 and 72, and glycine-containing tight
    turns at G23, G32, G57, G127  =>  pseudo-3-fold BETA-TREFOIL
    (interleukin-1 / FGF / ricin-B / Kunitz-STI superfold).
  * Trefoil topology used:
        subdomain i  =  b1(barrel) - b2(cap) - b3(cap) - b4(barrel)
        6-stranded barrel order  b1(1)-b4(1)-b1(2)-b4(2)-b1(3)-b4(3)-b1(1)
        triangular cap           b2(1)-b3(1)-b2(2)-b3(2)-b2(3)-b3(3)-b2(1)
    all ladders antiparallel.

Scores are heuristic ranks (ladder confidence x side-chain-pairing
propensity), NOT calibrated probabilities.
"""

SEQ = ("PNPLDVSKTYPTLHILLQFNHRGLEARIFRHGQLWAETHAEVVLRSKTKQISFLSNGSYPSM"
       "DATTPLNPWKSTYQAVLRAEPHRVTMDVYHKRIRPFRLPLVQKEWRTCEENVFGLYHVFETH"
       "YAGYFSDLLIHDVETN")
L = len(SEQ)
assert L == 140
NPAIRS = 266


def aa(i):                      # 1-based
    return SEQ[i - 1]


# ---------------------------------------------------------------- strands ---
# name: (start, end)  1-based inclusive.  Assigned from the burial profile
# (2-periodic hydrophobic moment) and from loop markers (P, G, charged runs).
STRANDS = {
    "b1_1": (12, 19),   # TLHILLQF      barrel, subdomain 1
    "b2_1": (24, 30),   # LEARIFR       cap
    "b3_1": (34, 40),   # LWAETHA       cap      (W35)
    "b4_1": (41, 47),   # EVVLRSK       barrel
    "b1_2": (51, 57),   # ISFLSNG       barrel, subdomain 2
    "b2_2": (62, 68),   # MDATTPL       cap
    "b3_2": (73, 80),   # STYQAVLR      cap      (follows W71)
    "b4_2": (85, 92),   # RVTMDVYH      barrel
    "b1_3": (102, 109),  # LVQKEWRT     barrel, subdomain 3 (W107)
    "b2_3": (114, 121),  # VFGLYHVF     cap
    "b3_3": (127, 134),  # GYFSDLLI     cap
    "b4_3": (134, 140),  # IHDVETN      barrel (short)
}

# ------------------------------------------------------------- side-chain ---
# propensity of each residue type to make a side-chain contact at all
PROP = {"G": 0.05, "A": 0.40, "S": 0.45, "P": 0.50, "T": 0.55, "C": 0.70,
        "D": 0.80, "N": 0.80, "V": 0.85, "K": 0.90, "E": 0.95, "Q": 0.95,
        "H": 0.95, "I": 0.95, "R": 1.00, "L": 1.00, "M": 1.00, "F": 1.00,
        "Y": 1.00, "W": 1.00}

HYDRO = set("AVILMFWYC")
AROM = set("FWY")
POS = set("KR")
NEG = set("DE")
POL = set("NQSTHY")


def pair_bonus(a, b):
    """extra multiplier for chemically sensible side-chain pairs"""
    m = 1.0
    if a in HYDRO and b in HYDRO:
        m *= 1.30
    if a in AROM and b in AROM:
        m *= 1.15
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        m *= 1.25                      # salt bridge
    if (a in POL and b in POL):
        m *= 1.05                      # cross-ladder polar pair
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        m *= 0.80                      # like charges repel
    if a == "G" or b == "G":
        m *= 0.15
    return m


# ------------------------------------------------------------------ ladders -
# (strandA, strandB, register_sum, confidence)
# antiparallel ladder: residue i on A faces residue (S - i) on B.
LADDERS = [
    # ---- cap hairpins (tight turns -> register is the most trustworthy) ----
    ("b2_1", "b3_1",  64, 1.00),   # turn 31-33 H-G-Q ; F29:W35, R27:E37, E25:H39
    ("b2_3", "b3_3", 249, 0.95),   # turn 122-127 ETHYAG ; F121:Y128, L117:L132
    ("b2_2", "b3_2", 140, 0.62),   # turn 69-71 N-P-W

    # ---- barrel / sheet continuations inside each subdomain ----
    ("b1_1", "b2_1",  43, 0.80),   # loop 20-23 NHRG ; I15:I28
    ("b1_2", "b2_2", 119, 0.55),   # loop 58-61 SYPS
    ("b1_3", "b2_3", 224, 0.72),   # loop 110-113 CEEN ; W107:Y118
    ("b3_1", "b4_1",  81, 0.40),   # short connection (mostly |i-j|<6)
    ("b3_2", "b4_2", 166, 0.60),   # loop 81-84 RAEP ; L79:M88
    ("b3_3", "b4_3", 268, 0.35),   # short connection

    # ---- the six-stranded barrel: b1(i)-b4(i) and b4(i)-b1(i+1) -----------
    ("b1_1", "b4_1",  59, 0.72),   # L16:V43
    ("b1_2", "b4_2", 141, 0.68),   # I51:V90, F53:M88, S55:V86
    ("b4_2", "b1_3", 194, 0.62),   # T87:W107
    ("b1_3", "b4_3", 243, 0.50),
    ("b4_3", "b1_1", 151, 0.50),   # barrel closure, very long range

    # ---- cap triangle: b3(i) against b2(i+1) ------------------------------
    ("b3_1", "b2_2", 102, 0.42),
    ("b3_2", "b2_3", 194, 0.44),
    ("b3_3", "b2_1", 157, 0.42),
]

# ------------------------------------------------------------------ build ---
cand = {}


def add(i, j, sc):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if sc > cand.get((i, j), 0.0):
        cand[(i, j)] = sc


for A, B, S, conf in LADDERS:
    a0, a1 = STRANDS[A]
    b0, b1_ = STRANDS[B]
    for i in range(a0, a1 + 1):
        for doff, dw in ((0, 1.0), (2, 0.48), (-2, 0.48), (4, 0.16), (-4, 0.16)):
            j = S - i + doff
            if not (b0 <= j <= b1_):
                continue
            w = conf * dw * PROP[aa(i)] * PROP[aa(j)] * pair_bonus(aa(i), aa(j))
            add(i, j, w)

# ---- extra: across-the-barrel core packing (non-adjacent barrel strands) ---
# the trefoil barrel is small; inward-pointing large side chains from strands
# two apart can still touch.  low confidence.
ACROSS = [("b1_1", "b1_2", 0.22), ("b1_2", "b1_3", 0.22), ("b1_3", "b1_1", 0.20),
          ("b4_1", "b4_2", 0.20), ("b4_2", "b4_3", 0.18), ("b4_1", "b1_3", 0.18)]
for A, B, conf in ACROSS:
    a0, a1 = STRANDS[A]
    b0, b1_ = STRANDS[B]
    for i in range(a0, a1 + 1):
        for j in range(b0, b1_ + 1):
            if aa(i) not in HYDRO or aa(j) not in HYDRO:
                continue
            w = conf * PROP[aa(i)] * PROP[aa(j)]
            add(i, j, w)

# ---- loops that cap the barrel bottom / top: a few specific guesses --------
EXTRA = [
    # N-terminal arm 1-11 lies along the outside of strand b1_1 / b4_3 edge
    (10, 137, 0.30), (10, 135, 0.28), (8, 139, 0.22), (6, 137, 0.20),
    (10, 19, 0.20), (9, 20, 0.16), (4, 13, 0.16), (6, 16, 0.18),
    (10, 29, 0.18), (10, 133, 0.22),
    # long loop 93-101 (KRIRPFRLP) folds back on the b4_2 / b1_3 corner
    (95, 102, 0.30), (98, 107, 0.32), (99, 106, 0.26), (95, 88, 0.26),
    (98, 121, 0.24), (100, 107, 0.26), (94, 85, 0.22), (98, 117, 0.22),
    (99, 135, 0.20), (96, 106, 0.20),
    # loop 58-61 / 69-71 near the cap of subdomain 2
    (59, 75, 0.22), (59, 71, 0.22), (71, 78, 0.20), (71, 118, 0.22),
    (75, 118, 0.24), (79, 115, 0.26),
    # subdomain-1 / subdomain-3 cap junction
    (29, 131, 0.26), (27, 129, 0.22), (35, 66, 0.24), (35, 64, 0.22),
    (19, 44, 0.26), (16, 45, 0.22), (14, 41, 0.20),
    # C-terminal strand against b1_3
    (137, 104, 0.26), (139, 102, 0.22),
    # buried aromatics cluster (W35 / F19 / F29 / Y118 / F115 / F121 / W107)
    (19, 29, 0.24), (115, 129, 0.26), (118, 132, 0.24), (107, 120, 0.22),
    (53, 90, 0.26), (51, 88, 0.24), (86, 105, 0.22),
    # surface salt bridges between neighbouring loops
    (25, 39, 0.30), (45, 82, 0.20), (47, 63, 0.18), (80, 89, 0.22),
    (93, 89, 0.20), (111, 105, 0.20), (122, 119, 0.0), (131, 135, 0.0),
    (136, 108, 0.22), (5, 92, 0.0),
]
for i, j, w in EXTRA:
    if w > 0:
        add(i, j, w)

# ------------------------------------------------------------------ output --
ranked = sorted(cand.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:NPAIRS]

import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_36765b_contacts.txt")
with open(out, "w") as fh:
    for (i, j), sc in ranked:
        fh.write("%d %d %.4f\n" % (i, j, sc))
print("wrote", len(ranked), "pairs to", out)
seps = [j - i for (i, j), _ in ranked]
print("median |i-j| =", sorted(seps)[len(seps) // 2],
      " frac >=24:", round(sum(1 for d in seps if d >= 24) / len(seps), 2))
