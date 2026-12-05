#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_8dd5eb (140 aa) from sequence alone.

Strategy
--------
1. Secondary-structure / burial assignment from the hydrophobic periodicity of
   each segment (alternation -> strand, i/i+3/i+4 face -> helix).
2. Recognition: residues ~12-93 show the classic thioredoxin-fold (GST-N-like)
   pattern  beta-alpha-beta-(loop/alpha)-beta-beta-alpha.  Residues ~97-139
   form a 4-stranded antiparallel meander (the G116-D117 beta-turn is the
   anchor) that packs on the solvent face of the very hydrophobic helix a2.
3. A coarse explicit 3-D model is built (strands as straight chains 3.4 A/res
   in a pleated sheet 4.8 A apart, helices as cylinders 1.5 A/res with a
   100 deg/res wheel).  Side-chain centroids are placed 3 A (strand) or 4 A
   (helix) off the backbone in the direction given by the pleat/wheel phase.
4. Pairs are ranked by a heuristic score = (side-chain size/contact propensity
   of each partner) x (distance decay) x (confidence in the two SSEs)
   x (inter-domain down-weight), with a bonus for the explicit beta-ladder
   H-bond partners.  Scores are heuristic ranks, NOT probabilities.
"""

import math, os

SEQ = ("GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINL"
       "NFFNDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS")
L = len(SEQ)
assert L == 140
N_OUT = 266
OUT = os.path.dirname(os.path.abspath(__file__))


def aa(i):            # 1-based
    return SEQ[i - 1]


# ----------------------------------------------------------------------------
# 1. secondary structure
# ----------------------------------------------------------------------------
# name : (start, end, type, confidence)
SSE = [
    ("Nterm", 1, 11, "C", 0.25),
    ("bA",   12, 18, "E", 1.00),   # DIVFYGH  - central strand of Trx sheet
    ("l1",   19, 21, "C", 0.45),   # KTP
    ("a1",   22, 32, "H", 0.90),   # KSVEIYLSEKN
    ("bB",   33, 39, "E", 0.95),   # IIYKIIN  - edge strand, parallel to bA
    ("l2",   40, 48, "C", 0.40),   # DQKISRGNG
    ("a2",   49, 60, "H", 0.85),   # HFISIMVNNYRT - doubly buried helix
    ("l3",   61, 63, "C", 0.45),   # HCG
    ("bC",   64, 68, "E", 1.00),   # VVDIN
    ("t1",   69, 70, "C", 0.45),   # LN  (tight beta turn)
    ("bD",   71, 75, "E", 1.00),   # FFNDI
    ("a3",   76, 90, "H", 0.90),   # LYSVRLKNISKLENM
    ("l4",   91, 96, "C", 0.40),   # EFCATK
    ("bE",   97, 102, "E", 0.80),  # QRVYFS
    ("l5",  103, 108, "C", 0.35),  # DKNKKA
    ("bF",  109, 115, "E", 0.90),  # SYKIINY
    ("t2",  116, 117, "C", 0.45),  # GD (beta turn)
    ("bG",  118, 125, "E", 0.90),  # YYDVDYYD
    ("l6",  126, 130, "C", 0.35),  # NNLKN
    ("bH",  131, 139, "E", 0.85),  # EVFDWIGKW
    ("Cend",140, 140, "C", 0.20),
]

seg_of = {}
conf = {}
for nm, s, e, t, c in SSE:
    for i in range(s, e + 1):
        seg_of[i] = nm
        conf[i] = c

# ----------------------------------------------------------------------------
# 2. coarse 3-D model : side-chain centroid coordinates
# ----------------------------------------------------------------------------
pos = {}

def strand(res_range, x_of, z, face_sign):
    """face_sign(i) -> +1 / -1 : which side of the sheet the side chain is on."""
    for i in res_range:
        pos[i] = (x_of(i), 3.0 * face_sign(i), z)

# --- main (thioredoxin) sheet.  strand order along z:  bB - bA - bC - bD
# +y face carries a1 and a3, -y face carries a2.
# bA parallel to bB (offset 20);  bA antiparallel to bC (i+j = 80);
# bC antiparallel to bD hairpin (i+j = 140).
odd = lambda i: 1 if i % 2 == 1 else -1
strand(range(12, 19), lambda i: (i - 13) * 3.4, 4.8, odd)      # bA
strand(range(33, 40), lambda i: (i - 33) * 3.4, 0.0, odd)      # bB
strand(range(64, 69), lambda i: (67 - i) * 3.4, 9.6, odd)      # bC
strand(range(71, 76), lambda i: (i - 73) * 3.4, 14.4, odd)     # bD


def helix(res_range, x0, dx, y_axis, z_axis, ref, phase, inward):
    """inward = +1 if 'phase 0' points toward +y, -1 if toward -y."""
    for i in res_range:
        x = x0 + (i - res_range[0]) * dx
        phi = math.radians((i - ref) * 100.0 + phase)
        y = y_axis + inward * 4.0 * math.cos(phi)
        z = z_axis + 4.0 * math.sin(phi)
        pos[i] = (x, y, z)


# a1 : follows bA, runs back (-x) over bA/bB on the +y face.
helix(list(range(22, 33)), 17.0, -1.5, 9.0, 2.4, 24, 0.0, -1)
# a3 : follows bD, runs back (-x) over bC/bD on the +y face.
helix(list(range(76, 91)), 10.0, -1.5, 9.0, 12.0, 84, 20.0, -1)
# a2 : sits on the -y face, runs +x, buried face points to +y.
helix(list(range(49, 61)), 2.5, 1.5, -9.0, 7.0, 54, 30.0, +1)

# --- C-terminal 4-stranded antiparallel sheet (bE-bF-bG-bH), lying under the
# -y face of the main sheet, shifted to the -x end, buried face toward +y.
CY = -14.0
def cstrand(res_range, x_of, z, buried_parity):
    for i in res_range:
        buried = (i % 2 == buried_parity)
        pos[i] = (x_of(i), CY + (3.0 if buried else -3.0), z)

cstrand(range(97, 103),  lambda i: -14 + 10 + (i - 99) * 3.4,  0.0, 1)   # bE
cstrand(range(109, 116), lambda i: -14 + 10 - (i - 112) * 3.4, 5.0, 0)   # bF
cstrand(range(118, 126), lambda i: -14 + 10 + (i - 121) * 3.4, 10.0, 1)  # bG
cstrand(range(131, 140), lambda i: -14 + 10 - (i - 135) * 3.4, 15.0, 1)  # bH

# --- loops: interpolate between flanking anchors, pushed slightly outward
def fill_loop(a, b):
    pa, pb = pos[a], pos[b]
    n = b - a
    for k in range(1, n):
        f = k / n
        bulge = 3.5 * math.sin(math.pi * f)
        p = [pa[j] + f * (pb[j] - pa[j]) for j in range(3)]
        p[1] += bulge * (1.0 if p[1] >= 0 else -1.0)
        pos[a + k] = tuple(p)

for a, b in [(18, 22), (32, 33), (39, 49), (60, 64), (68, 71), (75, 76),
             (90, 97), (102, 109), (115, 118), (125, 131)]:
    if b - a > 1:
        fill_loop(a, b)

# N-terminal tail: extended away from bA
for i in range(1, 12):
    pos[i] = (-3.4 - (12 - i) * 3.0, 0.0, 4.8)
pos[140] = (pos[139][0] - 3.4, pos[139][1], pos[139][2])

# ----------------------------------------------------------------------------
# 3. scoring
# ----------------------------------------------------------------------------
W = {'W': 1.00, 'F': 1.00, 'Y': 1.00, 'L': 0.95, 'I': 0.95, 'M': 0.95,
     'V': 0.85, 'R': 0.80, 'K': 0.78, 'E': 0.78, 'Q': 0.75,
     'N': 0.62, 'D': 0.62, 'H': 0.70, 'C': 0.65, 'T': 0.50,
     'S': 0.42, 'A': 0.40, 'P': 0.45, 'G': 0.12}

# explicit beta-ladder H-bond partners (highest geometric confidence)
LADDER = [
    # bA / bC  antiparallel (i+j = 80)
    (13, 67), (15, 65), (14, 66), (16, 64), (17, 63), (18, 62),
    # bA / bB  parallel (offset 20)
    (13, 33), (15, 35), (17, 37), (14, 34), (16, 36), (18, 38),
    # bC / bD  hairpin (i+j = 140)
    (65, 75), (66, 74), (67, 73),
    # bE / bF  antiparallel (i+j = 211)
    (99, 112), (101, 110), (100, 111), (102, 109), (98, 113), (97, 114),
    # bF / bG  hairpin (i+j = 233)
    (112, 121), (110, 123), (113, 120), (111, 122), (109, 124), (108, 125),
    # bG / bH  antiparallel (i+j = 256)
    (123, 133), (121, 135), (124, 132), (122, 134), (120, 136), (119, 137),
    (125, 131), (118, 138),
]
LADDER = set((min(a, b), max(a, b)) for a, b in LADDER if abs(a - b) >= 6)


def dist(i, j):
    a, b = pos[i], pos[j]
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in range(3)))


scores = {}
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(i, j)
        if d > 22:
            continue
        s = W[aa(i)] * W[aa(j)]
        s *= math.exp(-max(0.0, d - 5.0) / 3.0)
        s *= conf[i] * conf[j]
        # inter-domain (Trx domain vs C-terminal sheet) down-weight
        if (i <= 96) != (j <= 96):
            s *= 0.72
        # i,i+6/7 inside one helix are rarely true side-chain contacts
        if seg_of[i] == seg_of[j] and j - i < 9:
            s *= 0.35
        if (i, j) in LADDER:
            s *= 2.0
        # sequence-separation prior: ~3/4 of true side-chain contacts in a
        # globular domain of this size are |i-j| >= 24
        sep = j - i
        s *= 0.62 if sep < 12 else (0.88 if sep < 24 else 1.18)
        scores[(i, j)] = s

ranked_all = sorted(scores.items(), key=lambda kv: -kv[1])
ranked = ranked_all[:N_OUT]

# --- rescue: every large hydrophobic residue must be buried against something.
BIG = set('WFYLIMV')
used = set()
for (i, j), _ in ranked:
    used.add(i); used.add(j)
orphans = [i for i in range(5, L + 1) if aa(i) in BIG and i not in used]
extra = []
for o in orphans:
    cand = []
    for (i, j), sc in scores.items():
        if i == o or j == o:
            cand.append(((i, j), sc))
    cand.sort(key=lambda kv: -kv[1])
    extra.extend(c for c in cand[:3] if c[0] not in dict(ranked))
if extra:
    cut = int(0.6 * N_OUT)
    ranked = ranked[:cut] + extra + ranked[cut:]
    seen, dedup = set(), []
    for pr, sc in ranked:
        if pr not in seen:
            seen.add(pr); dedup.append((pr, sc))
    ranked = dedup[:N_OUT]

lines = []
top = ranked[0][1]
for rank, ((i, j), s) in enumerate(ranked):
    lines.append("%d %d %.4f" % (i, j, round(s / top, 4)))

with open(os.path.join(OUT, "protein_8dd5eb_contacts.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

print("wrote", len(lines), "pairs")
sep = [j - i for (i, j), _ in ranked]
print("frac |i-j|>=24 :", round(sum(1 for d in sep if d >= 24) / len(sep), 3))
print("top 30:")
for (i, j), s in ranked[:30]:
    print("  %3d %s - %3d %s   %.3f  d=%.1f" % (i, aa(i), j, aa(j), s, dist(i, j)))
