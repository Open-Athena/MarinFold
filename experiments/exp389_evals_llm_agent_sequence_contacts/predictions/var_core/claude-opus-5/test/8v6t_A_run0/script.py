#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_2afe93 (172 aa) from sequence alone.

Approach
--------
1.  Secondary structure / burial assignment from hydrophobic periodicity
    (helical moment, 100 deg/res, and beta moment, 180 deg/res) computed on
    this sequence only.
2.  Fold recognition from memory: the sequence has the hallmarks of a
    TIR (Toll/interleukin-1 receptor) domain -- a flavodoxin-like
    alpha/beta sandwich: 5 parallel strands, sheet order bB-bA-bC-bD-bE,
    helices aA + aE on one face and aB + aC + aD on the other; the
    "RDxxPG"-type BB-loop motif is present as R48-D49-T50-S51-K52-P53
    directly after strand bB.
    An extra beta-hairpin (93-99 / 103-108) is modelled at the bD position
    (the 93-99 segment shows a textbook 2-residue hydrophobic periodicity).
3.  A crude 3-D model is built by hand (idealised strands on a plane,
    helices as cylinders with the hydrophobic face turned towards the
    sheet, loops as interpolated arcs).
4.  Pseudo side-chain centres are placed, all i<j with j-i>=6 are scored
    with  (sigmoidal distance term) x (residue contact propensities)
    x (confidence weights), and the top N are written out.

The scores are heuristic ranks, NOT calibrated probabilities.
"""

import math, os

SEQ = ("SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQ"
       "VVLLGSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPK"
       "IIKYALDNYCVNYYSSSNSGSYLYPTSVYTKLGL")
L = len(SEQ)
assert L == 172
NPAIR = 327
OUT = os.path.dirname(os.path.abspath(__file__))

aa = lambda i: SEQ[i - 1]            # 1-based

# ---------------------------------------------------------------- residue data
SIZE = dict(G=0.0, A=0.6, S=0.9, C=1.1, T=1.1, P=1.1, V=1.3, N=1.6, D=1.6,
            I=2.0, L=2.0, M=2.4, E=2.3, Q=2.3, K=2.9, R=3.2, H=2.1, F=2.6,
            Y=2.9, W=3.1)
# empirical propensity to make side-chain contacts (Gly none, A/S/T few)
PROP = dict(G=0.05, A=0.45, S=0.45, T=0.50, P=0.50, C=0.85, V=0.85, N=0.70,
            D=0.75, E=0.90, Q=0.90, K=0.90, R=1.00, H=0.95, I=1.00, L=1.00,
            M=1.00, F=1.00, Y=1.00, W=1.00)

# ------------------------------------------------------------- 3-D model parts
pos = {}      # residue -> (CA-ish point, unit vector along the side chain)

def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v) if n else (0.0, 0.0, 1.0)

def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
def mul(a, s): return (a[0]*s, a[1]*s, a[2]*s)
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
                         a[0]*b[1]-a[1]*b[0])
def dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def dist(a, b): return math.sqrt(sum((p-q)**2 for p, q in zip(a, b)))

# --- beta sheet -------------------------------------------------------------
# (name, first, last, x, z0_residue, direction, parity_ref)
#   z = 3.3*dirn*(r - z0);   face B (+y) when (dirn*(r-z0)) % 2 == 0
STRANDS = [
    ("bB",  33,  40,  0.0,  40,  +1),
    ("bA",  10,  16,  4.8,  16,  +1),
    ("bC",  68,  74,  9.6,  74,  +1),
    ("bD",  93,  99, 14.4,  99,  +1),
    ("bDp",103, 108, 19.2, 103,  -1),
    ("bE", 130, 135, 24.0, 135,  +1),
]
for name, a, b, x, z0, dirn in STRANDS:
    for r in range(a, b + 1):
        lev = dirn * (r - z0)
        z = 3.3 * lev
        y = 1.5 if lev % 2 == 0 else -1.5
        pos[r] = ((x, y, z), (0.0, 1.0 if lev % 2 == 0 else -1.0, 0.0))

# --- helices ----------------------------------------------------------------
# (first, last, P0, P1, buried direction, reference residue for phase)
HELICES = [
    ("aA", 17,  31, (5.5, -10.0,  1.0), (0.3, -10.5, -17.5), (0, 1, 0), 24.6),
    ("aB", 54,  68, (0.5,  10.0,  0.5), (9.3,  10.5, -18.5), (0,-1, 0), 60.2),
    ("aC", 85,  92, (8.5,  10.0,  1.0), (13.0,  9.0, -13.5), (0,-1, 0), 88.7),
    ("aD",111, 121, (21.5, 10.0,-19.0), (25.0, 11.0,  -5.0), (0,-1, 0),114.1),
    ("aE",138, 152, (24.5,-10.0,  2.0), (15.5,-11.0, -18.0), (0, 1, 0),140.1),
]
for name, a, b, P0, P1, d, rref in HELICES:
    ax = unit(sub(P1, P0))
    dd = sub(d, mul(ax, dot(d, ax)))
    e1 = unit(dd)
    e2 = unit(cross(ax, e1))
    for r in range(a, b + 1):
        t = (r - a) / float(b - a)
        c = add(P0, mul(sub(P1, P0), t))
        th = math.radians(100.0 * (r - rref))
        u = unit(add(mul(e1, math.cos(th)), mul(e2, math.sin(th))))
        pos[r] = (add(c, mul(u, 3.3)), u)

# --- loops / termini (hand placed) ------------------------------------------
LOOP = {
    # N-terminal tail (SNAM is a cloning remnant) - trails into solvent
    1: (2.0, -6.0, -40.0), 2: (2.5, -4.0, -37.5), 3: (1.5, -6.0, -35.0),
    4: (1.0, -4.0, -32.5), 5: (1.5, -6.0, -30.0), 6: (2.0, -3.5, -28.0),
    7: (2.5, -5.5, -25.5), 8: (3.5, -3.0, -24.0), 9: (4.0, -4.5, -22.0),
    # aA -> bB
    32: (-0.5, -6.0, -21.0),
    # BB loop (41-53) sits on top of bB / bA, R48-D49..P53 motif
    41: (0.0, 1.0, 3.3),   42: (1.5, -0.5, 6.0),  43: (0.5, 1.5, 8.8),
    44: (1.8, 4.5, 7.0),   45: (-1.0, 4.5, 9.5),  46: (1.2, 7.0, 7.5),
    47: (-1.5, 8.5, 9.0),  48: (-3.5, 7.0, 7.0),  49: (-5.0, 8.5, 9.0),
    50: (-5.5, 10.5, 6.5), 51: (-4.0, 12.0, 8.5), 52: (-2.5, 11.5, 5.0),
    53: (-0.8, 10.5, 2.5),
    # CC loop (75-84), Gly/Ser rich, solvent exposed, over the top of bC
    75: (10.5, 2.5, 3.0),  76: (11.5, 1.5, 6.0),  77: (13.0, 3.0, 8.0),
    78: (14.0, 5.0, 10.5), 79: (13.0, 7.5, 12.0), 80: (11.0, 9.0, 13.5),
    81: (9.0, 10.5, 12.5), 82: (7.0, 11.0, 10.0), 83: (6.0, 10.5, 7.0),
    84: (7.0, 10.0, 4.0),
    # bD -> bD' hairpin turn
    100: (15.5, 0.5, 3.0), 101: (17.5, -0.5, 4.0), 102: (19.0, 0.5, 2.0),
    # bD' -> aD
    109: (19.5, 3.0, -19.0), 110: (20.3, 6.5, -20.5),
    # aD -> bE  (L123/L124 pack against the bE/bD' edge)
    122: (26.5, 9.5, -7.0), 123: (26.0, 6.5, -9.5), 124: (26.8, 4.0, -11.5),
    125: (26.0, 2.0, -14.0), 126: (27.0, 0.0, -16.5), 127: (26.0, -2.0, -19.0),
    128: (26.0, -1.0, -21.5), 129: (24.5, 1.0, -22.5),
    # bE -> aE
    136: (24.5, -1.5, 2.5), 137: (25.0, -5.5, 3.5),
    # C-terminal extension: modelled lying across the under-packed face A
    # of the central strands, then trailing off.
    153: (18.0, -7.0, -16.0), 154: (16.5, -5.5, -13.5), 155: (15.5, -7.0, -11.0),
    156: (14.0, -5.5, -9.0),  157: (13.0, -7.0, -6.5),  158: (11.5, -5.5, -4.5),
    159: (10.5, -7.0, -2.0),  160: (9.0, -5.0, -3.0),   161: (8.0, -5.5, -6.0),
    162: (7.0, -5.0, -8.5),   163: (6.0, -6.0, -11.0),  164: (5.5, -5.0, -13.5),
    165: (4.5, -6.5, -16.0),  166: (4.0, -5.0, -18.5),  167: (3.0, -6.5, -21.0),
    168: (2.0, -5.5, -23.5),  169: (1.0, -7.0, -26.0),  170: (0.0, -6.0, -28.0),
    171: (-1.0, -7.5, -30.5), 172: (-2.0, -6.5, -32.5),
}
CENTRE = (12.0, 0.0, -9.0)
for r, p in LOOP.items():
    pos[r] = (p, unit(sub(p, CENTRE)))

assert len(pos) == L, sorted(set(range(1, L + 1)) - set(pos))

# pseudo side-chain centre
SC = {r: add(p, mul(u, 0.45 * SIZE[aa(r)])) for r, (p, u) in pos.items()}

# ------------------------------------------------------- confidence weighting
# per-residue structural confidence (low where the model is a guess)
conf = {}
for r in range(1, L + 1):
    if r <= 9:            c = 0.30        # cloning tag / N-terminal tail
    elif r >= 153:        c = 0.45        # C-terminal extension, placement guessed
    elif 75 <= r <= 84:   c = 0.60        # Gly-rich CC loop
    elif 122 <= r <= 129: c = 0.65
    elif 41 <= r <= 53:   c = 0.75        # BB loop
    elif 100 <= r <= 110: c = 0.80
    else:                 c = 1.00
    conf[r] = c

# ------------------------------------------- curated high-confidence boosts
BOOST = {}
def boost(pairs, w):
    for i, j in pairs:
        a, b = min(i, j), max(i, j)
        BOOST[(a, b)] = max(BOOST.get((a, b), 0.0), w)

# cross-strand ladders, buried (face B) side -- the structural core
boost([(14, 38), (12, 36), (16, 40), (12, 70), (14, 72), (16, 74),
       (70, 95), (72, 97), (74, 99), (99, 103), (97, 105), (95, 107),
       (103, 135), (105, 133), (107, 131)], 0.55)
# cross-strand ladders, solvent-ward (face A) side
boost([(15, 39), (13, 37), (11, 35), (15, 73), (13, 71), (11, 69),
       (71, 96), (73, 98), (69, 94), (96, 106), (98, 104), (94, 108),
       (104, 134), (106, 132), (108, 130)], 0.35)
# helix / sheet core packing
boost([(21, 39), (21, 15), (24, 13), (25, 37), (25, 13), (28, 11), (28, 35),
       (56, 38), (56, 40), (60, 38), (60, 14), (64, 12), (64, 70),
       (88, 72), (88, 99), (89, 97), (85, 74), (92, 95),
       (114, 105), (114, 133), (118, 103), (118, 131), (111, 107),
       (140, 134), (144, 132), (144, 104), (147, 130), (147, 104),
       (148, 106), (151, 108)], 0.40)
# helix-helix packing on face B
boost([(60, 89), (64, 92), (56, 85), (118, 121)], 0.20)
# BB-loop hydrophobics buried at the top of the sheet
boost([(44, 40), (44, 56), (46, 56), (46, 60), (45, 38), (44, 16)], 0.20)

# ------------------------------------------------------------------- scoring
cands = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = dist(SC[i], SC[j])
        if d > 13.0:
            continue
        g = 1.0 / (1.0 + math.exp((d - 6.5) / 1.3))
        s = g * PROP[aa(i)] * PROP[aa(j)] * conf[i] * conf[j]
        sep = j - i
        if sep < 12:
            s *= 0.80                      # most true contacts are long range
        elif sep < 24:
            s *= 0.92
        s += BOOST.get((i, j), 0.0) * PROP[aa(i)] * PROP[aa(j)]
        if s > 0.0:
            cands.append((s, i, j))

cands.sort(key=lambda t: (-t[0], t[1], t[2]))
sel = cands[:NPAIR]

hi = sel[0][0]
with open(os.path.join(OUT, "protein_2afe93_contacts.txt"), "w") as fh:
    for s, i, j in sel:
        fh.write("%d %d %.4f\n" % (i, j, s / hi))

print("wrote", len(sel), "pairs; score range %.3f .. %.3f" % (sel[0][0], sel[-1][0]))
seps = [j - i for _, i, j in sel]
print("frac |i-j|>=24: %.2f" % (sum(1 for x in seps if x >= 24) / float(len(seps))))
for s, i, j in sel[:25]:
    print("%3d %-1s  %3d %-1s   %.3f" % (i, aa(i), j, aa(j), s))
