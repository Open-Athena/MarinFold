#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_8dd5eb (140 aa) from sequence alone.

Strategy
--------
1. Secondary structure assigned by hand from hydrophobic periodicity
   (alternating i/i+2 patterns -> strand, 3.6-periodic amphipathic faces ->
   helix, Gly/Pro/Asn-rich stretches -> turns).
2. A thioredoxin-like (GST-N / glutaredoxin-like) core was assumed for the
   N-terminal half, with the C-terminal beta-hairpins extending the same
   sheet and two further helices packing on the two faces.
3. An idealised coarse 3-D model is built (sheet residues on a pleated
   lattice, helices as ideal alpha-helices whose rotational phase is chosen
   so their hydrophobic face points at the sheet, loops interpolated).
4. Side-chain pseudo-centroid distances in that model are converted into
   heuristic ranks (NOT probabilities) weighted by residue type
   (large residues score high, Gly ~0, Ala/Ser/Thr low), by a salt-bridge /
   hydrophobic-pair bonus, and by a mild long-range bonus.
"""
import math, os, itertools

SEQ = ("GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFF"
       "NDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS")
L = len(SEQ)
assert L == 140
NPAIRS = 266
OUT = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# 1. secondary structure (1-based, inclusive)
# ----------------------------------------------------------------------------
STRANDS = {           # name: (start, stop, strand_index_in_sheet, y(i) function)
    'b2': (42, 46, 0, lambda i: i - 43),      # QKISRG   parallel to b1
    'b1': (12, 17, 1, lambda i: i - 13),      # DIVFYG   central strand
    'b3': (61, 67, 2, lambda i: i - 65),      # HCGVVDI  parallel to b1
    'b4': (71, 77, 3, lambda i: 73 - i),      # FFNDILY  antiparallel hairpin w/ b3
    'b7': (118, 124, 4, lambda i: i - 122),   # YYDVDYY  antiparallel to b4
    'b6': (109, 115, 5, lambda i: 111 - i),   # SYKIINY  antiparallel hairpin w/ b7
    'b5': (98, 102, 6, lambda i: i - 101),    # RVYFS    antiparallel to b6
}
# helices: (start, stop, axis_start, axis_end, face)  face +1 = z>0 side of sheet
HELICES = {
    'a1': (23, 38, (7.0, 14.0, 9.5), (1.0, -8.0, 10.0), +1),   # SVEIYLSEKNIIYKII
    'a2': (49, 59, (2.0, 8.0, -9.5), (8.0, -7.0, -10.0), -1),  # HFISIMVNNYR
    'a3': (78, 89, (14.0, -13.0, 9.5), (20.0, 4.0, 10.0), +1), # SVRLKNISKLEN
    'a4': (128, 139, (26.0, -10.0, -9.5), (22.0, 7.0, -10.0), -1),  # LKNEVFDWIGKW
}
DX, DY = 4.8, 3.4                      # inter-strand / intra-strand spacing

HPHOB = set('FWYLIMVC')
KD = {'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5,
      'G': -0.4, 'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8,
      'P': -1.6, 'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2}
# propensity of a residue to make a side-chain contact at all
WRES = {'G': 0.03, 'A': 0.40, 'S': 0.45, 'T': 0.50, 'P': 0.50, 'C': 0.85,
        'D': 0.70, 'N': 0.65, 'E': 0.80, 'Q': 0.80, 'H': 0.85, 'K': 0.80,
        'R': 0.85, 'M': 0.90, 'I': 0.95, 'L': 0.95, 'V': 0.90, 'F': 1.00,
        'W': 1.00, 'Y': 1.00}

def aa(i):            # 1-based
    return SEQ[i - 1]

# ----------------------------------------------------------------------------
# 2. build coarse coordinates (side-chain pseudo-centroid per residue)
# ----------------------------------------------------------------------------
cen = {}      # resnum -> (x,y,z) side-chain centroid
cb = {}       # resnum -> (x,y,z) backbone-ish anchor
ss = {i: 'C' for i in range(1, L + 1)}

for name, (a, b, idx, yf) in STRANDS.items():
    for i in range(a, b + 1):
        ss[i] = 'E'
        y = yf(i)
        side = 1.0 if (y % 2 == 0) else -1.0
        x = idx * DX
        cb[i] = (x, y * DY, side * 1.5)
        cen[i] = (x, y * DY, side * 4.0)

def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)

def helix_coords(a, b, p0, p1, face, phase):
    ax = unit(tuple(p1[k] - p0[k] for k in range(3)))
    tmp = (0.0, 0.0, 1.0)
    if abs(ax[2]) > 0.9:
        tmp = (1.0, 0.0, 0.0)
    u = unit((ax[1] * tmp[2] - ax[2] * tmp[1],
              ax[2] * tmp[0] - ax[0] * tmp[2],
              ax[0] * tmp[1] - ax[1] * tmp[0]))
    v = (ax[1] * u[2] - ax[2] * u[1],
         ax[2] * u[0] - ax[0] * u[2],
         ax[0] * u[1] - ax[1] * u[0])
    out = {}
    for k, i in enumerate(range(a, b + 1)):
        th = math.radians(phase + 100.0 * k)
        d = tuple(math.cos(th) * u[j] + math.sin(th) * v[j] for j in range(3))
        p = tuple(p0[j] + ax[j] * 1.5 * k for j in range(3))
        out[i] = (tuple(p[j] + 2.3 * d[j] for j in range(3)),
                  tuple(p[j] + 4.2 * d[j] for j in range(3)), d)
    return out

for name, (a, b, p0, p1, face) in HELICES.items():
    best, bestsc = None, -1e9
    for phase in range(0, 360, 5):
        co = helix_coords(a, b, p0, p1, face, phase)
        # buried direction is towards the sheet, i.e. -face in z
        sc = sum(KD[aa(i)] * (-face * co[i][2][2]) for i in range(a, b + 1))
        if sc > bestsc:
            bestsc, best = sc, co
    for i in range(a, b + 1):
        ss[i] = 'H'
        cb[i], cen[i] = best[i][0], best[i][1]

# loops: interpolate between the flanking anchored residues, bulge outwards
anch = sorted(cen)
for i in range(12, L + 1):
    if i in cen:
        continue
    lo = max([j for j in anch if j < i], default=None)
    hi = min([j for j in anch if j > i], default=None)
    if lo is None:
        lo = hi
    if hi is None:
        hi = lo
    t = (i - lo) / float(hi - lo) if hi != lo else 0.0
    base = tuple(cen[lo][k] * (1 - t) + cen[hi][k] * t for k in range(3))
    bulge = 3.0 * math.sin(math.pi * t)
    zsign = 1.0 if base[2] >= 0 else -1.0
    cen[i] = (base[0], base[1], base[2] + zsign * bulge)
    cb[i] = cen[i]
# N-terminal tag/disordered segment: park it far away so it makes no contacts
for i in range(1, 12):
    cen[i] = (-60.0 - i, 60.0, 60.0)

def dist(i, j):
    return math.sqrt(sum((cen[i][k] - cen[j][k]) ** 2 for k in range(3)))

# ----------------------------------------------------------------------------
# 3. score pairs
# ----------------------------------------------------------------------------
POS, NEG = set('KRH'), set('DE')
POLAR = set('NQSTYHKRDE')
pairs = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        ai, aj = aa(i), aa(j)
        if ai == 'G' or aj == 'G':
            continue
        if i <= 11 or j <= 11:
            continue
        d = dist(i, j)
        if d > 16.0:
            continue
        geo = math.exp(-max(0.0, d - 6.0) / 2.6)
        w = math.sqrt(WRES[ai] * WRES[aj])
        bonus = 1.0
        if ai in HPHOB and aj in HPHOB:
            bonus *= 1.25
        if (ai in POS and aj in NEG) or (ai in NEG and aj in POS):
            bonus *= 1.20
        if ai in POLAR and aj in POLAR and ss[i] == 'E' and ss[j] == 'E':
            bonus *= 1.10                     # cross-ladder polar pair
        if ss[i] == 'E' and ss[j] == 'E':
            bonus *= 1.25                     # strand-strand pairs are reliable
        elif ss[i] == 'C' or ss[j] == 'C':
            bonus *= 0.72                     # loop placements are unreliable
        sep = abs(j - i)
        if sep >= 24:
            bonus *= 1.10
        elif sep < 12:
            bonus *= 0.92
        pairs.append((geo * w * bonus, i, j, d))

# explicit beta-ladder register pairs get an extra, hand-set boost: these are
# the pairs I am most confident about if the topology is right at all.
LADDER = []
def ladder(p, q, n1, n2, anti, off):
    """pair strand p (a..b) with strand q using i+j=off (anti) or j-i=off."""
    a, b = n1
    for i in range(a, b + 1):
        j = (off - i) if anti else (i + off)
        if n2[0] <= j <= n2[1]:
            LADDER.append((min(i, j), max(i, j)))
            for k in (-1, 1):
                if n2[0] <= j + k <= n2[1] and abs((j + k) - i) >= 6:
                    LADDER.append((min(i, j + k), max(i, j + k)))

ladder('b3', 'b4', (61, 67), (71, 77), True, 138)
ladder('b6', 'b7', (109, 115), (118, 124), True, 233)
ladder('b1', 'b3', (12, 17), (61, 67), False, 52)
ladder('b1', 'b2', (12, 17), (42, 46), False, 30)
ladder('b4', 'b7', (71, 77), (118, 124), True, 195)
ladder('b5', 'b6', (98, 102), (109, 115), True, 212)
LAD = set(p for p in LADDER if p[1] - p[0] >= 6)

out = []
for sc, i, j, d in pairs:
    if (i, j) in LAD:
        sc *= 1.55
    out.append((sc, i, j))
out.sort(reverse=True)
out = out[:NPAIRS]

with open(os.path.join(OUT, 'protein_8dd5eb_contacts.txt'), 'w') as fh:
    for rank, (sc, i, j) in enumerate(out, 1):
        fh.write("%d %d %.4f\n" % (i, j, sc))
print("wrote", len(out), "pairs")
sepc = sum(1 for sc, i, j in out if j - i >= 24)
print("fraction |i-j|>=24:", round(sepc / float(len(out)), 3))
