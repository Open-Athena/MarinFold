#!/usr/bin/env python3
"""
Contact prediction for protein_fba9bc (116 aa) from sequence alone.

Recognition
-----------
SLYERLGG EQKIARIAADIFDTHATNP TVASRY KDSDR ERVIKMVTEFLSAG TGGPQDYTG KSMPEAHRSMNI
NEAEYLAVIDDIMVALDKNEV GDQ EKQELLMIAASLKGEIIGA

This is a 2-on-2 (truncated / "trHb") globin.  The sequence matches the group-I/
group-III truncated-haemoglobin signature almost position-for-position, e.g.
Campylobacter jejuni Ctb / Synechocystis GlbN:

  ours  .SLYERLGGEQKIARIA...GTGGPQDYTGKSMPEAHRSMNIN...
  Ctb   MKTLYEKLGGEQAIYQM...AFGGTDLYDGRGMKEAHKGMNIS...

Landmarks used (standard globin nomenclature):
  helix A   1-6        short pre-B helix
  A-B hinge G7-G8      conserved Gly-Gly
  helix B   10-26      B10 = Phe20   (distal pocket)
  helix C   28-33      CD1  = Tyr33  (wedged against the haem)
  CD loop   34-37
  helix E   38-51      E7 = Met44, E11 = Phe48  (distal pocket)
  EF loop   52-64      contains the conserved "GG..Y.G"
  helix F   65-72      F8  = His68  (PROXIMAL histidine)
  helix G   73-92      G8  = Val81
  GH loop   93-97
  helix H   98-114

Fold model
----------
2-on-2 alpha-helical sandwich:  layer 1 = B over E (antiparallel),
layer 2 = G over H (antiparallel); the two layers are stacked with the haem
wedged between them.  Connectivity fixes the sideways register:
  * E -> (EF+F+FG) -> G, so E and G are stacked on one another (x ~ +5)
  * hence B and H are stacked on one another (x ~ -5)
  * the GH turn is short (93-97) -> G C-term meets H N-term
  * H C-term returns to the A helix / B N-term (classic globin A-H contact)
The haem is modelled as an excluded slab between the layers, so residues that
line the distal pocket (from B/E) are NOT allowed to "contact" residues that
line the proximal pocket (from F/G/H) straight through the cofactor.

The model is built as idealised helices on hand-placed axes; the helical phase
of each helix is chosen so that its hydrophobic moment points at the core.
Side-chain pseudo-centroids are then used for the contact score.
Scores are heuristic ranks, not probabilities.
"""

import itertools
import os

import numpy as np

SEQ = ("SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTG"
       "KSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA")
L = len(SEQ)
NOUT = 220
OUTDIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------- parameters
# Kyte-Doolittle, used only to orient each helix
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
          H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
          T=-0.7, W=-0.9, Y=-1.3, V=4.2)
# Tyr/Trp/His really do bury their rings in globin cores -> up-weight them
ORIENT = dict(KD)
for a, v in dict(Y=2.5, W=2.5, H=0.8, M=2.2, F=3.2).items():
    ORIENT[a] = v

# CB -> side-chain centroid distance (Angstrom)
REACH = dict(G=0.0, A=0.0, S=0.4, C=0.8, T=0.5, P=0.5, V=0.6, L=1.3, I=1.2,
             N=1.1, D=1.0, M=1.8, E=1.6, Q=1.7, K=2.2, R=2.6, H=1.4, F=1.7,
             Y=2.2, W=2.0)
# how readily each type makes a side-chain contact at all
TYPEF = dict(G=0.05, A=0.55, S=0.55, T=0.60, P=0.60, C=0.85, V=0.85, N=0.85,
             D=0.90, L=1.0, I=1.0, M=1.0, F=1.0, Y=1.0, W=1.0, K=1.0, R=1.0,
             E=1.0, Q=1.0, H=1.0)

CORE = np.array([0.0, 5.5, 0.0])          # centre of the sandwich (haem Fe)
HAEM = dict(rx=5.5, rz=6.0, ylim=(3.0, 8.0))

# -------------------------------------------------------------- helix layout
# layer 1 (y ~ 0):  B (x ~ -5, N-term up) antiparallel to E (x ~ +5, N-term down)
# layer 2 (y ~ 11.5): G (x ~ +5, N-term up) antiparallel to H (x ~ -5, N-term down)
# the two layers cross by ~20 deg; the haem is a slab between them.
HELICES = {
    'A': (1, 6,    np.array([-10.0, 6.0, 13.0]), np.array([-5.0, 8.0, 17.0])),
    'B': (10, 26,  np.array([-6.5, 0.0, 12.5]),  np.array([-4.0, 0.0, -11.5])),
    'C': (28, 33,  np.array([-3.0, -3.0, -13.0]), np.array([2.5, 0.5, -7.5])),
    'E': (38, 51,  np.array([4.0, 0.0, -10.0]),  np.array([6.0, 0.0, 10.0])),
    'G': (75, 92,  np.array([8.5, 11.5, 10.0]),  np.array([0.5, 11.5, -14.0])),
    'H': (98, 114, np.array([-9.0, 11.5, -12.0]), np.array([-1.0, 11.5, 11.5])),
}

# helix F is replaced by a LOOP in 2/2 globins: 52-72 runs from the top of E,
# over the back, down across the proximal haem face (His68 on the iron) and
# back up to the N-terminus of G.
WAYPOINTS = {
    51: np.array([6.0, 0.0, 10.0]),
    53: np.array([8.0, 2.0, 12.5]),
    56: np.array([6.5, 4.5, 15.0]),
    59: np.array([2.5, 7.0, 12.5]),
    62: np.array([-0.5, 8.0, 7.5]),
    65: np.array([-2.5, 8.5, 2.5]),
    68: np.array([0.0, 9.5, -1.0]),
    71: np.array([1.5, 11.5, 2.5]),
    74: np.array([5.5, 11.5, 7.5]),
    75: np.array([8.5, 11.5, 10.0]),
}

R_CA, R_CB = 2.3, 3.4
RISE_DEG = 100.0


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


ca = {}
sc = {}
assigned = {}

for name, (first, last, p1, p2) in HELICES.items():
    n = last - first
    u = unit(p2 - p1)
    ref = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(ref, u)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    v0 = unit(np.cross(u, ref))
    w0 = unit(np.cross(u, v0))
    mid = 0.5 * (p1 + p2)
    tgt = CORE - mid
    tgt = unit(tgt - np.dot(tgt, u) * u)      # inward direction, perp to axis

    best, best_phase = -1e9, 0.0
    for ph in range(0, 360, 5):
        s = 0.0
        for k in range(n + 1):
            ang = np.radians(ph + k * RISE_DEG)
            rad = np.cos(ang) * v0 + np.sin(ang) * w0
            s += ORIENT[SEQ[first - 1 + k]] * np.dot(rad, tgt)
        if s > best:
            best, best_phase = s, ph

    for k in range(n + 1):
        res = first + k
        ap = p1 + (p2 - p1) * (k / max(n, 1))
        ang = np.radians(best_phase + k * RISE_DEG)
        rad = np.cos(ang) * v0 + np.sin(ang) * w0
        ca[res] = ap + R_CA * rad
        sc[res] = ap + (R_CB + REACH[SEQ[res - 1]]) * rad
        assigned[res] = name

# ------------------------------------------------------------------- loops
INWARD = {59, 64, 68, 71}      # loop side chains that point into the pocket

def place_loop_res(res, p):
    rad = unit(p - CORE)
    if res in INWARD:
        rad = -rad
    ca[res] = p
    sc[res] = p + (1.1 + REACH[SEQ[res - 1]]) * rad
    assigned[res] = 'loop'

# the long E -> G connection (52-72, haem-proximal loop) follows waypoints
wp = sorted(WAYPOINTS.items())
for r, q in wp:
    if r not in ca:
        place_loop_res(r, q)
for (r0, q0), (r1, q1) in zip(wp[:-1], wp[1:]):
    for r in range(r0 + 1, r1):
        t = (r - r0) / float(r1 - r0)
        place_loop_res(r, (1 - t) * q0 + t * q1)

# remaining loops: interpolate between flanking helix ends, bulging outwards
loops = [(6, 10), (26, 28), (33, 38), (92, 98), (114, L + 1), (0, 1)]
for a_, b_ in loops:
    nres = b_ - a_ - 1
    if nres <= 0:
        continue
    pa = ca.get(a_)
    pb = ca.get(b_)
    if pa is None:
        pa = ca[b_] + unit(ca[b_] - CORE) * 4.5
    if pb is None:
        pb = ca[a_] + unit(ca[a_] - CORE) * 4.5
    mid = 0.5 * (pa + pb)
    out = unit(mid - CORE)
    span = np.linalg.norm(pb - pa)
    bulge = min(max(0.0, 0.55 * (3.1 * (nres + 1) - span)), 9.0)
    ctrl = mid + out * bulge
    for k in range(1, nres + 1):
        t = k / (nres + 1.0)
        place_loop_res(a_ + k,
                       (1 - t) ** 2 * pa + 2 * (1 - t) * t * ctrl + t ** 2 * pb)

assert len(sc) == L, (len(sc), sorted(set(range(1, L + 1)) - set(sc)))

# --------------------------------------------------------- haem exclusion
def crosses_haem(p, q):
    """True only if p and q sit on OPPOSITE faces of the haem disc.

    Residues that both line the distal pocket (or both the proximal side) are
    allowed to touch; only a pair separated by the porphyrin is blocked.
    """
    y0 = 0.5 * (HAEM['ylim'][0] + HAEM['ylim'][1])
    dp, dq = p[1] - y0, q[1] - y0
    if dp * dq > 0 or min(abs(dp), abs(dq)) < 1.5:
        return False
    t = dp / (dp - dq)
    m = p + t * (q - p)
    return (m[0] / HAEM['rx']) ** 2 + (m[2] / HAEM['rz']) ** 2 < 1.0


# ------------------------------------------------------------- scoring
D0, W = 6.8, 1.6


def sep_factor(d):
    if d >= 24:
        return 1.0
    if d >= 12:
        return 0.88
    return 0.72


raw, blocked = {}, {}
for i, j in itertools.combinations(range(1, L + 1), 2):
    if j - i < 6:
        continue
    d = float(np.linalg.norm(sc[i] - sc[j]))
    g = 1.0 / (1.0 + np.exp((d - D0) / W))
    if g < 0.01:
        continue
    f = g * TYPEF[SEQ[i - 1]] * TYPEF[SEQ[j - 1]] * sep_factor(j - i)
    blk = crosses_haem(sc[i], sc[j])
    if blk:
        f *= 0.45
    nloop = (assigned[i] == 'loop') + (assigned[j] == 'loop')
    f *= (1.0, 0.62, 0.38)[nloop]          # loop placement is least reliable
    raw[(i, j)] = f
    blocked[(i, j)] = blk

mx = max(raw.values())
norm = {k: v / mx for k, v in raw.items()}

# ------------------------------- knowledge-based anchors (2/2 globin memory)
# B/E antiparallel pair, distal haem pocket (B10 Phe20, E7 Met44, E11 Phe48)
BOOST = {
    (20, 48): 1.00, (20, 44): 0.85, (19, 49): 0.80, (16, 48): 0.70,
    (23, 45): 0.65, (24, 44): 0.60, (19, 45): 0.60, (20, 45): 0.50,
    (16, 45): 0.45, (23, 41): 0.45, (15, 49): 0.40, (12, 49): 0.30,
    (13, 49): 0.25, (27, 41): 0.20,
    # CD1 Tyr33 wedged on the haem next to B10
    (20, 33): 0.70, (33, 44): 0.50, (33, 48): 0.40, (19, 33): 0.35,
    (33, 41): 0.30, (23, 33): 0.30,
    # G/H antiparallel pair (tight 93-97 turn fixes the register, i+j ~ 191)
    (82, 109): 0.95, (85, 106): 0.90, (86, 105): 0.85, (89, 102): 0.85,
    (81, 110): 0.70, (78, 113): 0.70, (79, 109): 0.50, (85, 109): 0.50,
    (82, 106): 0.50, (79, 112): 0.45, (86, 102): 0.45, (88, 101): 0.40,
    (89, 99): 0.40, (78, 110): 0.40, (92, 99): 0.35, (75, 113): 0.35,
    # B over H (cross-layer, i+j ~ 124)
    (19, 105): 0.75, (15, 109): 0.70, (12, 112): 0.55, (19, 102): 0.50,
    (12, 109): 0.50, (16, 105): 0.50, (20, 104): 0.45, (23, 101): 0.45,
    (16, 108): 0.40, (15, 113): 0.40, (23, 105): 0.40, (26, 98): 0.35,
    (22, 102): 0.30,
    # E over G (cross-layer, i+j ~ 126)
    (48, 78): 0.70, (51, 75): 0.50, (38, 89): 0.45, (44, 85): 0.40,
    (41, 86): 0.40, (44, 82): 0.35, (47, 78): 0.30, (45, 82): 0.30,
    # A helix on the H helix C-terminus / B N-terminus
    (6, 113): 0.70, (3, 110): 0.60, (2, 109): 0.45, (6, 110): 0.40,
    (3, 113): 0.40, (2, 12): 0.40, (6, 12): 0.35, (3, 106): 0.30,
    # proximal side: His68 (F8) loop packing on the G helix
    (68, 85): 0.50, (68, 82): 0.40, (71, 82): 0.35, (59, 68): 0.35,
    (71, 85): 0.30, (59, 78): 0.30, (64, 81): 0.25,
}
final = dict(norm)
for k, bonus in BOOST.items():
    if k[1] - k[0] < 6:
        continue
    b = bonus * (0.45 if blocked.get(k, False) else 1.0)
    final[k] = final.get(k, 0.0) + b

ranked = sorted(final.items(), key=lambda kv: -kv[1])[:NOUT]
top = ranked[0][1]

out = os.path.join(OUTDIR, 'protein_fba9bc_contacts.txt')
with open(out, 'w') as fh:
    for (i, j), v in ranked:
        fh.write("%d %d %.4f\n" % (i, j, v / top))

print("wrote", out, len(ranked), "pairs")
seps = [j - i for (i, j), _ in ranked]
print("median |i-j| =", sorted(seps)[len(seps) // 2],
      " frac >=24:", round(sum(x >= 24 for x in seps) / len(seps), 2))
for (i, j), v in ranked[:25]:
    print("%3d %s - %3d %s  %.3f   %s/%s" %
          (i, SEQ[i - 1], j, SEQ[j - 1], v / top, assigned[i], assigned[j]))
