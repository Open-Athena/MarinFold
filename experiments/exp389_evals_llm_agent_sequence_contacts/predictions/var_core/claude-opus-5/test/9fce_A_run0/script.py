#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_3c5cb5 (229 aa) from sequence alone.

Recognition
-----------
The sequence carries the canonical Class-I (Rossmann-like) SAM-dependent
methyltransferase fingerprints:

    motif I    V51-L52-D53-L54-G55-A56-G57-T58-G59   ("(V/I)L(D/E)xGxGxG")
    motif II   E73-V74-V75-L76-V77-D78                (acidic end of beta2)
    motif III  V97..T101-G102-D103                    ("TGD", adenine N6)
    post-beta4 F113-D114-A115-V116-V117-S118-G119
    "..LRPGG-VFVNV.."  (beta5 after the  KPGG  turn)
    "..LRDAGF-RSVDCLAK-DFR-FATYAGW"  (C-terminal beta6/beta7 hairpin)

It aligns residue-for-residue with the UbiE/MenG/Coq5 family
(2-methoxy-6-polyprenyl-1,4-benzoquinol / demethylmenaquinone methylase,
Pfam Methyltransf_11 plus the family-specific N- and C-terminal extensions):
e.g. ours 205-DAGFRSVDCLAKDFRFATYAGWVS-229  vs  E. coli UbiE
          ...QDAGFESVDYYNLTAGVVALHRGYKF.

Model
-----
An idealised backbone is built for the canonical class-I MTase topology:

  7-stranded mixed sheet, strand order  b3-b2-b1-b4-b5-b7-b6
  b1..b6 parallel, b7 antiparallel (inserted between b5 and b6; b6/b7 are a
  C-terminal hairpin).  Right-handed crossovers put aA,aB on one face and
  aC,aD,aE on the other.  The N-terminal extension (aZ1,aZ2) caps the
  otherwise-bare b4/b5/b7/b6 part of the aA/aB face, and aE/aF form the
  substrate "lid".

Strands are laid out as a flat sheet (4.8 A between strands, 3.3 A rise,
Cbeta alternating +-1.5 A).  Helices are ideal alpha-helices placed on
hand-chosen axes; the helical phase is fitted so that the amphipathic
"buried" face (read off the sequence periodicity) points at the core.

Pairs are then ranked by a heuristic score combining modelled Cbeta distance,
per-residue side-chain contact propensity, and a confidence weight for the
secondary-structure elements involved.  The scores are heuristic ranks, NOT
calibrated probabilities.
"""

import math
import os

import numpy as np

SEQ = ("GSAQTFEIKGNDLWDPTTFDALRRQLIPSFDLIYEAAVRTVAATVPTAPRVLDLGAGTGLLSAAILRELP"
       "DSEVVLVDRSELMLTQARGRFASQDGVTVQTGDLTDPLPEGGFDAVVSGLAIHHLSHTGKRDLFRRIREA"
       "LRPGGVFVNVEQVQGPLPHLESLYDSQHELHVIREQAPAHEWAAGRERMKFDVCIDLETQLQWLRDAGFR"
       "SVDCLAKDFRFATYAGWVS")
L = len(SEQ)
assert L == 229
NOUT = 435
OUTDIR = os.path.dirname(os.path.abspath(__file__))

aa = lambda r: SEQ[r - 1]

CENTER = np.array([14.4, -3.0, 0.0])      # approximate core centroid

# ----------------------------------------------------------------- strands --
# (name, first, last, x, sign, ref, parity_for_+z)   t(r) = sign*(r-ref)
STRANDS = [
    ("b3",  96, 103,  0.0, +1, 100, 1),
    ("b2",  72,  79,  4.8, +1,  77, 0),
    ("b1",  49,  55,  9.6, +1,  53, 0),
    ("b4", 112, 118, 14.4, +1, 116, 1),
    ("b5", 146, 150, 19.2, +1, 148, 1),
    ("b7", 221, 227, 24.0, -1, 223, 0),
    ("b6", 211, 217, 28.8, +1, 214, 1),
]

# ------------------------------------------------------------------ helices --
# (name, first, last, axis_start, axis_end_direction_point, buried_face)
HELICES = [
    ("aZ1",  17,  28, (12.0, -4.0, 20.0), (25.0,  7.0, 15.0), [19, 22, 26]),
    ("aZ2",  31,  45, (26.0, 10.0, 13.0), (12.0, -5.0,  6.0), [34, 37, 38, 41, 45]),
    ("aA",   59,  69, (12.5,  5.0,  9.5), (8.5, -12.0,  9.5), [62, 65, 66, 69]),
    ("aB",   80,  94, (3.5,   6.5, 10.5), (-1.5, -14.5, 10.5), [83, 84, 87, 91]),
    ("aD1", 119, 126, (15.5,  8.5, -7.0), (11.0, 16.0, -11.0), [121, 122, 125]),
    ("aD2", 131, 142, (12.5, 11.0, -12.5), (20.5, -6.0, -12.5), [133, 134, 137, 140, 141]),
    ("aE",  159, 175, (14.0, 16.0, -16.0), (36.0,  8.0, -20.0), [160, 163, 167, 170, 174]),
    ("aF",  185, 208, (14.0, 22.0, -13.0), (31.0, -10.0, -9.0), [189, 193, 197, 201, 204]),
]

RISE = 1.5
RAD_CA = 2.3
RAD_CB = 3.6
TWIST = math.radians(100.0)

CA, CB, SSE = {}, {}, {}


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


# -- build sheet ---------------------------------------------------------------
for name, first, last, x, sign, ref, par in STRANDS:
    for r in range(first, last + 1):
        t = sign * (r - ref)
        ca = np.array([x, 3.3 * t, 0.0])
        zs = 1.5 if (r % 2 == par) else -1.5
        CA[r] = ca
        CB[r] = ca + np.array([0.0, 0.0, zs])
        SSE[r] = name

# -- build helices -------------------------------------------------------------
for name, first, last, p0, p1, buried in HELICES:
    p0 = np.array(p0, dtype=float)
    d = unit(np.array(p1, dtype=float) - p0)
    # orthonormal frame
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, d)) > 0.9:
        tmp = np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(d, tmp))
    v = np.cross(d, u)
    n = last - first + 1

    best, best_phase = None, 0.0
    for k in range(72):
        ph = k * math.pi / 36.0
        tot = 0.0
        for r in buried:
            i = r - first
            ang = ph + i * TWIST
            rad = math.cos(ang) * u + math.sin(ang) * v
            cb = p0 + d * (RISE * i) + RAD_CB * rad
            tot += np.linalg.norm(cb - CENTER)
        if best is None or tot < best:
            best, best_phase = tot, ph

    for i in range(n):
        r = first + i
        ang = best_phase + i * TWIST
        rad = math.cos(ang) * u + math.sin(ang) * v
        CA[r] = p0 + d * (RISE * i) + RAD_CA * rad
        CB[r] = p0 + d * (RISE * i) + RAD_CB * rad
        SSE[r] = name

# -- build loops ---------------------------------------------------------------
LOOPS = [
    (29, 30, None), (46, 48, None), (56, 58, (12.0, 10.0, 4.0)),
    (70, 71, None), (95, 95, None), (104, 111, (6.0, -6.0, -13.0)),
    (127, 130, (8.0, 20.0, -12.0)), (143, 145, None),
    (151, 158, (24.0, 14.0, -8.0)), (176, 184, (30.0, 20.0, -24.0)),
    (209, 210, None), (218, 220, (29.0, 15.0, 2.0)),
]
for first, last, ctrl in LOOPS:
    a, b = CA[first - 1], CA[last + 1]
    c = np.array(ctrl, dtype=float) if ctrl is not None else (a + b) / 2.0
    n = last - first + 1
    for i in range(n):
        s = (i + 1.0) / (n + 1.0)
        ca = (1 - s) ** 2 * a + 2 * (1 - s) * s * c + s ** 2 * b
        CA[first + i] = ca
        CB[first + i] = ca + 1.5 * unit(ca - CENTER + 1e-6)
        SSE[first + i] = "loop"

# N-terminal tail 1-16 : extended, away from the core, anchored at aZ1
anchor = CA[17]
tail_dir = unit(anchor - CENTER) * 0.55 + unit(np.array([-1.0, -0.6, 0.6])) * 0.85
for r in range(16, 0, -1):
    ca = CA[r + 1] + 3.0 * tail_dir + np.array([0.0, 0.0, 0.0])
    CA[r] = ca
    CB[r] = ca + 1.5 * unit(ca - CENTER)
    SSE[r] = "nterm"

# C-terminal tail 228-229
for r in (228, 229):
    ca = CA[r - 1] + 3.2 * unit(CA[r - 1] - CENTER + np.array([0.0, -1.0, 0.0]))
    CA[r] = ca
    CB[r] = ca + 1.5 * unit(ca - CENTER)
    SSE[r] = "cterm"

assert len(CA) == L

# ------------------------------------------------------------------ scoring --
RW = {'G': 0.12, 'A': 0.48, 'S': 0.50, 'T': 0.62, 'C': 0.85, 'P': 0.50,
      'V': 0.95, 'I': 1.00, 'L': 1.00, 'M': 1.00, 'F': 1.05, 'Y': 1.05,
      'W': 1.05, 'K': 0.90, 'R': 1.00, 'E': 0.90, 'Q': 0.90, 'D': 0.80,
      'N': 0.80, 'H': 0.92}

CONF = {"b1": 1.00, "b2": 1.00, "b3": 0.97, "b4": 1.00, "b5": 0.97,
        "b6": 0.78, "b7": 0.78,
        "aA": 0.90, "aB": 0.88, "aD1": 0.80, "aD2": 0.86,
        "aZ1": 0.50, "aZ2": 0.58, "aE": 0.48, "aF": 0.50,
        "loop": 0.38, "nterm": 0.16, "cterm": 0.30}

CORE_STRANDS = {"b1", "b2", "b3", "b4", "b5"}

# extra knowledge-based boosts (cofactor site / family specifics)
BOOST = {
    (53, 78): 1.45,   # motif-I / motif-II acidics, both on the SAM ribose
    (78, 103): 1.35,  # ribose + adenine-N6 acidic of the SAM pocket
    (58, 78): 1.15,   # Gly-rich loop over the methionine arm
    (53, 77): 1.10,
    (55, 118): 1.10,
    (82, 103): 1.15,  # aB N-cap lines the adenine pocket
    (83, 103): 1.15,
    (102, 113): 1.10,
    (147, 224): 1.20,  # b5/b7 aromatic pair
    (113, 147): 1.15,
}

pairs = []
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        d = float(np.linalg.norm(CB[i] - CB[j]))
        if d > 12.5:
            continue
        si, sj = SSE[i], SSE[j]
        if si == sj and si not in ("loop", "nterm", "cterm"):
            continue                      # i,i+6 inside one SSE never touches
        dm = max(d, 4.9)              # sub-contact distances are model artefacts
        dw = 1.0 if dm <= 5.2 else math.exp(-((dm - 5.2) ** 2) / 11.0)
        if si.startswith("a") and sj.startswith("a"):
            dw *= 0.80                # helix/helix placement is the least precise
        rw = math.sqrt(RW[aa(i)] * RW[aa(j)])
        cw = math.sqrt(CONF.get(si, 0.3) * CONF.get(sj, 0.3))
        s = dw * rw * cw
        if si in CORE_STRANDS and sj in CORE_STRANDS:
            # cross-strand partners whose Cbeta point to opposite faces are
            # only kept as a register hedge -> demote them
            if CB[i][2] * CB[j][2] < 0:
                s *= 0.62
        if si in CORE_STRANDS and sj in CORE_STRANDS:
            s *= 1.18                     # sheet ladders are the safest bet
        if (si in CORE_STRANDS) != (sj in CORE_STRANDS):
            s *= 1.04
        s *= BOOST.get((i, j), 1.0)
        if abs(i - j) >= 24:
            s *= 1.05                     # ~3/4 of true contacts are long range
        pairs.append((s, i, j, d))

pairs.sort(key=lambda p: -p[0])
sel = pairs[:NOUT]

top = sel[0][0]
with open(os.path.join(OUTDIR, "protein_3c5cb5_contacts.txt"), "w") as fh:
    for s, i, j, d in sel:
        fh.write("%d %d %.4f\n" % (i, j, s / top))

print("wrote %d pairs" % len(sel))
for s, i, j, d in sel[:45]:
    print("%4d %s  %4d %s   d=%.1f  %s/%s  %.3f" %
          (i, aa(i), j, aa(j), d, SSE[i], SSE[j], s / top))
