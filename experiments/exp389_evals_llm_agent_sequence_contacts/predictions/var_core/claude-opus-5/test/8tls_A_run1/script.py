#!/usr/bin/env python3
"""
Contact prediction for protein_fba9bc (116 aa) from sequence alone.

Reasoning chain (all from sequence + remembered fold knowledge, no DB lookups):

1. Sequence:
   SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTGKSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA
   Composition is strongly alpha-helical, 116 aa, with Gly/Pro punctuation at
   G7-G8, P27, G52/G54/G55/P56, G61/P65, G95, G111/G115.
   The motifs "..LYERLGG.." near the N-terminus and "GG.x.Y.G..M.EAH.." in the
   middle (our G54-G55 ... Y59 ... M64 ... H68) are the hallmark of the
   2/2 (truncated) haemoglobin / globin-like family (group I trHb, e.g.
   cyanobacterial GlbN / mycobacterial HbN).  H68 is the proximal HisF8.
   => assume the 2-on-2 alpha-helical sandwich globin fold.

2. Secondary structure from the Gly/Pro punctuation + amphipathic periodicity:
     A  2-6      (short pre-A/A helix)
     B  10-26    (ends at P27)
     CD 27-36    (loop)
     E  37-51    (ends at G52-G54-G55-P56)
     EF 52-63    (long Gly/Pro-rich loop)
     F  64-73    (short, proximal His68 = F8)
     G  76-93    (ends at G95)
     H  97-115
   Helical-wheel analysis of each helix (below) gives the buried face.

3. Topology (2/2 globin):  B and E antiparallel (distal layer), G and H
   antiparallel (proximal layer); B lies in the groove of the G/H pair, so
   B/G, B/H and G/H are all interfaces; E packs on B and touches H only at
   the edge.  Classical globin helix-helix interfaces A/H, B/E, B/G, B/H,
   F/H, G/H are reproduced.  Chain directions fixed by the loops:
   B runs "down" (N-term away from haem), E "up", G "up", H "down".

4. Idealised helix axes are placed with those relative positions, the
   rotational phase of every helix and the axial offsets are optimised to
   bury the hydrophobic face, side-chain pseudo-centroids are built, and
   pairs are ranked by a packing score (distance x residue-type propensity
   x sequence-separation prior x salt-bridge bonus).
"""

import math
import numpy as np

SEQ = ("SLYERLGGEQKIARIAADIFDTHATNPTVASRYKDSDRERVIKMVTEFLSAGTGGPQDYTG"
       "KSMPEAHRSMNINEAEYLAVIDDIMVALDKNEVGDQEKQELLMIAASLKGEIIGA")
L = len(SEQ)
assert L == 116
NPAIRS = 220
OUT = "protein_fba9bc_contacts.txt"

aa = lambda i: SEQ[i - 1]          # 1-based

# ----------------------------------------------------------------- scales
# side-chain pseudo-centroid distance from the helix axis (Angstrom)
RSC = dict(G=2.3, A=3.3, S=3.5, C=4.0, T=3.8, P=3.7, V=4.1, I=4.6, L=4.7,
           D=4.1, N=4.2, E=4.9, Q=5.0, M=5.1, K=5.4, R=5.9, H=4.9, F=5.1,
           Y=5.5, W=5.8)
# "how often does this residue make a side-chain contact" propensity
PROP = dict(G=0.05, A=0.45, S=0.45, T=0.55, P=0.50, C=0.90, V=0.95, I=1.05,
            L=1.05, M=1.05, F=1.10, Y=1.10, W=1.10, H=0.95, K=0.95, R=1.00,
            E=0.95, Q=0.95, D=0.80, N=0.80)
# hydrophobicity used to orient (bury) the helix faces
HYD = dict(I=4.5, V=4.2, L=3.8, F=3.4, C=2.5, M=2.6, A=1.8, W=2.2, Y=1.5,
           G=-0.4, T=-0.7, S=-0.8, P=-1.6, H=-0.8, E=-3.5, Q=-3.0, D=-3.5,
           N=-3.0, K=-3.9, R=-4.0)
POS = set("KR")
NEG = set("DE")

# ------------------------------------------------- secondary structure
HELICES = {                      # name: (first, last)
    "A": (2, 6),
    "B": (10, 26),
    "E": (37, 51),
    "F": (64, 73),
    "G": (76, 93),
    "H": (97, 115),
}
LOOPS = {                        # name: (first, last, control points)
    "AB": (7, 9, []),
    "CD": (27, 36, [(1.5, 2.5, -16.5), (5.0, 4.0, -19.0), (8.5, 3.0, -15.0)]),
    "EF": (52, 63, [(13.0, 4.0, 10.0), (15.5, 1.5, 3.0), (14.0, -2.0, -2.0)]),
    "FG": (74, 75, []),
    "GH": (94, 96, [(1.5, -12.0, 13.5)]),
}

# helix axis endpoints: (point at first residue, point at last residue)
# layer 1 (distal) : B at (0,0), E at (9.5,1)
# layer 2 (proximal): G at (-3.5,-9.5), H at (6,-9.5)
# z fixed by the inter-helix registers derived from hydrophobic matching:
#   B/E  i+j = 60.5 ;  B/G  i+j = 104.5 ;  G/H  i+j = 191
AXES = {
    "A": (np.array([7.5, -4.5, 15.5]), np.array([2.5, -3.0, 13.0])),
    "B": (np.array([-1.0, 0.5, 12.0]), np.array([1.0, -0.5, -12.0])),
    "E": (np.array([10.5, 1.5, -8.25]), np.array([9.5, 0.5, 12.75])),
    "F": (np.array([10.5, -2.5, -6.0]), np.array([-0.5, -6.5, -13.0])),
    "G": (np.array([-4.0, -10.5, -15.75]), np.array([-3.0, -9.5, 9.75])),
    "H": (np.array([7.0, -9.5, 11.25]), np.array([6.0, -10.5, -15.75])),
}
# reliability of each helix placement (A = flexible pre-A arm, F = loop-like)
RELY = {"A": 0.55, "B": 1.0, "E": 1.0, "F": 0.72, "G": 1.0, "H": 1.0}
RCB = 3.4          # CB distance from the helix axis
EXT = {k: max(v - 3.3, -0.6) for k, v in RSC.items()}   # reach beyond CB
# axial shifts that the optimiser may apply (A and F move with their anchors)
SHIFT_GROUPS = {"E": ["E"], "GH": ["G", "H"], "H": ["H"], "B": ["B"]}


def frame(d):
    """orthonormal (u, v, d) right-handed"""
    d = d / np.linalg.norm(d)
    tmp = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tmp, d)) > 0.9:
        tmp = np.array([1.0, 0.0, 0.0])
    u = np.cross(tmp, d)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    return u, v, d


def build(phases, shifts):
    """return dict res -> (axis point, side-chain centroid, CB, sc direction)"""
    pts, cen, cb, sdir = {}, {}, {}, {}
    ax = {}
    for h, (p0, p1) in AXES.items():
        dz = np.array([0.0, 0.0, 0.0])
        for g, members in SHIFT_GROUPS.items():
            if h in members:
                dz = dz + np.array([0.0, 0.0, shifts.get(g, 0.0)])
        ax[h] = (p0 + dz, p1 + dz)

    for h, (i0, i1) in HELICES.items():
        p0, p1 = ax[h]
        d = p1 - p0
        n = i1 - i0
        u, v, dd = frame(d)
        for i in range(i0, i1 + 1):
            t = (i - i0) / max(n, 1)
            a = p0 + t * d
            th = math.radians(phases[h] + 100.0 * (i - i0))
            e = math.cos(th) * u + math.sin(th) * v
            pts[i] = a
            cen[i] = a + RSC[aa(i)] * e
            cb[i] = a + RCB * e
            sdir[i] = e
    # loops: spline through control points, side chain in/out by hydrophobicity
    centre = np.mean([v for v in pts.values()], axis=0)
    for name, (i0, i1, ctrl) in LOOPS.items():
        prev = ax[_before(i0)][1] if _before(i0) else None
        nxt = ax[_after(i1)][0] if _after(i1) else None
        path = [prev] + [np.array(c) for c in ctrl] + [nxt]
        path = [p for p in path if p is not None]
        n = i1 - i0 + 1
        for k, i in enumerate(range(i0, i1 + 1)):
            t = (k + 1.0) / (n + 1.0)
            a = _spline(path, t)
            w = HYD[aa(i)]
            dirn = centre - a
            nd = np.linalg.norm(dirn)
            dirn = dirn / nd if nd > 1e-6 else np.array([0.0, 0.0, 1.0])
            sgn = 1.0 if w > 0.5 else -0.6
            pts[i] = a
            cen[i] = a + sgn * RSC[aa(i)] * dirn
            cb[i] = a + sgn * RCB * dirn
            sdir[i] = sgn * dirn
    return pts, cen, cb, sdir


def _before(i):
    for h, (a, b) in HELICES.items():
        if b == i - 1:
            return h
    return None


def _after(i):
    for h, (a, b) in HELICES.items():
        if a == i + 1:
            return h
    return None


def _spline(path, t):
    """piecewise-linear interpolation along the control polyline"""
    if len(path) == 1:
        return path[0]
    segs = len(path) - 1
    x = t * segs
    k = min(int(x), segs - 1)
    f = x - k
    return path[k] * (1 - f) + path[k + 1] * f


def burial_score(cen):
    """high when hydrophobics are buried and charges are exposed"""
    keys = sorted(cen)
    X = np.array([cen[i] for i in keys])
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    W = np.exp(-(D ** 2) / (2 * 7.0 ** 2))
    for a_, i in enumerate(keys):
        for b_, j in enumerate(keys):
            if abs(i - j) < 5:
                W[a_, b_] = 0.0
    bur = W.sum(axis=1)
    hyd = np.array([HYD[aa(i)] for i in keys])
    clash = float(np.clip(4.2 - D[D > 0], 0, None).sum()) * 0.5
    return float((hyd * bur).sum()) - clash


def obj(phases, shifts):
    pen = 6.0 * sum(v * v for v in shifts.values())   # keep derived registers
    return burial_score(build(phases, shifts)[1]) - pen


def optimise():
    phases = {h: 0.0 for h in HELICES}
    shifts = {"E": 0.0, "GH": 0.0, "H": 0.0, "B": 0.0}
    best = obj(phases, shifts)
    for rnd in range(6):
        for h in HELICES:
            cur = phases[h]
            bp, bs = cur, best
            for p in range(0, 360, 5):
                phases[h] = float(p)
                s = obj(phases, shifts)
                if s > bs:
                    bs, bp = s, float(p)
            phases[h] = bp
            best = bs
        if rnd in (1, 3):
            for g in ("E", "GH", "H"):
                cur = shifts[g]
                bg, bs = cur, best
                for d in (-3.0, -1.5, 0.0, 1.5, 3.0):
                    shifts[g] = cur + d
                    s = obj(phases, shifts)
                    if s > bs:
                        bs, bg = s, cur + d
                shifts[g] = bg
                best = bs
    return phases, shifts, best


def main():
    phases, shifts, sc = optimise()
    pts, cen, cb, sdir = build(phases, shifts)
    print("phases", {k: round(v) for k, v in phases.items()})
    print("shifts", shifts, "score %.1f" % sc)

    inhelix = {}
    for h, (i0, i1) in HELICES.items():
        for i in range(i0, i1 + 1):
            inhelix[i] = h

    rows = []
    for i in range(1, L + 1):
        for j in range(i + 6, L + 1):
            if i not in cen or j not in cen:
                continue
            d = float(np.linalg.norm(cb[i] - cb[j]))
            if d > 15.0:
                continue
            # does each side chain point at the other?
            vij = cb[j] - cb[i]
            nv = np.linalg.norm(vij)
            vij = vij / max(nv, 1e-6)
            ci = float(np.dot(sdir[i], vij))
            cj = float(np.dot(sdir[j], -vij))
            fdir = (0.30 + 0.70 * max(0.0, (ci + 1.0) / 2.0)) * \
                   (0.30 + 0.70 * max(0.0, (cj + 1.0) / 2.0))
            thresh = 6.3 + 0.55 * (EXT[aa(i)] + EXT[aa(j)])
            g = fdir / (1.0 + math.exp((d - thresh) / 1.3))
            # residue-type propensity
            p = PROP[aa(i)] * PROP[aa(j)]
            # sequence separation prior (long range dominates in this fold)
            sep = j - i
            sp = 1.18 if sep >= 24 else (1.0 if sep >= 12 else 0.78)
            # loop residues are placed much less reliably
            rel = RELY.get(inhelix.get(i), 0.45) * RELY.get(inhelix.get(j), 0.45)
            # known-interface bonus (classical globin helix packings)
            hi, hj = inhelix.get(i), inhelix.get(j)
            pair = tuple(sorted([hi or "-", hj or "-"]))
            bonus = 1.0
            if pair in (("B", "E"), ("B", "G"), ("B", "H"), ("G", "H")):
                bonus = 1.15
            elif pair in (("A", "H"), ("F", "H"), ("F", "G")):
                bonus = 1.05
            elif pair == ("E", "H"):
                bonus = 0.95
            ci_, cj_ = aa(i), aa(j)
            if (ci_ in POS and cj_ in POS) or (ci_ in NEG and cj_ in NEG):
                bonus *= 0.60          # like charges rarely pack together
            s = g * p * sp * rel * bonus
            # salt bridge / polar pair bonus on the surface
            if d < 9.0:
                ci, cj = aa(i), aa(j)
                if (ci in POS and cj in NEG) or (ci in NEG and cj in POS):
                    s += 0.12 * (1.0 / (1.0 + math.exp((d - 8.5) / 1.0))) * sp
            if s > 0.02:
                rows.append((s, i, j, d))

    rows.sort(key=lambda r: -r[0])

    # ---- alternative-topology hedge (E/G interface; swapped proximal layer)
    hedge = []
    for j in range(38, 52):
        for off in (43, 44, 45):
            k = j + off
            if 76 <= k <= 93:
                w = PROP[aa(j)] * PROP[aa(k)] * (1.0 if off == 44 else 0.8)
                hedge.append((w, j, k))
    hedge.sort(key=lambda r: -r[0])
    hedge = [(0.0, j, k, 99.0) for w, j, k in hedge[:26] if w > 0.45]

    keep = NPAIRS - len(hedge)
    seen = set()
    final = []
    for r in rows[:keep]:
        seen.add((r[1], r[2]))
        final.append(r)
    for r in hedge:
        if (r[1], r[2]) not in seen:
            seen.add((r[1], r[2]))
            final.append(r)
    for r in rows[keep:]:
        if len(final) >= NPAIRS:
            break
        if (r[1], r[2]) not in seen:
            seen.add((r[1], r[2]))
            final.append(r)
    rows = final[:NPAIRS]
    if len(rows) < NPAIRS:
        raise SystemExit("only %d pairs" % len(rows))

    with open(OUT, "w") as fh:
        for rank, (s, i, j, d) in enumerate(rows, 1):
            fh.write("%d %d %.4f\n" % (i, j, round(1.0 - rank / (NPAIRS + 1.0), 4)))
    print("wrote", OUT, len(rows))
    for s, i, j, d in rows[:25]:
        print("%3d %-3s %3d %-3s  d=%4.1f  s=%.3f" % (i, aa(i), j, aa(j), d, s))


if __name__ == "__main__":
    main()
