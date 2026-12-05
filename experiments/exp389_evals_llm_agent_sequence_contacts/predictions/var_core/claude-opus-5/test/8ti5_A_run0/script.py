#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_3e3875 (134 aa).

Recognition: the sequence (after the SGSGS cloning-tag remnant) is a PROFILIN.
Diagnostics used, all readable from the sequence itself:
   W6-x-x-Y9-V10-D11-N12       ~ profilin N-terminal helix  (W3/Y6 of the PLP site)
   ...G27-L28-Q29-D30-G31-A32-V33-W34   ~ the conserved Trp of strand beta2 (W31)
   L71-G72-G73-E74-K75-Y76-I77 ~ the conserved "HLGG.KY" tight hairpin
   V86-R87-G88-R89-K90-G91     ~ the conserved "IRGKKG" loop
   F113-P114-P115-G116-Q117 ... V121-V122-E123-K124-L125-G126-D127-Y128-L129
                               ~ the conserved "(V/P)TPGQ..VVERLGDYL" C-terminal helix
Topology taken from memory of the profilin fold:
   alpha1 - beta1 - beta2 - alpha2 - beta3 - beta4 - beta5 - beta6 - beta7 - alpha4
   seven-stranded antiparallel sheet, spatial strand order  b2-b1-b7-b6-b5-b4-b3
   (b3..b7 a simple meander; the b1/b2 hairpin docks against b7 so that the
    N- and C-terminal helices meet and form the poly-proline groove together
    with W34 of b2 -- the classic W3/Y6/W31/H133/Y139 aromatic cradle).

Method: an idealised 3-D cartoon of that topology is built (flat twist-free
sheet, helices as cylinders on the two faces), each residue is given a
pseudo-side-chain centroid whose reach depends on residue type, and pairs are
ranked by a heuristic score = type weight x distance term.  A small curated
set of fold-memory contacts (the poly-proline aromatic cradle) is promoted to
the top.  Scores are heuristic ranks, NOT probabilities.
"""
import math, os, itertools

SEQ = ("SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSNPNSFLEGG"
       "IHLGGEKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNNVVEKLGDYLKANNY")
L = len(SEQ)
assert L == 134
NPAIRS = 255
aa = lambda i: SEQ[i-1]                      # 1-based

# ---------------------------------------------------------------- residue data
REACH = dict(G=-1.2, A=1.5, S=1.9, C=2.4, T=2.1, V=2.2, P=1.9, L=3.1, I=2.8,
             N=2.5, D=2.5, Q=3.2, E=3.2, M=3.3, K=4.0, R=4.5, H=3.2, F=3.4,
             Y=3.9, W=4.0)
WEIGHT = dict(G=0.05, A=0.45, S=0.45, T=0.55, P=0.45, C=0.90, V=0.90, I=1.00,
              L=1.00, M=1.00, F=1.00, Y=1.00, W=1.00, N=0.65, D=0.80, Q=0.90,
              E=0.90, K=0.85, R=1.00, H=0.90)

# ---------------------------------------------------------- secondary structure
#  element: (name, first, last, kind)
SSE = [("a1",   6,  19, "H"),
       ("b1",  20,  27, "E"),
       ("b2",  32,  41, "E"),
       ("a2",  43,  59, "H"),
       ("b3",  63,  71, "E"),
       ("b4",  74,  82, "E"),
       ("b5",  83,  90, "E"),
       ("b6",  93, 100, "E"),
       ("b7", 103, 110, "E"),
       ("a4", 117, 134, "H")]

# ------------------------------------------------------------------ sheet build
# x runs along the strands, y across the sheet, z normal to it.
# +z is the face carrying the N- and C-terminal helices (the poly-Pro face).
# Each strand: (ylevel, x of first residue, step per residue, parity that is +z)
DX = 3.4
STRANDS = {
    #            y     x(first res)   direction   residues with odd/even index on +z
    "b2": (-4.8, 23.8 + DX*32, -DX, 0),   # 32..41, register 27<->32, even on +z
    "b1": ( 0.0, 0.0  - DX*20,  DX, 1),   # 20..27, odd on +z
    "b7": ( 4.8, 23.8 + DX*103, -DX, 1),  # 103..110, register 20<->110, odd +z
    "b6": ( 9.6, 0.0  - DX*93,  DX, 0),   # 93..100, register 100<->103, even +z
    "b5": (14.4, 0.0  + DX*88, -DX, 1),   # 83..90,  register 88<->93, odd +z
    "b4": (19.2, 10.2 - DX*81,  DX, 1),   # 74..82,  register 81<->85, odd +z
    "b3": (24.0, -13.6+ DX*71, -DX, 0),   # 63..71,  register 71<->74, even +z
}
# ------------------------------------------------------------------ helix build
#  axis(residue) = A + (res - r0) * 1.5 * unit  ;  side-chain radial angle phi
HELICES = {
    #        range      axis start point          axis direction     phi(res0)
    "a1": (( 6, 19), (19.5, -3.5,  8.5), (-1.0, 0.0, 0.0), 6, 230.0),
    "a4": ((117,134), (-2.0,  5.0,  8.5), ( 1.0, 0.0, 0.0), 117, 190.0),
    "a2": (( 43, 59), (-2.0,  0.0, -9.0), (0.5547, 0.8321, 0.0), 43, 110.0),
}
# phi is measured in the plane perpendicular to the axis, spanned by
#   e1 = z-ish  and  e2 = (axis x z)

def unit(v):
    n = math.sqrt(sum(c*c for c in v));  return tuple(c/n for c in v)

def helix_frame(axis_dir):
    a = unit(axis_dir)
    # e2 = normalised a x zhat  (horizontal, perpendicular to axis)
    zc = (0.0, 0.0, 1.0)
    e2 = (a[1]*zc[2]-a[2]*zc[1], a[2]*zc[0]-a[0]*zc[2], a[0]*zc[1]-a[1]*zc[0])
    e2 = unit(e2)
    # e1 = e2 x a  (points "up" out of the helix, roughly +z)
    e1 = (e2[1]*a[2]-e2[2]*a[1], e2[2]*a[0]-e2[0]*a[2], e2[0]*a[1]-e2[1]*a[0])
    e1 = unit(e1)
    if e1[2] < 0:  e1 = tuple(-c for c in e1); e2 = tuple(-c for c in e2)
    return a, e1, e2

CA, SC, ELEM = {}, {}, {}

for name, (y, x0, step, par) in STRANDS.items():
    lo, hi = [ (f, l) for n, f, l, k in SSE if n == name ][0]
    for i in range(lo, hi+1):
        x = x0 + step*i
        z = 0.0
        CA[i] = (x, y, z)
        s = 1.0 if (i % 2) == par else -1.0
        d = (0.0, 0.0, s)
        r = 1.2 + REACH[aa(i)]
        SC[i] = (x, y, z + s*r)
        ELEM[i] = name

for name, (rng, A, adir, r0, phi0) in HELICES.items():
    a, e1, e2 = helix_frame(adir)
    for i in range(rng[0], rng[1]+1):
        t = 1.5*(i - r0)
        ax = tuple(A[k] + a[k]*t for k in range(3))
        phi = math.radians(phi0 + 100.0*(i - r0))
        d = tuple(math.cos(phi)*e1[k] + math.sin(phi)*e2[k] for k in range(3))
        CA[i] = tuple(ax[k] + 2.3*d[k] for k in range(3))
        r = 2.3 + 0.85*max(REACH[aa(i)], 0.0)
        SC[i] = tuple(ax[k] + r*d[k] for k in range(3))
        ELEM[i] = name

# ----------------------------------------------------------------- loop filling
# loops: straight interpolation between the flanking element ends, pushed
# slightly outward; used only for weak extra contacts.
known = sorted(CA)
for i in range(6, L+1):
    if i in CA: continue
    lo = max([k for k in known if k < i], default=None)
    hi = min([k for k in known if k > i], default=None)
    if lo is None or hi is None:
        continue
    f = (i - lo)/(hi - lo)
    p = tuple(CA[lo][k]*(1-f) + CA[hi][k]*f for k in range(3))
    CA[i] = p
    nrm = math.sqrt(p[0]**2 + p[1]**2 + p[2]**2) or 1.0
    r = 1.2 + max(REACH[aa(i)], 0.0)
    SC[i] = tuple(p[k] + r*p[k]/nrm*0.3 for k in range(3))
    ELEM[i] = "loop"

def dist(i, j):
    return math.sqrt(sum((SC[i][k]-SC[j][k])**2 for k in range(3)))

# ------------------------------------------------------- curated fold knowledge
# poly-proline binding cradle of profilin: W3 / Y6 / W31 / H133 / Y139
# -> here W6 / Y9 / W34 / Y128 / Y134 (+ the a1-a4 antiparallel helix pair)
CURATED = {
    # poly-proline cradle (W3/Y6/W31/H133/Y139 of profilin) -- fold memory
    (6, 34): 3.0, (6, 128): 2.9, (6, 134): 2.9, (9, 34): 2.8, (9, 128): 2.4,
    (9, 134): 2.5, (34, 128): 2.5, (34, 131): 1.0, (6, 131): 1.8, (9, 131): 0.9,
    # alpha1 / alpha4 antiparallel helix pair
    (10, 128): 2.0, (13, 125): 1.9, (14, 124): 1.7, (10, 34): 2.1, (10, 125): 1.5,
    (14, 121): 1.5, (17, 121): 1.3, (18, 120): 0.9, (13, 128): 1.0, (14, 125): 1.0,
    (11, 127): 0.9, (15, 123): 0.9, (8, 127): 0.7,
    # beta1/beta2 hairpin core and beta1/beta7 long-range sheet pairing
    (25, 34): 2.0, (22, 37): 2.2, (24, 35): 1.8, (25, 105): 1.45, (20, 110): 1.35,
    (24, 106): 1.1, (22, 108): 1.1, (21, 109): 0.9, (26, 104): 0.9,
    # beta3/beta4, beta4/beta5, beta5/beta6, beta6/beta7 hairpins
    (69, 77): 1.9, (64, 81): 1.3, (69, 76): 1.2, (66, 79): 1.1, (65, 80): 1.1,
    (79, 87): 1.2, (77, 89): 1.2, (76, 90): 1.0,
    (85, 96): 1.3, (86, 95): 1.3, (83, 98): 1.0, (84, 97): 0.9,
    (98, 105): 1.25, (97, 106): 1.0, (96, 107): 0.9, (95, 108): 0.9, (94, 109): 0.8,
    # alpha2 packing on the back face of the sheet; F113 wedged into the core
    (53, 95): 1.4, (45, 110): 1.2, (49, 95): 1.0, (53, 86): 1.0, (57, 80): 0.8,
    (50, 113): 1.5, (113, 110): 1.4, (113, 104): 1.3, (46, 110): 0.8, (50, 95): 0.9,
}
CUR = {}
for (a_, b_), v in CURATED.items():
    i, j = (a_, b_) if a_ < b_ else (b_, a_)
    CUR[(i, j)] = max(CUR.get((i, j), 0.0), v)

# -------------------------------------------------------------- score all pairs
rows = []
for i in range(1, L+1):
    for j in range(i+6, L+1):
        if i <= 5:                 # SGSGS cloning tag: disordered
            continue
        if i not in SC or j not in SC:
            continue
        d = dist(i, j)
        wi, wj = WEIGHT[aa(i)], WEIGHT[aa(j)]
        w = math.sqrt(wi*wj)
        base = math.exp(-max(d - 5.0, 0.0)/2.2)
        sc = w * base
        # loops are modelled crudely -> damp them
        if ELEM[i] == "loop": sc *= 0.55
        if ELEM[j] == "loop": sc *= 0.55
        # a flat cartoon exaggerates how close sequential neighbours are
        if j - i < 12: sc *= 0.92
        sc += CUR.get((i, j), 0.0)
        if sc > 0.02:
            rows.append((sc, i, j, d))

rows.sort(key=lambda r: -r[0])
rows = rows[:NPAIRS]

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "protein_3e3875_contacts.txt")
with open(out, "w") as fh:
    for rank, (sc, i, j, d) in enumerate(rows, 1):
        fh.write("%d %d %.4f\n" % (i, j, sc))
print("wrote", out, len(rows), "pairs")
