#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_025123 (sequence only).

Assumed fold: (beta/alpha)8 TIM barrel of the methylenetetrahydrofolate-reductase
(MTHFR / MetF) type, recognised from sequence motifs.  No database, alignment or
structure-prediction tool is used.  The script builds a crude idealised barrel
(8 parallel strands, shear 8, helices packed outside in the grooves) and averages
a contact function over an ensemble of models in which the uncertain parameters
(strand register / parity, helix height, helix phase) are sampled from hand-set
priors.  The output scores are heuristic ranks, not calibrated probabilities.
"""
import os
import numpy as np

SEQ = ("MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDRPIPMKPKMDVLDFWTIIRPE"
       "LPGIRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGVPRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQ"
       "GRFEFKCERGATYGMTQLLYSDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRL"
       "AGLEPADKRKLMVDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG")
L = len(SEQ)
NPAIRS = 570
rng = np.random.default_rng(25123)

# ---------------------------------------------------------------- residue scales
SIZE = dict(G=0.0, A=1.0, S=1.0, T=1.5, P=1.5, C=1.6, V=2.0, D=2.0, N=2.0, I=2.5, L=2.5,
            M=3.0, E=2.7, Q=2.7, H=2.7, K=3.0, R=3.3, F=3.0, Y=3.3, W=3.5)
# burial propensity used for helix phases (positive = likes to be buried)
BUR = dict(A=0.5, C=1.0, D=-1.5, E=-1.3, F=1.8, G=0.0, H=-0.3, I=1.8, K=-1.6, L=1.7, M=1.3,
           N=-1.0, P=-0.5, Q=-1.0, R=-1.3, S=-0.4, T=-0.2, V=1.5, W=1.4, Y=0.8)
HYD = set("AVILMFWYC")
POS, NEG = set("KR"), set("DE")

# ---------------------------------------------------------------- secondary structure
# strands: (first, last, [(offset, prior weight), ...]);  layer = residue - offset.
# Odd strands point into the barrel lumen at odd layers, even strands at even layers.
STRANDS = {
    1: (3, 12,   [(4, .50), (6, .32), (5, .09), (3, .09)]),          # T5,A7,Q9,V11 in
    2: (43, 51,  [(43, .50), (45, .12), (41, .08), (44, .15), (42, .15)]),  # I45,H47,M49 in
    3: (83, 91,  [(84, .40), (83, .38), (85, .10), (82, .06), (86, .06)]),  # R85,L87,T89 in
    4: (113, 121, [(114, .52), (116, .18), (112, .05), (113, .12), (115, .13)]),  # A116,V118,V120
    5: (148, 156, [(149, .38), (150, .32), (151, .15), (148, .10), (152, .05)]),
    6: (173, 182, [(173, .62), (175, .20), (171, .05), (172, .06), (174, .07)]),  # M175,Q177,L179
    7: (199, 207, [(199, .60), (201, .24), (197, .04), (198, .06), (200, .06)]),  # E200,L202,S204
    8: (266, 277, [(267, .48), (269, .36), (268, .08), (266, .04), (270, .04)]),  # P269/S271,H273,E275
}
# helices: (first, last, angular slot in strand units, radius, direction, weight)
HELICES = {
    'a1':  (22, 39, 1.5, 16.5, -1, 1.0),
    'a2':  (66, 78, 2.5, 16.5, -1, 1.0),
    'a3':  (96, 110, 3.5, 16.5, -1, 1.0),
    'a4':  (134, 145, 4.5, 16.5, -1, 1.0),
    'a5':  (157, 170, 5.5, 16.5, -1, 1.0),
    'a6':  (182, 195, 6.45, 16.5, -1, 1.0),
    'a7':  (209, 223, 7.2, 17.0, -1, 0.9),
    'a7b': (228, 241, 7.55, 24.5, +1, 0.6),   # extra helix, placement uncertain
    'a7c': (245, 262, 7.9, 17.0, -1, 0.9),
    'a8':  (283, 296, 8.6, 16.5, -1, 1.0),
}

R_CA, R_IN, R_OUT = 7.55, 6.1, 9.0
DX, DT, DZ = 5.93, 1.94, 2.67         # circumferential strand spacing, tilt drift, rise / residue
HEL_SLOPE = 0.048                      # d(phi)/dz of helix axes (rad / A)
ZMID = 8.0


def build_model():
    """Sample one idealised model; return CB coordinates, element id and class."""
    xyz = np.full((L + 1, 3), np.nan)
    elem = np.zeros(L + 1, dtype=int)       # 0 = unmodelled, 1-8 strands, 11.. helices
    wres = np.ones(L + 1)
    for k, (a, b, offs) in STRANDS.items():
        o = offs[rng.choice(len(offs), p=np.array([w for _, w in offs]) /
                            sum(w for _, w in offs))][0]
        for r in range(a, b + 1):
            lay = r - o
            if lay < -1.5 or lay > 8.5:
                continue
            inward = (int(lay) % 2) == (k % 2)
            rad = R_IN if inward else R_OUT
            phi = (DX * k + DT * lay) / R_CA
            xyz[r] = (rad * np.cos(phi), rad * np.sin(phi), DZ * lay)
            elem[r] = k
            if lay < 0 or lay > 7:
                wres[r] = 0.7
    for n, (name, (a, b, slot, rh, direc, w)) in enumerate(HELICES.items()):
        rh = rh + rng.normal(0, 0.8)
        slot = slot + rng.normal(0, 0.12)
        res = np.arange(a, b + 1)
        # phase from the burial moment, plus jitter
        best, bw = None, -1e9
        for w0 in np.radians(np.arange(0, 360, 10)):
            om = w0 + np.radians(100.0) * (res - a)
            sc = sum(BUR[SEQ[r - 1]] * np.cos(o) for r, o in zip(res, om))
            if sc > bw:
                best, bw = w0, sc
        w0 = best + rng.normal(0, np.radians(18))
        rise = 1.5 * np.cos(np.radians(38))
        if direc < 0:        # N-terminus at the top (catalytic face), C-terminus at the bottom
            zend = rng.uniform(-1.5, 3.5)
            z = zend + rise * (b - res)
        else:
            zstart = rng.uniform(-1.0, 4.0)
            z = zstart + rise * (res - a)
        phi = (DX * slot + DT * 3.0) / R_CA + HEL_SLOPE * (z - ZMID)
        for r, zz, ph in zip(res, z, phi):
            p = np.array([rh * np.cos(ph), rh * np.sin(ph), zz])
            t = np.array([-rh * HEL_SLOPE * np.sin(ph), rh * HEL_SLOPE * np.cos(ph), 1.0])
            ax = direc * t / np.linalg.norm(t)          # direction of the chain
            e1 = -np.array([np.cos(ph), np.sin(ph), 0.0])
            e1 = e1 - ax * (e1 @ ax)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(ax, e1)
            om = w0 + np.radians(100.0) * (r - a)
            xyz[r] = p + 3.3 * (np.cos(om) * e1 + np.sin(om) * e2)
            elem[r] = 11 + n
            wres[r] = w
    return xyz, elem, wres


size = np.array([0.0] + [SIZE[c] for c in SEQ])
thr = 3.7 + 0.42 * (size[:, None] + size[None, :])


def pair_type_factor(i, j, cls):
    a, b = SEQ[i - 1], SEQ[j - 1]
    if a == 'G' or b == 'G':
        return 0.03
    f = 1.0
    for c in (a, b):
        if c == 'A':
            f *= 0.75
        elif c in 'ST':
            f *= 0.8
        elif c == 'P':
            f *= 0.7
    if cls == 'ss':                       # lumen / sheet pairs: polar pairs are fine
        return f
    ha, hb = a in HYD, b in HYD
    if ha and hb:
        return f
    if (a in POS and b in NEG) or (a in NEG and b in POS):
        return f * 0.8
    if (a in POS and b in POS) or (a in NEG and b in NEG):
        return f * 0.25
    if ha or hb:
        return f * 0.6
    return f * 0.45


NS = 600
acc = np.zeros((L + 1, L + 1))
for _ in range(NS):
    xyz, elem, wres = build_model()
    ok = ~np.isnan(xyz[:, 0])
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    g = 1.0 / (1.0 + np.exp((d - thr) / 0.8))
    g[~ok, :] = 0
    g[:, ~ok] = 0
    isS = (elem >= 1) & (elem <= 8)
    isH = elem >= 11
    cw = np.zeros_like(g)
    cw[np.ix_(isS, isS)] = 1.0
    cw[np.ix_(isS, isH)] = 0.75
    cw[np.ix_(isH, isS)] = 0.75
    cw[np.ix_(isH, isH)] = 0.5
    same = (elem[:, None] == elem[None, :])
    cw[same] = 0.0                                   # no intra-element pairs
    acc += g * cw * wres[:, None] * wres[None, :]
acc /= NS

pairs = []
strand_res = set()
for a, b, _ in STRANDS.values():
    strand_res.update(range(a, b + 1))
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        s = acc[i, j]
        if s <= 0:
            continue
        cls = 'ss' if (i in strand_res and j in strand_res) else 'x'
        s *= pair_type_factor(i, j, cls)
        if j - i < 12:
            s *= 0.8                                 # short-range pairs are rarer
        pairs.append((s, i, j))
pairs.sort(reverse=True)
pairs = pairs[:NPAIRS]
assert len(pairs) == NPAIRS
smax = pairs[0][0]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_025123_contacts.txt")
with open(out, "w") as fh:
    for s, i, j in pairs:
        fh.write(f"{i} {j} {s / smax:.4f}\n")
print("wrote", out, len(pairs))
