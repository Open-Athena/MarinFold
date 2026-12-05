#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_025123 (sequence only).

Fold hypothesis (from memory of the family, not from any database lookup):
MTHFR-like (beta/alpha)8 TIM barrel.  A coarse 3-D barrel is built
(8 parallel strands, tilt 36 deg, shear 8; helices outside), strand registers
are fixed by the "residue before Pro = barrel top" rule and in/out parity,
and pairs are scored by rule (strand ladder) or pseudo-centroid distance
(helix contacts).  Register / helix-phase uncertainty is handled by averaging
over shifted variants.  Scores are heuristic ranks, not probabilities.
"""
import math, itertools, os
import numpy as np

SEQ = ("MTLNTIALQLVPPNSDGPDGGREQAVEDARKVLRCAAETGLAGRIGHVMIPGMIEEDPDRPIPMKPKMDVLDFWTIIRPELPG"
       "IRGLCTQVTAFLDEPALRRRLGDLSAAGFDGIAFVGVPRTMNDGEGHGVAPTDALSMFADLVPNRGAILIPTRDGEQGRFEFKC"
       "ERGATYGMTQLLYSDAIVGFLREFARRTDHRPEILLSFGFVPKLEAKVGLINWLIQDPGNPAVAAEQEFVRRLAGLEPADKRKLM"
       "VDLYKRVIDGVADLGFPLSVHLEATYGVSVPAFETFAEMLAYWSPGQG")
L = len(SEQ); NOUT = 570
aa = lambda i: SEQ[i-1]

HYD = dict(I=1.8, L=1.7, F=1.8, V=1.2, M=1.2, W=1.6, Y=0.9, C=1.0, A=0.3, G=0.0, T=0.0, S=-0.1,
           P=0.2, H=0.1, Q=-0.6, N=-0.6, E=-0.8, D=-0.9, K=-1.0, R=-0.9)
EXT = dict(G=0.0, A=1.0, S=1.4, C=1.6, T=1.6, P=1.5, V=1.8, D=2.0, N=2.0, I=2.4, L=2.5, H=2.6,
           E=2.8, Q=2.8, M=2.8, F=3.0, Y=3.3, W=3.4, K=3.3, R=3.8)
FAC = dict(G=0.03, A=0.55, S=0.6, T=0.7, P=0.5, C=0.8, D=0.7, N=0.7, H=1.0, K=0.9, R=1.0, E=1.0,
           Q=1.0, I=1.1, L=1.1, V=1.05, M=1.1, F=1.15, Y=1.1, W=1.15)
CHG = dict(K=1, R=1, D=-1, E=-1)

def pairfac(i, j):
    f = FAC[aa(i)] * FAC[aa(j)]
    ci, cj = CHG.get(aa(i), 0), CHG.get(aa(j), 0)
    if ci * cj < 0: f *= 1.2
    if ci * cj > 0: f *= 0.5
    return f

# ---------------- barrel geometry ----------------
R = 7.6; TILT = math.radians(36); RISE_Z = 3.3 * math.cos(TILT)
DTH = 3.3 * math.sin(TILT) / R                      # angular shift per residue along a strand
# strands: (first, last, top residue (height 0), parity of heights that point INTO the barrel)
STRANDS = [(4, 12, 11, 0), (43, 51, 50, 1), (83, 92, 90, 0), (112, 121, 120, 1),
           (146, 154, 153, 0), (171, 180, 178, 1), (199, 209, 208, 0), (268, 277, 276, 1)]
SHIFT_P = {0: 0.70, -1: 0.15, 1: 0.15}

def strand_variant(k, d):
    a, b, top, par = STRANDS[k]
    res = list(range(a, b + 1)); out = []
    for i in res:
        h = i - (top + d)
        inward = (h % 2) == par
        th = k * math.pi / 4 + h * DTH
        r = R + (-1 if inward else 1) * (0.8 + EXT[aa(i)] * 0.8)
        out.append((i, h, inward, np.array([r * math.cos(th), r * math.sin(th), RISE_Z * h])))
    return out

# helices: (first, last, slot strand index k, angular offset deg, radius, direction(+1 = N-term at top), weight)
HELICES = [(22, 41, 0, 0, 16.0, 1, 1.0), (67, 81, 1, 0, 16.0, 1, 1.0), (97, 111, 2, 0, 16.0, 1, 1.0),
           (134, 145, 3, 0, 16.0, 1, 1.0), (159, 170, 4, 0, 16.0, 1, 1.0), (181, 195, 5, 0, 16.0, 1, 1.0),
           (246, 266, 6, 14, 16.0, 1, 0.9), (281, 295, 7, 0, 16.0, 1, 0.9),
           (210, 223, 6, -14, 16.0, 1, 0.6), (228, 243, 6, 0, 25.0, -1, 0.5)]
TAU = math.radians(35)

def helix_phase(a, b):
    best = None
    for p in range(0, 360, 5):
        s = sum(HYD[aa(i)] * math.cos(math.radians(p + 100 * (i - a))) for i in range(a, b + 1))
        if best is None or s > best[0]: best = (s, p)
    return best[1]

def helix_variant(hx, dphase, dax):
    a, b, k, off, rh, direc, w = hx
    n = b - a + 1
    thm = k * math.pi / 4 + math.radians(-21.5 + off)
    rhat = np.array([math.cos(thm), math.sin(thm), 0.0]); phat = np.array([-math.sin(thm), math.cos(thm), 0.0])
    zhat = np.array([0, 0, 1.0])
    u = -(math.cos(TAU) * zhat + math.sin(TAU) * phat) * direc      # N -> C
    c = rh * rhat + np.array([0, 0, -8.0])
    e1 = -rhat; e2 = np.cross(u, e1)
    ph0 = helix_phase(a, b) + dphase
    out = []
    for m in range(n):
        i = a + m
        if direc == 1: s = 6.0 / math.cos(TAU) - (n - 1 - m) * 1.5 + dax
        else:          s = (m - (n - 1) / 2) * 1.5 + dax
        ang = math.radians(ph0 + 100 * m)
        d = math.cos(ang) * e1 + math.sin(ang) * e2
        out.append((i, c + s * u + d * (2.3 + 0.8 * EXT[aa(i)] + 0.6)))
    return out

HVAR = [(dp, da, wp * wa) for dp, wp in ((-30, .25), (0, .5), (30, .25)) for da, wa in ((-1.5, .25), (0, .5), (1.5, .25))]
pc = lambda d, d0=6.5, w=1.0: 1.0 / (1.0 + math.exp((d - d0) / w))

score = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if j - i < 6 or s <= 0: return
    score[(i, j)] = score.get((i, j), 0.0) + s

# ---------------- strand-strand rules ----------------
def ladder(hi, ini, hj, inj, sep):
    """contact weight for residue (strand k, height hi) vs (strand k+sep, height hj)"""
    if sep == 1:
        if ini == inj:
            if hj == hi - 1: return 1.0                      # lateral ladder partner (same face)
            if hj == hi + 1: return 0.40 if ini else 0.08    # adjacent layer inside the barrel
            return 0.0
        return 0.15 if hj in (hi, hi - 2) else 0.0           # opposite faces, flanking
    if sep == 2 and ini and inj:
        if hj == hi: return 0.30                             # same interior layer
        if hj == hi - 2: return 0.15
    if sep in (3, 4) and ini and inj and abs(hj - hi - (-sep // 2)) <= 1:
        return 0.06
    return 0.0

for k in range(8):
    for sep in (1, 2, 3, 4):
        k2 = (k + sep) % 8
        if sep == 4 and k >= 4: continue
        for d1, p1 in SHIFT_P.items():
            for d2, p2 in SHIFT_P.items():
                A = strand_variant(k, d1); B = strand_variant(k2, d2)
                for (i, hi, ini, _) in A:
                    for (j, hj, inj, _) in B:
                        w = ladder(hi, ini, hj, inj, sep)
                        if w:
                            edge = (0.6 if (hi < -6 or hi > 0) else 1.0) * (0.6 if (hj < -6 or hj > 1) else 1.0)
                            add(i, j, p1 * p2 * w * edge * pairfac(i, j))

# ---------------- helix-strand and helix-helix by pseudo-centroid distance ----------------
for hx in HELICES:
    for k in range(8):
        for d1, p1 in SHIFT_P.items():
            S = strand_variant(k, d1)
            for dp, da, wv in HVAR:
                H = helix_variant(hx, dp, da)
                for (i, hi, ini, xi) in S:
                    if ini: continue
                    for (j, xj) in H:
                        add(i, j, 0.75 * hx[6] * p1 * wv * pc(np.linalg.norm(xi - xj)) * pairfac(i, j))
for h1, h2 in itertools.combinations(HELICES, 2):
    for dp1, da1, w1 in HVAR:
        H1 = helix_variant(h1, dp1, da1)
        for dp2, da2, w2 in HVAR:
            H2 = helix_variant(h2, dp2, da2)
            for (i, xi) in H1:
                for (j, xj) in H2:
                    add(i, j, 0.55 * h1[6] * h2[6] * w1 * w2 * pc(np.linalg.norm(xi - xj)) * pairfac(i, j))

# ---------------- output ----------------
ranked = sorted(score.items(), key=lambda kv: -kv[1])
ranked = [(p, s) for p, s in ranked if FAC[aa(p[0])] > 0.1 and FAC[aa(p[1])] > 0.1]
assert len(ranked) >= NOUT, len(ranked)
top = ranked[:NOUT]; mx = top[0][1]
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "protein_025123_contacts.txt"), "w") as f:
    for (i, j), s in top:
        f.write(f"{i} {j} {s / mx:.4f}\n")
if __name__ == "__main__":
    for (i, j), s in top[:150]:
        print(i, aa(i), j, aa(j), round(s / mx, 3))
    print(len(ranked), L)
