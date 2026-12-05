#!/usr/bin/env python3
"""Heuristic contact prediction for protein_fccd57 (sequence only).

Recognised as a TlpA/ResA-like thioredoxin-fold protein (CPSC active site, cis-Pro116).
A crude 3D "cartoon" is built: 5-stranded sheet (ins-b2-b1-b3-b4) on a flat grid,
helices a1/a2/a4 above face A, a3' below face B; pseudo side-chain centroids are
compared by distance. Hand-specified pairs cover the N-terminal hairpin and loops.
Scores are heuristic ranks, not probabilities.
"""
import math, os
import numpy as np

seq = ("GIDPFTSKDTGKVGEKSAEISAKDTLGKAVKLADDNTSLKVLVFFQNGCPSCLKELPSLDEFIQNHPNKISVYAINSID"
       "NANVVKVLAEQFDFKNVKVLKDDLKITNDRYAVFATPTTIIIKDGMIKDRILGEKPWEFFESKLISLL")
L = len(seq); N = 279
aa = lambda i: seq[i-1]
# side-chain contact propensity (size) weights
W = dict(G=0.0, A=0.45, S=0.5, T=0.62, P=0.6, C=0.8, D=0.6, N=0.65, E=0.8, Q=0.8, K=0.85,
         R=0.9, H=0.9, V=0.95, I=1.0, L=1.0, M=1.0, F=1.0, Y=1.0, W=1.0)
HYD = dict(G=0, A=.3, S=-.2, T=0, P=0, C=.6, D=-1, N=-.8, E=-1, Q=-.7, K=-.9, R=-.8, H=-.1,
           V=.8, I=1, L=1, M=.8, F=1, Y=.5, W=.8)

def build(ins_off):
    pos, kind = {}, {}
    RISE, DX, ZS = 3.3, 4.8, 2.5
    def strand(rng, x, yfun, plus_even):
        for r in rng:
            up = (r % 2 == 0) == plus_even
            pos[r] = np.array([x, yfun(r), ZS if up else -ZS]); kind[r] = 'E'
    strand(range(38, 47), 0.0, lambda r: (r-42)*RISE, False)          # b1 (face A = odd)
    strand(range(69, 78), -DX, lambda r: (r-73)*RISE, True)           # b2 parallel, offset 31
    strand(range(94, 101), -2*DX, lambda r: (r-ins_off-73)*RISE, True) # insert strand, parallel to b2
    strand(range(116, 123), DX, lambda r: (119-r)*RISE, True)         # b3 antiparallel, i+j=161
    strand(range(124, 132), 2*DX, lambda r: (r-128)*RISE, False)      # b4 antiparallel, i+j=247
    def helix(rng, p0, p1, zaxis, target):
        rng = list(rng); p0 = np.array(p0+[zaxis], float); p1 = np.array(p1+[zaxis], float)
        u = (p1-p0)/np.linalg.norm(p1-p0); step = np.linalg.norm(p1-p0)/(len(rng)-1)
        n1 = np.array([0, 0, 1.0]); n2 = np.cross(u, n1)
        t = np.array(target, float); t /= np.linalg.norm(t)
        best = None
        for ph in range(0, 360, 5):               # choose phase by hydrophobic moment
            s = 0
            for k, r in enumerate(rng):
                a = math.radians(ph + 100*k); d = math.cos(a)*n1 + math.sin(a)*n2
                s += HYD[aa(r)]*d.dot(t)
            if best is None or s > best[0]: best = (s, ph)
        for k, r in enumerate(rng):
            a = math.radians(best[1] + 100*k); d = math.cos(a)*n1 + math.sin(a)*n2
            pos[r] = p0 + u*step*k + 3.5*d; kind[r] = 'H'
    helix(range(50, 67), [1.5, 15.0], [-3.5, -9.0], 10.0, [0, 0, -1])       # a1 (CxxC helix), face A
    helix(range(80, 92), [-8.5, 10.0], [-12.0, -6.5], 10.0, [0.5, 0, -1])   # a2 (insert helix), face A
    helix(range(135, 148), [9.5, 11.0], [5.5, -7.0], 10.0, [-0.3, 0, -1])   # a4 (C-term), face A
    helix(range(102, 112), [-10.1, 9.7], [0.1, 3.3], -10.0, [0, 0, 1])      # a3' face B
    for r, p in {47: [0.5, 15.5, 1.0], 49: [2.5, 14.5, 4.5], 112: [2.0, 7.5, -5.5],
                 113: [5.5, 11.0, -6.0], 114: [4.5, 14.5, -3.0], 115: [3.5, 13.5, 0.0],
                 78: [-7.5, 14.0, 5.5], 93: [-13.0, -9.0, 5.0]}.items():
        pos[r] = np.array(p); kind[r] = 'L'
    return pos, kind

def model_scores(ins_off):
    pos, kind = build(ins_off); sc = {}
    rs = sorted(pos)
    for a in rs:
        for b in rs:
            if b - a < 6: continue
            d = np.linalg.norm(pos[a]-pos[b])
            s = 1/(1+math.exp((d-6.8)/1.0))
            ka, kb = kind[a], kind[b]
            if ka == 'E' and kb == 'E':
                if pos[a][2]*pos[b][2] < 0: s *= 0.25
            elif 'H' in (ka, kb) and 'E' in (ka, kb): s *= 0.8
            elif ka == 'H' and kb == 'H': s *= 0.7
            else: s *= 0.7
            if 94 <= a <= 100 or 94 <= b <= 100 or 80 <= a <= 93 or 80 <= b <= 93: s *= 0.75
            ends = (38, 46, 69, 77, 122, 124, 94, 100)   # strand termini: pairing less certain
            if a in ends or b in ends: s *= 0.7
            s *= math.sqrt(W[aa(a)]*W[aa(b)])
            sc[(a, b)] = s
    return sc

s24, s26 = model_scores(24), model_scores(26)
score = {k: 0.55*s24[k] + 0.45*s26.get(k, 0) for k in s24}

# hand-specified pairs (max with model): N-terminal hairpin, active site, loops
manual = {
 # N-terminal hairpin (19-23 / 28-32), register i+j=52, alternatives lower
 (20, 32): .50, (22, 30): .36, (21, 31): .30, (23, 29): .24, (24, 28): .22, (19, 33): .12,
 (23, 30): .16, (22, 31): .16, (21, 32): .16, (20, 31): .10, (21, 30): .10, (20, 30): .14, (22, 32): .12,
 # hairpin hydrophobics covering face B of b3/b4 (low confidence)
 (30, 126): .22, (32, 126): .22, (30, 121): .20, (32, 121): .22, (20, 126): .18, (20, 130): .18,
 (30, 130): .18, (22, 130): .12, (26, 130): .14, (32, 40): .16, (30, 119): .14, (20, 121): .14,
 (26, 126): .12, (32, 42): .12, (20, 119): .10, (26, 113): .12, (20, 113): .10, (30, 128): .10,
 # active site: CxxC / cis-Pro loop
 (49, 116): .55, (49, 115): .50, (52, 116): .40, (45, 116): .45, (45, 56): .40, (45, 53): .30,
 (52, 118): .25, (45, 115): .25, (115, 131): .20, (116, 131): .35, (116, 136): .25,
 # face B extras
 (44, 110): .50, (75, 110): .45, (44, 112): .45, (75, 112): .30, (112, 117): .30, (73, 110): .25,
 (113, 130): .25, (113, 117): .15, (110, 119): .30, (105, 113): .12, (42, 110): .2,
 (75, 103): .40, (99, 103): .2, (73, 103): .25, (119, 130): .2, (121, 128): .15, (42, 121): .2, (44, 119): .25,
 (42, 75): .22, (44, 73): .22, (40, 73): .12,
 # face A diagonal / helix extras
 (41, 74): .25, (43, 72): .25, (41, 118): .2, (43, 120): .2, (78, 98): .15, (78, 53): .0,
 (53, 78): .2, (56, 78): .15, (62, 91): .3, (66, 91): .3, (63, 87): .25, (62, 87): .2,
 (39, 147): .3, (39, 66): .35, (39, 143): .2, (59, 139): .35, (59, 143): .35, (63, 143): .3,
 (56, 139): .35, (63, 146): .2, (63, 147): .25, (129, 140): .2, (127, 144): .15, (129, 137): .15,
}
for (a, b), s in manual.items():
    if a > b: a, b = b, a
    if b - a >= 6 and W[aa(a)] > 0 and W[aa(b)] > 0:
        score[(a, b)] = max(score.get((a, b), 0), s)

ranked = sorted(score.items(), key=lambda kv: -kv[1])
ranked = [(k, v) for k, v in ranked if W[aa(k[0])] > 0 and W[aa(k[1])] > 0][:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_fccd57_contacts.txt")
with open(out, "w") as f:
    for (a, b), v in ranked:
        f.write(f"{a} {b} {v:.4f}\n")
if __name__ == "__main__":
    for (a, b), v in ranked[:150]:
        print(a, aa(a), b, aa(b), round(v, 3))
