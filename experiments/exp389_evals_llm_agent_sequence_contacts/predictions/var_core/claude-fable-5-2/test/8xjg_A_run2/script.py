#!/usr/bin/env python3
"""Heuristic contact prediction for protein_21209f (GatB/YqeY-like, all-alpha).
Model: N-terminal up-down-up-down 4-helix bundle (H1-H4) + C-terminal 3-helix bundle (H5-H7).
Ideal straight helices are placed on a square / triangle; the phase of each helix is set so
its hydrophobic face points to the bundle axis; pseudo side-chain tips are compared.
Scores are averaged over both bundle handednesses and small register shifts.
Scores are heuristic ranks, not probabilities."""
import math, itertools, os
seq = "GSAKDPMALIDQLKEEQKLAMKAKDKLRLGTIRLALAAIKQREVDEQITLNDDDILAVLTKMVKQRRDSVTQYEAAGRQDLADVEQAEITVLEEFMPQPLTEEEVAALIEKAIAESGAAGMQDMGKVMGVLKPQIQGRADMGKVSGLVRAKLA"
L = len(seq); N = 291
size = dict(G=0.05, A=0.45, S=0.4, T=0.55, C=0.8, P=0.45, D=0.5, N=0.55, V=0.9, I=1, L=1, M=1,
            F=1, Y=1, W=1, K=0.75, R=0.85, E=0.75, Q=0.75, H=0.8)
hyd = set("AVILMFYWC"); pos = set("KR"); neg = set("DE")
RISE, OMEGA, RTIP, DAX = 1.5, math.radians(360/3.5), 4.5, 9.8

# helix: (start, end, direction, zref residue (z=0), core weights)
N_dom = {
 'H1': (7, 24, +1, 17.0, {9:1, 10:1, 13:1, 16:.3, 17:.6, 20:.7, 21:1, 24:.3}),
 'H2': (26, 44, -1, 32.0, {29:1, 32:1, 35:.4, 36:1, 39:1, 43:.3, 44:.4}),
 'H3': (52, 76, +1, 66.0, {55:1, 56:.7, 59:1, 62:1, 63:.7, 66:.5, 70:1, 73:1}),
 'H4': (78, 96, -1, 88.0, {81:1, 84:1, 87:.4, 88:.5, 91:.8, 92:1, 95:1, 89:.4, 96:.5}),
}
C_dom = {
 'H5': (100, 116, +1, 109.0, {105:1, 108:.8, 109:1, 112:.6, 113:1, 116:.3, 101:.4}),
 'H6': (120, 136, -1, 127.5, {121:.7, 124:1, 127:.8, 128:1, 131:1, 135:.7}),
 'H7': (139, 152, +1, 144.5, {141:1, 144:1, 147:.8, 148:1, 151:.4, 152:.8}),
}

def build(dom, xy, zshift):
    """return {res: (x,y,z)} tip coordinates"""
    cx = sum(p[0] for p in xy.values())/len(xy); cy = sum(p[1] for p in xy.values())/len(xy)
    out = {}
    for h, (s, e, d, zref, core) in dom.items():
        ax, ay = xy[h]
        phi = math.atan2(cy-ay, cx-ax)
        # theta_i = t0 + d*OMEGA*(i-s); choose t0 maximising core pointing to centre
        S = sum(w*math.sin(phi - d*OMEGA*(i-s)) for i, w in core.items())
        C = sum(w*math.cos(phi - d*OMEGA*(i-s)) for i, w in core.items())
        t0 = math.atan2(S, C)
        for i in range(s, e+1):
            th = t0 + d*OMEGA*(i-s)
            out[i] = (ax + RTIP*math.cos(th), ay + RTIP*math.sin(th),
                      d*RISE*(i-zref) + zshift.get(h, 0.0))
    return out

def chem(a, b):
    if a in hyd and b in hyd: return 1.25
    if (a in pos and b in neg) or (a in neg and b in pos): return 1.15
    if (a in pos and b in pos) or (a in neg and b in neg): return 0.5
    return 0.9 if (a in hyd or b in hyd) else 0.8

def pairs_score(tips):
    sc = {}
    for i, j in itertools.combinations(sorted(tips), 2):
        if j - i < 6: continue
        d = math.dist(tips[i], tips[j])
        a, b = seq[i-1], seq[j-1]
        sc[(i, j)] = math.exp(-(d/5.5)**2) * size[a]*size[b]*chem(a, b)
    return sc

acc = {}
def add(sc, w):
    for k, v in sc.items(): acc[k] = acc.get(k, 0) + w*v

# ---- N-terminal 4-helix bundle ensemble
sq = [(0, 0), (DAX, 0), (DAX, DAX), (0, DAX)]
ens = []
for order in (['H1', 'H2', 'H3', 'H4'], ['H1', 'H4', 'H3', 'H2']):   # two handednesses
    for dz in (-1.5, 0, 1.5):                       # slide of H1/H2 pair vs H3/H4 pair
        for dz1 in (-1.5, 0, 1.5):                  # slide of H1 alone
            ens.append((dict(zip(order, sq)), {'H1': dz+dz1, 'H2': dz}))
for xy, zs in ens: add(pairs_score(build(N_dom, xy, zs)), 1/len(ens))

# ---- C-terminal 3-helix bundle ensemble
r = DAX/math.sqrt(3)
tri = [(r*math.cos(a), r*math.sin(a)) for a in (math.pi/2, math.pi*7/6, math.pi*11/6)]
ens = []
for order in (['H5', 'H6', 'H7'], ['H5', 'H7', 'H6']):
    for dz in (-1.5, 0, 1.5):
        ens.append((dict(zip(order, tri)), {'H7': dz}))
for xy, zs in ens: add(pairs_score(build(C_dom, xy, zs)), 1/len(ens))

# ---- manual extras: loops capping the bundles, linker, tentative inter-domain packing
mx = max(acc.values())
extra = {(50, 56): .30, (48, 55): .28, (48, 56): .18, (10, 50): .22, (7, 50): .15, (50, 96): .15,
         (44, 50): .22, (39, 50): .12, (48, 95): .10, (27, 73): .25, (27, 81): .15, (24, 73): .2,
         (96, 105): .12, (95, 105): .10, (100, 135): .2, (101, 135): .2, (92, 100): .1,
         (135, 141): .3, (131, 138): .1, (113, 121): .2, (116, 124): .12, (73, 80): .15,
         (70, 80): .12, (20, 29): .25, (21, 27): .2, (100, 109): .1}
for k, v in extra.items(): acc[k] = max(acc.get(k, 0), v*mx)

ranked = sorted(acc.items(), key=lambda kv: -kv[1])[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_21209f_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        assert i < j and j - i >= 6
        f.write(f"{i} {j} {s/mx:.4f}\n")
if __name__ == "__main__":
    for (i, j), s in ranked[:80]:
        print(f"{seq[i-1]}{i:<4d}{seq[j-1]}{j:<4d}{s/mx:.3f}", end="   ")
    print(); print(len(ranked))
