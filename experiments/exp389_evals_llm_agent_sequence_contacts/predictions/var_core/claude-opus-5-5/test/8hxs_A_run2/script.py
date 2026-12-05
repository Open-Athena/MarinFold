"""Contact prediction for protein_b7fb7f from sequence + Ig V-set fold template (memory).
Coarse 3D sandwich model: sheet1 (A-B-E-D) at z=0, sheet2 (A'-G-F-C-C'-C'') at z=10.
Residue heights/facings follow the V-domain strand registers inferred from conserved
motifs (C15..W25..C80 disulfide/Trp, DSGKYYC, FG-x-x G strand). Scores are heuristic ranks."""
import math, os

seq = "QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAAKDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE"
L = len(seq)
R = 3.3
# strand: (range, x, z, height function, inward-parity)  inward toward the other sheet
strands = {
    "A'": (range(2, 7),   -9.6, 10, lambda i: -(i-1)*R,        1),   # odd inward (3,5)
    "B":  (range(10, 18),  0.0,  0, lambda i: (i-15)*R,         1),   # 11,13,15,17
    "C":  (range(23, 29),  4.8, 10, lambda i: -(i-25)*R,        1),   # 23,25,27
    "C'": (range(34, 41),  9.6, 10, lambda i: (i-37)*R,         1),   # 35,37,39
    "C''":(range(43, 48), 14.4, 10, lambda i: -(i-43)*R+6.6,    1),   # 43,45,47
    "D":  (range(50, 57),  9.6,  0, lambda i: (i-56)*R,         0),   # 50..56 even
    "E":  (range(62, 69),  4.8,  0, lambda i: -(i-63)*R,        1),   # 63,65,67
    "F":  (range(74, 85),  0.0, 10, lambda i: (i-80)*R,         0),   # 76,78,80,82,84
    "G":  (range(93, 100),-4.8, 10, lambda i: -(i-94)*R,        0),   # 94,96,98
}
size = dict(G=0.0, A=1.5, S=1.9, C=2.0, T=2.0, V=2.0, P=1.9, D=2.4, N=2.4, I=2.6, L=2.6,
            M=3.0, E=3.0, Q=3.0, K=3.5, R=4.0, H=3.0, F=3.4, Y=3.8, W=3.8)
pos = {}
for name, (rng, x, z, hf, par) in strands.items():
    for i in rng:
        inward = (i % 2 == par)
        d = (1 if z == 0 else -1) * (1 if inward else -1)
        pos[i] = (name, inward, (x, hf(i), z), (x, hf(i), z + d*size[seq[i-1]]))
# F90 (outward, interface face, bulge before G strand)
pos[90] = ("G", False, (-4.8, 3.3, 10), (-4.8, 3.3, 10 + 3.4))
pos[92] = ("G", False, (-4.8, 1.5, 10), (-4.8, 1.5, 10 + 3.5))

hyd = set("FWYLIMVC")
def model_score(i, j):
    ni, ini, bi, ci = pos[i]; nj, inj, bj, cj = pos[j]
    if seq[i-1] == 'G' or seq[j-1] == 'G':
        return 0
    d = math.dist(ci, cj); db = math.dist(bi, bj)
    if db > 12: return 0
    s = max(0.0, 7.5 - d) / 7.5
    same_sheet = bi[2] == bj[2]
    if same_sheet and ini != inj: return 0
    if not same_sheet and not (ini and inj): return 0
    if ini and inj: s *= 1.25
    if seq[i-1] in hyd and seq[j-1] in hyd: s *= 1.2
    if seq[i-1] in "AST": s *= 0.7
    if seq[j-1] in "AST": s *= 0.7
    charge = {'K': 1, 'R': 1, 'D': -1, 'E': -1}
    if charge.get(seq[i-1], 0) * charge.get(seq[j-1], 0) == -1: s *= 1.3
    return s

scores = {}
keys = sorted(pos)
for a in keys:
    for b in keys:
        if b - a >= 6:
            s = model_score(a, b)
            if s > 0.05:
                scores[(a, b)] = s

# Manual priors from V-domain knowledge (heuristic ranks)
manual = {
    (15, 80): 2.0,  # canonical disulfide B-F
    (25, 80): 1.3, (15, 25): 1.2, (13, 25): 0.9, (25, 78): 1.0, (25, 37): 1.1,
    (25, 65): 0.9, (27, 74): 0.9, (27, 35): 0.8, (23, 82): 0.8, (27, 78): 0.8,
    (11, 67): 0.9, (13, 65): 1.0, (15, 63): 0.9, (54, 65): 0.8, (56, 63): 0.6,
    (37, 63): 0.7, (37, 65): 0.6, (13, 78): 0.9, (11, 78): 0.6, (65, 78): 0.8,
    (63, 80): 0.6, (67, 82): 0.0,
    (26, 79): 0.9, (26, 36): 0.8, (79, 90): 0.8, (36, 90): 0.5, (26, 90): 0.4,
    (24, 81): 0.6, (28, 77): 0.5, (24, 38): 0.4, (78, 96): 0.8, (78, 94): 0.6,
    (80, 94): 0.6, (17, 82): 0.6, (17, 80): 0.5, (13, 80): 0.6, (17, 23): 0.0,
    (11, 96): 0.5, (11, 98): 0.4, (5, 98): 0.4, (5, 96): 0.3, (70, 11): 0.0,
    (11, 70): 0.5, (70, 78): 0.4, (67, 76): 0.0, (70, 96): 0.4, (13, 96): 0.5,
    (39, 43): 0.4, (37, 54): 0.5, (39, 52): 0.0, (39, 54): 0.4, (40, 54): 0.4,
    (82, 88): 0.4, (79, 88): 0.4, (36, 88): 0.3, (26, 88): 0.3, (81, 90): 0.3,
    (10, 68): 0.4, (12, 66): 0.2, (14, 64): 0.2, (16, 62): 0.3, (53, 66): 0.4,
    (51, 68): 0.5, (55, 64): 0.2, (77, 97): 0.4, (79, 97): 0.5, (79, 95): 0.3,
    (81, 92): 0.3, (4, 99): 0.3, (6, 92): 0.0, (84, 92): 0.0, (71, 74): 0.0,
    (71, 13): 0.0, (18, 81): 0.3, (21, 77): 0.3, (20, 72): 0.3, (62, 73): 0.0,
    (68, 10): 0.0, (3, 98): 0.2, (6, 99): 0.0, (7, 10): 0.0,
}
for (a, b), v in manual.items():
    a, b = min(a, b), max(a, b)
    if v <= 0 or b - a < 6: continue
    scores[(a, b)] = scores.get((a, b), 0) * 0.5 + v

ranked = sorted(scores.items(), key=lambda kv: -kv[1])
N = 190
out = ranked[:N]
# pad if needed with sequence-local long-range filler (hydrophobic i,i+k pairs)
if len(out) < N:
    have = {p for p, _ in out}
    extra = []
    for a in range(1, L+1):
        for b in range(a+6, L+1):
            if (a, b) in have: continue
            if seq[a-1] == 'G' or seq[b-1] == 'G': continue
            s = 0.01 * (size[seq[a-1]] + size[seq[b-1]]) / max(1, abs(b-a-30)/10+1)
            if a in pos and b in pos:  # second tier: looser geometric neighbours in model
                dc = math.dist(pos[a][3], pos[b][3])
                if dc < 10.5:
                    s += 0.04 * (10.5 - dc)
            extra.append(((a, b), s))
    extra.sort(key=lambda kv: -kv[1])
    out += extra[:N-len(out)]
out.sort(key=lambda kv: -kv[1])
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_b7fb7f_contacts.txt"), "w") as f:
    for (a, b), s in out:
        f.write(f"{a} {b} {s:.3f}\n")
print(len(ranked), "scored pairs")
for (a, b), s in out[:60]:
    print(a, seq[a-1], b, seq[b-1], round(s, 3))
