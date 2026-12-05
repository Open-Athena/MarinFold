#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_bc2093 (sequence only).

Model: PH-like beta sandwich.  Strands b1 10-15, b2 19-25, b3 29-34, b4 37-43,
helices a1 48-58 / a2 62-70, b5 77-83, b6 98-103, b7 109-116, b8 119-127,
b9 132-137, b10 142-150, C-terminal helix 153-169 (F161 = PH "Trp").
Scores are heuristic ranks, not probabilities.
"""
import math, os
seq = ("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKYPENCVV"
       "KELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVKLKRNEPCLTREE"
       "FLKKVEECRK")
L = len(seq); N = 323
W = dict(G=0.05, A=0.55, S=0.55, T=0.65, P=0.45, D=0.7, N=0.7, C=0.8, H=0.85)
w = lambda i: W.get(seq[i-1], 1.0)
S = {}
def add(i, j, base, size=True):
    if i > j: i, j = j, i
    if j - i < 6 or i < 1 or j > L: return
    sc = base * (math.sqrt(w(i)*w(j)) if size else 1.0)
    if sc > S.get((i, j), 0): S[(i, j)] = sc

def ladder(total, lo, hi, base, decay=0.025, diag=0.0, jlo=0, jhi=999):
    """antiparallel ladder: i in [lo,hi] pairs with total-i; decay away from turn."""
    k = 0
    for i in range(hi, lo-1, -1):
        j = total - i
        add(i, j, base*(1-decay*k))
        if diag:
            if j+2 <= jhi: add(i, j+2, base*diag*(1-decay*k))
            if j-2 >= jlo: add(i, j-2, base*diag*(1-decay*k))
        k += 1

# --- hairpins (most confident) ---------------------------------------------
ladder(55, 19, 24, 0.95, diag=0.45, jlo=29, jhi=35)      # b2/b3, K-D-G turn
ladder(71, 28, 32, 0.93, diag=0.45, jlo=37, jhi=43)      # b3/b4, D-G turn
ladder(235, 108, 114, 0.88, diag=0.42, jlo=119, jhi=127)   # b7/b8, N-G turn
ladder(212, 97, 103, 0.74, diag=0.0)     # b6/b7 (3-res loop GFQ)
ladder(214, 98, 103, 0.56)               # b6/b7 alt register, same faces
ladder(213, 98, 103, 0.28)
ladder(278, 132, 136, 0.72)              # b9/b10 (GKG loop)
ladder(280, 132, 137, 0.62)
ladder(279, 132, 137, 0.25)
ladder(259, 121, 127, 0.70)              # b8/b9 (DEPG loop)
ladder(261, 123, 128, 0.58)
ladder(260, 122, 127, 0.30)
ladder(33, 8, 13, 0.72, decay=0.07)               # b1/b2
ladder(34, 9, 13, 0.36); ladder(32, 8, 12, 0.36)

# --- b1 / b10 closing the sandwich (PH b1-b7 pairing) -----------------------
ladder(157, 8, 13, 0.40); ladder(159, 9, 13, 0.36); ladder(158, 9, 13, 0.30)
# alternative: b1 pairs with b7 (109-116)
ladder(124, 9, 13, 0.16); ladder(126, 10, 13, 0.14)

# --- C-terminal helix: F161 into the core, helix over b1/b2/b10 -------------
for i, j, b in [(161,11,.50),(161,24,.48),(161,22,.44),(161,149,.46),(161,12,.36),
                (161,13,.34),(161,31,.30),(161,147,.34),(161,20,.26),(162,149,.38),
                (162,147,.30),(165,11,.36),(165,149,.30),(165,24,.30),(162,24,.28),
                (156,149,.44),(156,147,.32),(156,136,.26),(155,149,.26),(158,149,.22),
                (165,25,.26),(164,11,.20),(168,11,.22),(162,136,.22),(165,30,.22),
                (157,147,.2),(162,133,.22),(165,133,.2),(161,144,.24),(158,11,.2),
                (162,126,.22),(165,126,.2),(161,126,.2),(156,126,.2),(165,2,.22),(161,2,.2),
                (169,2,.15),(162,9,.15)]:
    add(i, j, b)

# --- helix-turn-helix a1/a2 and their packing on the outer face of sheet 1 --
for i, j, b in [(56,65,.46),(56,66,.36),(53,69,.42),(53,66,.36),(56,69,.34),(52,69,.26),
                (49,69,.2),(53,65,.26),(57,65,.2),(46,53,.22),(48,56,.2),(50,70,.2),
                (53,70,.18),(56,62,.25),(46,69,.2),(48,69,.2),(57,66,.15)]:
    add(i, j, b)
outerA = [23, 25, 30, 32, 39, 41, 43]
for h, b in [(53,.2),(56,.22),(65,.2),(66,.18),(69,.2),(46,.16),(48,.14)]:
    for r in outerA: add(h, r, b)
for i, j in [(41,56),(39,56),(43,53),(32,65),(30,69),(41,53),(23,65),(43,48),(41,48),(39,46)]:
    add(i, j, 0.26)

# --- b5 (77-83): guess pairing with b6 and b4 edge --------------------------
ladder(180, 77, 83, 0.20)   # antiparallel to b6: 80-100, 79-101 ...
ladder(182, 79, 83, 0.14)
ladder(120, 77, 83, 0.14)   # antiparallel to b4: 80-40 ...
for i, j in [(86,101),(90,101),(93,102),(90,99),(86,103),(83,90),(80,90),(79,93),(83,93),(74,80)]:
    add(i, j, 0.16)

# --- sandwich core: inner face of sheet 1 vs sheet 2 ------------------------
inner1 = [11, 13, 20, 22, 24, 31, 33, 38, 40]
innerP = [121, 123, 127, 134, 136, 142, 144, 114, 110]
innerQ = [126, 133, 147, 149, 111, 113]
for a in inner1:
    for b in innerP: add(a, b, 0.17)
    for b in innerQ: add(a, b, 0.11)
for i, j in [(22,144),(24,144),(22,136),(31,136),(33,136),(31,134),(33,123),(38,123),
             (40,121),(38,121),(24,142),(20,142),(31,144),(33,134),(38,127),(40,123)]:
    add(i, j, 0.24)
# same-face i,i+2 neighbours across adjacent hairpins within sheet 2
for i, j in [(114,136),(121,136),(123,134),(121,134),(127,144),(123,144),(112,136),
             (101,124),(113,126),(111,126),(99,122),(126,147),(133,149),(124,147)]:
    add(i, j, 0.2)

# --- filler: any remaining large hydrophobic pairs --------------------------
hyd = [i for i in range(1, L+1) if seq[i-1] in "FILMVYWC"]
for a in hyd:
    for b in hyd:
        if b - a >= 24: add(a, b, 0.03 + 0.0001*((a*7 + b*3) % 50))

ranked = sorted(S.items(), key=lambda kv: (-kv[1], kv[0]))[:N]
assert len(ranked) == N
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_bc2093_contacts.txt")
with open(out, "w") as f:
    for (i, j), sc in ranked:
        f.write(f"{i} {j} {sc:.4f}\n")
print("wrote", out, len(ranked))
