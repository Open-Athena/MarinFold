"""Heuristic contact prediction for protein_bc2093 from sequence only.
Secondary structure assigned by hand from hydrophobic periodicity and turn motifs
(DG / NG / GKG / Pro). Scores are heuristic ranks, not probabilities."""
import itertools

s = ("MYSVKKSKSGYIFDKPRERIAFMFLKDGTYFMYHDGRILCYSLKPVDVSREELEEFERTGEPPELIKRVKAGKYP"
     "ENCVVKELPPIDKGLAQLNPNRKCVIIFTGFQDTVIDYVECNGETLAVARLIDEPGKVCRFAGKGNYKVAAVKLK"
     "RNEPCLTREEFLKKVEECRK")
L = len(s)
N = 323
aa = lambda i: s[i - 1]

# side-chain contact propensity weight
W = {'G': 0.1, 'A': 0.45, 'S': 0.45, 'T': 0.55, 'P': 0.4, 'C': 0.8, 'D': 0.6, 'N': 0.6,
     'E': 0.8, 'Q': 0.8, 'K': 0.8, 'R': 0.9, 'H': 0.8, 'V': 0.95, 'I': 1.0, 'L': 1.0,
     'M': 1.0, 'F': 1.0, 'Y': 1.0, 'W': 1.0}
HYD = set('VILMFYWC')

def w(i, j):
    a, b = aa(i), aa(j)
    x = (W[a] * W[b]) ** 0.5
    if a in HYD and b in HYD:
        x *= 1.15
    if (a in 'KR' and b in 'DE') or (a in 'DE' and b in 'KR'):
        x *= 1.1
    return x

strands = {'E1': (19, 26), 'E2': (29, 34), 'E3': (37, 43), 'E4': (64, 70),
           'E5': (77, 82), 'E6': (98, 104), 'E7': (108, 115), 'E8': (119, 126),
           'E9': (132, 137), 'E10': (141, 149)}
helices = {'H1': (50, 58), 'H2': (157, 169)}

scores = {}
def add(i, j, sc):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    scores[(i, j)] = max(scores.get((i, j), 0), sc)

# antiparallel ladders: (strandA, strandB, i+j sum, confidence)
ladders = [('E1', 'E2', 55, 1.0), ('E2', 'E3', 71, 1.0), ('E6', 'E7', 212, 1.0),
           ('E7', 'E8', 234, 0.95), ('E9', 'E10', 278, 0.95),
           ('E8', 'E9', 258, 0.7), ('E3', 'E6', 142, 0.5), ('E1', 'E10', 170, 0.5),
           ('E5', 'E6', 180, 0.45), ('E4', 'E5', 147, 0.45)]
for A, B, S, c in ladders:
    a0, a1 = strands[A]
    b0, b1 = strands[B]
    for i in range(a0, a1 + 1):
        for d, f in ((0, 1.0), (2, 0.55), (-2, 0.55)):
            j = S - i + d
            if b0 <= j <= b1:
                add(i, j, c * f * w(i, j))

# helix H2 packs onto sheet face: hydrophobic helix positions vs buried strand residues
h2_core = [158, 161, 162, 165, 168, 169]
h1_core = [52, 53, 56, 57]
sheet_core = [i for A, (a, b) in strands.items() for i in range(a, b + 1) if aa(i) in HYD]
for h in h2_core:
    for k in sheet_core:
        if k >= 141:
            add(h, k, 0.32 * w(h, k))
        elif k >= 98:
            add(h, k, 0.28 * w(h, k))
        else:
            add(h, k, 0.22 * w(h, k))
for h in h1_core:
    for k in sheet_core:
        if k < 50 or 60 < k < 110:
            add(h, k, 0.24 * w(h, k))

# helix internal i/i+7 not allowed (<6 needs j-i>=6): i,i+7 on same face
for (a, b) in helices.values():
    for i in range(a, b - 6):
        add(i, i + 7, 0.2 * w(i, i + 7))

# generic: buried hydrophobic pairs far apart
for i, j in itertools.combinations(range(1, L + 1), 2):
    if j - i >= 6 and aa(i) in HYD and aa(j) in HYD:
        add(i, j, 0.12 * w(i, j))

ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:N]
with open('protein_bc2093/protein_bc2093_contacts.txt', 'w') as f:
    for (i, j), sc in ranked:
        f.write(f"{i} {j} {sc:.3f}\n")
print(len(ranked))
