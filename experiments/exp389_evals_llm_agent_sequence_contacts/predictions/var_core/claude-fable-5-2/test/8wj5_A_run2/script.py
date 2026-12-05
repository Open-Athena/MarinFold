#!/usr/bin/env python3
"""Heuristic side-chain contact prediction for protein_8dd5eb (sequence only).
Model: PH-like, all-antiparallel 10-strand meander (A..J) + C-terminal helix.
Scores are heuristic ranks, not probabilities."""
import os
seq = ("GSHMADNNSNSDIVFYGHKTPKSVEIYLSEKNIIYKIINDQKISRGNGHFISIMVNNYRTHCGVVDINLNFF"
       "NDILYSVRLKNISKLENMEFCATKQRVYFSDKNKKASYKIINYGDYYDVDYYDNNLKNEVFDWIGKWS")
L = len(seq); N = 266
# side-chain size / contact propensity
W = dict(F=1, W=1, Y=1, L=1, I=1, M=1, V=.9, K=.85, R=.88, E=.85, Q=.82, H=.8,
         N=.65, D=.68, C=.7, T=.6, S=.45, A=.45, P=.5, G=.02)
aa = lambda i: seq[i-1]
sc = {}
def add(i, j, s):
    if i > j: i, j = j, i
    if i < 1 or j > L or j - i < 6: return
    s *= (W[aa(i)] * W[aa(j)]) ** 0.5
    if s > sc.get((i, j), 0): sc[(i, j)] = s

# Strands (residue ranges) ; interior (core-facing) residues have the parity given
S = dict(A=(12,17), B=(23,29), C=(32,39), D=(49,56), E=(64,72), F=(75,82),
         G=(89,94), H=(97,102), I=(108,114), J=(118,124))
# antiparallel ladders: (strand1, strand2, i+j register, confidence, diagonal factor)
ladders = [
    ("E","F",146,1.00,.45),  # 3-res turn F72-N73-D74; L69-Y77, I67-V79, D66-R80
    ("G","H",191,0.97,.45),  # turn T95-K96; F92-V99, M90-F101, E91-Y100
    ("I","J",231,0.95,.50),  # turn Y115-G116; I112-Y119, Y110-V121, K111-D120
    ("B","C", 61,0.95,.45),  # turn E30-K31; I26-Y35, Y27-I34, E25-K36
    ("A","B", 41,0.80,.50),  # turn T20-P21; F15-I26, I13-L28, V14-Y27
    ("C","D", 88,0.70,.50),  # I37-I51, I35-I53, I38-F50, I34-M54
    ("F","G",171,0.68,.50),  # V79-F92, L81-M90, R80-E91
    ("H","I",211,0.62,.60),  # F101-Y110, V99-I112 (alt 213)
    ("D","E",122,0.42,.60),  # corner; V55-I67, I53-L69, F50-F72 (alt 120)
    ("A","J",134,0.30,.60),  # barrel closure (PH b1-b7 like)
    ("A","J",136,0.28,.50),
]
for a, b, reg, w, dg in ladders:
    a0, a1 = S[a]; b0, b1 = S[b]
    for i in range(a0-1, a1+2):
        j = reg - i
        edge = 1.0 if (a0 <= i <= a1 and b0 <= j <= b1) else 0.6
        if b0-1 <= j <= b1+1:
            add(i, j, w*edge)
        for d in (-2, 2):
            if b0 <= j+d <= b1 and a0 <= i <= a1:
                add(i, j+d, w*dg)

# Cross-sheet core packing (flattened barrel: A|I, B|H, C|G, D|F ; E,J corners)
core = [(13,110),(15,112),(28,101),(26,99),(26,101),(24,99),(33,90),(35,92),
        (37,92),(37,94),(55,81),(53,79),(51,77),(51,75)]
for i, j in core: add(i, j, .34)
core2 = [(13,112),(15,110),(28,110),(26,112),(24,112),(28,99),(35,99),(33,101),
         (35,90),(33,92),(53,92),(55,90),(53,81),(55,79),(53,77),(51,79),(37,79),
         (35,79),(37,77),(26,92),(24,92),(28,90),(15,99),(13,101),(35,101),
         (37,99),(33,81),(35,81),(69,92),(67,90),(69,94),(15,121),(26,121),(13,26),
         (15,35),(24,35),(26,37),(35,51),(37,53),(67,53),(69,51),(65,55)]
for i, j in core2: add(i, j, .20)

# C-terminal amphipathic helix 126-139 (L128,V132,W135,I136,W139 face) plugging
# the 'bottom' end of the barrel (PH-like conserved Trp = W135)
hel = [(135,13,.32),(135,28,.30),(135,123,.32),(135,33,.24),(135,110,.24),
       (132,123,.30),(132,110,.24),(132,13,.26),(132,101,.20),(128,121,.20),
       (128,110,.20),(136,28,.25),(136,33,.25),(136,101,.20),(136,90,.20),
       (139,33,.20),(139,55,.20),(139,90,.18),(139,81,.15),(135,101,.20),
       (135,15,.20),(131,123,.16),(133,123,.15),(133,13,.15),(128,119,.15),
       (128,135,.15),(132,139,.15),(129,136,.10),(136,55,.15),(139,65,.14),
       (135,26,.18),(132,121,.18),(136,13,.16),(139,28,.15),(124,132,.15),
       (124,131,.14),(118,128,.12)]
for i, j, s in hel: add(i, j, s)
# alternative: helix on the outer hydrophobic patch of sheet A-D
for h in (132,135,136,139):
    for r in (14,16,27,34,38,50,54): add(h, r, .09)
# loop / misc guesses
for i, j, s in [(43,50,.2),(43,38,.0),(58,50,.15),(58,72,.15),(84,90,.2),(87,81,.2),
                (84,77,.15),(62,93,.12),(59,66,.18),(104,110,.1),(43,36,.15),
                (115,98,.2),(115,100,.15),(87,79,.12),(58,64,.15),(18,25,.2)]:
    add(i, j, s)

ranked = sorted(sc.items(), key=lambda kv: (-kv[1], kv[0]))
# pad if needed with generic hydrophobic pairs
if len(ranked) < N:
    hyd = [i for i in range(1, L+1) if aa(i) in "FWYLIMV"]
    extra = [((i, j), 0.01*W[aa(i)]*W[aa(j)]) for i in hyd for j in hyd
             if j - i >= 24 and (i, j) not in sc]
    ranked += extra[:N-len(ranked)]
ranked = ranked[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protein_8dd5eb_contacts.txt")
with open(out, "w") as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked), "pairs written; total candidates", len(sc))
