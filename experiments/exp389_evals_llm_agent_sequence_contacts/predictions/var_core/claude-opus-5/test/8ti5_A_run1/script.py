#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_3e3875 (L=134).

Recognition: the sequence is a PROFILIN (Bet v 2 / plant-allergen type).
  ours   SGSGS WQSYVDNQICQHVDC RLAVIAGLQDGAVWAK ... IHLGGEKYICIQ ... PPGQLNNVVEKLGDYLKANNY
  Bet v2  M  S WQTYVDEHLMCDID GQGQHLAAAAILGHDGSVWAQ ... LHLGGIKYMVIQ ... TPGQCNMVVERLGDYLIDQGL
"SGSGS" (1-5) is an expression-tag linker.

Fold model (profilin fold): a strongly curved 7-stranded antiparallel beta-sheet,
strand order 2-1-7-6-5-4-3, with the N-terminal helix a1 and the C-terminal
helix a3 packing on one face (face "Y", the poly-L-proline face: W6/Y9/W34/Y128/Y134)
and the long central helix a2 crossing the other face (face "X").

Secondary structure (this numbering):
  a1  5-19    b1 22-28   b2 32-40   a2 45-59   b3 63-71 (GG bulge 67-68)
  b4 74-81    b5 83-89   b6 94-100  b7 104-111 loop 112-117  a3 118-133

Scores are heuristic confidence ranks, not probabilities.
"""

SEQ = ("SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSNPNSFLEGG"
       "IHLGGEKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNNVVEKLGDYLKANNY")
L = len(SEQ)
assert L == 134, L
N_OUT = 255

aa = lambda i: SEQ[i - 1]

# ---------------------------------------------------------------- explicit model
# (i, j, score).  Beta-ladder registers:
#   b1/b2  i+j=59   (turn Q29-D30-G31)
#   b3/b4  i+j=145  (turn G72-G73)
#   b4/b5  i+j=164
#   b5/b6  i+j=183
#   b6/b7  i+j=204  (turn N101-T102-C103)
#   b7/b1  i+j=132  (long-range sheet closure, order ...7-1-2)
explicit = [
    # --- beta ladders (highest confidence) ---
    (25, 34, .970), (22, 37, .962), (69, 76, .955), (79, 85, .945),
    (97, 107, .938), (98, 106, .932), (26, 33, .925), (24, 35, .920),
    (78, 86, .912), (96, 108, .905), (28, 104, .900), (26, 106, .892),
    (6, 34, .888), (24, 108, .882), (99, 105, .877), (85, 98, .871),
    (95, 109, .864), (23, 36, .858), (21, 38, .852), (86, 97, .846),
    (77, 87, .840), (94, 110, .833), (22, 110, .828), (25, 107, .822),
    (64, 81, .816), (66, 79, .810), (27, 105, .804), (23, 109, .799),
    (65, 80, .792), (67, 78, .786), (68, 77, .780), (87, 96, .774),
    (88, 95, .769), (75, 89, .762), (76, 88, .757), (84, 99, .750),
    (93, 111, .742), (63, 82, .735), (74, 90, .728), (83, 100, .722),
    (20, 39, .600),
    # --- helix a1 / a3 : the poly-L-proline aromatic cluster ---
    (6, 128, .800), (9, 34, .783), (9, 128, .745), (6, 129, .720),
    (6, 134, .700), (6, 33, .682), (10, 25, .700), (9, 125, .662),
    (14, 122, .680), (18, 121, .660), (13, 25, .658), (14, 25, .656),
    (14, 121, .640), (10, 34, .638), (18, 118, .636), (10, 128, .620),
    (13, 122, .600), (6, 32, .598), (17, 118, .580), (14, 107, .552),
    (14, 23, .548), (10, 107, .520), (18, 111, .500), (128, 34, .548),
    (134, 34, .478), (129, 25, .500), (125, 25, .498),
    # --- helix a3 on the sheet face / loop 112-117 ---
    (95, 121, .622), (97, 121, .618), (95, 118, .582), (97, 118, .578),
    (105, 125, .620), (107, 125, .616), (105, 122, .602), (107, 122, .598),
    (107, 128, .580), (105, 113, .578), (113, 121, .560), (113, 118, .540),
    (107, 113, .520), (86, 122, .470), (86, 118, .455),
    # --- helix a2 across face X ---
    (22, 45, .620), (24, 45, .600), (45, 110, .580), (50, 104, .578),
    (53, 98, .600), (57, 79, .578), (56, 85, .560), (57, 64, .558),
    (50, 110, .556), (56, 77, .552), (57, 77, .550), (52, 98, .540),
    (54, 85, .538), (56, 64, .536), (37, 45, .540), (53, 96, .520),
    (53, 85, .518), (50, 108, .516), (54, 98, .500), (53, 110, .482),
    (49, 110, .478), (49, 106, .462), (57, 81, .460), (45, 104, .470),
    (64, 110, .440),
    # --- near-disulfide / turn packing ---
    (96, 103, .450),
    # --- beta-ladder diagonals (i, j+-2) ---
    (25, 36, .470), (25, 32, .450), (23, 34, .468), (22, 35, .460),
    (24, 37, .466), (26, 35, .452), (21, 36, .420),
    (69, 78, .462), (67, 76, .450), (66, 77, .448), (65, 78, .444),
    (64, 79, .452), (63, 80, .430),
    (79, 87, .456), (77, 85, .458), (76, 86, .440),
    (85, 96, .448), (86, 95, .446), (87, 98, .436), (84, 97, .428),
    (97, 105, .458), (98, 108, .450), (96, 106, .448), (95, 107, .446),
    (99, 107, .436), (94, 108, .430),
    (24, 110, .440), (26, 108, .438), (28, 106, .436), (22, 108, .428),
    (25, 105, .424), (27, 107, .420), (23, 107, .416), (26, 104, .414),
    # --- alternative b3/b4 register if the GG bulge shifts the register ---
    (66, 77 - 0, .000),  # placeholder removed below
]
explicit = [t for t in explicit if t[2] > 0]

# ---------------------------------------------------------------- background
# segments
SEG = {
    "a1": range(5, 20), "b1": range(21, 29), "b2": range(32, 41),
    "a2": range(45, 60), "l60": range(60, 67), "b3": range(63, 72),
    "b4": range(74, 82), "b5": range(83, 90), "b6": range(94, 101),
    "b7": range(104, 112), "l112": range(112, 118), "a3": range(118, 134),
}
# segment pairs believed to touch, with a prior weight
SEGPAIR = {
    ("a1", "b1"): .55, ("a1", "b2"): .60, ("a1", "a3"): .60, ("a1", "b7"): .35,
    ("b1", "b2"): .75, ("b1", "b7"): .70, ("b1", "a2"): .45, ("b2", "a2"): .40,
    ("a2", "b7"): .45, ("a2", "b6"): .45, ("a2", "b5"): .45, ("a2", "b4"): .45,
    ("a2", "l60"): .40, ("l60", "b4"): .35, ("l60", "b7"): .25,
    ("b3", "b4"): .72, ("b4", "b5"): .72, ("b5", "b6"): .72, ("b6", "b7"): .75,
    ("b7", "a3"): .55, ("b6", "a3"): .50, ("b5", "a3"): .35,
    ("l112", "a3"): .45, ("l112", "b7"): .40, ("l112", "b1"): .20,
    ("a3", "b1"): .35, ("a3", "b2"): .30, ("b3", "a2"): .30,
}
# propensity of each residue type to make a side-chain contact
W = {"W": 1.00, "F": .98, "Y": .96, "L": .95, "I": .95, "M": .92, "V": .88,
     "R": .82, "K": .78, "E": .76, "Q": .74, "H": .78, "N": .60, "D": .60,
     "T": .52, "C": .72, "S": .42, "A": .48, "P": .45, "G": .08}

cand = {}
for (sa, sb), w in SEGPAIR.items():
    for i in SEG[sa]:
        for j in SEG[sb]:
            a, b = (i, j) if i < j else (j, i)
            if b - a < 6 or a < 5 or b > L:
                continue
            s = w * W[aa(a)] * W[aa(b)]
            s *= 1.0 + 0.12 * (1 if b - a >= 24 else 0)
            cand[(a, b)] = max(cand.get((a, b), 0.0), s)

# explicit pairs win over background
final = {}
for i, j, s in explicit:
    a, b = (i, j) if i < j else (j, i)
    if b - a < 6:
        continue
    final[(a, b)] = s
for k, s in cand.items():
    if k not in final:
        final[k] = min(s * 0.42, 0.39)   # background capped below model pairs

ranked = sorted(final.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:N_OUT]
assert len(ranked) == N_OUT, len(ranked)

out = "protein_3e3875/protein_3e3875_contacts.txt"
with open(out, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.3f\n" % (i, j, s))
print("wrote", len(ranked), "pairs to", out)
