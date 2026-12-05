"""Contact prediction for protein_3e3875 (profilin fold, from memory + sequence pattern).

Assumed SS (1-based):
  a1 (N-term helix) 5-15, b1 20-26, b2 32-37, a2 43-58, b3 63-71, b4 74-81,
  b5 84-89 (uncertain), b6 94-100, b7 103-110, a3 (C-term helix) 117-133.
Sheet order (antiparallel): b2-b1-b7-b6-b5-b4-b3.
a1 + a3 on one face (poly-Pro site W6/Y9/W34/Y128/Y134), a2 on the other face.
Scores are heuristic ranks, not probabilities.
"""
import os

seq = ("SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSNPNSFLEGGIHLGG"
       "EKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNNVVEKLGDYLKANNY")
L = len(seq)
N = 255
scores = {}


def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L:
        return
    if seq[i - 1] == 'G' or seq[j - 1] == 'G':
        s *= 0.3
    scores[(i, j)] = max(scores.get((i, j), 0), s)


def ladder(r1, r2, const, conf):
    """antiparallel: residues i in r1 paired with const-i in r2"""
    for i in range(r1[0], r1[1] + 1):
        j = const - i
        if r2[0] <= j <= r2[1]:
            add(i, j, conf)
            # diagonal neighbours on same face (weaker)
            add(i, j + 2, conf * 0.55)
            add(i, j - 2, conf * 0.55)


big = set('FWYLIMVKREQHC')

ladder((20, 26), (32, 38), 58, 1.0)      # b1-b2 hairpin
ladder((63, 71), (74, 82), 145, 0.95)    # b3-b4 hairpin (GG turn)
ladder((94, 100), (103, 110), 203, 0.95)  # b6-b7 hairpin (NT turn)
ladder((20, 26), (103, 110), 129, 0.6)   # b1-b7 (register uncertain)
ladder((74, 81), (84, 90), 164, 0.5)     # b4-b5
ladder((84, 89), (94, 100), 182, 0.45)   # b5-b6

# size bonus for ladder pairs
for (i, j), s in list(scores.items()):
    a, b = seq[i - 1], seq[j - 1]
    bonus = (0.1 if a in big else -0.1) + (0.1 if b in big else -0.1)
    scores[(i, j)] = s * (1 + bonus)

# poly-Pro binding aromatic cluster (a1 / b2 / a3)
for i, j, s in [(6, 134, 0.9), (9, 34, 0.85), (6, 34, 0.7), (9, 128, 0.7),
                (34, 128, 0.55), (6, 130, 0.45), (10, 129, 0.6), (13, 125, 0.55),
                (14, 125, 0.6), (14, 121, 0.55), (10, 125, 0.5), (13, 129, 0.45),
                (17, 121, 0.35), (9, 131, 0.4), (6, 9 + 128 - 128 + 0, 0)]:
    add(i, j, s)

# a1 core face onto b1/b2 (helix side of sheet: even b1, even b2)
for i, j, s in [(10, 24, 0.55), (14, 22, 0.55), (10, 34, 0.5), (14, 24, 0.45),
                (7, 34, 0.35), (10, 22, 0.4), (14, 20, 0.35), (13, 36, 0.35),
                (11, 36, 0.3), (6, 32, 0.35), (3 + 3, 36, 0.3)]:
    add(i, j, s)

# a3 core face (L118, V122, L125, L129) onto b1/b7/b6 helix-side residues
for i, j, s in [(122, 105, 0.55), (118, 107, 0.5), (125, 22, 0.55), (129, 24, 0.5),
                (122, 22, 0.45), (118, 96, 0.45), (125, 105, 0.45), (121, 107, 0.35),
                (129, 20, 0.35), (118, 109, 0.4), (122, 103, 0.4), (125, 20, 0.4),
                (132, 24, 0.3), (115, 96, 0.3), (113, 118, 0.0), (113, 96, 0.4),
                (113, 122, 0.4), (113, 98, 0.35), (110, 118, 0.35), (114, 98, 0.25)]:
    add(i, j, s)

# a2 face (I45 T46 E49 L50 I53 A54 I57) onto the other sheet face
for i, j, s in [(45, 37, 0.45), (46, 33, 0.45), (45, 35, 0.4), (49, 25, 0.4),
                (50, 25, 0.55), (50, 23, 0.45), (50, 104, 0.5), (53, 104, 0.45),
                (53, 106, 0.45), (53, 97, 0.5), (54, 95, 0.4), (57, 95, 0.45),
                (57, 97, 0.4), (57, 77, 0.4), (54, 108, 0.35), (46, 25, 0.4),
                (42, 37, 0.3), (49, 33, 0.35), (57, 85, 0.35), (53, 85, 0.3),
                (58, 79, 0.3), (61, 64, 0), (57, 64, 0.35), (50, 110, 0.3)]:
    add(i, j, s)

# cross-sheet: residues on same face in neighbouring strands two apart
for i, j, s in [(25, 106, 0.35), (33, 23, 0.0), (37, 21, 0.3), (104, 97, 0.35),
                (110, 95, 0.0), (85, 77, 0.0), (64, 79, 0.0),
                (96, 24, 0.3), (98, 22, 0.25), (76, 87, 0.3), (69, 78, 0.3),
                (65, 78, 0.3), (71, 76, 0.35)]:
    add(i, j, s)

# b3/b4 helix-side residues with C-terminal part / loop 82-93
for i, j, s in [(65, 87, 0.25), (79, 95, 0.3), (77, 97, 0.3), (64, 77, 0.0),
                (66, 79, 0.3), (85, 97, 0.3), (85, 95, 0.3)]:
    add(i, j, s)

# salt bridges / polar surface guesses
for i, j, s in [(36, 21, 0.4), (38, 19, 0.3), (39, 49, 0.25), (51, 55, 0.0),
                (123, 130, 0.0), (124, 127, 0.0), (75, 66, 0.35), (80, 87, 0.3),
                (87, 74, 0.3), (89, 82, 0.0), (124, 11, 0.3), (130, 7, 0.3),
                (49, 58, 0.0), (44, 47, 0.0), (38, 43, 0.25)]:
    add(i, j, s)

# filler: hydrophobic pairs between elements by a weak burial heuristic
hyd = {'I': 4.5, 'V': 4.2, 'L': 3.8, 'F': 2.8, 'C': 2.5, 'M': 1.9, 'A': 1.8,
       'W': 1.5, 'Y': 1.3}
elems = [(5, 15), (20, 26), (32, 37), (43, 58), (63, 71), (74, 81), (84, 89),
         (94, 100), (103, 110), (117, 133)]
def el(i):
    for k, (a, b) in enumerate(elems):
        if a <= i <= b:
            return k
    return -1
for i in range(1, L + 1):
    for j in range(i + 6, L + 1):
        if (i, j) in scores:
            continue
        a, b = seq[i - 1], seq[j - 1]
        if a in hyd and b in hyd and el(i) >= 0 and el(j) >= 0 and el(i) != el(j):
            scores[(i, j)] = 0.05 + 0.01 * (hyd[a] + hyd[b]) / 9 - 0.0003 * abs(j - i - 40)

ranked = sorted([(p, s) for p, s in scores.items() if s > 0], key=lambda x: -x[1])[:N]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'protein_3e3875_contacts.txt')
with open(out, 'w') as f:
    for (i, j), s in ranked:
        f.write(f"{i} {j} {s:.3f}\n")
print(len(ranked))
