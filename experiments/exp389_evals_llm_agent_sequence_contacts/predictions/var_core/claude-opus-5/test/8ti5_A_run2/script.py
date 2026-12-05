#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_3e3875 (134 aa).

Recognition
-----------
The sequence (after the expression-tag remnant SGSGS, res 1-5) is a PROFILIN:
    ..SWQSYVDNQ..  ~ plant profilin  MSWQTYVDEHL..   / human profilin  AGWNAYIDNL..
    ..GAVWAKF..    ~ ..DGSVWAQS..    / ..PSVWAAV..     (the conserved Trp of the PLP site)
    ..GIHLGGEKYICIQ.. ~ ..GLHLGGIKYMVIQ.. / ..GLTLGGQKCSVIRD..
    ..VRGRKGSS..   ~ ..VIRGKKGSGG..   (the basic PIP2 loop)
    ..PPGQLNNVVEKLGDYLKANNY ~ ..TPGQCNMVVERLGDYLIDQGL / ..HGGLINKKCYEMASHLRRSQY
Profilin fold: 7-stranded antiparallel beta sheet; N-terminal helix a1 and
C-terminal helix a3 pack antiparallel on one face (they form the poly-L-proline
groove together with the beta2 Trp); the long helix a2 lies on the other face.

Secondary structure assumed (this sequence, 1-based)
----------------------------------------------------
 a1  6-20     helix          (W6 Y9 V10 I14 V18 buried / PLP face)
 b1  21-29    strand
 b2  31-40    strand         (hairpin with b1, 4-residue turn 28-31)
 a2  44-59    helix          (long, amphipathic: L50 I53 A54 A56 I57 buried)
 b3  64-71    strand         (Gly-Gly bulge at 67-68)
 b4  75-82    strand         (hairpin with b3, GG turn 72-74)
 b5  83-88    strand         (hairpin with b4)
 b6  93-100   strand         (b5-b6 joined by the basic loop 89-92)
 b7  103-110  strand         (tight hairpin with b6, turn N101-T102)
 a3  117-133  helix          (L118 V121 V122 L125 Y128 L129 buried; Y134 = PLP)

Topology assumed: single antiparallel sheet, strand order
      b2 - b1 - b7 - b6 - b5 - b4 - b3
(b3..b7 a meander; the b1/b2 hairpin docks next to b7 so that a1, which
precedes b1, and a3, which follows b7, end up side by side).
Face A (a1/a3 side): b1 21/23/25/27, b2 32/34/36/38, b7 104/106/108/110,
                     b6 95/97/99, b5 85/87, b4 77/79/81, b3 65/67/69/71
Face B (a2 side):    the complementary positions.

Scores are heuristic confidence ranks, NOT probabilities.
"""

SEQ = ("SGSGSWQSYVDNQICQHVDCRLAVIAGLQDGAVWAKFEKDLPKQITQQELKTIADAIRSNPNSFLEGG"
       "IHLGGEKYICIQADNSLVRGRKGSSALCIVATNTCLLAAATVDGFPPGQLNNVVEKLGDYLKANNY")
L = len(SEQ)
assert L == 134
NPAIRS = 255
OUT = "protein_3e3875_contacts.txt"

# ----------------------------------------------------------------- weights
# how often a residue type forms a side-chain contact (prompt guidance)
RW = {'G': 0.15, 'A': 0.45, 'S': 0.45, 'T': 0.55, 'P': 0.50,
      'C': 0.80, 'D': 0.75, 'N': 0.75}
def rw(i):
    return RW.get(SEQ[i - 1], 1.0)

# per-residue reliability inside each strand (ends / bulges down-weighted)
REL = {}
def setrel(d):
    REL.update(d)
setrel({21:.90, 22:1.0, 23:1.0, 24:1.0, 25:1.0, 26:1.0, 27:.90, 28:.85, 29:.60})
setrel({31:.50, 32:.80, 33:1.0, 34:1.0, 35:1.0, 36:1.0, 37:1.0, 38:.90, 39:.80, 40:.60})
setrel({64:.70, 65:.85, 66:.70, 67:.50, 68:.50, 69:1.0, 70:1.0, 71:1.0})
setrel({75:.85, 76:1.0, 77:1.0, 78:1.0, 79:1.0, 80:1.0, 81:.90, 82:.80})
setrel({83:.70, 84:.80, 85:1.0, 86:1.0, 87:.90, 88:.70})
setrel({93:.70, 94:.90, 95:1.0, 96:1.0, 97:1.0, 98:1.0, 99:.90, 100:.80})
setrel({103:.90, 104:1.0, 105:1.0, 106:1.0, 107:1.0, 108:1.0, 109:.90, 110:.90})
def rel(i):
    return REL.get(i, 1.0)

# ----------------------------------------------------------------- store
pairs = {}
def add(i, j, s):
    if i > j:
        i, j = j, i
    if j - i < 6 or i < 1 or j > L or s <= 0:
        return
    if pairs.get((i, j), 0.0) < s:
        pairs[(i, j)] = s

# ------------------------------------------------- beta ladders
def ladder(a, b, sums, base):
    """antiparallel ladder: residue i pairs j with i+j == S.
    Several S values cover both register uncertainty (+-2) and the
    diagonal cross-strand neighbours, at reduced weight."""
    for S, mult in sums.items():
        for i in range(a[0], a[1] + 1):
            j = S - i
            if b[0] <= j <= b[1]:
                add(i, j, base * mult * rw(i) * rw(j) * rel(i) * rel(j))

b1, b2 = (21, 29), (31, 40)
b3, b4 = (64, 71), (75, 82)
b5, b6 = (83, 88), (93, 100)
b7 = (103, 110)

# b1/b2 hairpin, turn L28-Q29-D30-G31 -> i+j = 59
ladder(b1, b2, {59: 1.00, 57: 0.50, 61: 0.50, 55: 0.20, 63: 0.20}, 0.90)
# b3/b4 hairpin, turn G72-G73-E74 -> i+j = 146   (most reliable: GG turn)
ladder(b3, b4, {146: 1.00, 144: 0.50, 148: 0.50, 142: 0.20, 150: 0.20}, 1.00)
# b4/b5 hairpin, turn D82-N83-S84 (register least certain here)
ladder(b4, b5, {166: 0.90, 164: 0.90, 165: 0.70, 162: 0.35, 168: 0.35}, 0.80)
# b5/b6, connected by the basic loop R89-K90-G91-S92
ladder(b5, b6, {182: 1.00, 180: 0.60, 184: 0.60, 178: 0.25, 186: 0.25}, 0.80)
# b6/b7 hairpin, tight turn N101-T102 -> i+j = 203
ladder(b6, b7, {203: 1.00, 201: 0.50, 205: 0.50, 199: 0.20, 207: 0.20}, 0.95)
# b1/b7 (the hairpin docking onto the meander); register centred on 131
ladder(b1, b7, {131: 1.00, 133: 0.60, 129: 0.50, 135: 0.25, 127: 0.25}, 0.70)

# ------------------------------------------------- poly-L-proline site
# memory of the profilin PLP groove: W3/Y6 (a1) + W31 (b2) + H133/Y139 (a3)
# here W6/Y9 + W34 + Y128/Y134
for i, j, s in [(6, 134, 0.95), (6, 34, 0.90), (34, 128, 0.70),
                (34, 134, 0.62), (9, 134, 0.68), (9, 34, 0.55),
                (6, 37, 0.45), (128, 134, 0.46), (6, 128, 0.40),
                (25, 34, 0.85), (6, 25, 0.42), (9, 128, 0.34),
                (125, 134, 0.28), (10, 134, 0.26)]:
    add(i, j, s)

# ------------------------------------------------- a1 / a3 helix pair
# antiparallel, register 6<->134 (i + j = 140), with +-1,+-3,+-4 slippage
for i, j, s in [(10, 130, 0.60), (10, 129, 0.56), (14, 126, 0.50),
                (14, 125, 0.56), (18, 122, 0.55), (18, 121, 0.55),
                (13, 129, 0.45), (13, 126, 0.40), (17, 122, 0.48),
                (17, 121, 0.36), (6, 131, 0.42), (9, 131, 0.38),
                (10, 133, 0.38), (9, 130, 0.34), (14, 122, 0.33),
                (13, 125, 0.33), (18, 118, 0.30), (14, 129, 0.30),
                (10, 126, 0.28), (17, 118, 0.26), (6, 130, 0.26),
                (20, 118, 0.24), (18, 125, 0.24), (13, 122, 0.22)]:
    add(i, j, s)

# ------------------------------------------------- a1 onto sheet face A
for i, j, s in [(18, 25, 0.50), (14, 25, 0.46), (10, 25, 0.34),
                (14, 34, 0.40), (10, 34, 0.42), (18, 110, 0.35),
                (14, 110, 0.26), (6, 36, 0.30), (10, 37, 0.28),
                (14, 23, 0.24), (18, 23, 0.0), (17, 25, 0.28),
                (10, 36, 0.25), (6, 32, 0.22), (14, 21, 0.24),
                (18, 108, 0.24), (20, 110, 0.22), (18, 27, 0.22)]:
    add(i, j, s)

# ------------------------------------------------- a3 onto sheet face A
for i, j, s in [(110, 118, 0.50), (110, 121, 0.46), (108, 121, 0.40),
                (108, 118, 0.35), (106, 122, 0.34), (106, 125, 0.35),
                (104, 125, 0.40), (104, 128, 0.30), (97, 125, 0.30),
                (97, 121, 0.26), (99, 121, 0.24), (95, 125, 0.26),
                (25, 129, 0.34), (25, 125, 0.28), (23, 125, 0.22),
                (21, 121, 0.24), (21, 118, 0.28), (23, 118, 0.22),
                (104, 121, 0.26), (106, 118, 0.26), (95, 129, 0.22),
                (97, 129, 0.22), (87, 125, 0.20), (85, 129, 0.20)]:
    add(i, j, s)

# ------------------------------------------------- loop 111-116 (F113)
for i, j, s in [(113, 118, 0.40), (113, 121, 0.36), (113, 22, 0.30),
                (113, 104, 0.30), (113, 106, 0.26), (113, 125, 0.24),
                (113, 28, 0.22), (111, 117, 0.0), (113, 102, 0.18)]:
    add(i, j, s)

# ------------------------------------------------- a2 onto sheet face B
for i, j, s in [(37, 45, 0.50), (33, 45, 0.36), (35, 45, 0.30),
                (28, 50, 0.46), (26, 50, 0.35), (37, 50, 0.36),
                (28, 53, 0.42), (24, 53, 0.40), (26, 53, 0.30),
                (22, 53, 0.26), (24, 57, 0.26), (53, 103, 0.30),
                (57, 103, 0.35), (57, 105, 0.34), (57, 98, 0.30),
                (53, 105, 0.26), (57, 100, 0.24), (33, 50, 0.26),
                (24, 50, 0.26), (22, 57, 0.20), (54, 103, 0.22),
                (56, 105, 0.22), (46, 37, 0.22), (49, 33, 0.18),
                (50, 105, 0.20), (53, 98, 0.22), (41, 45, 0.0),
                (45, 52, 0.0), (37, 41, 0.0)]:
    add(i, j, s)

# ------------------------------------------------- loop 60-68 (F64, L65)
for i, j, s in [(57, 64, 0.35), (53, 64, 0.26), (64, 80, 0.30),
                (64, 76, 0.28), (64, 82, 0.24), (64, 70, 0.22),
                (63, 69, 0.20), (60, 65, 0.0), (58, 64, 0.20),
                (65, 76, 0.22), (56, 64, 0.20), (64, 71, 0.18)]:
    add(i, j, s)

# ------------------------------------------------- surface polar / salt bridges
for i, j, s in [(111, 89, 0.34), (111, 90, 0.30), (87, 111, 0.24),
                (82, 90, 0.24), (74, 87, 0.24), (74, 90, 0.22),
                (30, 36, 0.24), (123, 130, 0.22), (117, 124, 0.18),
                (11, 17, 0.18), (29, 35, 0.18), (89, 95, 0.20),
                (91, 97, 0.18), (92, 98, 0.18), (38, 44, 0.18),
                (39, 45, 0.20), (40, 46, 0.0), (55, 59, 0.0),
                (12, 16, 0.0), (119, 127, 0.16), (120, 127, 0.16),
                (49, 55, 0.0), (47, 55, 0.0), (43, 49, 0.0),
                (36, 43, 0.18), (39, 48, 0.16), (36, 30, 0.0),
                (90, 96, 0.16), (82, 87, 0.0), (75, 82, 0.0),
                (66, 74, 0.16), (16, 20, 0.0), (7, 13, 0.14),
                (123, 127, 0.0), (124, 130, 0.0), (127, 134, 0.14),
                (78, 103, 0.14), (78, 96, 0.14), (96, 103, 0.16),
                (15, 20, 0.0), (15, 22, 0.16), (20, 25, 0.14),
                (44, 50, 0.0), (48, 52, 0.0), (102, 109, 0.0)]:
    add(i, j, s)

# ------------------------------------------------- weak filler
# extra low-rank guesses inside the assumed core so the list reaches N:
# hydrophobic x hydrophobic pairs between elements already judged adjacent.
BIG = set("FWYLIMV")
ADJ = [((6, 20), (21, 29)), ((6, 20), (31, 40)), ((6, 20), (117, 134)),
       ((21, 29), (31, 40)), ((21, 29), (103, 110)), ((21, 29), (44, 59)),
       ((31, 40), (44, 59)), ((44, 59), (103, 110)), ((44, 59), (93, 100)),
       ((64, 71), (75, 82)), ((75, 82), (83, 88)), ((83, 88), (93, 100)),
       ((93, 100), (103, 110)), ((103, 110), (117, 134)),
       ((93, 100), (117, 134)), ((83, 88), (117, 134)),
       ((21, 29), (117, 134)), ((111, 116), (117, 134)), ((60, 68), (75, 82))]
for (a0, a1), (c0, c1) in ADJ:
    for i in range(a0, a1 + 1):
        for j in range(c0, c1 + 1):
            if j - i < 6:
                continue
            if SEQ[i - 1] in BIG and SEQ[j - 1] in BIG:
                add(i, j, 0.10 * rw(i) * rw(j))

# ----------------------------------------------------------------- output
ranked = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
ranked = ranked[:NPAIRS]
with open(OUT, "w") as fh:
    for (i, j), s in ranked:
        fh.write("%d %d %.4f\n" % (i, j, s))
print("wrote %d pairs (pool %d)" % (len(ranked), len(pairs)))
print("top 20:", ranked[:20])
