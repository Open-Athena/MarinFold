#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_116a9d (248 aa), from sequence only.

Approach
--------
1.  Secondary structure assigned by hand from hydrophobic periodicity
    (2-residue alternation -> beta strand, 3.6-residue alternation -> helix)
    and from the position of Gly/Pro breakers.
2.  Beta-hairpin registers chosen so that (a) the loop length between the two
    strands is consistent with the chosen innermost pair and (b) the two faces
    of the resulting sheet are chemically consistent (one hydrophobic face that
    is buried throughout the sheet, one mixed/polar face exposed).
3.  Ladder pairs (i,j) with i+j = register constant are the top-ranked
    predictions, diversified across all hairpins so that one wrong register
    does not destroy the whole top of the list.
4.  Below those: alternative registers (off by one), amphipathic-helix ->
    sheet packing, a putative disulfide, and a pseudo-two-fold cross-domain
    interface (the two alpha+beta halves are assumed to pack face to face with
    an offset of about +138 residues).
5.  The tail of the list is filled by a heuristic score
    (burial x burial x sequence-separation prior).

Scores printed are heuristic ranks rescaled to (0,1], not probabilities.
"""

SEQ = ("DDSQIKKADATSVAVDASISAFPKKMGPPQWPFSTQYELIGKGVRCVSSITFKAYGLGIYVAAEDKHLVSEVLDS"
       "KFLSQAFIDTAAPPSPENSHQDNLRAALNDPAKAPILINNLLDSGIRLMSKNTPIKAGSFKLLMDGTKKSVLKNP"
       "DSQSQDKDRLEAGFQELHDCFRSVKGLVARDDDFFIELNKDCSMNLSYYARKKDEFVILGTVKEPLIGKLLFAHY"
       "LAAVDPPSPEARKEVIDALVSLS")
L = len(SEQ)
NPAIRS = 471
MINSEP = 6

def aa(i):            # 1-based
    return SEQ[i - 1]

# ---------------------------------------------------------------- 1. topology
# strands (1-based, inclusive)
STRANDS = {
    "E1":  (11, 21),   # TSVAVDASISA
    "E2":  (33, 40),   # FSTQYELI
    "E3":  (44, 55),   # VRCVSSITFKAY
    "E4":  (59, 63),   # IYVAA
    "E5":  (67, 73),   # HLVSEVL
    "E6":  (77, 85),   # FLSQAFIDT
    "E7":  (111, 117), # ILINNLL      (insert sub-domain, low confidence)
    "E8":  (121, 127), # IRLMSKN
    "E9":  (134, 140), # SFKLLMD
    "E10": (144, 149), # KSVLKN
    "E11": (183, 189), # DFFIELN
    "E12": (194, 200), # MNLSYYA
    "E13": (204, 212), # DEFVILGTV
    "E14": (216, 228), # LIGKLLFAHYLAA
}
HELICES = {
    "A1": (96, 105),   # QDNLRAALND
    "A2": (157, 180),  # KDRLEAGFQELHDCFRSVKGLVAR   long amphipathic helix
    "A3": (236, 247),  # ARKEVIDALVSL
}
# buried (core-facing) side of each amphipathic helix, from the helical wheel
HELIX_FACE = {
    "A2": [160, 163, 164, 167, 170, 171, 174, 177, 178],
    "A1": [99, 102, 103],
    "A3": [240, 241, 244, 245, 247],
}

# beta-hairpin registers: (strand_a, strand_b, primary i+j, alternative i+j)
HAIRPINS = [
    ("E2", "E3", 83, 84),
    ("E3", "E4", 113, 114),
    ("E4", "E5", 130, 131),
    ("E5", "E6", 150, 149),
    ("E7", "E8", 240, 238),
    ("E9", "E10", 284, 285),
    ("E11", "E12", 384, 383),
    ("E12", "E13", 404, 405),
    ("E13", "E14", 428, 427),
]
# confidence weight per hairpin (register chemistry + loop quality)
HP_W = {("E2","E3"):0.90, ("E3","E4"):0.80, ("E4","E5"):0.78, ("E5","E6"):0.88,
        ("E7","E8"):0.45, ("E9","E10"):0.60, ("E11","E12"):0.95,
        ("E12","E13"):0.85, ("E13","E14"):0.95}

KD = {'A':1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C':2.5,'Q':-3.5,'E':-3.5,'G':-0.4,
      'H':-3.2,'I':4.5,'L':3.8,'K':-3.9,'M':1.9,'F':2.8,'P':-1.6,'S':-0.8,
      'T':-0.7,'W':-0.9,'Y':-1.3,'V':4.2}
# propensity to actually make a side-chain contact (size of the side chain)
SIZE = {'G':0.02,'A':0.25,'S':0.30,'T':0.40,'C':0.60,'P':0.35,'V':0.75,
        'N':0.55,'D':0.60,'I':0.95,'L':1.00,'M':0.95,'E':0.80,'Q':0.80,
        'K':0.85,'R':0.95,'H':0.85,'F':1.00,'Y':1.00,'W':1.00}

def chem(i, j):
    """chemistry bonus for a cross-strand pair"""
    a, b = aa(i), aa(j)
    sc = 0.5 * (SIZE[a] + SIZE[b])
    hp = 0.5 * (KD[a] + KD[b]) / 4.5
    sc += 0.45 * max(hp, -0.2)
    if (a in 'DE' and b in 'KRH') or (b in 'DE' and a in 'KRH'):
        sc += 0.30                      # salt bridge
    if a in 'FWYLIMV' and b in 'FWYLIMV':
        sc += 0.25                      # hydrophobic pair
    if a in 'NQSTY' and b in 'NQSTY':
        sc += 0.10                      # cross-ladder polar pair
    return sc

ranked = []          # list of (pair, score) in rank order
seen = set()

def add(i, j, sc):
    if i > j:
        i, j = j, i
    if j - i < MINSEP or i < 1 or j > L:
        return
    if (i, j) in seen:
        return
    seen.add((i, j))
    ranked.append(((i, j), sc))

# ------------------------------------------------- 2. ladder pairs (top block)
ladder_primary, ladder_alt = [], []
for a, b, reg, alt in HAIRPINS:
    a0, a1 = STRANDS[a]
    b0, b1 = STRANDS[b]
    w = HP_W[(a, b)]
    for i in range(a0 - 1, a1 + 2):            # allow one residue of overhang
        j = reg - i
        if b0 - 1 <= j <= b1 + 1 and j - i >= MINSEP:
            # pairs deep in the hairpin (small separation) are the most certain
            dpen = 1.0 - 0.012 * (j - i)
            ladder_primary.append(((i, j), w * (chem(i, j) + 0.55) * dpen))
        j = alt - i
        if b0 - 1 <= j <= b1 + 1 and j - i >= MINSEP:
            ladder_alt.append(((i, j), 0.42 * w * (chem(i, j) + 0.55)))

ladder_primary.sort(key=lambda t: -t[1])
ladder_alt.sort(key=lambda t: -t[1])
for (i, j), sc in ladder_primary:
    add(i, j, sc)

# --------------------------------------- 3. tertiary packing (hand-built sets)
tert = []

def pack(pairs, w):
    for i, j in pairs:
        tert.append(((i, j), w * (chem(i, j) + 0.5)))

# long helix A2 lying on the beta-sheet of the C-terminal half.
# (a) running roughly antiparallel to E11/E12
pack([(178, 184), (177, 185), (174, 186), (174, 188), (171, 188),
      (171, 196), (167, 196), (167, 198), (164, 198), (164, 200),
      (160, 200), (163, 199)], 0.62)
# (b) running across the strands of the sheet
pack([(178, 186), (174, 196), (171, 206), (167, 208), (164, 220),
      (160, 222), (177, 188), (170, 198)], 0.46)
# putative disulfide / loop clamp
tert.append(((170, 190), 0.62))

# C-terminal helix A3 packing on E14 / E11 and on A2
pack([(240, 224), (241, 221), (244, 220), (241, 225), (244, 217),
      (247, 220), (240, 228), (244, 226), (245, 222), (241, 186),
      (244, 184), (240, 164), (244, 160), (237, 226)], 0.50)

# helix A1 packing on the N-terminal half sheet
pack([(99, 82), (103, 83), (99, 85), (102, 79), (103, 79), (99, 33),
      (103, 37), (102, 113), (99, 116), (103, 112)], 0.40)

# edge strand E1 pairing antiparallel with E6 (register i+j = 96)
pack([(13, 83), (15, 81), (17, 79), (19, 77), (11, 85), (13, 81),
      (19, 79), (15, 83)], 0.40)
# alternative: E1 against E2
pack([(13, 39), (15, 37), (17, 35), (19, 33), (13, 37)], 0.26)

# insert sub-domain E7-E10 packing on itself and on the N-terminal sheet
pack([(113, 138), (116, 137), (112, 139), (117, 135), (123, 138),
      (124, 137), (121, 139), (123, 146), (124, 147), (116, 146),
      (112, 147), (113, 147)], 0.33)
pack([(111, 83), (113, 85), (116, 82), (135, 123), (137, 121),
      (124, 99), (146, 112)], 0.25)

tert.sort(key=lambda t: -t[1])
for (i, j), sc in tert:
    add(i, j, sc)

# ---------------------------------------------- 4. alternative-register ladder
for (i, j), sc in ladder_alt:
    add(i, j, sc)

# ------------------------------- 5. pseudo-two-fold cross-half beta-sandwich
# the two alpha+beta halves are assumed to pack face to face; structurally
# equivalent positions are separated by about +138 residues.
FACE_X = [33, 35, 37, 39, 44, 46, 48, 50, 52, 54, 59, 61, 63,
          67, 69, 71, 73, 77, 79, 81, 83, 85]
FACE_P = [184, 186, 188, 194, 196, 198, 200, 204, 206, 208, 210, 212,
          216, 218, 220, 222, 224, 226, 228]
cross = []
for i in FACE_X:
    for j in FACE_P:
        d = (j - i) - 138.0
        w = 2.718 ** (-(d * d) / (2 * 14.0 * 14.0))
        cross.append(((i, j), 0.30 * w * (chem(i, j) + 0.3)))
cross.sort(key=lambda t: -t[1])
for (i, j), sc in cross[:120]:
    add(i, j, sc)

# ------------------------------------------------------- 6. generic filler
# burial estimate: strand/helix membership + hydrophobicity + core-face bonus
burial = {}
ss = {}
for name, (a, b) in STRANDS.items():
    for k in range(a, b + 1):
        ss[k] = 'E'
for name, (a, b) in HELICES.items():
    for k in range(a, b + 1):
        ss[k] = 'H'
core_face = set(FACE_X) | set(FACE_P)
for name, f in HELIX_FACE.items():
    core_face |= set(f)
for k in range(1, L + 1):
    b = 0.25 + 0.14 * KD[aa(k)] / 4.5 * 3
    if ss.get(k) == 'E':
        b += 0.25
    elif ss.get(k) == 'H':
        b += 0.15
    if k in core_face:
        b += 0.30
    if k < 10 or k > L - 2:
        b -= 0.25
    burial[k] = max(0.02, b) * (0.35 + 0.65 * SIZE[aa(k)])

filler = []
for i in range(1, L + 1):
    for j in range(i + MINSEP, L + 1):
        if (i, j) in seen:
            continue
        sep = j - i
        if sep < 12:
            pr = 0.45
        elif sep < 30:
            pr = 0.75
        elif sep < 90:
            pr = 1.00
        elif sep < 160:
            pr = 0.85
        else:
            pr = 0.55
        sc = burial[i] * burial[j] * pr
        if (aa(i) in 'DE' and aa(j) in 'KR') or (aa(j) in 'DE' and aa(i) in 'KR'):
            sc *= 1.15
        filler.append(((i, j), 0.22 * sc))
filler.sort(key=lambda t: -t[1])
for (i, j), sc in filler:
    if len(ranked) >= NPAIRS:
        break
    add(i, j, sc)

ranked = ranked[:NPAIRS]

# ----------------------------------------------------------------- 7. output
out = []
n = len(ranked)
for r, ((i, j), sc) in enumerate(ranked):
    score = round(1.0 - 0.95 * r / max(1, n - 1), 4)
    out.append("%d %d %.4f" % (i, j, score))

import os
d = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(d, "protein_116a9d_contacts.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")
print("wrote", len(out), "pairs")
print("\n".join(out[:25]))
