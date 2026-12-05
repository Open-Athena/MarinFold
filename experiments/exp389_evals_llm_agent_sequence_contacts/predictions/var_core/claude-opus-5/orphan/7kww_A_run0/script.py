#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_542cc3 (L = 62).

SEQ (1-based):
  1  NVSGVQGFLF HTDGKESYGY RAFINGVEIG IKDIETVQGF QQIIPSINIS HSDVEAIRKA MK  62

REASONING (sequence only; no databases, no structure tools)
-----------------------------------------------------------
1) Secondary structure from hydrophobic periodicity + turn signatures.
   The chain is beta-dominated: every segment alternates polar/apolar with
   period 2, and the segments are separated by classic tight-turn motifs.

   b1  2-6    (N V S G V Q)       weak, N-terminal edge strand
   b2  8-12   (F L F H T)
   loop 13-16 (D G K E)           3-residue loop, G14 -> 3:5 turn
   b3  17-24  (S Y G Y R A F I)
   turn 25-26 (N G)               canonical type-I' NG hairpin turn
   b4  27-35/37 (V E I G I K D I E T V)
   turn 38-39 (Q G)               2-residue hairpin turn
   b5  40-44  (F Q Q I I)
   turn 45-46 (P S)               2-residue hairpin turn
   b6  47-51  (I N I S H)
   a1  53-62  (D V E A I R K A M K)  amphipathic helix, face V54/I57/A60/M61

   The only helix is the C-terminal one; everything else is a meander of
   hairpins, so b2-b3-b4-b5-b6 must all lie in ONE sheet, in that order.

2) Registers fixed by the turns (antiparallel, i+j = const):
   b2:b3  i+j = 28   (12<->16; puts F8,F10 opposite Y20,Y18 -> aromatic core)
   b3:b4  i+j = 51   (24<->27, NG turn)
   b4:b5  i+j = 77   (37<->40, QG turn)
   b5:b6  i+j = 91   (44<->47, PS turn)

3) Two faces of the sheet (a residue and its direct cross-strand partner
   point to the SAME side):
   face X = F8 F10 T12 | Y18 Y20 A22 I24 | V27 I29 I31 D33 E35 | F40 Q42 I44
            | I47 I49 H51        -> 14 apolar: too big for a helix, so this
            is the barrel interior; the sheet curls and b2 comes back onto b6
            (row 10-18-33-44-47 closes with 10<->47).
   face Y = L9 H11 | F23 | I34 | I43        -> exactly a helix-sized patch,
            so a1 (V54/I57/A60/M61) packs there; the N-terminal segment
            (V2,V5) packs at the b6/b1 edge.

4) Contact rules applied when ranking:
   - Gly (4,7,14,19,26,30,39) never given a side-chain contact.
   - Ala/Ser/Thr demoted; F,Y,I,L,V,M,K,R,E,Q promoted.
   - |i-j| >= 6 enforced; same-strand pairs excluded.
   - Long-range pairs (helix->sheet, b2<->b6, cross-barrel) pushed up,
     since ~3/4 of true contacts are expected at |i-j| >= 24.

Scores below are heuristic confidence ranks, NOT probabilities.
"""

import os

SEQ = "NVSGVQGFLFHTDGKESYGYRAFINGVEIGIKDIETVQGFQQIIPSINISHSDVEAIRKAMK"
L = len(SEQ)
N_OUT = 118
OUTDIR = os.path.dirname(os.path.abspath(__file__))

GLY = {4, 7, 14, 19, 26, 30, 39}

# strands, for the same-strand sanity check
STRANDS = [(2, 6), (8, 12), (17, 24), (27, 37), (40, 44), (47, 51), (53, 62)]

# ---------------------------------------------------------------------------
# ranked model: (i, j, heuristic score, short justification)
# ---------------------------------------------------------------------------
RANKED = [
    # --- tier 1: cross-strand partners from turn-anchored registers, big side chains
    (34, 43, 0.92, "b4:b5 pair (i+j=77), I-I, helix-face core"),
    (10, 18, 0.90, "b2:b3 pair (i+j=28), F-Y aromatic core"),
    (20, 31, 0.89, "b3:b4 pair (i+j=51), Y-I core"),
    ( 8, 20, 0.88, "b2:b3 pair, F-Y aromatic core"),
    (33, 44, 0.85, "b4:b5 pair, D-I"),
    (42, 49, 0.84, "b5:b6 pair, Q-I"),
    (18, 33, 0.82, "b3:b4 pair, Y-D"),
    (40, 51, 0.80, "b5:b6 pair, F-H"),
    (22, 29, 0.78, "b3:b4 pair, A-I"),
    (35, 42, 0.76, "b4:b5 pair, E-Q"),
    (17, 34, 0.74, "b3:b4 pair, S-I"),
    (18, 31, 0.73, "b3/b4 same-face diagonal, Y-I"),
    # --- tier 2: barrel closure + cross-barrel interior + first helix contacts
    (10, 44, 0.72, "cross-barrel face X, F-I"),
    (18, 44, 0.71, "cross-barrel face X (row 10-18-33-44-47), Y-I"),
    (10, 47, 0.70, "b2:b6 barrel closure (10<->47), F-I"),
    ( 8, 31, 0.69, "cross-barrel face X, F-I"),
    (23, 57, 0.68, "helix I57 on face-Y patch F23"),
    (11, 54, 0.67, "helix V54 near H11 (helix starts above b6/b2)"),
    (11, 17, 0.65, "b2:b3 pair, H-S"),
    ( 9, 20, 0.64, "b2:b3 alternate register / same-face diagonal, L-Y"),
    (20, 33, 0.63, "b3/b4 diagonal, Y-D"),
    (34, 41, 0.62, "b4/b5 diagonal face Y, I-Q"),
    (36, 43, 0.61, "b4/b5 diagonal face Y, T-I"),
    (35, 44, 0.60, "b4/b5 diagonal, E-I"),
    (34, 61, 0.59, "helix M61 on face-Y patch I34"),
    ( 9, 54, 0.58, "helix V54 / L9 face Y"),
    (12, 49, 0.57, "b2:b6 closure, T-I"),
    (41, 50, 0.56, "b5:b6 pair, Q-S"),
    ( 2, 49, 0.555, "N-term segment onto b6 edge, V-I"),
    (20, 29, 0.55, "b3/b4 diagonal, Y-I"),
    ( 8, 18, 0.545, "b2/b3 diagonal, F-Y"),
    (10, 20, 0.54, "b2/b3 diagonal, F-Y"),
    ( 9, 57, 0.535, "helix I57 / L9"),
    (21, 28, 0.53, "face-Y cross-strand salt bridge R21-E28"),
    ( 5, 47, 0.525, "N-term V5 onto b6 I47"),
    (22, 31, 0.52, "b3/b4 diagonal, A-I"),
    (23, 58, 0.515, "helix R58 near F23"),
    (40, 49, 0.51, "b5/b6 diagonal, F-I"),
    (33, 42, 0.505, "b4/b5 diagonal, D-Q"),
    (31, 44, 0.50, "cross/diagonal face X, I-I"),
    (11, 18, 0.495, "b2:b3 alternate register, H-Y"),
    ( 2, 51, 0.49, "N-term onto b6, V-H"),
    ( 5, 49, 0.485, "N-term V5 / I49"),
    (11, 57, 0.48, "helix I57 / H11"),
    (23, 60, 0.475, "helix A60 / F23"),
    (23, 32, 0.47, "b3/b4 face-Y diagonal, F-K (cation-pi)"),
    (12, 47, 0.465, "b2:b6 closure, T-I"),
    (10, 49, 0.46, "b2:b6 closure diagonal, F-I"),
    (42, 51, 0.455, "b5/b6 diagonal, Q-H"),
    (23, 61, 0.45, "helix M61 / F23"),
    (43, 54, 0.445, "helix V54 / I43 (alternative helix direction)"),
    (31, 42, 0.44, "cross-barrel face X, I-Q"),
    (20, 42, 0.435, "cross-barrel face X, Y-Q"),
    (34, 58, 0.43, "helix R58 / I34"),
    (11, 48, 0.425, "b2:b6 closure face Y, H-N"),
    (32, 45, 0.42, "b4:b5 pair, K-P"),
    (41, 48, 0.415, "b5/b6 diagonal, Q-N"),
    (18, 35, 0.41, "b3/b4 diagonal, Y-E"),
    (10, 33, 0.405, "cross-barrel, F-D"),
    (34, 60, 0.40, "helix A60 / I34"),
    (43, 50, 0.395, "b5/b6 diagonal, I-S"),
    # --- tier 3: lower-confidence padding (edges, alternate registers, helix fringe)
    ( 8, 47, 0.39, "b2:b6 closure, shifted register"),
    ( 2, 47, 0.385, "N-term / b6"),
    ( 6, 47, 0.38, "N-term / b6"),
    ( 9, 48, 0.375, "b2:b6 closure, L-N"),
    (34, 54, 0.37, "helix V54 / I34"),
    (11, 61, 0.365, "helix M61 / H11"),
    (18, 47, 0.36, "cross-barrel, Y-I"),
    (16, 35, 0.355, "sheet end, E-E (H-bonded edge)"),
    (12, 18, 0.35, "b2/b3 diagonal"),
    ( 9, 60, 0.345, "helix A60 / L9"),
    (31, 47, 0.34, "cross-barrel face X, I-I"),
    (29, 47, 0.335, "cross-barrel face X, I-I"),
    ( 2, 10, 0.33, "N-term folds back on b2, V-F"),
    ( 5, 51, 0.325, "N-term / b6 top"),
    ( 2, 12, 0.32, "N-term / b2"),
    (43, 57, 0.315, "helix I57 / I43"),
    (23, 56, 0.31, "helix A56 / F23"),
    (24, 40, 0.305, "cross-barrel face X, I-F"),
    (20, 44, 0.30, "cross-barrel face X, Y-I"),
    (12, 42, 0.295, "cross-barrel, T-Q"),
    (16, 32, 0.29, "surface salt bridge E16-K32"),
    (13, 59, 0.285, "loop-helix salt bridge D13-K59"),
    ( 5, 61, 0.28, "N-term / helix C-term"),
    ( 2, 61, 0.275, "N-term / helix C-term"),
    (32, 43, 0.27, "b4/b5 face Y, K-I"),
    (21, 32, 0.265, "b3/b4 face Y, R-K (unlikely, both +)"),
    (17, 32, 0.26, "b3/b4 face Y, S-K"),
    (29, 44, 0.255, "cross-barrel face X"),
    (48, 57, 0.25, "helix / b6 face Y"),
    (43, 61, 0.245, "helix M61 / I43"),
    (34, 62, 0.24, "helix K62 / I34"),
    (43, 53, 0.235, "helix N-cap near I43"),
    (11, 56, 0.23, "helix A56 / H11"),
    (34, 56, 0.225, "helix A56 / I34"),
    (11, 60, 0.22, "helix A60 / H11"),
    ( 9, 58, 0.215, "helix R58 / L9"),
    (47, 54, 0.21, "helix start over b6"),
    ( 9, 62, 0.205, "helix K62 / L9"),
    (11, 55, 0.20, "helix E55 / H11"),
    ( 3, 49, 0.195, "N-term alternate register"),
    ( 6, 49, 0.19, "N-term alternate register"),
    ( 5, 44, 0.185, "N-term near b5 end"),
    ( 2, 44, 0.18, "N-term near b5 end"),
    ( 1, 47, 0.175, "chain terminus near b6"),
    (12, 44, 0.17, "cross-barrel face X"),
    ( 8, 49, 0.165, "b2:b6 closure alternate register"),
    ( 9, 47, 0.16, "b2:b6 closure alternate register"),
    (16, 31, 0.155, "sheet end"),
    (22, 33, 0.15, "b3/b4 diagonal, A-D"),
    (24, 31, 0.145, "b3/b4 diagonal, I-I"),
    ( 8, 33, 0.14, "cross-barrel, F-D"),
    (16, 33, 0.135, "sheet end, E-D"),
    (15, 59, 0.13, "loop/helix, K-K (weak)"),
    (17, 36, 0.125, "b3/b4 diagonal, S-T"),
    ( 9, 17, 0.12, "b2/b3 alternate register, L-S"),
    (11, 20, 0.115, "b2/b3 diagonal, H-Y"),
    ( 5, 54, 0.11, "N-term V5 / helix V54"),
]


def strand_of(r):
    for k, (a, b) in enumerate(STRANDS):
        if a <= r <= b:
            return k
    return None


def main():
    seen, out = set(), []
    for i, j, s, why in RANKED:
        i, j = min(i, j), max(i, j)
        assert j - i >= 6, f"short range {i} {j}"
        assert i not in GLY and j not in GLY, f"glycine pair {i} {j}"
        si, sj = strand_of(i), strand_of(j)
        assert not (si is not None and si == sj), f"same-element pair {i} {j}"
        if (i, j) in seen:
            continue
        seen.add((i, j))
        out.append((i, j, s))

    out = out[:N_OUT]
    assert len(out) == N_OUT, f"have {len(out)} pairs, need {N_OUT}"

    path = os.path.join(OUTDIR, "protein_542cc3_contacts.txt")
    with open(path, "w") as fh:
        for i, j, s in out:
            fh.write(f"{i} {j} {s:.3f}\n")

    lr = sum(1 for i, j, _ in out if j - i >= 24)
    print(f"wrote {len(out)} pairs to {path}")
    print(f"long-range (|i-j|>=24): {lr} ({lr/len(out):.0%})")


if __name__ == "__main__":
    main()
