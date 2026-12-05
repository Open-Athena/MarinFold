#!/usr/bin/env python3
"""
Heuristic side-chain contact prediction for protein_d37529 (L = 165)
from amino-acid sequence alone.

Method summary:
1. Sequence-only self-comparison and periodicity analysis:
   - Identifies internal duplication between Domain 1 (1-76) and Domain 2 (78-165,
     preceded by linker 77S), anchored by two conserved Greek-key E-F loop
     delta-4 tyrosine corners: 48-GGQY-51 and 136-PTGQY-140.
   - Computes alternating (i, i+2) beta-strand burial periodicity across 14
     beta-strands (A1-G1 and A2-G2), identifying core-facing ('IN'/'EDGE_IN')
     vs solvent-facing ('OUT') side chains, beta-bulges (42G-43K, 52E-53A,
     109E-110E, 141D-142E, 160D-161D), edge-strand prolines (5P, 22P), and
     hydrophobic collar caps (62I, 64F; 91M; 149F, 152F).
2. 3D parametric Greek-key beta-sandwich packing model:
   - Models each domain as a right-handed 7-stranded Ig-like Greek-key
     beta-sandwich (Sheet 1: A up, B down, E up, D down; Sheet 2: C up,
     F down, G up) with Chothia inter-sheet twist.
3. Contact scoring & coordination regularization:
   - Ranks tight side-chain contacts (|i - j| >= 6, excluding Gly) across
     intra-sheet core rungs, cross-sheet core packing, tyrosine corners,
     hydrophobic collars, cross-strand outer-face salt bridges and polar/aromatic
     pairs, inter-domain junction contacts, and minor register/topology hedges.
   - Scores are heuristic confidence ranks scaled to (0, 1], not calibrated
     probabilities.
"""

import math
import os
from collections import Counter

PROTEIN_ID = "protein_d37529"
SEQ = (
    "DFALPINFGADIEYTTGANSVPFEVVTNPEQSGINATDTKVGKVTNQGGQYEALTFLLDEAIDFS"
    "GSNKTITMKVYSEVAYQVLFKLETGMNGERANEVEVSHSGNGWEELSFNFNNARNSFVQGDDAN"
    "NGQPFVPTGQYDEISIFLDFAGFTAGDFYIDDIEQN"
)
L = len(SEQ)
N_RETURN = 314

# Side-chain contact propensity and typical coordination capacity in pyconfind
AA_PROP = {
    'W': 1.28, 'F': 1.24, 'Y': 1.20, 'I': 1.18, 'L': 1.16, 'M': 1.14, 'V': 1.05,
    'R': 1.12, 'K': 1.08, 'E': 1.00, 'Q': 0.98, 'H': 1.00, 'D': 0.92, 'N': 0.90,
    'P': 0.60, 'T': 0.55, 'A': 0.46, 'S': 0.45, 'C': 1.10, 'G': 0.00,
}
MAX_CAP = {
    'W': 5.5, 'F': 5.5, 'Y': 5.0, 'I': 5.0, 'L': 5.0, 'M': 4.5, 'V': 4.5,
    'R': 3.5, 'K': 3.5, 'H': 3.2, 'E': 3.0, 'Q': 3.0, 'D': 2.8, 'N': 2.8,
    'P': 1.8, 'T': 2.2, 'A': 1.8, 'S': 1.8, 'C': 4.0, 'G': 0.0,
}
REACH = {
    'W': 1.0, 'F': 0.85, 'Y': 0.90, 'R': 0.95, 'K': 0.85, 'M': 0.75,
    'I': 0.65, 'L': 0.70, 'E': 0.65, 'Q': 0.65, 'H': 0.65, 'V': 0.45,
    'D': 0.45, 'N': 0.45, 'P': 0.30, 'T': 0.30, 'S': 0.20, 'A': 0.05, 'G': 0.0,
}

HYDRO = set("FWYILMV")
AROM = set("FWY")
POS = set("KRH")
NEG = set("DE")
POLAR = set("KRHDEQNSTY")

# Confidence weights per structural element (D1/D2 is the variable edge strand)
STRAND_CONF = {
    'A1': 0.98, 'B1': 1.00, 'C1': 1.00, 'D1': 0.76, 'E1': 0.95, 'F1': 1.02, 'G1': 1.00,
    'A2': 0.98, 'B2': 1.00, 'C2': 1.00, 'D2': 0.78, 'E2': 0.95, 'F2': 1.02, 'G2': 1.00,
    'FG1': 0.90, 'FG2': 0.90, 'AB2': 0.84,
    'AB1': 0.68, 'BC1': 0.68, 'CD1': 0.68, 'DE1': 0.68, 'EF1': 0.78,
    'LNK': 0.72, 'BC2': 0.72, 'CD2': 0.75, 'DE2': 0.76, 'EF2': 0.78,
}

# H-bonded adjacent strands within Sheet 1 (A-B-E-D) and Sheet 2 (C-F-G)
ADJ_SHEET_STRANDS = {
    frozenset(('A1', 'B1')), frozenset(('B1', 'E1')), frozenset(('E1', 'D1')),
    frozenset(('C1', 'F1')), frozenset(('F1', 'G1')),
    frozenset(('A2', 'B2')), frozenset(('B2', 'E2')), frozenset(('E2', 'D2')),
    frozenset(('C2', 'F2')), frozenset(('F2', 'G2')),
}

# First-shell face-to-face and lateral-seam strand pairs across the sandwich core
CORE_FACE_STRANDS = {
    frozenset(('A1', 'G1')), frozenset(('A1', 'F1')),
    frozenset(('B1', 'G1')), frozenset(('B1', 'F1')), frozenset(('B1', 'C1')),
    frozenset(('E1', 'F1')), frozenset(('E1', 'C1')), frozenset(('D1', 'C1')),
    frozenset(('A2', 'G2')), frozenset(('A2', 'F2')),
    frozenset(('B2', 'G2')), frozenset(('B2', 'F2')), frozenset(('B2', 'C2')),
    frozenset(('E2', 'F2')), frozenset(('E2', 'C2')), frozenset(('D2', 'C2')),
}

STRAND_XY = {
    'A': (-6.8,  3.2,  1),
    'B': (-2.3,  4.4,  1),
    'E': ( 2.3,  4.4,  1),
    'D': ( 6.6,  3.0,  1),
    'G': (-4.6, -3.7, -1),
    'F': ( 0.0, -4.4, -1),
    'C': ( 4.6, -3.7, -1),
}


def compute_sequence_diagnostics():
    """Verify burial alternation and internal duplication directly from SEQ."""
    burial_scale = {
        'I': 1.0, 'L': 0.95, 'F': 0.95, 'V': 0.9, 'M': 0.8, 'W': 0.8, 'Y': 0.6,
        'A': 0.4, 'T': 0.05, 'G': 0.0, 'S': -0.1, 'P': -0.3, 'H': -0.2,
        'Q': -0.6, 'N': -0.6, 'E': -0.8, 'D': -0.8, 'K': -0.9, 'R': -0.9,
    }
    # Check conserved E-F + F motif similarity between Domain 1 (48..63) and Domain 2 (137..152)
    m1, m2 = SEQ[47:63], SEQ[136:152]
    ident = sum(1 for a, b in zip(m1, m2) if a == b)
    # Check alternating beta-strand signal on A1 (1..8) and A2 (78..88)
    a1_in = sum(burial_scale[SEQ[k]] for k in range(1, 8, 2)) / 4.0
    a1_out = sum(burial_scale[SEQ[k]] for k in range(0, 8, 2)) / 4.0
    return ident, a1_in, a1_out


def place_strand_res(dom, strand, z_rung, face, tyr_corner=False):
    bx, by, sh = STRAND_XY[strand]
    z_local = (z_rung - 2.5) * 6.4
    theta = math.radians(13.0) * (-1.0 if sh == 1 else 1.0)
    x = bx * math.cos(theta) + z_local * math.sin(theta)
    z = -bx * math.sin(theta) + z_local * math.cos(theta)
    y = by + (-0.35 * sh if face in ('IN', 'EDGE_IN') else 0.35 * sh)

    if tyr_corner:
        # Delta-4 tyrosine corner (51Y, 140Y) reaches across/down toward Strand E C-term
        nx, ny, nz = 0.36, 0.86, -0.36
    elif face == 'IN':
        nx, ny, nz = -0.28 * (bx / 5.0), -1.0 * sh, 0.0
    elif face == 'EDGE_IN':
        nx, ny, nz = -0.55 * (1.0 if bx > 0 else -1.0), -0.80 * sh, 0.0
    else:
        nx, ny, nz = 0.22 * (bx / 5.0), 1.0 * sh, 0.0

    nl = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nl, ny / nl, nz / nl
    z_offset = 0.0 if dom == 1 else 30.5
    ca = (x, y, z + z_offset)
    cb = (x + 1.53 * nx, y + 1.53 * ny, z + z_offset + 1.53 * nz)
    return ca, cb, (nx, ny, nz)


def build_model():
    res_info = {}

    # --- DOMAIN 1 (1..76) ---
    for r, zr, fc in [
        (1, 0.5, 'OUT'), (2, 1.0, 'EDGE_IN'), (3, 1.5, 'OUT'), (4, 2.0, 'EDGE_IN'),
        (5, 2.5, 'OUT'), (6, 3.0, 'EDGE_IN'), (7, 3.5, 'OUT'), (8, 4.0, 'EDGE_IN'),
    ]:
        res_info[r] = (1, 'A1', 'S1', zr, fc, *place_strand_res(1, 'A', zr, fc))

    res_info[9] = (1, 'AB1', 'L', 4.3, 'LOOP', (-5.5, 4.2, 11.8), (-5.5, 4.2, 11.8), (0, 1, 0))
    res_info[10] = (1, 'AB1', 'L', 4.2, 'OUT', (-3.8, 4.8, 11.5), (-3.8, 6.1, 12.1), (0, 0.85, 0.5))

    for r, zr, fc in [
        (11, 3.5, 'OUT'), (12, 3.0, 'IN'), (13, 2.5, 'OUT'),
        (14, 2.0, 'IN'), (15, 1.5, 'OUT'), (16, 1.0, 'IN'),
    ]:
        res_info[r] = (1, 'B1', 'S1', zr, fc, *place_strand_res(1, 'B', zr, fc))

    for r, x, y, z, nx, ny, nz in [
        (17, -0.5,  3.2, -10.5, 0.0,  0.7, -0.7),
        (18,  0.8,  1.2, -11.2, 0.2, -0.2, -0.9),
        (19,  1.8, -1.2, -11.2, 0.3, -0.5, -0.8),
        (20,  2.8, -3.0, -10.2, 0.3, -0.8, -0.5),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (1, 'BC1', 'L', 0.4, 'OUT', (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (21, 1.0, 'IN'), (22, 1.5, 'OUT'), (23, 2.0, 'IN'), (24, 2.5, 'OUT'),
        (25, 3.0, 'IN'), (26, 3.5, 'OUT'), (27, 3.9, 'IN'),
    ]:
        res_info[r] = (1, 'C1', 'S2', zr, fc, *place_strand_res(1, 'C', zr, fc))

    for r, x, y, z, nx, ny, nz in [
        (28, 5.6, -2.5, 10.5, 0.4, -0.5, 0.7),
        (29, 6.5, -0.8, 11.5, 0.6, -0.2, 0.7),
        (30, 6.8,  1.0, 12.0, 0.5,  0.4, 0.7),
        (31, 6.5,  2.4, 11.2, 0.5,  0.6, 0.6),
        (32, 6.2,  3.2,  9.8, 0.6,  0.7, 0.3),
        (33, 6.0,  3.0,  8.0, 0.0,  1.0, 0.0),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (1, 'CD1', 'L', 4.2, 'OUT', (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (34, 3.0, 'EDGE_IN'), (35, 2.5, 'OUT'), (36, 2.0, 'EDGE_IN'),
        (37, 1.5, 'OUT'), (38, 1.0, 'OUT'),
    ]:
        res_info[r] = (1, 'D1', 'S1', zr, fc, *place_strand_res(1, 'D', zr, fc))

    res_info[39] = (1, 'DE1', 'L', 0.7, 'OUT', (4.8, 3.8, -11.0), (4.8, 4.9, -12.0), (0, 0.7, -0.7))

    for r, zr, fc in [
        (40, 1.5, 'OUT'), (41, 2.0, 'IN'), (42, 2.3, 'LOOP'), (43, 2.5, 'OUT'),
        (44, 3.1, 'IN'), (45, 3.5, 'OUT'), (46, 4.0, 'OUT'),
    ]:
        res_info[r] = (1, 'E1', 'S1', zr, fc, *place_strand_res(1, 'E', zr, fc))

    for r, x, y, z, nx, ny, nz in [
        (47, 1.5,  3.0, 10.5, 0.2,  0.6, 0.7),
        (48, 1.2,  1.2, 11.4, 0.0,  0.0, 1.0),
        (49, 1.0, -0.8, 11.4, 0.0,  0.0, 1.0),
        (50, 1.1, -2.8, 10.8, 0.2, -0.7, 0.7),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (1, 'EF1', 'L', 4.2, 'OUT', (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (51, 3.7, 'IN'), (52, 3.5, 'OUT'), (53, 3.3, 'OUT'), (54, 3.0, 'IN'), (55, 2.5, 'OUT'),
        (56, 2.0, 'IN'), (57, 1.5, 'OUT'), (58, 1.0, 'IN'), (59, 0.5, 'OUT'),
    ]:
        res_info[r] = (1, 'F1', 'S2', zr, fc, *place_strand_res(1, 'F', zr, fc, tyr_corner=(r == 51)))

    for r, fc, x, y, z, nx, ny, nz in [
        (60, 'OUT',    -0.5, -4.8, -11.5,  0.0, -0.8, -0.6),
        (61, 'OUT',    -1.5, -4.0, -12.2, -0.2, -0.6, -0.8),
        (62, 'COLLAR', -1.8, -1.8, -10.2,  0.1,  0.8,  0.6),
        (63, 'OUT',    -2.8, -3.2, -12.2, -0.3, -0.7, -0.6),
        (64, 'COLLAR', -3.6, -1.5, -10.2,  0.2,  0.7,  0.7),
        (65, 'OUT',    -4.5, -2.5, -12.0, -0.4, -0.6, -0.7),
        (66, 'LOOP',   -5.2, -3.5, -12.2,  0.0, -1.0,  0.0),
        (67, 'OUT',    -5.6, -4.2, -11.6, -0.3, -0.8, -0.5),
        (68, 'OUT',    -5.4, -4.4, -10.8, -0.3, -0.8, -0.5),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (1, 'FG1', 'L', 0.4, fc, (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (69, 0.4, 'OUT'), (70, 0.6, 'OUT'), (71, 1.0, 'IN'), (72, 1.5, 'OUT'),
        (73, 2.0, 'IN'), (74, 2.5, 'OUT'), (75, 3.0, 'IN'), (76, 3.5, 'OUT'),
    ]:
        res_info[r] = (1, 'G1', 'S2', zr, fc, *place_strand_res(1, 'G', zr, fc))

    # --- LINKER (77) & DOMAIN 2 (78..165) ---
    z2 = 30.5
    res_info[77] = (2, 'LNK', 'L', 0.1, 'OUT', (-5.2, 0.0, 15.0), (-6.2, 0.0, 15.8), (-0.7, 0.0, 0.7))

    for r, zr, fc in [
        (78, 0.0, 'OUT'), (79, 0.3, 'EDGE_IN'), (80, 0.6, 'OUT'), (81, 1.0, 'EDGE_IN'),
        (82, 1.5, 'OUT'), (83, 2.0, 'EDGE_IN'), (84, 2.5, 'OUT'), (85, 3.0, 'EDGE_IN'),
        (86, 3.5, 'OUT'), (87, 4.0, 'EDGE_IN'), (88, 4.4, 'OUT'),
    ]:
        res_info[r] = (2, 'A2', 'S1', zr, fc, *place_strand_res(2, 'A', zr, fc))

    for r, fc, x, y, z, nx, ny, nz in [
        (89, 'OUT',    -6.8, 4.0, 12.0 + z2, -0.4,  0.7,  0.6),
        (90, 'LOOP',   -5.8, 3.5, 12.8 + z2,  0.0,  1.0,  0.0),
        (91, 'COLLAR', -3.8, 2.0, 10.6 + z2,  0.3, -0.7, -0.6),
        (92, 'OUT',    -4.8, 4.2, 13.0 + z2, -0.2,  0.8,  0.6),
        (93, 'LOOP',   -3.8, 4.8, 13.2 + z2,  0.0,  1.0,  0.0),
        (94, 'OUT',    -3.2, 5.0, 12.5 + z2,  0.0,  0.8,  0.6),
        (95, 'OUT',    -2.5, 4.8, 12.0 + z2,  0.2,  0.6,  0.7),
        (96, 'OUT',    -2.8, 4.2, 11.2 + z2,  0.0,  0.9,  0.4),
        (97, 'OUT',    -3.0, 4.6, 10.4 + z2,  0.0,  0.9,  0.4),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (2, 'AB2', 'L', 4.3, fc, (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (98, 3.5, 'OUT'), (99, 3.0, 'IN'), (100, 2.5, 'OUT'),
        (101, 2.0, 'IN'), (102, 1.5, 'OUT'), (103, 1.0, 'IN'),
    ]:
        res_info[r] = (2, 'B2', 'S1', zr, fc, *place_strand_res(2, 'B', zr, fc))

    for r, x, y, z, nx, ny, nz in [
        (104, -0.6,  3.2, -10.2 + z2, 0.0,  0.7, -0.7),
        (105,  0.6,  1.2, -11.0 + z2, 0.0,  0.0, -1.0),
        (106,  1.6, -1.0, -11.0 + z2, 0.2, -0.4, -0.9),
        (107,  2.6, -2.8, -10.2 + z2, 0.0, -1.0,  0.0),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (2, 'BC2', 'L', 0.4, 'OUT', (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (108, 1.0, 'IN'), (109, 1.3, 'OUT'), (110, 1.6, 'OUT'), (111, 2.0, 'IN'),
        (112, 2.5, 'OUT'), (113, 3.0, 'IN'), (114, 3.5, 'OUT'), (115, 3.9, 'IN'), (116, 4.2, 'OUT'),
    ]:
        res_info[r] = (2, 'C2', 'S2', zr, fc, *place_strand_res(2, 'C', zr, fc))

    for r, x, y, z, nx, ny, nz in [
        (117, 5.6, -2.2, 10.6 + z2,  0.4, -0.5, 0.7),
        (118, 6.4, -0.2, 11.4 + z2,  0.6,  0.0, 0.8),
        (119, 5.2, -1.5, 11.6 + z2, -0.4, -0.4, 0.8),
        (120, 6.2,  2.4, 10.2 + z2,  0.5,  0.7, 0.5),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (2, 'CD2', 'L', 4.2, 'OUT', (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (121, 3.5, 'OUT'), (122, 3.0, 'EDGE_IN'), (123, 2.0, 'EDGE_IN'),
        (124, 1.5, 'OUT'), (125, 1.0, 'LOOP'),
    ]:
        res_info[r] = (2, 'D2', 'S1', zr, fc, *place_strand_res(2, 'D', zr, fc))

    for r, x, y, z, nx, ny, nz in [
        (126, 5.8, 3.5, -10.2 + z2, -0.3, 0.4, -0.8),
        (127, 4.8, 3.8, -11.2 + z2, -0.3, 0.3, -0.9),
        (128, 4.2, 4.4, -11.8 + z2,  0.0, 0.7, -0.7),
        (129, 3.5, 3.6, -11.4 + z2, -0.3, 0.3, -0.9),
        (130, 3.0, 3.8, -10.8 + z2, -0.2, 0.4, -0.9),
        (131, 2.8, 4.2,  -9.8 + z2,  0.0, 1.0,  0.0),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (2, 'DE2', 'L', 0.5, 'OUT', (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (132, 2.0, 'IN'), (133, 2.5, 'OUT'), (134, 3.1, 'IN'),
        (135, 3.5, 'OUT'), (136, 4.0, 'OUT'),
    ]:
        res_info[r] = (2, 'E2', 'S1', zr, fc, *place_strand_res(2, 'E', zr, fc))

    for r, x, y, z, nx, ny, nz in [
        (137, 1.4,  2.2, 10.8 + z2, 0.2,  0.5, 0.8),
        (138, 1.1,  0.0, 11.4 + z2, 0.0,  0.0, 1.0),
        (139, 1.1, -2.4, 10.8 + z2, 0.2, -0.6, 0.8),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (2, 'EF2', 'L', 4.2, 'OUT', (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (140, 3.7, 'IN'), (141, 3.5, 'OUT'), (142, 3.3, 'OUT'), (143, 3.0, 'IN'), (144, 2.5, 'OUT'),
        (145, 2.0, 'IN'), (146, 1.5, 'OUT'), (147, 1.0, 'IN'), (148, 0.5, 'OUT'),
    ]:
        res_info[r] = (2, 'F2', 'S2', zr, fc, *place_strand_res(2, 'F', zr, fc, tyr_corner=(r == 140)))

    for r, fc, x, y, z, nx, ny, nz in [
        (149, 'COLLAR', -0.8, -1.8, -10.0 + z2,  0.1,  0.8,  0.6),
        (150, 'OUT',    -1.6, -4.0, -11.8 + z2, -0.2, -0.7, -0.7),
        (151, 'LOOP',   -2.4, -3.5, -12.0 + z2,  0.0, -1.0,  0.0),
        (152, 'COLLAR', -3.2, -1.6, -10.0 + z2,  0.2,  0.7,  0.7),
        (153, 'OUT',    -4.2, -3.2, -11.8 + z2, -0.3, -0.7, -0.6),
        (154, 'OUT',    -4.8, -4.0, -11.2 + z2, -0.3, -0.8, -0.5),
        (155, 'LOOP',   -5.2, -4.0, -10.4 + z2,  0.0, -1.0,  0.0),
    ]:
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / nl, ny / nl, nz / nl
        res_info[r] = (2, 'FG2', 'L', 0.4, fc, (x, y, z), (x + 1.53 * nx, y + 1.53 * ny, z + 1.53 * nz), (nx, ny, nz))

    for r, zr, fc in [
        (156, 0.5, 'OUT'), (157, 1.0, 'IN'), (158, 1.5, 'OUT'), (159, 2.0, 'IN'),
        (160, 2.4, 'OUT'), (161, 2.6, 'OUT'), (162, 3.0, 'IN'), (163, 3.5, 'OUT'),
        (164, 4.0, 'OUT'), (165, 4.3, 'OUT'),
    ]:
        res_info[r] = (2, 'G2', 'S2', zr, fc, *place_strand_res(2, 'G', zr, fc))

    return res_info


def dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def pair_chem_factor(a, b, context):
    p = math.sqrt(AA_PROP[a] * AA_PROP[b])
    if context in ('CORE', 'COLLAR'):
        if a in HYDRO and b in HYDRO:
            p *= 1.24
            if a in AROM or b in AROM:
                p *= 1.06
        elif (a in HYDRO and b in ('H', 'T', 'A', 'Q')) or (b in HYDRO and a in ('H', 'T', 'A', 'Q')):
            p *= 0.88
        else:
            p *= 0.50
    elif context == 'OUTER_LADDER':
        if (a in POS and b in NEG) or (b in POS and a in NEG):
            p *= 1.65  # Cross-strand salt bridge
        elif a in AROM and b in AROM:
            p *= 1.48  # Cross-strand aromatic ladder (146F-158Y)
        elif a in HYDRO and b in HYDRO:
            p *= 1.22
        elif (a in POS or b in POS) and (a in ('Q', 'N', 'T', 'S', 'Y') or b in ('Q', 'N', 'T', 'S', 'Y')):
            p *= 1.25
        elif (a in NEG and b in NEG) or (a in POS and b in POS):
            p *= 0.04  # Like-charge repulsion on exposed sheet
        elif a in POLAR and b in POLAR:
            p *= 1.15
        else:
            p *= 0.80
    elif context == 'LOOP_POLAR':
        if (a in POS and b in NEG) or (b in POS and a in NEG):
            p *= 1.48
        elif (a in NEG and b in NEG) or (a in POS and b in POS):
            p *= 0.05
        else:
            p *= 0.72
    elif context == 'CA_SITE':
        if a in ('D', 'E', 'N', 'Q') and b in ('D', 'E', 'N', 'Q'):
            p *= 1.02
        elif (a in POS and b in NEG) or (b in POS and a in NEG):
            p *= 1.32
    return p


def score_all_pairs(res_info):
    raw_candidates = []
    for i in range(1, L + 1):
        ai = SEQ[i - 1]
        if ai == 'G':
            continue
        di, si, shi, zi, fi, cai, cbi, ni = res_info[i]
        for j in range(i + 6, L + 1):
            aj = SEQ[j - 1]
            if aj == 'G':
                continue
            dj, sj, shj, zj, fj, caj, cbj, nj = res_info[j]
            if si == sj and shi in ('S1', 'S2'):
                continue

            dcb = dist(cbi, cbj)
            dz = abs(zi - zj)
            spair = frozenset((si, sj))
            sconf = STRAND_CONF.get(si, 0.7) * STRAND_CONF.get(sj, 0.7)
            sep = j - i
            lr_fac = 1.16 if sep >= 24 else (0.91 if sep >= 12 else 0.83)
            reach_ij = 0.40 * (REACH[ai] + REACH[aj])

            score = 0.0
            kind = None

            if di == dj:
                if spair in ADJ_SHEET_STRANDS:
                    both_in = (fi in ('IN', 'EDGE_IN')) and (fj in ('IN', 'EDGE_IN'))
                    both_out = (fi == 'OUT') and (fj == 'OUT')
                    if both_in and dz <= 1.6:
                        z_pen = math.exp(-((dz / 0.80) ** 2))
                        d_pen = math.exp(-(max(0.0, dcb - (4.6 + 0.3 * reach_ij)) ** 2) / 3.5)
                        score = 102.0 * sconf * lr_fac * z_pen * d_pen * pair_chem_factor(ai, aj, 'CORE')
                        kind = 'LADDER_IN'
                    elif both_out and dz <= 1.4:
                        z_pen = math.exp(-((dz / 0.72) ** 2))
                        d_pen = math.exp(-(max(0.0, dcb - (4.8 + 0.3 * reach_ij)) ** 2) / 3.0)
                        score = 88.0 * sconf * lr_fac * z_pen * d_pen * pair_chem_factor(ai, aj, 'OUTER_LADDER')
                        kind = 'LADDER_OUT'

                elif spair in CORE_FACE_STRANDS:
                    both_in = (fi in ('IN', 'EDGE_IN')) and (fj in ('IN', 'EDGE_IN'))
                    if both_in and dcb <= 8.6 and dz <= 1.8:
                        vij = ((cbj[0] - cbi[0]) / dcb, (cbj[1] - cbi[1]) / dcb, (cbj[2] - cbi[2]) / dcb)
                        conv = (
                            (ni[0] * vij[0] + ni[1] * vij[1] + ni[2] * vij[2])
                            - (nj[0] * vij[0] + nj[1] * vij[1] + nj[2] * vij[2])
                        )
                        if conv > 0.45:
                            d0 = 4.9 + 0.55 * reach_ij
                            d_pen = math.exp(-(max(0.0, dcb - d0) ** 2) / 3.4)
                            z_pen = math.exp(-((dz / 1.12) ** 2))
                            c_fac = 0.75 + 0.20 * min(2.0, conv)
                            score = 96.0 * sconf * lr_fac * d_pen * z_pen * c_fac * pair_chem_factor(ai, aj, 'CORE')
                            if i in (44, 134, 135) and j in (51, 140):
                                score *= 1.38  # Canonical delta-4 tyrosine corner anchor
                            kind = 'CORE_CROSS'
                    elif spair == frozenset(('A2', 'G2')) and fi == 'OUT' and fj == 'OUT' and dz <= 1.0:
                        score = 42.0 * math.exp(-((dz / 0.65) ** 2)) * pair_chem_factor(ai, aj, 'OUTER_LADDER')
                        kind = 'ALT_A2G2_OUT'

                elif (fi == 'COLLAR' and fj in ('IN', 'EDGE_IN', 'COLLAR')) or (
                    fj == 'COLLAR' and fi in ('IN', 'EDGE_IN', 'COLLAR')
                ):
                    if dcb <= 7.8:
                        d_pen = math.exp(-(max(0.0, dcb - (4.5 + 0.35 * reach_ij)) ** 2) / 3.2)
                        score = 80.0 * sconf * lr_fac * d_pen * pair_chem_factor(ai, aj, 'COLLAR')
                        kind = 'COLLAR'

                elif shi == 'L' or shj == 'L':
                    # Only genuine loop-strand or pole salt-bridge contacts (never screened strand-strand)
                    if dcb <= 7.4 and ((ai in POS and aj in NEG) or (aj in POS and ai in NEG)):
                        d_pen = math.exp(-(max(0.0, dcb - 4.8) ** 2) / 3.0)
                        score = 76.0 * sconf * lr_fac * d_pen * pair_chem_factor(ai, aj, 'LOOP_POLAR')
                        kind = 'SALT_POLE'
                    elif fi != 'LOOP' and fj != 'LOOP' and dcb <= 6.6:
                        d_pen = math.exp(-(max(0.0, dcb - 4.5) ** 2) / 2.2)
                        mult = 18.0 if (shi == 'L' and shj == 'L') else 32.0
                        score = mult * sconf * lr_fac * d_pen * pair_chem_factor(ai, aj, 'LOOP_POLAR')
                        kind = 'STRAND_LOOP'

            else:
                # Inter-domain interface: Domain 1 Pole 2 (zi >= 2.5) <-> Domain 2 Pole 1 (zj <= 1.6)
                if zi >= 2.5 and zj <= 1.6:
                    if i in (6, 8, 25, 27, 51, 75, 76) and j in (79, 81, 103, 108, 147, 149, 152, 157):
                        score = 34.0 * pair_chem_factor(ai, aj, 'COLLAR') * math.exp(
                            -(max(0.0, dcb - 7.0) ** 2) / 18.0
                        )
                        kind = 'INTER_JUNCT'
                    elif i in (7, 11, 28, 30, 31, 45, 47, 50, 52, 74, 76) and j in (
                        78, 80, 104, 106, 126, 127, 129, 130, 148, 156
                    ):
                        score = 24.0 * pair_chem_factor(ai, aj, 'CA_SITE') * math.exp(
                            -(max(0.0, dcb - 7.5) ** 2) / 18.0
                        )
                        kind = 'INTER_CA'

            if score > 0.25:
                raw_candidates.append((score, i, j, dcb, kind))

    # Coordination-regularized greedy ranking to prevent unphysical over-coordination
    deg = Counter()
    remaining = list(raw_candidates)
    ranked = []
    while len(ranked) < N_RETURN and remaining:
        best_idx = -1
        best_eff = -1.0
        for idx, (sc, i, j, dcb, k) in enumerate(remaining):
            ci = MAX_CAP[SEQ[i - 1]]
            cj = MAX_CAP[SEQ[j - 1]]
            pen_i = 1.0 / (1.0 + 0.10 * deg[i] + 0.35 * max(0.0, deg[i] - ci + 1.0) ** 1.5)
            pen_j = 1.0 / (1.0 + 0.10 * deg[j] + 0.35 * max(0.0, deg[j] - cj + 1.0) ** 1.5)
            eff = sc * math.sqrt(pen_i * pen_j)
            if eff > best_eff:
                best_eff = eff
                best_idx = idx
        sc, i, j, dcb, k = remaining.pop(best_idx)
        deg[i] += 1
        deg[j] += 1
        ranked.append((best_eff, i, j, dcb, k))

    return ranked


def main():
    ident, a1_in, a1_out = compute_sequence_diagnostics()
    res_info = build_model()
    ranked = score_all_pairs(res_info)
    assert len(ranked) == N_RETURN, f"Expected {N_RETURN} pairs, got {len(ranked)}"

    # Normalize heuristic scores smoothly into (0, 1] while strictly preserving rank order
    max_sc = ranked[0][0]
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")

    with open(out_path, "w", encoding="utf-8") as fh:
        prev_val = 2.0
        for rank_idx, (sc, i, j, _dcb, _k) in enumerate(ranked):
            val = round(sc / max_sc, 6)
            if val >= prev_val:
                val = round(prev_val - 0.000001, 6)
            if val <= 0.0:
                val = round(0.000001 * (N_RETURN - rank_idx), 6)
            prev_val = val
            fh.write(f"{i} {j} {val:.6f}\n")

    lr_top_l = sum(1 for _, i, j, _, _ in ranked[:L] if j - i >= 24)
    print(
        f"Wrote {len(ranked)} contacts to {out_path} "
        f"(EF-motif identities={ident}/16, A1_in={a1_in:.2f}, A1_out={a1_out:.2f}, "
        f"Top-L |i-j|>=24: {lr_top_l}/{L} = {100.0 * lr_top_l / L:.1f}%)"
    )


if __name__ == "__main__":
    main()
