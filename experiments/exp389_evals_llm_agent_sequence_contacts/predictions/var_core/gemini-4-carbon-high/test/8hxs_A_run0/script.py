#!/usr/bin/env python3
"""
Heuristic side-chain contact prediction for protein_b7fb7f (L = 100, N = 190)
from sequence alone.

Approach:
1. Identify secondary-structure segments and alternating inward/outward burial
   phases from sequence periodicity and canonical V-set Immunoglobulin (IgV)
   hallmarks (C15-C80 disulfide, W25FRQ in strand C, PEFLVYI in strand C',
   KYS in strand D, KVTLTVK in strand E, DFRKEDSGKYYC in EF-loop/strand F,
   and ALTFGKPQDYYVEE in strand G with the G91-K92-P93 beta-bulge).
2. Assemble a clash-free, continuous 3D two-sheet IgV beta-sandwich backbone
   and side-chain vector model (back sheet B-E-D; front sheet A'-G-F-C-C'
   with ~16 deg right-handed Chothia-Janin inter-sheet crossing angle).
3. Rank all eligible residue pairs (1 <= i < j <= 100, j - i >= 6, non-Gly)
   by heuristic contact confidence combining C-beta / distal heavy-atom
   proximity, side-chain vector alignment, side-chain size/reach, and
   physicochemical pairing (disulfide, buried hydrophobic core, conserved
   buried salt bridges R27-D74 / K53-D74, and cross-strand polar/aromatic
   pairs on the solvent-exposed beta-sheet faces).

Note: Output scores are heuristic ranking scores, not calibrated probabilities.
"""

import math
from pathlib import Path

PROTEIN_ID = "protein_b7fb7f"
SEQ = (
    "QSTRVEEGSKVAISCSLMADEGVHWFRQGKKPNPEFLVYISGIGSQNPAA"
    "KDKYSADKSSQKVTLTVKDFRKEDSGKYYCLMVKNRALTFGKPQDYYVEE"
)
L = len(SEQ)
N_PAIRS = 190

# Physical side-chain extension past C-beta (Angstroms) along rotamer axis
SC_EXT = {
    "G": 0.00, "A": 0.00,
    "S": 0.95, "P": 0.95, "T": 1.05, "C": 1.15, "V": 1.15,
    "D": 1.65, "N": 1.65, "I": 1.80, "L": 1.85,
    "H": 2.25, "M": 2.35, "E": 2.40, "Q": 2.45,
    "F": 2.80, "K": 2.85,
    "Y": 3.20, "R": 3.30,
    "W": 3.55,
}

# Relative side-chain contact propensity (reflecting heavy-atom count & reach)
SC_PROP = {
    "G": 0.00, "A": 0.42, "S": 0.54, "T": 0.68, "P": 0.62,
    "C": 1.08, "D": 1.04, "N": 0.98, "H": 1.12,
    "V": 1.16, "E": 1.18, "Q": 1.18, "K": 1.20,
    "I": 1.32, "L": 1.34, "M": 1.34,
    "R": 1.44, "F": 1.46, "Y": 1.48, "W": 1.68,
}

HYDROPHOBIC = set("VILMFYWC")
ALIPHATIC_STRICT = set("AVILMC")
NONPOLAR_STRICT = set("AVILMFWC")
AROMATIC = set("FWY")
POS_STRONG = set("KR")
NEG = set("DE")
CHARGED = POS_STRONG | NEG
POLAR = set("STNQHDEKRY")


def rot_xz(x: float, z: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    return (
        x * math.cos(rad) + z * math.sin(rad),
        -x * math.sin(rad) + z * math.cos(rad),
    )


def dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def build_igv_model() -> dict[int, dict]:
    coords: dict[int, dict] = {}

    def add_strand(
        i: int,
        s_idx: float,
        z_step: float,
        sheet: str,
        face: str,
        region: str,
        conf: float = 1.0,
        rot_bias: tuple[float, float] = (0.0, 0.0),
        cyl_shift: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        aa = SEQ[i - 1]
        xl = (s_idx - 0.40) * 4.60
        zl = z_step * 3.34
        ang = -8.0 if sheet == "BACK" else +8.0
        xg, zg = rot_xz(xl, zl, ang)
        xg += cyl_shift[0]

        norm_x = max(-0.92, min(0.92, xg / 9.5))
        y_mag = 3.95 * math.sqrt(max(0.24, 1.0 - 0.50 * (norm_x ** 2)))
        nx_in = -0.32 * norm_x

        if sheet == "BACK":
            ca_y = -y_mag + (0.48 if face == "IN" else -0.48) + cyl_shift[1]
            dy = +1.42 if face == "IN" else -1.42
            dx_norm = nx_in if face == "IN" else -nx_in
        else:
            ca_y = +y_mag - (0.48 if face == "IN" else -0.48) + cyl_shift[1]
            dy = -1.42 if face == "IN" else +1.42
            dx_norm = nx_in if face == "IN" else -nx_in

        tx, tz = rot_bias
        vx, vy, vz = dx_norm + tx, dy, tz
        norm = math.sqrt(vx * vx + vy * vy + vz * vz)
        ux, uy, uz = vx / norm, vy / norm, vz / norm
        cb_len = 0.0 if aa == "G" else 1.53
        cb = (xg + ux * cb_len, ca_y + uy * cb_len, zg + uz * cb_len)
        ext = SC_EXT[aa]
        tip = (
            cb[0] + ux * (0.74 * ext),
            cb[1] + uy * (0.74 * ext),
            cb[2] + uz * (0.74 * ext),
        )
        coords[i] = {
            "ca": (xg, ca_y, zg),
            "cb": cb,
            "tip": tip,
            "u": (ux, uy, uz),
            "sheet": sheet,
            "face": face,
            "region": region,
            "s_idx": s_idx,
            "z_step": z_step,
            "conf": conf,
        }

    def add_loop(
        i: int,
        ca: tuple[float, float, float],
        vec: tuple[float, float, float],
        sheet: str,
        face: str,
        region: str,
        conf: float = 0.72,
    ) -> None:
        aa = SEQ[i - 1]
        vx, vy, vz = vec
        norm = math.sqrt(vx * vx + vy * vy + vz * vz)
        ux, uy, uz = vx / norm, vy / norm, vz / norm
        cb_len = 0.0 if aa == "G" else 1.53
        cb = (ca[0] + ux * cb_len, ca[1] + uy * cb_len, ca[2] + uz * cb_len)
        ext = SC_EXT[aa]
        tip = (
            cb[0] + ux * (0.74 * ext),
            cb[1] + uy * (0.74 * ext),
            cb[2] + uz * (0.74 * ext),
        )
        coords[i] = {
            "ca": ca,
            "cb": cb,
            "tip": tip,
            "u": (ux, uy, uz),
            "sheet": sheet,
            "face": face,
            "region": region,
            "s_idx": None,
            "z_step": None,
            "conf": conf,
        }

    # 1. Strand A' (1..6): parallel to Strand G2 on front-sheet edge
    add_strand(1, -1.72,  0.0, "FRONT", "OUT", "A'", conf=0.88, rot_bias=(+0.40, 0.0), cyl_shift=(+0.7, -1.2))
    add_strand(2, -1.72, -1.0, "FRONT", "OUT", "A'", conf=0.86, cyl_shift=(+0.7, -1.2))
    add_strand(3, -1.66, -2.0, "FRONT", "IN",  "A'", conf=0.90, rot_bias=(+0.55, 0.0), cyl_shift=(+0.7, -1.2))
    add_strand(4, -1.72, -3.0, "FRONT", "OUT", "A'", conf=0.94, rot_bias=(+0.35, 0.0), cyl_shift=(+0.7, -1.2))
    add_strand(5, -1.64, -4.0, "FRONT", "IN",  "A'", conf=0.96, rot_bias=(+0.85, +0.15), cyl_shift=(+0.8, -1.2))
    add_strand(6, -1.72, -5.0, "FRONT", "OUT", "A'", conf=0.84, cyl_shift=(+0.7, -1.2))

    # A'-B cross-sheet bottom arch (7..9)
    add_loop(7, (-9.2, -0.2, -17.6), (-0.5, +0.3, -0.8), "LOOP", "OUT", "AB_loop", conf=0.68)
    add_loop(8, (-6.4, -2.4, -19.2), (-0.2, -0.4, -0.9), "LOOP", "OUT", "AB_loop", conf=0.68)
    add_loop(9, (-3.4, -4.2, -18.4), (+0.1, -0.7, -0.7), "LOOP", "OUT", "AB_loop", conf=0.70)

    # 2. Strand B (10..17): back sheet, antiparallel to E
    add_strand(10, -0.25, -4.8, "BACK", "OUT", "B", conf=0.88)
    add_strand(11, -0.25, -3.8, "BACK", "IN",  "B", conf=0.98, rot_bias=(-0.25, 0.0))
    add_strand(12, -0.25, -2.9, "BACK", "OUT", "B", conf=0.90)
    add_strand(13, -0.25, -2.0, "BACK", "IN",  "B", conf=1.00)
    add_strand(14, -0.25, -1.0, "BACK", "OUT", "B", conf=0.90)
    add_strand(15, -0.04,  0.0, "BACK", "IN",  "B", conf=1.00, rot_bias=(+0.28, 0.0))
    add_strand(16, -0.25, +1.0, "BACK", "OUT", "B", conf=0.90)
    add_strand(17, -0.25, +2.0, "BACK", "IN",  "B", conf=0.99, rot_bias=(+0.20, 0.0))

    # BC arch / CDR1-equivalent loop (18..22)
    add_loop(18, (-3.2, -2.2,  +9.6), (+0.3, +0.2, +0.6), "LOOP", "IN",  "BC_loop", conf=0.78)
    add_loop(19, (-1.4, -2.6, +12.6), (-0.2, -0.6, +0.8), "LOOP", "OUT", "BC_loop", conf=0.68)
    add_loop(20, (+1.2, -0.6, +13.8), (+0.2, -0.2, +0.9), "LOOP", "OUT", "BC_loop", conf=0.72)
    add_loop(21, (+3.6, +1.6, +12.8), (-0.2, +0.3, +0.9), "LOOP", "OUT", "BC_loop", conf=0.74)
    add_loop(22, (+4.6, +3.4,  +9.6), (+0.3, +0.6, +0.7), "LOOP", "OUT", "BC_loop", conf=0.68)

    # 3. Strand C (23..28): front sheet, antiparallel between F and C'
    add_strand(23, +1.16, +2.0, "FRONT", "IN",  "C", conf=0.98, rot_bias=(-0.35, 0.0))
    add_strand(24, +1.16, +1.0, "FRONT", "OUT", "C", conf=0.95)
    add_strand(25, +1.14,  0.0, "FRONT", "IN",  "C", conf=1.00, rot_bias=(-0.90, -0.18))
    add_strand(26, +1.16, -1.0, "FRONT", "OUT", "C", conf=0.99)
    add_strand(27, +1.16, -2.0, "FRONT", "IN",  "C", conf=0.99, rot_bias=(-0.25, -0.65))
    add_strand(28, +1.16, -3.0, "FRONT", "OUT", "C", conf=0.95)

    # CC' bottom hairpin loop (29..34)
    add_loop(29, (+1.8, +5.2, -13.8), (-0.2, +0.6, -0.8), "LOOP", "OUT", "CCp_loop", conf=0.68)
    add_loop(30, (+3.2, +4.2, -16.8), (-0.2, -0.3, -0.9), "LOOP", "OUT", "CCp_loop", conf=0.72)
    add_loop(31, (+6.2, +5.2, -18.2), (+0.2, +0.5, -0.8), "LOOP", "OUT", "CCp_loop", conf=0.70)
    add_loop(32, (+8.8, +5.6, -16.4), (+0.5, +0.5, -0.6), "LOOP", "OUT", "CCp_loop", conf=0.70)
    add_loop(33, (+9.8, +5.4, -13.2), (+0.5, +0.7, -0.4), "LOOP", "OUT", "CCp_loop", conf=0.70)
    add_loop(34, (+9.0, +4.8, -10.2), (+0.6, +0.5, -0.3), "LOOP", "OUT", "CCp_loop", conf=0.72)

    # 4. Strand C' (35..41): front-sheet outer strand
    add_strand(35, +2.12, -3.0, "FRONT", "OUT", "Cp", conf=0.93, rot_bias=(-0.35, 0.0))
    add_strand(36, +2.06, -2.0, "FRONT", "IN",  "Cp", conf=0.96, rot_bias=(-0.55, -0.1))
    add_strand(37, +2.12, -1.0, "FRONT", "OUT", "Cp", conf=0.96, rot_bias=(-0.20, 0.0))
    add_strand(38, +2.06,  0.0, "FRONT", "IN",  "Cp", conf=0.99, rot_bias=(-0.55, -0.15))
    add_strand(39, +2.12, +1.0, "FRONT", "OUT", "Cp", conf=0.95)
    add_strand(40, +2.06, +2.0, "FRONT", "IN",  "Cp", conf=0.96, rot_bias=(-0.55, 0.0))
    add_strand(41, +2.12, +3.0, "FRONT", "OUT", "Cp", conf=0.85)

    # C'C'' turn, short C'' segment, and CD linker (42..53)
    add_loop(42, (+11.4, +3.0, +10.4), (+0.6, +0.4, +0.7), "LOOP",  "OUT", "CpCpp",   conf=0.68)
    add_loop(43, (+12.6, +1.2,  +7.4), (-0.85,-0.35,-0.2), "FRONT", "IN",  "Cpp",     conf=0.80)
    add_loop(44, (+13.6, +2.4,  +4.2), (+0.8, +0.5,  0.0), "LOOP",  "OUT", "Cpp",     conf=0.68)
    add_loop(45, (+13.6, +3.2,  +0.8), (+0.7, +0.6,  0.0), "LOOP",  "OUT", "Cpp",     conf=0.70)
    add_loop(46, (+12.4, +3.8,  -2.2), (-0.5, +0.7, +0.4), "FRONT", "OUT", "Cpp",     conf=0.78)
    add_loop(47, (+13.2, +2.0,  -5.2), (+0.8, +0.5,  0.0), "LOOP",  "OUT", "CD_loop", conf=0.68)
    add_loop(48, (+12.6, +0.2,  -8.2), (+0.8, +0.2, -0.3), "LOOP",  "OUT", "CD_loop", conf=0.68)
    add_loop(49, (+11.4, -1.6, -10.8), (+0.6, -0.3, -0.4), "LOOP",  "OUT", "CD_loop", conf=0.68)
    add_loop(50, (+10.4, -2.8, -13.6), (-0.5, +0.2, -0.3), "LOOP",  "IN",  "CD_loop", conf=0.70)
    add_loop(51, (+9.2,  -5.2, -15.6), (+0.4, -0.7, -0.5), "LOOP",  "OUT", "CD_loop", conf=0.72)
    add_loop(52, (+7.6,  -5.6, -12.6), (-0.4, -0.6, -0.5), "BACK",  "OUT", "CD_loop", conf=0.80)
    add_loop(53, (+6.8,  -2.6, -10.0), (-0.85,+0.30,-0.45),"LOOP",  "IN",  "D_base",  conf=0.94)

    # 5. Strand D (54..57): back-sheet outer strand, antiparallel to E
    add_strand(54, +1.65, -2.2, "BACK", "IN",  "D", conf=0.99, rot_bias=(-0.35, +0.15))
    add_strand(55, +1.65, -1.2, "BACK", "OUT", "D", conf=0.88)
    add_strand(56, +1.65, -0.2, "BACK", "IN",  "D", conf=0.90, rot_bias=(-0.35, 0.0))
    add_strand(57, +1.65, +0.8, "BACK", "OUT", "D", conf=0.88)

    # DE hairpin loop (58..61)
    add_loop(58, (+6.2, -5.0,  +6.6), (+0.4, -0.8, +0.4), "LOOP", "OUT", "DE_loop", conf=0.70)
    add_loop(59, (+5.2, -5.8,  +9.6), (+0.2, -0.8, +0.5), "LOOP", "OUT", "DE_loop", conf=0.68)
    add_loop(60, (+2.2, -6.0, +10.4), ( 0.0, -0.8, +0.6), "LOOP", "OUT", "DE_loop", conf=0.68)
    add_loop(61, (+0.4, -5.2,  +8.2), (-0.2, -0.7, +0.6), "LOOP", "OUT", "DE_loop", conf=0.70)

    # 6. Strand E (62..68): central back-sheet strand between B and D
    add_strand(62, +0.70, +1.5, "BACK", "OUT", "E", conf=0.90, rot_bias=(0.0, +0.3))
    add_strand(63, +0.70, +0.5, "BACK", "IN",  "E", conf=0.99)
    add_strand(64, +0.70, -0.5, "BACK", "OUT", "E", conf=0.90)
    add_strand(65, +0.70, -1.5, "BACK", "IN",  "E", conf=1.00)
    add_strand(66, +0.70, -2.5, "BACK", "OUT", "E", conf=0.90)
    add_strand(67, +0.70, -3.5, "BACK", "IN",  "E", conf=0.98)
    add_strand(68, +0.70, -4.5, "BACK", "OUT", "E", conf=0.88, rot_bias=(+0.4, 0.0))

    # EF loop & conserved 3_10 turn (69..75: DFRKEDS)
    add_loop(69, (+2.8, -4.4, -17.6), (-0.4, -0.6, -0.5), "BACK", "OUT", "EF_loop", conf=0.80)
    add_loop(70, (+0.6, -1.0, -16.2), (-0.45,+0.45,+0.77),"LOOP", "IN",  "EF_loop", conf=0.94)
    add_loop(71, (+0.2, -1.4, -19.8), (-0.2, -0.6, -0.8), "LOOP", "OUT", "EF_loop", conf=0.72)
    add_loop(72, (+3.6, -1.4, -20.2), (+0.3, -0.5, -0.8), "LOOP", "OUT", "EF_loop", conf=0.70)
    add_loop(73, (+5.0, -0.8, -16.8), (+0.5, -0.1, -0.5), "LOOP", "OUT", "EF_loop", conf=0.78)
    add_loop(74, (+3.0, -0.2, -13.4), (+0.20,+0.35,+0.91),"LOOP", "IN",  "EF_loop", conf=0.98)
    add_loop(75, (-0.6, +2.2, -14.5), (-0.1, +0.7, -0.7), "LOOP", "OUT", "EF_loop", conf=0.72)

    # 7. Strand F (76..83): central front-sheet strand between G and C
    add_strand(76, +0.25, -4.0, "FRONT", "OUT", "F", conf=0.88)
    add_strand(77, +0.25, -3.0, "FRONT", "OUT", "F", conf=0.96)
    add_strand(78, +0.25, -2.0, "FRONT", "IN",  "F", conf=1.00, rot_bias=(0.0, -0.55))
    add_strand(79, +0.25, -1.0, "FRONT", "OUT", "F", conf=0.98)
    add_strand(80, +0.10,  0.0, "FRONT", "IN",  "F", conf=1.00, rot_bias=(-0.2, 0.0))
    add_strand(81, +0.25, +1.0, "FRONT", "OUT", "F", conf=0.96)
    add_strand(82, +0.25, +2.0, "FRONT", "IN",  "F", conf=0.98)
    add_strand(83, +0.25, +3.0, "FRONT", "OUT", "F", conf=0.88)

    # FG hairpin / CDR3-equivalent turn (84..86: KNR)
    add_loop(84, (+1.2, +5.2, +13.4), (+0.2, +0.4, +0.8), "LOOP", "OUT", "FG_loop", conf=0.74)
    add_loop(85, (-0.8, +6.2, +16.2), ( 0.0, +0.6, +0.8), "LOOP", "OUT", "FG_loop", conf=0.70)
    add_loop(86, (-3.6, +5.8, +16.2), (+0.5, -0.3, +0.7), "LOOP", "OUT", "FG_loop", conf=0.74)

    # 8. Strand G1 (87..90), G-bulge (91..93: GKP), Strand G2 (94..100)
    add_strand(87, -0.70, +4.0, "FRONT", "OUT", "G1", conf=0.86)
    add_strand(88, -0.64, +3.0, "FRONT", "IN",  "G1", conf=0.95, rot_bias=(+0.35, -0.20))
    add_strand(89, -0.70, +2.0, "FRONT", "OUT", "G1", conf=0.88)
    add_strand(90, -0.64, +1.2, "FRONT", "IN",  "G1", conf=0.99, rot_bias=(+0.50, -0.20))

    add_loop(91, (-6.8, +5.4, +3.8), (-0.5, +0.8, 0.0), "LOOP", "OUT", "G_bulge", conf=0.68)
    add_loop(92, (-8.8, +6.6, +2.0), (-0.5, +0.8, 0.0), "LOOP", "OUT", "G_bulge", conf=0.70)
    add_loop(93, (-8.4, +6.2, -0.6), (-0.5, +0.8, 0.0), "LOOP", "OUT", "G_bulge", conf=0.70)

    add_strand(94, -0.74,  0.0, "FRONT", "OUT", "G2", conf=0.90, rot_bias=(-0.35, 0.0))
    add_strand(95, -0.70, -1.0, "FRONT", "OUT", "G2", conf=0.94)
    add_strand(96, -0.64, -2.0, "FRONT", "IN",  "G2", conf=0.99, rot_bias=(+0.40, 0.0))
    add_strand(97, -0.70, -3.0, "FRONT", "OUT", "G2", conf=0.96)
    add_strand(98, -0.64, -4.0, "FRONT", "IN",  "G2", conf=0.98, rot_bias=(+0.40, +0.20))
    add_strand(99, -0.70, -5.0, "FRONT", "OUT", "G2", conf=0.86)
    add_loop(100,(-6.8, +4.4, -19.0),(-0.2, -0.5, -0.8),"LOOP", "OUT", "G2_tail", conf=0.70)

    # Sanity-check model integrity (continuous chain & clash-free CA trace)
    assert len(coords) == L
    for i in range(1, L):
        d_bond = dist(coords[i]["ca"], coords[i + 1]["ca"])
        assert 2.5 <= d_bond <= 4.6, f"Bad CA-CA step {i}-{i+1}: {d_bond:.2f}"
    for i in range(1, L + 1):
        for j in range(i + 2, L + 1):
            d_nb = dist(coords[i]["ca"], coords[j]["ca"])
            assert d_nb >= 3.65, f"CA steric clash {i}-{j}: {d_nb:.2f}"

    return coords


def rank_contacts(coords: dict[int, dict]) -> list[tuple[int, int, float]]:
    scored: list[tuple[float, int, int]] = []

    for i in range(1, L + 1):
        aa_i = SEQ[i - 1]
        if aa_i == "G":
            continue
        ci = coords[i]

        for j in range(i + 6, L + 1):
            aa_j = SEQ[j - 1]
            if aa_j == "G":
                continue
            cj = coords[j]

            # Opposite faces of the same beta-sheet point 180 deg apart
            if ci["sheet"] == cj["sheet"] and ci["sheet"] in ("BACK", "FRONT"):
                if ci["face"] != cj["face"]:
                    continue

            # Solvent-facing residues on one sheet do not cross the sandwich core
            if {ci["sheet"], cj["sheet"]} == {"BACK", "FRONT"}:
                if ci["face"] != "IN" or cj["face"] != "IN":
                    continue

            # Like-charge electrostatic repulsion
            if (aa_i in POS_STRONG and aa_j in POS_STRONG) or (aa_i in NEG and aa_j in NEG):
                continue

            # Lower polar cavity anchors D74 and K53 pair with polar/charged/aromatic partners
            if (i == 74 and aa_j in NONPOLAR_STRICT) or (j == 74 and aa_i in NONPOLAR_STRICT):
                continue
            if (i == 53 and aa_j in NONPOLAR_STRICT) or (j == 53 and aa_i in NONPOLAR_STRICT):
                continue

            # Residues >=6 apart along the same beta-strand are ~20 A apart
            if (
                ci["sheet"] == cj["sheet"]
                and ci["s_idx"] is not None
                and cj["s_idx"] is not None
                and abs(ci["s_idx"] - cj["s_idx"]) < 0.25
            ):
                continue

            d_ca = dist(ci["ca"], cj["ca"])
            d_cb = dist(ci["cb"], cj["cb"])
            d_tip = dist(ci["tip"], cj["tip"])

            if d_cb > 9.4 and d_tip > 7.5:
                continue

            dx = cj["ca"][0] - ci["ca"][0]
            dy = cj["ca"][1] - ci["ca"][1]
            dz = cj["ca"][2] - ci["ca"][2]
            dca = max(d_ca, 1e-6)
            proj_i = (ci["u"][0] * dx + ci["u"][1] * dy + ci["u"][2] * dz) / dca
            proj_j = -(cj["u"][0] * dx + cj["u"][1] * dy + cj["u"][2] * dz) / dca

            is_adj_ladder = (
                ci["sheet"] == cj["sheet"]
                and ci["s_idx"] is not None
                and cj["s_idx"] is not None
                and abs(abs(ci["s_idx"] - cj["s_idx"]) - 0.98) < 0.35
                and abs(ci["z_step"] - cj["z_step"]) < 0.85
            )

            if is_adj_ladder:
                flex_reach = 0.34 * (SC_EXT[aa_i] + SC_EXT[aa_j])
                d_tip_eff = max(2.40, min(d_tip, d_cb - flex_reach))
                orient = 0.36
            else:
                d_tip_eff = max(2.40, d_tip)
                if proj_i > 0.20 and proj_j > 0.20:
                    orient = 0.30 * (proj_i + proj_j)
                elif proj_i < -0.25 or proj_j < -0.25:
                    orient = -0.55
                else:
                    orient = 0.0

            d_cb_c = max(3.95, d_cb)
            d_eff = 0.45 * d_cb_c + 0.55 * d_tip_eff
            geom = math.exp(-((d_eff - 3.15) / 2.50) ** 2) + 0.22 * orient
            if geom <= 0.003:
                continue

            size_w = math.sqrt(SC_PROP[aa_i] * SC_PROP[aa_j])

            chem = 1.0
            if aa_i == "C" and aa_j == "C":
                chem = 2.50  # Canonical IgV disulfide bond
            elif (aa_i in POS_STRONG and aa_j in NEG) or (aa_i in NEG and aa_j in POS_STRONG):
                chem = 1.44  # Salt bridge
            elif (aa_i in POS_STRONG and aa_j in AROMATIC) or (aa_i in AROMATIC and aa_j in POS_STRONG):
                chem = 1.25  # Cation-pi interaction
            elif aa_i in HYDROPHOBIC and aa_j in HYDROPHOBIC:
                chem = 1.36 if (ci["face"] == "IN" and cj["face"] == "IN") else 1.20
            elif (aa_i in CHARGED and aa_j in ALIPHATIC_STRICT) or (aa_j in CHARGED and aa_i in ALIPHATIC_STRICT):
                chem = 0.78  # Desolvation penalty for bare charged-aliphatic contact
            elif aa_i in POLAR and aa_j in POLAR and is_adj_ladder:
                chem = 1.18  # Cross-strand polar hydrogen-bonding pair

            raw_score = geom * size_w * chem * (ci["conf"] * cj["conf"])
            scored.append((raw_score, i, j))

    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    assert len(scored) >= N_PAIRS, f"Expected >= {N_PAIRS} pairs, got {len(scored)}"

    top = scored[:N_PAIRS]
    max_sc = top[0][0]
    results: list[tuple[int, int, float]] = []
    for idx, (raw_sc, i, j) in enumerate(top):
        # Heuristic rank score scaled to (0, 1] with strict monotonic ordering
        norm_sc = (raw_sc / max_sc) - idx * 1e-6
        results.append((i, j, norm_sc))

    return results


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / f"{PROTEIN_ID}_contacts.txt"

    coords = build_igv_model()
    ranked = rank_contacts(coords)

    lines = [f"{i} {j} {sc:.4f}" for i, j, sc in ranked]
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} contacts to {out_file}")


if __name__ == "__main__":
    main()
