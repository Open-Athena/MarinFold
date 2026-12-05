#!/usr/bin/env python3
"""
Side-chain contact prediction for protein_2afe93 from sequence alone.

Structural model:
  Single-domain 7-strand Rossmann-like alpha/beta/alpha sandwich
  Strand order (left -> right): b3(+) - b2(+) - b1(+) - b4(+) - b5(+) - b6(+) - b7(-)
  (1-based native sequence starts at M4; 1-3 SNA is an N-terminal cleavage tag).

Secondary structure elements:
  b1 :  11-15  YVAFA             (interior parallel, Back: V12,F14; Front: Y11,A13,A15)
  a1 :  18-31  DIKFYRLMEAWKAN    (Back -Z crossover helix, b1 -> b2; buried F21,L24,M25,W28)
  b2 :  34-39  IDFNFF            (interior parallel, Back: I34,F36,F38; Front: D35,N37,F39)
  a2a:  40-47  DAHDLFIS          (short Back -Z cap helix after b2; buried A41,L44,F45,I46)
  a2b:  53-68  PETIKRNLRERMKNAK  (Back -Z crossover helix, b2 -> b3; buried I56,L60,M64,A67)
  b3 :  70-74  VVLLG             (left parallel, Back: V70,L72; Front: V71,L73)
  L3 :  75-85  SGNTKRKGSDG       (Gly-rich basic active-site crossover loop)
  a3 :  86-99  VSFLAHEIDLIVEF    (Front +Z switch crossover helix, b3 -> b4; polar S87,H91,D94,E98)
  b4 : 103-108 VVIANL            (interior parallel, Front: V104,A106,L108; Back: V103,I105,N107)
  L4 : 109-128 DGDRTVDKNFIPKPLLDSEH (Front +Z active-site DGD + short helix 112-119 + PKP + LL123-124)
  b5 : 129-135 YTVSVSF           (parallel, Front: Y129,V131,V133,F135; Back solvent: T130,S132,S134)
  a5 : 137-145 PKIIKYALD         (Front +Z crossover helix, b5 -> b6; buried I139,I140,A143,L144)
  b6 : 147-153 YCVNYYS           (parallel, Front: Y147,V149,Y151; Back solvent: C148,N150,Y152)
  L6 : 154-159 SSNSGS            (tight beta-hairpin turn)
  b7 : 160-172 YLYPTSVYTKLGL     (antiparallel right-edge strand with P163 bulge/kink)
"""

import math
import os
import numpy as np

SEQ = (
    "SNAMSYRNKTYVAFASEDIKFYRLMEAWKANEKIDFNFFDAHDLFISRDTSKPETIKRNLRERMKNAKQVVLL"
    "GSGNTKRKGSDGVSFLAHEIDLIVEFNLPVVIANLDGDRTVDKNFIPKPLLDSEHYTVSVSFQPKIIKYALDN"
    "YCVNYYSSSNSGSYLYPTSVYTKLGL"
)
L = len(SEQ)
N_PAIRS = 327

# Side-chain contact propensity weights (Gly = 0; Ala/Ser/Thr small; large hydrophobic/aromatic/charged high)
SIZE_W = {
    "W": 1.32, "F": 1.28, "Y": 1.24, "I": 1.22, "L": 1.22, "M": 1.16, "V": 1.12,
    "R": 1.12, "K": 1.08, "E": 1.08, "Q": 1.06, "H": 1.08, "D": 1.02, "N": 1.00,
    "C": 1.04, "P": 0.78, "T": 0.80, "S": 0.68, "A": 0.68, "G": 0.00,
}

# Approximate effective side-chain length from Calpha to side-chain centroid (Angstroms)
SC_LEN = {
    "W": 3.8, "R": 3.8, "K": 3.6, "Y": 3.6, "F": 3.4, "M": 3.2, "Q": 3.1,
    "H": 3.1, "E": 3.0, "L": 2.7, "I": 2.6, "N": 2.6, "D": 2.5, "C": 2.3,
    "V": 2.2, "P": 2.0, "T": 2.0, "S": 1.9, "A": 1.5, "G": 0.0,
}

HYD = set("ILVFMWA")
ARO = set("FWY")
POS = set("KRH")
NEG = set("DE")
POL = set("STNQH")


def pair_chemistry_factor(a, b, same_ladder=False):
    """Heuristic physicochemical contact multiplier for side-chain pair (a, b)."""
    if a == "G" or b == "G":
        return 0.0
    base = 0.5 * (SIZE_W[a] + SIZE_W[b])
    if a in HYD | ARO | {"C"} and b in HYD | ARO | {"C"}:
        chem = 1.25
        if a in ARO and b in ARO:
            chem = 1.30
        elif a == "A" and b == "A":
            chem = 0.70
    elif (a in POS and b in NEG) or (a in NEG and b in POS):
        chem = 1.38
    elif (a in POS and b in POS) or (a in NEG and b in NEG):
        chem = 0.20
    elif (a in POL | POS | NEG) and (b in POL | POS | NEG):
        chem = 1.24 if same_ladder else 0.96
    elif (a in ARO and b in POS) or (b in ARO and a in POS):
        chem = 1.04
    elif (a in HYD | ARO and b in {"T", "Y", "H", "Q", "K", "R", "N"}) or (
        b in HYD | ARO and a in {"T", "Y", "H", "Q", "K", "R", "N"}
    ):
        chem = 0.80
    else:
        chem = 0.62
    return base * chem


def build_3d_model():
    """
    Build a coarse-grained 3D model (Calpha and side-chain centroid coordinates)
    for the 7-strand Rossmann-like alpha/beta/alpha sandwich:
      Strand order (left to right along +X): b3(+), b2(+), b1(+), b4(+), b5(+), b6(+), b7(-)
    """
    ca = {}
    sc = {}
    unit_sc = {}

    def sheet_transform(x_slot, y, z_local):
        dx = (x_slot - 3.0) * 4.75
        twist = math.radians(8.0 * (x_slot - 3.0))
        x = dx
        z = z_local + 0.12 * (x_slot - 3.0) ** 2
        yt = y * math.cos(twist) - z * math.sin(twist) * 0.20
        zt = z * math.cos(twist) + (y - 9.0) * math.sin(twist) * 0.30
        return np.array([x, yt, zt], dtype=float)

    def place_strand(res_list, x_slot, y_start, direction, first_z_sign):
        for idx, r in enumerate(res_list):
            y = y_start + direction * idx * 3.35
            z_sign = first_z_sign if (idx % 2 == 0) else -first_z_sign
            p_ca = sheet_transform(x_slot, y, 0.45 * z_sign)
            p_tip = sheet_transform(x_slot, y, (0.45 + SC_LEN[SEQ[r - 1]]) * z_sign)
            vec = p_tip - p_ca
            norm = np.linalg.norm(vec)
            u = vec / norm if norm > 1e-6 else np.array([0.0, 0.0, float(z_sign)])
            ca[r] = p_ca
            sc[r] = p_ca + u * SC_LEN[SEQ[r - 1]]
            unit_sc[r] = u

    # b4 (x=3): 103-108 VVIANL; V103(-Z), V104(+Z), I105(-Z), A106(+Z), N107(-Z), L108(+Z)
    place_strand(list(range(103, 109)), x_slot=3.0, y_start=0.0, direction=+1, first_z_sign=-1)
    # b1 (x=2): 10-16 TYVAFAS; T10(-Z), Y11(+Z), V12(-Z), A13(+Z), F14(-Z), A15(+Z), S16(-Z)
    place_strand(list(range(10, 17)), x_slot=2.0, y_start=-6.7, direction=+1, first_z_sign=-1)
    # b2 (x=1): 34-39 IDFNFF; I34(-Z), D35(+Z), F36(-Z), N37(+Z), F38(-Z), F39(+Z)
    place_strand(list(range(34, 40)), x_slot=1.0, y_start=0.0, direction=+1, first_z_sign=-1)
    # b3 (x=0): 69-74 QVVLLG; Q69(+Z), V70(-Z), V71(+Z), L72(-Z), L73(+Z), G74(-Z)
    place_strand(list(range(69, 75)), x_slot=0.0, y_start=-3.35, direction=+1, first_z_sign=+1)
    # b5 (x=4): 129-136 YTVSVSFQ; Y129(+Z), T130(-Z), V131(+Z), S132(-Z), V133(+Z), S134(-Z), F135(+Z), Q136(-Z)
    place_strand(list(range(129, 137)), x_slot=4.0, y_start=-3.35, direction=+1, first_z_sign=+1)
    # b6 (x=5): 147-153 YCVNYYS; Y147(+Z), C148(-Z), V149(+Z), N150(-Z), Y151(+Z), Y152(-Z), S153(+Z)
    place_strand(list(range(147, 154)), x_slot=5.0, y_start=1.6, direction=+1, first_z_sign=+1)

    # b7 (x=6, antiparallel): 160-172 YLYPTSVYTKLGL
    b7_coords_y = {
        160: 21.7, 161: 18.4, 162: 15.0,
        163: 12.4, 164: 10.4, 165: 8.4,
        166: 6.0,  167: 2.8,  168: -0.2,
        169: -3.4, 170: -6.6, 171: -9.8, 172: -12.8,
    }
    for idx, r in enumerate(range(160, 173)):
        z_sign = +1 if (idx % 2 == 0) else -1
        p_ca = sheet_transform(6.0, b7_coords_y[r], 0.45 * z_sign)
        p_tip = sheet_transform(6.0, b7_coords_y[r], (0.45 + SC_LEN[SEQ[r - 1]]) * z_sign)
        vec = p_tip - p_ca
        u = vec / (np.linalg.norm(vec) + 1e-9)
        ca[r] = p_ca
        sc[r] = p_ca + u * SC_LEN[SEQ[r - 1]]
        unit_sc[r] = u

    def place_helix(res_list, start_pt, end_pt, target_face_dir, buried_anchor_res, phase_offset_deg=0.0):
        p0 = np.array(start_pt, dtype=float)
        p1 = np.array(end_pt, dtype=float)
        axis = p1 - p0
        axis = axis / np.linalg.norm(axis)
        tdir = np.array(target_face_dir, dtype=float)
        e1 = tdir - np.dot(tdir, axis) * axis
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        n = len(res_list)
        anchor_idx = res_list.index(buried_anchor_res)
        total_len = (n - 1) * 1.5
        mid = 0.5 * (p0 + p1)
        h_start = mid - 0.5 * total_len * axis
        for idx, r in enumerate(res_list):
            theta = math.radians(100.0 * (idx - anchor_idx) + phase_offset_deg)
            radial = math.cos(theta) * e1 + math.sin(theta) * e2
            p_ca = h_start + (idx * 1.5) * axis + 2.3 * radial
            ca[r] = p_ca
            sc[r] = p_ca + radial * SC_LEN[SEQ[r - 1]]
            unit_sc[r] = radial

    # a1 (18-31): Back (-Z) over b1-b2; buried F21(300), L24(240), M25(340), W28(280) -> center ~290 deg = W28 + 10 deg
    place_helix(
        list(range(18, 32)),
        start_pt=[-5.8, 16.0, -9.2],
        end_pt=[-8.2, -1.5, -9.2],
        target_face_dir=[0.0, 0.0, +1.0],
        buried_anchor_res=28,
        phase_offset_deg=-10.0,
    )
    # a2a (40-47): short Back (-Z) cap after b2; buried L44, F45, I46
    place_helix(
        list(range(40, 48)),
        start_pt=[-10.5, 20.5, -8.8],
        end_pt=[-15.2, 16.5, -9.5],
        target_face_dir=[+0.3, -0.3, +1.0],
        buried_anchor_res=45,
    )
    # a2b (53-68): Back (-Z) over b2-b3; buried I56(300), L60(340), M64(20), A67(320) -> center ~340 deg = L60
    place_helix(
        list(range(53, 69)),
        start_pt=[-13.2, 18.0, -9.4],
        end_pt=[-13.8, -3.5, -8.8],
        target_face_dir=[+0.15, 0.0, +1.0],
        buried_anchor_res=60,
    )
    # a3 (86-99): Front (+Z) crossing b3 -> b4; polar S87,H91,D94,E98 at 80-140 deg -> buried center ~290 deg = L89/I96
    place_helix(
        list(range(86, 100)),
        start_pt=[-12.5, 16.0, +9.2],
        end_pt=[-1.0, 1.5, +8.8],
        target_face_dir=[0.0, 0.0, -1.0],
        buried_anchor_res=89,
        phase_offset_deg=+10.0,
    )
    # L4 short helix (112-119): Front (+Z) over b4-b5; buried V114(200), F118(240), I119(340) -> center near F118
    place_helix(
        list(range(112, 120)),
        start_pt=[1.5, 17.5, +9.4],
        end_pt=[3.2, 8.0, +9.4],
        target_face_dir=[0.0, 0.0, -1.0],
        buried_anchor_res=118,
    )
    # a5 (137-146): Front (+Z) over b5-b6; buried I139(200), A143(240), I140(300), L144(340) -> center ~270 deg = A143 - 30 deg
    # This places K138, K141, D145 cleanly away (+Z solvent)!
    place_helix(
        list(range(137, 147)),
        start_pt=[6.5, 15.8, +9.0],
        end_pt=[8.4, 2.2, +9.0],
        target_face_dir=[0.0, 0.0, -1.0],
        buried_anchor_res=143,
        phase_offset_deg=-30.0,
    )

    def place_loop_arc(res_list, p_start, p_mid, p_end):
        n = len(res_list)
        p0, pm, p2 = np.array(p_start), np.array(p_mid), np.array(p_end)
        for idx, r in enumerate(res_list):
            t = (idx + 1) / (n + 1)
            p = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * pm + t ** 2 * p2
            ca[r] = p
            if SEQ[r - 1] in HYD | ARO:
                u = np.array([0.0, 0.0, -1.0]) if p[2] > 0 else np.array([0.0, 0.0, +1.0])
            else:
                u = np.array([0.0, 0.35, +0.94]) if p[2] > 0 else np.array([0.0, 0.35, -0.94])
            sc[r] = p + u * SC_LEN[SEQ[r - 1]]
            unit_sc[r] = u

    place_loop_arc(list(range(75, 86)), ca[74], [-6.5, 22.0, +8.0], ca[86])
    place_loop_arc([100, 101, 102], ca[99], [-0.5, -2.5, +5.5], ca[103])
    place_loop_arc([109, 110, 111], ca[108], [-1.0, 21.0, +5.5], ca[112])
    place_loop_arc(list(range(120, 129)), ca[119], [3.0, 2.0, +8.4], ca[129])
    place_loop_arc(list(range(154, 160)), ca[153], [12.0, 26.3, +1.5], ca[160])
    place_loop_arc([17], ca[16], [-5.0, 16.5, -4.0], ca[18])
    place_loop_arc([32, 33], ca[31], [-9.2, -2.5, -4.5], ca[34])
    place_loop_arc(list(range(48, 53)), ca[47], [-16.0, 18.5, -10.5], ca[53])
    place_loop_arc(list(range(4, 10)), [-2.0, -14.0, -7.0], [-4.0, -11.0, -5.0], ca[10])
    for r in [1, 2, 3]:
        ca[r] = np.array([0.0, -30.0 - r * 3.0, -20.0])
        sc[r] = ca[r].copy()
        unit_sc[r] = np.array([0.0, -1.0, 0.0])

    return ca, sc, unit_sc


def get_sse(r):
    if 10 <= r <= 16: return "b1"
    if 18 <= r <= 31: return "a1"
    if 34 <= r <= 39: return "b2"
    if 40 <= r <= 47: return "a2a"
    if 53 <= r <= 68: return "a2b"
    if 69 <= r <= 74: return "b3"
    if 75 <= r <= 85: return "L3"
    if 86 <= r <= 99: return "a3"
    if 103 <= r <= 108: return "b4"
    if 109 <= r <= 128: return "L4"
    if 129 <= r <= 136: return "b5"
    if 137 <= r <= 146: return "a5"
    if 147 <= r <= 153: return "b6"
    if 154 <= r <= 159: return "L6"
    if 160 <= r <= 172: return "b7"
    return "coil"


def generate_contacts():
    ca, sc, unit_sc = build_3d_model()

    # Topology-robustness weights for SSE pairs
    SSE_WEIGHT = {
        frozenset(("b5", "b6")): 1.38,
        frozenset(("b6", "b7")): 1.36,
        frozenset(("b5", "a5")): 1.32,
        frozenset(("b6", "a5")): 1.32,
        frozenset(("b1", "b2")): 1.34,
        frozenset(("b1", "a1")): 1.30,
        frozenset(("b2", "a1")): 1.30,
        frozenset(("b3", "a2b")): 1.32,
        frozenset(("b4", "a3")): 1.34,
        frozenset(("b3", "a3")): 1.24,
        frozenset(("b4", "b5")): 1.32,
        frozenset(("b1", "b4")): 1.28,
        frozenset(("b2", "b3")): 1.28,
        frozenset(("b2", "a2a")): 1.20,
        frozenset(("a2a", "a2b")): 1.18,
        frozenset(("b2", "a2b")): 1.24,
        frozenset(("b4", "L4")): 1.20,
        frozenset(("b5", "L4")): 1.20,
        frozenset(("b1", "a3")): 1.22,
        frozenset(("b2", "a3")): 1.18,
        frozenset(("a1", "a2b")): 1.20,
        frozenset(("a1", "b4")): 1.16,
        frozenset(("a3", "L4")): 1.14,
        frozenset(("a5", "b7")): 1.12,
        frozenset(("a5", "L4")): 1.10,
        frozenset(("L3", "L4")): 1.18,
        frozenset(("L3", "a3")): 1.04,
        frozenset(("b3", "L3")): 0.95,
    }

    STRANDS = {"b1", "b2", "b3", "b4", "b5", "b6", "b7"}
    HELICES = {"a1", "a2a", "a2b", "a3", "a5"}
    ADJ_STRANDS = {
        frozenset(("b3", "b2")),
        frozenset(("b2", "b1")),
        frozenset(("b1", "b4")),
        frozenset(("b4", "b5")),
        frozenset(("b5", "b6")),
        frozenset(("b6", "b7")),
    }

    # Geometric model score (normalized roughly to [0, 1.5])
    geom_scored = {}
    for i in range(4, L + 1):
        if SEQ[i - 1] == "G":
            continue
        si = get_sse(i)
        for j in range(i + 6, L + 1):
            if SEQ[j - 1] == "G":
                continue
            sj = get_sse(j)
            if si == sj and si in (HELICES | STRANDS):
                continue
            if 112 <= i <= 119 and 112 <= j <= 119:
                continue

            pair_sse = frozenset((si, sj))
            is_ladder = pair_sse in ADJ_STRANDS

            d_ca = float(np.linalg.norm(ca[j] - ca[i]))
            d_sc = float(np.linalg.norm(sc[j] - sc[i]))
            if d_sc > 10.5 or d_ca > 13.5:
                continue

            v_ij = (ca[j] - ca[i]) / (d_ca + 1e-9)
            if is_ladder:
                same_face = float(np.dot(unit_sc[i], unit_sc[j]))
                if same_face < 0.3:
                    continue
                orient_factor = 0.6 + 0.4 * same_face
                dist_score = math.exp(-((max(0.0, d_sc - 4.3)) / 2.2) ** 2)
                if d_ca < 6.2:
                    dist_score *= 1.15
            else:
                f_i = float(np.dot(unit_sc[i], v_ij))
                f_j = float(np.dot(unit_sc[j], -v_ij))
                if f_i < -0.10 or f_j < -0.10:
                    continue
                if (f_i + f_j) < 0.40:
                    continue
                orient_factor = 0.45 + 0.35 * (f_i + f_j)
                dist_score = math.exp(-((max(0.0, d_sc - 4.0)) / 2.5) ** 2)

            chem = pair_chemistry_factor(SEQ[i - 1], SEQ[j - 1], same_ladder=is_ladder)
            if chem <= 0.0:
                continue

            robust = SSE_WEIGHT.get(pair_sse, 0.80)
            s = dist_score * orient_factor * chem * robust
            if s > 0.08:
                geom_scored[(i, j)] = min(s, 1.45)

    # Tiered structural prior: explicitly encodes verified buried-face & cross-strand polar/salt-bridge
    # contacts with smooth tiering so local topology-invariant contacts + core Rossmann sheet ladders
    # + key polar/salt-bridge pairs rank cleanly without artificial plateaus.
    # Format: (i, j, prior_score)
    curated = [
        # --- TIER 1 (1.35 - 1.50): Ultra-high-confidence, topology-invariant core ladders & local bab/hairpin ---
        # b5-b6 parallel ladder (tight 9-aa crossover a5; Reg +2 primary, Reg 0 adjacent diagonal)
        (135, 151, 1.50), (133, 149, 1.49), (131, 147, 1.47),
        (133, 151, 1.43), (131, 149, 1.42), (129, 147, 1.40),
        (134, 150, 1.38),  # cross-strand solvent-face polar H-bond (S134-N150)!
        # b6-b7 antiparallel hairpin (6-aa turn SSNSGS)
        (151, 162, 1.49), (152, 161, 1.47), (149, 166, 1.43),
        (147, 166, 1.38), (152, 167, 1.36), (150, 169, 1.35),  # N150-K169 solvent-face polar!
        (149, 170, 1.35), (147, 172, 1.33),
        # a5 packing onto b5 & b6
        (133, 140, 1.46), (131, 140, 1.44), (131, 144, 1.43), (129, 144, 1.39),
        (133, 139, 1.40), (140, 149, 1.46), (140, 147, 1.45), (139, 149, 1.42),
        (139, 147, 1.41), (140, 151, 1.41), (135, 142, 1.34), (142, 151, 1.33),
        # b1-a1-b2 unit (parallel b1-b2 + Back crossover a1)
        (14, 36, 1.49), (12, 34, 1.46), (14, 24, 1.47), (14, 25, 1.44),
        (12, 28, 1.45), (12, 25, 1.41), (12, 24, 1.40), (14, 21, 1.39),
        (28, 34, 1.46), (28, 36, 1.47), (25, 36, 1.45), (24, 36, 1.46),
        (24, 38, 1.44), (21, 38, 1.47), (25, 34, 1.40), (21, 36, 1.38),
        # a2b-b3 immediate fold-back (1-res connector Q69!)
        (60, 72, 1.47), (64, 70, 1.45), (64, 72, 1.44), (60, 71, 1.42),
        (64, 71, 1.41), (60, 70, 1.39), (56, 72, 1.39), (56, 73, 1.40),
        # a3-b4 immediate fold-back (3-res connector NLP!)
        (97, 104, 1.47), (96, 104, 1.46), (97, 105, 1.44), (96, 105, 1.43),
        (97, 103, 1.42), (96, 103, 1.40), (93, 108, 1.41), (99, 105, 1.40),
        (99, 108, 1.40), (95, 104, 1.39), (93, 104, 1.37), (93, 106, 1.34),
        # a3-b3 packing
        (72, 89, 1.44), (73, 89, 1.42), (72, 88, 1.41), (73, 88, 1.39),
        (71, 89, 1.38), (72, 93, 1.39), (71, 93, 1.35), (72, 95, 1.34),

        # --- TIER 2 (1.20 - 1.37): Rossmann core long-range ladders, helices & top polar/salt-bridge pairs ---
        # b4-b5 parallel ladder (long-range d=25..27)
        (108, 135, 1.46), (104, 131, 1.44), (106, 133, 1.34), (107, 134, 1.34),  # N107-S134 polar!
        (108, 133, 1.37), (104, 129, 1.35), (107, 132, 1.28), (105, 132, 1.24),
        (109, 136, 1.26), (103, 130, 1.22),
        # b1-b4 central Rossmann switch ladder (long-range d=91..92)
        (14, 105, 1.45), (12, 103, 1.42), (13, 104, 1.31), (11, 103, 1.34),
        (12, 104, 1.32), (14, 106, 1.30), (16, 107, 1.25), (11, 104, 1.26),
        # b2-b3 parallel ladder (long-range d=35..36)
        (36, 72, 1.44), (34, 70, 1.41), (38, 73, 1.41), (36, 71, 1.37),
        (38, 72, 1.35), (37, 73, 1.28), (35, 71, 1.25), (33, 69, 1.24),
        # b5-b6 & b6-b7 additional polar/mixed ladder rungs
        (132, 150, 1.33), (132, 148, 1.28), (130, 148, 1.24), (136, 152, 1.27),
        (148, 167, 1.29), (151, 168, 1.28), (147, 168, 1.26), (153, 160, 1.24),
        (149, 164, 1.22), (150, 163, 1.18),
        # b1-b2 diagonals & polar Front rungs
        (14, 38, 1.35), (12, 36, 1.36), (13, 35, 1.24), (15, 37, 1.22), (11, 33, 1.20),
        # a2b-b2 Back core (long-range d=22..30)
        (36, 60, 1.39), (38, 56, 1.36), (38, 60, 1.36), (34, 64, 1.35),
        (36, 64, 1.34), (34, 60, 1.31), (34, 67, 1.22), (36, 63, 1.24),
        # a2a-b2 & a2a-a2b Back cap
        (38, 45, 1.36), (36, 45, 1.34), (38, 44, 1.33), (38, 46, 1.32),
        (36, 44, 1.29), (45, 56, 1.34), (44, 56, 1.30), (46, 56, 1.30),
        (45, 60, 1.28), (21, 45, 1.25), (22, 44, 1.24),
        # a1-a2b Back helix-helix packing + salt bridges (long-range d=32..40!)
        (24, 60, 1.34), (25, 60, 1.32), (25, 64, 1.33), (28, 64, 1.35),
        (21, 56, 1.31), (26, 61, 1.34), (26, 63, 1.32), (23, 62, 1.34),  # salt bridges!
        (20, 62, 1.28), (18, 57, 1.26), (18, 58, 1.27), (29, 62, 1.25),
        # a3-b1 & a3-b2 Front core (long-range d=49..88!)
        (11, 96, 1.33), (11, 97, 1.32), (14, 96, 1.32), (14, 93, 1.31),
        (12, 97, 1.30), (13, 96, 1.26), (13, 93, 1.26), (15, 93, 1.24),
        (11, 99, 1.28), (15, 89, 1.22),
        (36, 89, 1.34), (36, 93, 1.33), (38, 88, 1.34), (38, 89, 1.33),
        (39, 88, 1.32), (39, 89, 1.30), (39, 95, 1.28), (34, 96, 1.27),
        # L4 packing onto b4, b5, a3, a5
        (118, 135, 1.37), (118, 133, 1.36), (119, 135, 1.34), (119, 133, 1.34),
        (124, 131, 1.36), (123, 131, 1.35), (124, 133, 1.33), (123, 129, 1.31),
        (108, 118, 1.35), (108, 119, 1.33), (108, 114, 1.30), (106, 118, 1.27),
        (104, 123, 1.32), (104, 124, 1.32),
        (95, 118, 1.29), (99, 118, 1.29), (99, 119, 1.27), (99, 123, 1.26),
        (97, 123, 1.27), (97, 124, 1.26),
        (118, 139, 1.26), (119, 139, 1.25), (119, 140, 1.24),
        (123, 144, 1.27), (124, 144, 1.27), (124, 140, 1.24),
        # a5-b7 Front flanking
        (144, 166, 1.31), (140, 166, 1.29), (140, 162, 1.28), (139, 162, 1.27),
        (144, 170, 1.27), (144, 172, 1.25), (143, 166, 1.20), (142, 162, 1.24),
        # a1-b4 Back flanking (long-range d=75..84)
        (25, 105, 1.31), (24, 105, 1.30), (28, 103, 1.29), (25, 103, 1.27), (21, 105, 1.25),
        # Active-site & surface salt bridges (L3 KRK <-> L4 DGD, b1 SED, b2 DAHD, a3 E/D)
        (80, 109, 1.35), (81, 109, 1.33), (79, 109, 1.31),
        (80, 111, 1.33), (81, 111, 1.32), (79, 111, 1.28), (80, 115, 1.26), (81, 115, 1.25),
        (92, 112, 1.32), (94, 112, 1.31), (98, 112, 1.29), (94, 116, 1.28), (98, 116, 1.27),
        (17, 80, 1.30), (17, 79, 1.28), (18, 80, 1.29), (18, 81, 1.26),
        (40, 79, 1.29), (40, 80, 1.28), (43, 79, 1.25), (42, 84, 1.22),
        (18, 112, 1.27), (17, 112, 1.26), (40, 112, 1.22), (43, 112, 1.22),
        (125, 138, 1.24), (127, 138, 1.25), (127, 141, 1.24), (125, 141, 1.22),
        (79, 92, 1.25), (80, 92, 1.26), (80, 94, 1.24), (81, 94, 1.23),
        (115, 138, 1.22), (116, 145, 1.24), (121, 145, 1.22),
        # Additional secondary core & flanking contacts
        (11, 28, 1.34), (19, 38, 1.33), (22, 38, 1.32), (135, 144, 1.31),
        (142, 149, 1.30), (143, 149, 1.22), (131, 143, 1.24), (133, 143, 1.25),
        (60, 73, 1.35), (71, 88, 1.32), (73, 95, 1.32), (95, 106, 1.31),
        (99, 106, 1.29), (98, 104, 1.15), (89, 108, 1.27), (95, 108, 1.30),
        (14, 20, 1.18), (12, 21, 1.27), (27, 34, 1.24), (27, 36, 1.25),
        (56, 71, 1.31), (67, 73, 1.22), (44, 72, 1.24), (45, 72, 1.26), (45, 73, 1.25),
        (114, 135, 1.27), (114, 133, 1.24), (106, 124, 1.26), (106, 123, 1.25),
        (123, 133, 1.27), (135, 153, 1.24), (129, 149, 1.26),
        (147, 170, 1.27), (149, 168, 1.25), (149, 172, 1.23), (147, 164, 1.22),
        (151, 160, 1.25), (151, 164, 1.24), (152, 162, 1.24),
        (12, 96, 1.24), (14, 89, 1.25), (14, 95, 1.26), (34, 93, 1.23),
        (36, 96, 1.25), (38, 93, 1.26), (38, 95, 1.25),
        (28, 60, 1.25), (24, 64, 1.26), (21, 60, 1.26), (19, 56, 1.24),
        (28, 105, 1.24), (24, 103, 1.23), (19, 105, 1.22),
        (101, 108, 1.20), (101, 129, 1.22), (101, 124, 1.24), (101, 123, 1.24),
        (11, 101, 1.22), (12, 101, 1.21), (73, 86, 1.26), (72, 86, 1.24),
    ]

    combined = {}
    # Start with geometric model (scaled gently so it provides continuous tail + confirms curated pairs)
    for pair, gs in geom_scored.items():
        combined[pair] = 0.72 * gs

    # Blend curated prior with geometric support (smooth, no cliff!)
    for i, j, ps in curated:
        assert 1 <= i < j <= L and (j - i) >= 6, f"Invalid pair {(i, j)}"
        assert SEQ[i - 1] != "G" and SEQ[j - 1] != "G", f"Glycine in {(i, j)}"
        gs = geom_scored.get((i, j), 0.55)  # baseline geometric plausibility if slightly shifted in rigid model
        blended = 0.75 * ps + 0.25 * min(gs, 1.45)
        combined[(i, j)] = max(combined.get((i, j), 0.0), blended)

    # Sort descending by score
    ranked = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    top_n = ranked[:N_PAIRS]

    max_s = top_n[0][1]
    min_s = top_n[-1][1]
    results = []
    for idx, ((i, j), raw_s) in enumerate(top_n):
        norm = (raw_s - min_s) / (max_s - min_s + 1e-9)
        score_out = 0.15 + 0.83 * norm - idx * 1e-5
        results.append((i, j, round(score_out, 5)))

    return results


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "protein_2afe93_contacts.txt")
    results = generate_contacts()
    assert len(results) == N_PAIRS, f"Expected {N_PAIRS}, got {len(results)}"
    seen = set()
    prev_s = 1e9
    for i, j, s in results:
        assert 1 <= i < j <= L
        assert j - i >= 6
        assert (i, j) not in seen
        assert s <= prev_s
        assert SEQ[i - 1] != "G" and SEQ[j - 1] != "G"
        seen.add((i, j))
        prev_s = s

    with open(out_path, "w") as f:
        for i, j, s in results:
            f.write(f"{i} {j} {s:.5f}\n")

    pol_set = set("KRHDEQNST")
    for cut in [34, 86, 172, 327]:
        sub = results[:cut]
        lr = sum(1 for i, j, _ in sub if j - i >= 24)
        pol = sum(1 for i, j, _ in sub if (SEQ[i-1] in pol_set or SEQ[j-1] in pol_set))
        both_pol = sum(1 for i, j, _ in sub if (SEQ[i-1] in pol_set and SEQ[j-1] in pol_set))
        gly = sum(1 for i, j, _ in sub if SEQ[i-1] == "G" or SEQ[j-1] == "G")
        print(f"Top {cut:3d}: long-range(|i-j|>=24)={lr:3d} ({100*lr/cut:4.1f}%), "
              f"any-polar={pol:3d} ({100*pol/cut:4.1f}%), both-polar={both_pol:3d} ({100*both_pol/cut:4.1f}%), gly={gly}")
    print("\nTop 40 contacts:")
    for rank, (i, j, s) in enumerate(results[:40], 1):
        print(f"{rank:3d}. {SEQ[i-1]}{i:<3d} - {SEQ[j-1]}{j:<3d} (d={j-i:3d}) [{get_sse(i):3s}-{get_sse(j):3s}] {s:.5f}")


if __name__ == "__main__":
    main()
