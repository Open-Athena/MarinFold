#!/usr/bin/env python3
"""
Ab initio / fold-informed side-chain contact prediction for protein_578de4.

Sequence analysis & fold assignment:
- Length L = 121, N = 230 pairs returned (1-based, i < j, j - i >= 6).
- Sequence motifs, amphipathic periodicities, Pro/Gly helix caps, and Cys/His
  clusters identify a long-form C-type lectin-like domain (CTLD) fold with a
  structured alpha-helix (alpha3, 72-85) in the long-loop region and polar/metal
  clusters at both poles:
    * Lower antiparallel beta-sheet: beta0 (4-9, up) - beta0' (12-16, down) -
      beta1 (24-28, up) - beta5 (117-121, down), stabilized by conserved CTLD
      disulfides C3-C22 (C0-C0') and C26-C119 (C1-C4) plus a 4-strand polar
      ladder (Q5-Q15-Q24-K121) and hydrophobic spine (V6-L14-V25-L120).
    * Flanking helices: alpha1 (29-38) on the -y face of the lower/waist core,
      crossing via I41-I42 into alpha2 (43-51, Schellman C-cap K52-G53) on the
      +y face packing against I57, V111, A92, and the lower sheet.
    * Upper 3-stranded antiparallel beta-sheet: beta2 (55-61, up) -
      beta4 (108-113, down) - beta3 (89-96, up), packed on its -y hydrophobic
      cradle by alpha3 (72-85: W73, I76, I77, V80, Y81, Y84) and capped at the
      distal pole by the C69/C71 - H94/H97 Cys2His2 Zn/polar cluster and L4
      loop hydrophobic plug I102.

Note: Output scores are heuristic confidence ranks scaled to (0, 1), not
calibrated probabilities.
"""

import math
import os
import random

PROTEIN_ID = "protein_578de4"
SEQ = (
    "HDCHQVTVSRDVTLQNKERHDCNQVCASIDKETENKLNTDIIPRLTRYMS"
    "VKGNSIIARVQQSNSDPKCSCTWRAIIWRVYKAYDENSLNVALHVSHPNQ"
    "QIGENPDWSLVISNPNVHCLK"
)
L = len(SEQ)
N_RETURN = 230


# --- Basic 3D vector operations ---
def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vmul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vcross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vnorm(a):
    return math.sqrt(vdot(a, a))


def vunit(a):
    n = vnorm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-9 else (0.0, 0.0, 0.0)


def vdist(a, b):
    return vnorm(vsub(a, b))


# --- Side-chain geometry & pyconfind contact propensities ---
SC_REACH = {
    "G": 0.00, "A": 1.55, "S": 1.90, "C": 2.15, "T": 2.00, "P": 1.85,
    "V": 2.25, "D": 2.45, "N": 2.50, "I": 2.65, "L": 2.85, "M": 3.05,
    "H": 2.95, "E": 3.05, "Q": 3.15, "K": 3.35, "R": 3.65, "Y": 3.50,
    "W": 3.65, "F": 3.35,
}

AA_WEIGHT = {
    "G": 0.00, "A": 0.46, "S": 0.50, "T": 0.58, "P": 0.56,
    "N": 0.76, "D": 0.78, "C": 0.94, "H": 0.92, "Q": 0.90,
    "E": 0.88, "K": 0.88, "R": 0.96, "V": 0.96, "M": 1.02,
    "I": 1.06, "L": 1.08, "Y": 1.10, "W": 1.14, "F": 1.10,
}

AA_CAP = {
    "G": 0.0, "A": 2.0, "S": 2.0, "T": 2.5, "P": 2.0,
    "N": 2.8, "D": 2.8, "Q": 3.4, "E": 3.4, "K": 3.4, "R": 4.0,
    "C": 3.6, "H": 3.8, "V": 4.6, "M": 4.8, "I": 5.2, "L": 5.4,
    "Y": 5.4, "W": 5.8, "F": 5.4,
}

HYDRO_SET = set("ILVMFWYCA")
POS_SET = set("KRH")
NEG_SET = set("DE")
HARD_POS = set("KR")
HARD_NEG = set("DE")
POLAR_SET = set("STNQHDEKR")

SS_CORE = (
    set(range(4, 10))
    | set(range(12, 17))
    | set(range(24, 29))
    | set(range(117, 122))
    | set(range(29, 39))
    | set(range(43, 52))
    | set(range(55, 62))
    | set(range(72, 86))
    | set(range(89, 98))
    | set(range(108, 114))
    | {3, 22, 41, 42, 69, 71, 102}
)


def build_ctld_conformation(rng=None):
    """Build C-alpha coordinates and side-chain unit vectors for 1..121."""
    ca, usc = {}, {}

    def jvec(sigma):
        if rng is None:
            return (0.0, 0.0, 0.0)
        return (rng.gauss(0, sigma), rng.gauss(0, sigma), rng.gauss(0, sigma))

    def jval(sigma):
        return 0.0 if rng is None else rng.gauss(0, sigma)

    def place_strand(res_list, start_xyz, end_xyz, normal_even, pleat_amp=0.45, s_jit=0.35):
        sh = jvec(s_jit)
        n = len(res_list)
        axis = vunit(vsub(end_xyz, start_xyz))
        n_even = vunit(vsub(normal_even, vmul(axis, vdot(normal_even, axis))))
        for idx, r in enumerate(res_list):
            frac = idx / max(1, n - 1)
            base = vadd(vadd(start_xyz, vmul(vsub(end_xyz, start_xyz), frac)), sh)
            sgn = 1.0 if (idx % 2 == 0) else -1.0
            ca[r] = vadd(base, vmul(n_even, sgn * pleat_amp))
            usc[r] = vmul(n_even, sgn)

    def place_helix(res_list, axis_start, axis_end, e1_hint, theta0_deg, ref_idx=0, h_jit=0.90, th_jit=8.5):
        sh = jvec(h_jit)
        dth = jval(th_jit)
        n = len(res_list)
        s_hat = vunit(vsub(axis_end, axis_start))
        e1 = vunit(vsub(e1_hint, vmul(s_hat, vdot(e1_hint, s_hat))))
        e2 = vcross(s_hat, e1)
        for idx, r in enumerate(res_list):
            frac = idx / max(1, n - 1)
            center = vadd(vadd(axis_start, vmul(vsub(axis_end, axis_start), frac)), sh)
            ang = math.radians(theta0_deg + dth + 100.0 * (idx - ref_idx))
            radial = vadd(vmul(e1, math.cos(ang)), vmul(e2, math.sin(ang)))
            ca[r] = vadd(center, vmul(radial, 2.28))
            usc[r] = vunit(vadd(radial, vmul(s_hat, -0.18)))

    def interp_loop(r_start, r_end, bulge_vec, l_jit=2.2):
        p0, p1 = ca[r_start], ca[r_end]
        k_tot = r_end - r_start
        for step in range(1, k_tot):
            r = r_start + step
            t = step / k_tot
            arc = math.sin(math.pi * t)
            ca[r] = vadd(vadd(vadd(vmul(p0, 1 - t), vmul(p1, t)), vmul(bulge_vec, arc)), jvec(l_jit))
            usc[r] = vunit(vadd(bulge_vec, jvec(0.35)))

    # 1. Upper 3-stranded antiparallel sheet: beta2 (55-61, up) - beta4 (108-113, down) - beta3 (89-96, up)
    place_strand([55, 56, 57, 58, 59, 60, 61], (-4.7, 0.2, -1.5), (-4.5, 0.2, 17.2), (0.10, 1.0, 0.0))
    place_strand([108, 109, 110, 111, 112, 113], (0.0, 0.0, 14.2), (0.0, 0.0, -1.5), (0.0, -1.0, 0.0))
    place_strand([89, 90, 91, 92, 93, 94, 95, 96], (4.7, 0.2, -4.2), (4.5, 0.2, 17.2), (-0.10, -1.0, 0.0))

    # 2. Lower 4-stranded antiparallel sheet: beta0 (4-9, up) - beta0' (12-16, down) - beta1 (24-28, up) - beta5 (117-121, down)
    n_low = (0.0, -0.98, 0.20)
    n_low_pos = (0.0, 0.98, -0.20)
    place_strand([117, 118, 119, 120, 121], (-0.4, -0.6, -3.5), (-2.8, -1.2, -15.4), n_low)
    place_strand([24, 25, 26, 27, 28], (-7.5, -1.2, -15.4), (-5.1, -0.6, -3.5), n_low)
    place_strand([12, 13, 14, 15, 16], (-9.8, -0.2, -3.5), (-12.2, -0.8, -15.4), n_low_pos)
    place_strand([4, 5, 6, 7, 8, 9], (-16.8, 0.2, -14.8), (-14.2, 0.8, -0.5), n_low_pos)

    # 3. Helix alpha3 (72-85) packing against the -y hydrophobic cradle of beta2-beta4-beta3
    place_helix(
        list(range(72, 86)),
        (0.2, -8.5, 15.0),
        (1.8, -8.3, -3.2),
        (0.0, 1.0, 0.0),
        -10.0,
        ref_idx=1,  # W73
    )

    # 4. Helix alpha1 (29-38) packing on -y side of lower sheet & waist
    place_helix(
        list(range(29, 39)),
        (-3.6, -7.8, -2.5),
        (-1.2, -8.2, -14.2),
        (0.05, 1.0, 0.20),
        -42.0,
        ref_idx=0,  # I29
    )

    # 5. Helix alpha2 (43-51) packing on +y side against I57, V111, A92, and lower core
    place_helix(
        list(range(43, 52)),
        (-2.2, 6.8, -7.8),
        (-2.8, 6.9, 5.2),
        (-0.10, -1.0, 0.0),
        42.0,
        ref_idx=2,  # L45
    )

    # 6. Loops, turns, disulfides, and Zn/polar coordination poles
    ca[3] = vadd((-16.8, -0.8, -17.8), jvec(0.7)); usc[3] = vunit((1.0, 0.0, 0.0))
    ca[2] = vadd((-19.0, -3.0, -19.8), jvec(2.4)); usc[2] = vunit((0.6, -0.4, -0.2))
    ca[1] = vadd((-17.0, -5.5, -20.8), jvec(2.8)); usc[1] = vunit((0.7, 0.3, 0.2))

    ca[22] = vadd((-11.8, -0.9, -17.8), jvec(0.7)); usc[22] = vunit((-1.0, 0.0, 0.0))
    ca[23] = vadd((-9.2, -1.0, -16.8), jvec(1.5)); usc[23] = vunit((-0.2, -0.6, -0.5))
    ca[17] = vadd((-13.2, 1.8, -18.0), jvec(2.5)); usc[17] = vunit((-0.2, 0.6, -0.6))
    ca[18] = vadd((-14.2, 0.2, -21.2), jvec(2.8)); usc[18] = vunit((0.3, -0.2, -0.8))
    ca[19] = vadd((-12.2, -3.2, -22.0), jvec(2.6)); usc[19] = vunit((-0.4, -0.3, 0.3))
    ca[20] = vadd((-14.2, -5.2, -19.8), jvec(1.8)); usc[20] = vunit((-0.5, 0.4, 0.3))
    ca[21] = vadd((-13.8, -3.8, -17.2), jvec(2.2)); usc[21] = vunit((-0.5, -0.5, 0.0))

    ca[10] = vadd((-13.4, 2.2, 1.5), jvec(1.6)); usc[10] = vunit((0.5, 0.8, -0.2))
    ca[11] = vadd((-10.8, 1.8, -1.2), jvec(1.6)); usc[11] = vunit((0.4, 0.8, 0.2))

    ca[39] = vadd((0.4, -8.2, -15.5), jvec(1.8)); usc[39] = vunit((0.3, -0.7, -0.6))
    ca[40] = vadd((1.8, -5.5, -14.8), jvec(1.8)); usc[40] = vunit((0.4, -0.5, -0.7))
    ca[41] = vadd((2.2, -1.8, -12.2), jvec(1.1)); usc[41] = vunit((-0.88, 0.15, 0.35))
    ca[42] = vadd((1.2, 2.8, -9.5), jvec(1.1)); usc[42] = vunit((-0.82, -0.35, 0.35))

    ca[52] = vadd((-3.4, 8.2, 6.2), jvec(1.6)); usc[52] = vunit((-0.2, 0.7, 0.6))
    ca[53] = vadd((-4.5, 5.5, 3.2), jvec(1.6)); usc[53] = (0.0, 0.0, 0.0)
    ca[54] = vadd((-5.2, 2.8, 0.8), jvec(1.6)); usc[54] = vunit((-0.6, 0.7, -0.2))

    ca[97] = vadd((4.2, 3.5, 14.8), jvec(0.8)); usc[97] = vunit((-0.35, -0.35, -0.80))
    ca[62] = vadd((-5.2, 2.5, 19.8), jvec(2.2)); usc[62] = vunit((-0.5, 0.6, 0.5))
    ca[63] = vadd((-5.5, 5.8, 18.2), jvec(2.6)); usc[63] = vunit((-0.5, 0.8, 0.2))
    ca[64] = vadd((-4.2, 8.2, 16.2), jvec(2.8)); usc[64] = vunit((-0.2, 0.9, -0.1))
    ca[65] = vadd((-2.2, 9.0, 14.2), jvec(2.6)); usc[65] = vunit((0.0, 0.9, -0.2))
    ca[66] = vadd((-2.2, 6.2, 11.5), jvec(1.8)); usc[66] = vunit((-0.55, -0.75, -0.2))
    ca[67] = vadd((0.8, 7.5, 11.2), jvec(2.4)); usc[67] = vunit((0.3, 0.9, -0.2))
    ca[68] = vadd((2.8, 7.5, 13.8), jvec(2.4)); usc[68] = vunit((0.5, 0.8, 0.2))
    ca[69] = vadd((2.0, 5.0, 12.2), jvec(0.8)); usc[69] = vunit((0.55, -0.75, 0.25))
    ca[70] = vadd((0.6, 2.8, 15.8), jvec(2.0)); usc[70] = vunit((-0.3, 0.7, 0.6))
    ca[71] = vadd((2.0, -0.6, 14.6), jvec(0.8)); usc[71] = vunit((0.55, 0.80, -0.35))

    interp_loop(85, 89, (1.8, -1.5, -1.5), l_jit=2.0)

    ca[98] = vadd((5.2, 4.0, 18.5), jvec(2.2)); usc[98] = vunit((0.6, 0.6, 0.4))
    ca[99] = vadd((4.8, 3.0, 22.0), jvec(2.6)); usc[99] = vunit((0.5, 0.5, 0.7))
    ca[100] = vadd((2.8, 1.0, 24.0), jvec(2.8)); usc[100] = vunit((0.2, 0.3, 0.9))
    ca[101] = vadd((1.5, -2.0, 22.4), jvec(2.4)); usc[101] = vunit((0.0, -0.4, 0.9))
    ca[102] = vadd((1.2, -2.5, 19.0), jvec(1.0)); usc[102] = vunit((-0.1, -0.15, -0.98))
    ca[103] = vadd((-1.8, -3.5, 21.0), jvec(2.4)); usc[103] = (0.0, 0.0, 0.0)
    ca[104] = vadd((-3.8, -1.5, 22.5), jvec(2.6)); usc[104] = vunit((-0.6, -0.2, 0.7))
    ca[105] = vadd((-4.2, 1.8, 23.2), jvec(2.6)); usc[105] = vunit((-0.6, 0.5, 0.6))
    ca[106] = vadd((-3.0, 3.8, 20.2), jvec(2.2)); usc[106] = vunit((-0.4, 0.8, 0.4))
    ca[107] = vadd((-2.2, 3.4, 15.6), jvec(1.6)); usc[107] = vunit((-0.65, -0.45, -0.55))

    interp_loop(113, 117, (2.2, 1.8, -0.5), l_jit=2.0)

    return ca, usc


def predict_contacts():
    rng = random.Random(2026)
    ensemble = [build_ctld_conformation(None)] + [
        build_ctld_conformation(rng) for _ in range(60)
    ]

    # Fold-invariant topological priors (in-register beta-ladders, disulfides, Zn cluster, salt bridges)
    in_reg_hydro_sheet = {
        (25, 120): 0.48, (6, 14): 0.44, (14, 25): 0.40,
        (56, 112): 0.50, (57, 111): 0.48, (60, 108): 0.50, (58, 110): 0.32,
        (91, 112): 0.48, (93, 110): 0.50, (95, 108): 0.48,
        (8, 14): 0.24, (6, 12): 0.24, (12, 27): 0.18, (12, 25): 0.20,
        (89, 112): 0.28, (91, 110): 0.26, (93, 108): 0.26,
        (56, 110): 0.24, (60, 110): 0.22, (26, 117): 0.20,
    }

    disulfide_and_zn = {
        (26, 119): 0.80,  # Conserved C1-C4 CTLD disulfide
        (3, 22): 0.74,    # Conserved C0-C0' CTLD N-hairpin disulfide
        (69, 94): 0.50,   # Upper Cys2His2 Zn / active site
        (71, 94): 0.44,
        (69, 97): 0.46,
        (71, 97): 0.50,
        (1, 20): 0.18,
        (4, 20): 0.22,
    }

    polar_ladder_and_salt = {
        (5, 15): 0.38,
        (15, 24): 0.32,
        (24, 121): 0.32,
        (4, 16): 0.22,
        (90, 113): 0.24,
        (94, 109): 0.24,
        (59, 109): 0.24,
        (92, 111): 0.18,
        (59, 107): 0.42,
        (59, 66): 0.30,
        (34, 121): 0.24,
        (40, 121): 0.22,
        (30, 118): 0.20,
        (2, 19): 0.18,
        (19, 34): 0.16,
        (40, 47): 0.16,
        (11, 44): 0.15,
        (52, 66): 0.18,
        (74, 107): 0.16,
        (74, 104): 0.16,
    }

    raw_scores = {}
    for i in range(1, L + 1):
        ai = SEQ[i - 1]
        if ai == "G":
            continue
        for j in range(i + 6, L + 1):
            aj = SEQ[j - 1]
            if aj == "G":
                continue

            geom_sum = 0.0
            for ca, usc in ensemble:
                cbi = vadd(ca[i], vmul(usc[i], 1.53))
                cbj = vadd(ca[j], vmul(usc[j], 1.53))
                sci = vadd(ca[i], vmul(usc[i], SC_REACH[ai]))
                scj = vadd(ca[j], vmul(usc[j], SC_REACH[aj]))
                dcb = vdist(cbi, cbj)
                dsc = vdist(sci, scj)
                dca = vdist(ca[i], ca[j])

                r_ij = vunit(vsub(ca[j], ca[i]))
                towards_i = vdot(usc[i], r_ij)
                towards_j = vdot(usc[j], vmul(r_ij, -1.0))
                parallel = vdot(usc[i], usc[j])

                if dcb > dca + 0.45 and parallel < -0.35:
                    orient_factor = 0.05
                elif parallel > 0.65 and dca < 6.0:
                    orient_factor = 1.08
                elif towards_i > 0.12 and towards_j > 0.12:
                    orient_factor = 1.00 + 0.12 * min(1.2, towards_i + towards_j)
                elif towards_i > -0.05 and towards_j > -0.05:
                    orient_factor = 0.85 if (j - i) >= 18 else 0.55
                else:
                    orient_factor = 0.25

                d_eff = 0.48 * dcb + 0.52 * dsc
                if d_eff <= 4.9:
                    crush = (
                        0.88
                        if (d_eff < 3.0 and (i, j) not in ((3, 22), (26, 119)))
                        else 1.00
                    )
                    g = crush * orient_factor
                elif d_eff < 9.5:
                    g = math.exp(-((d_eff - 4.9) / 1.95) ** 2) * orient_factor
                else:
                    g = 0.0
                geom_sum += g

            geom_score = geom_sum / len(ensemble)

            chem = math.sqrt(AA_WEIGHT[ai] * AA_WEIGHT[aj])
            if (ai in HARD_NEG and aj in HARD_NEG) or (ai in HARD_POS and aj in HARD_POS):
                chem *= 0.25
            elif ai in HYDRO_SET and aj in HYDRO_SET:
                chem *= 1.18
            elif (ai in POS_SET and aj in NEG_SET) or (ai in NEG_SET and aj in POS_SET):
                chem *= 1.18
            elif ai in POLAR_SET and aj in POLAR_SET:
                chem *= 0.95
            else:
                if (ai in "DNK" and aj in "ILVM") or (aj in "DNK" and ai in "ILVM"):
                    chem *= 0.52
                else:
                    chem *= 0.76

            if i not in SS_CORE and j not in SS_CORE:
                chem *= 0.50
            elif i not in SS_CORE or j not in SS_CORE:
                chem *= 0.80

            lr_factor = 1.12 if (j - i) >= 24 else 0.90

            pair = (i, j)
            prior = (
                disulfide_and_zn.get(pair, 0.0)
                + in_reg_hydro_sheet.get(pair, 0.0)
                + polar_ladder_and_salt.get(pair, 0.0)
            )
            total = (geom_score * chem + prior) * lr_factor
            if total > 1e-4:
                raw_scores[pair] = total

    # Iterative steric-saturation ranking to match native pyconfind degree limits
    remaining = dict(raw_scores)
    deg_used = {r: 0.0 for r in range(1, L + 1)}
    ranked_raw = []

    for _ in range(N_RETURN):
        best_pair = None
        best_adj = -1.0
        for pair, sc in remaining.items():
            i, j = pair
            ai, aj = SEQ[i - 1], SEQ[j - 1]
            ov_i = max(0.0, deg_used[i] - AA_CAP[ai])
            ov_j = max(0.0, deg_used[j] - AA_CAP[aj])
            adj = sc * math.exp(-0.30 * (ov_i + ov_j))
            if adj > best_adj:
                best_adj = adj
                best_pair = pair
        if best_pair is None:
            break
        ranked_raw.append((best_pair[0], best_pair[1], best_adj))
        deg_used[best_pair[0]] += 1.0
        deg_used[best_pair[1]] += 1.0
        del remaining[best_pair]

    # Rescale heuristic rank scores monotonically into (0.05, 0.99)
    max_s = ranked_raw[0][2]
    min_s = ranked_raw[-1][2]
    ranked_final = []
    prev_val = 1.0
    for i, j, s in ranked_raw:
        norm = 0.05 + 0.94 * ((s - min_s) / max(1e-9, max_s - min_s))
        val = min(norm, prev_val - 1e-4)
        prev_val = val
        ranked_final.append((i, j, val))

    return ranked_final


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, f"{PROTEIN_ID}_contacts.txt")
    contacts = predict_contacts()
    assert len(contacts) == N_RETURN, f"Expected {N_RETURN} contacts, got {len(contacts)}"
    with open(out_path, "w", encoding="utf-8") as f:
        for i, j, score in contacts:
            assert 1 <= i < j <= L and (j - i) >= 6
            f.write(f"{i} {j} {score:.4f}\n")
    print(f"Wrote {len(contacts)} ranked contacts to {out_path}")


if __name__ == "__main__":
    main()
