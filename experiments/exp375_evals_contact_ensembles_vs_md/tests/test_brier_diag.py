# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from exp375 import brier_diag as bd
from exp375 import repro375 as rp
from exp375.bootstrap import bootstrap_weights


def test_shrunk_p_limits():
    k = np.array([0, 5, 10])
    assert np.allclose(bd.shrunk_p(k, 10, 0.0), k / 10)
    assert np.allclose(bd.shrunk_p(k, 10, 1.0), (k + 1) / 12)
    assert bd.shrunk_p(0, 512, 0.5) > 0


def test_bias_correction_unbiased_by_simulation():
    rng = np.random.default_rng(0)
    p, f, n = 0.3, 0.6, 20
    ph = rng.binomial(n, p, 200000) / n
    plug = (ph - f) ** 2 + f * (1 - f)
    corr = plug - bd.brier_bias_correction(ph, n)
    truth = (p - f) ** 2 + f * (1 - f)
    assert abs(corr.mean() - truth) < 2e-3 and abs(plug.mean() - truth) > 4e-3


def test_thin_frequencies_mean_preserved():
    rng = np.random.default_rng(1)
    f = np.full(200000, 0.2)
    ft = bd.thin_frequencies(f, 600, 60, rng)
    assert abs(ft.mean() - 0.2) < 2e-3
    assert set(np.unique(np.round(ft * 60, 6))) <= set(range(61))


def test_pair_plddt_weight():
    w = bd.pair_plddt_weight([100, 50, 80], np.array([0, 0]), np.array([1, 2]))
    assert np.allclose(w, [0.5, 0.8])


def test_wmean_reps_matches_bruteforce_and_nan_masking():
    rng = np.random.default_rng(2)
    P = 12
    x = rng.random(P); x[3] = np.nan; ok = np.isfinite(x); w = rng.integers(1, 9, P).astype(float)
    mult = bootstrap_weights(P, 50, 0)
    pt, reps = bd.wmean_reps(x, ok, w, mult)
    assert np.isclose(pt, np.average(x[ok], weights=w[ok]))
    b = 7; m = mult[b] * ok
    assert np.isclose(reps[b], (m * w * np.nan_to_num(x)).sum() / (m * w).sum())


def test_clim_pooled_reps_matches_const_brier():
    n = np.array([10., 20., 30.]); sf = np.array([4., 5., 9.])
    mult = bootstrap_weights(3, 5, 1)
    pt, _ = bd.clim_pooled_reps(n, sf, mult, "pooled")
    c = sf.sum() / n.sum()
    assert np.isclose(pt, rp.const_brier_sum(n, sf, c).sum() / n.sum())
    pt2, reps2 = bd.clim_pooled_reps(n, sf, mult, "per_protein")
    assert np.isclose(pt2, np.mean(rp.const_brier_sum(n, sf, c) / n))
    # bootstrap replicate with multiplicities m equals recomputation on the resampled set
    m = mult[0]; idx = np.repeat(np.arange(3), m.astype(int))
    cc = sf[idx].sum() / n[idx].sum()
    assert np.isclose(reps2[0], np.mean([(cc * cc * n[i] - 2 * cc * sf[i] + sf[i]) / n[i] for i in idx]))


def test_forking_null_shapes_and_distance():
    rng = np.random.default_rng(4)
    mf, ex, cl = rng.random(30) * .2, rng.random(30) * .2, rng.random(30) * .3
    D = bd.forking_null(mf, ex, cl, [5, 10, 15], R=200, seed=0)
    assert D.shape == (3, 200) and (D >= 0).all()
    assert np.allclose(D, bd.forking_null(mf, ex, cl, [5, 10, 15], R=200, seed=0))
    assert bd.subset_distance(0.104, 0.149, 0.224) == 0
