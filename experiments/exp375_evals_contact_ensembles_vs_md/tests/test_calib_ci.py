# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from exp375 import calib_ci as cc
from exp375.repro375 import DEFAULT_EDGES


def synth_prot(pid, rng, U=400, n=64, q=None, deterministic=False):
    q = rng.beta(0.5, 2, U) if q is None else q
    M = (rng.random((n, U)) < q)
    if deterministic:
        M = np.tile(M[:1], (n, 1))
    sid, idx = np.nonzero(M)
    f = np.round(rng.random(U) * (q > 0.2) * 600) / 600
    exp = (rng.random(U) < q).astype(float)
    return cc.make_prot(pid, sid, idx, n, f, exp)


def test_point_H_matches_direct_and_total():
    rng = np.random.default_rng(0)
    pr = synth_prot("a", rng)
    H = cc.point_H(pr)
    assert H[:, 0].sum() == pr.U and H.shape == (pr.n + 1, 3)
    W = np.ones((1, pr.n), int)                       # identity resample == observed data
    assert np.allclose(cc.resample_H(pr, W)[0], H)


def test_multinomial_resample_reproduces_p_in_expectation():
    rng = np.random.default_rng(1)
    pr = synth_prot("a", rng, U=60, n=50)
    k_obs = np.asarray(pr.inc.sum(0)).ravel()
    W = cc.multinomial_W(rng, pr.n, 4000)
    k = (pr.inc.T @ W.T.astype(float)).mean(1)
    assert np.allclose(k / pr.n, k_obs / pr.n, atol=0.02)
    assert np.allclose(W.sum(1), pr.n)


def test_deterministic_rollouts_collapse_to_protein_only():
    rng = np.random.default_rng(2)
    prots = [synth_prot(f"p{i}", rng, n=32, deterministic=True) for i in range(5)]
    point, reps = cc.run_bootstrap(prots, B=30, seed=3)
    for w in cc.WEIGHTINGS:
        assert np.allclose(reps[("two_level", w)], reps[("protein", w)])
        assert np.allclose(reps[("rollout", w)], point[w][None], atol=1e-9)


def test_single_protein_two_level_equals_rollout_only_widths():
    rng = np.random.default_rng(4)
    pr = synth_prot("a", rng, U=3000, n=256, q=rng.beta(0.6, 1.5, 3000))
    point, reps = cc.run_bootstrap([pr], B=400, seed=5)
    tab = cc.bin_table(point, reps, pr.n, DEFAULT_EDGES, 1.0, 1)
    d = tab[(tab.weighting == "pooled") & (tab.n_raw > 50)]
    wp = d[d.source == "protein"]; assert (wp.x_hi - wp.x_lo).max() == 0       # one protein: no protein-level variation
    r = d[d.source == "rollout"].y_exp_sd.values; t = d[d.source == "two_level"].y_exp_sd.values
    assert np.allclose(t, r, rtol=0.35)


def test_two_level_wider_than_either_source():
    rng = np.random.default_rng(6)
    prots = [synth_prot(f"p{i}", rng, U=300, n=32, q=rng.beta(0.5, 2, 300) * rng.uniform(.5, 1)) for i in range(8)]
    point, reps = cc.run_bootstrap(prots, B=300, seed=7)
    v = {s: reps[(s, "pooled")][:, :, 1].sum(1).var() for s in cc.SOURCES}   # total sum f variance
    assert v["two_level"] > 0.8 * max(v["protein"], v["rollout"])


def test_pava_monotone_and_exact_small():
    bx, by = cc.pava([0, 1, 2, 3], [0.5, 0.2, 0.9, 0.8], [1, 1, 1, 1])
    assert np.allclose(by, [0.35, 0.85]) and np.all(np.diff(by) > 0)
    A = np.zeros((11, 3)); A[:, 0] = 10; A[:, 2] = 10 * np.linspace(0, 1, 11)
    assert np.allclose(cc.iso_curve(A, 10, 2, np.linspace(0, 1, 11)), np.linspace(0, 1, 11))
