# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from exp375 import checks as ck
from exp375.repro375 import brier_vs_frames


def synth_pd(U=3000, N=400, seed=0):
    rng = np.random.default_rng(seed)
    q = np.where(rng.random(U) < 0.05, rng.uniform(0.2, 0.9, U), 0.003)
    X = rng.random((N, U)) < q
    sid, idx = np.nonzero(X)
    f = np.where(q > 0.1, np.clip(q + rng.normal(0, .1, U), 0, 1), 0.0)
    y = (rng.random(U) < q).astype(float)
    return ck.PD("syn", U, f, y, sid.astype(np.int64), idx.astype(np.int64), N, np.ones(N, bool),
                 np.full(N, 100, np.int32)), q


def test_counts_nested_and_blocks():
    d, _ = synth_pd()
    assert (d.counts(100) <= d.counts(200)).all()
    assert d.counts(100, lo=100).sum() + d.counts(100).sum() == d.counts(200).sum()
    assert (d.subset_counts(np.arange(100)) == d.counts(100)).all()


def test_binomial_expectation_matches_nested_deviation():
    d, q = synth_pd(U=4000, N=1000, seed=1)
    pN = d.p(1000)
    exp = ck.binom_expect_rmse(pN, 128, 1000)
    obs = np.sqrt(np.mean((d.p(128) - pN) ** 2))
    assert abs(obs / exp - 1) < 0.1


def test_unbiased_brier_removes_finite_n_bias():
    rng = np.random.default_rng(2)
    U, n = 20000, 16
    q = rng.beta(0.3, 3, U); y = (rng.random(U) < q).astype(float); f = q
    truth = ck.protein_metrics(q, 10 ** 9, f, y)["brier_md_all"]
    plug, unb = [], []
    for _ in range(40):
        p = rng.binomial(n, q) / n
        m = ck.protein_metrics(p, n, f, y); plug.append(m["brier_md_all"]); unb.append(m["brier_md_all_unb"])
    assert abs(np.mean(unb) - truth) < abs(np.mean(plug) - truth) / 5
    assert np.mean(plug) > truth


def test_aggregate_and_paired_diff():
    rng = np.random.default_rng(3)
    P = 8
    V = {k: rng.uniform(0.1, 0.2, P) for k in ["brier_md_all", "brier_md_all_unb", "brier_md_md", "brier_md_md_unb",
         "brier_exp", "brier_exp_unb", "rel_exp", "res_exp", "unc_exp", "rel_md", "res_md", "unc_md",
         "clim_md_all", "clim_md_md", "clim_exp"]}
    a = ck.aggregate(V)
    assert np.isclose(a["brier_exp"][0], V["brier_exp"].mean())
    assert np.isclose(a["bss_exp"][0], 1 - V["brier_exp"].mean() / V["clim_exp"].mean())
    df = ck.paired_diff(V, V, B=50)
    assert (df["diff"].abs() < 1e-12).all() and (df.ci_lo.abs() < 1e-12).all()
    V2 = {k: v + 0.05 for k, v in V.items()}
    r = ck.paired_diff(V2, V, B=200).set_index("metric")
    assert r.loc["brier_exp", "ci_excludes_0"] and np.isclose(r.loc["brier_exp", "diff"], 0.05)


def test_z2_null_is_one_and_detects_shift():
    rng = np.random.default_rng(4)
    q = rng.beta(0.5, 5, 20000); n = 256
    c1, c2 = rng.binomial(n, q), rng.binomial(n, q)
    assert abs(ck.z2_stat(c1, n, c2, n)[0] - 1) < 0.05
    c3 = rng.binomial(n, np.clip(q * 1.3, 0, 1))
    assert ck.z2_stat(c1, n, c3, n)[0] > 1.5


def test_split_agreement_identical_and_perturbed():
    s = np.random.default_rng(5).random(30)
    r = ck.split_agreement(s, s)
    assert r["n_switch"] == 0 and r["spearman"] == 1
    t = s.copy(); order = np.argsort(s); k = order[7]; k2 = order[8]; t[k], t[k2] = s[k2], s[k]
    assert ck.split_agreement(s, t)["n_switch"] == 2


def test_protein_metrics_brier_matches_manual():
    rng = np.random.default_rng(6)
    p = rng.integers(0, 5, 100) / 4; f = rng.random(100) * (rng.random(100) < .3); y = (rng.random(100) < .2).astype(float)
    m = ck.protein_metrics(p, 4, f, y)
    assert np.isclose(m["brier_md_all"], brier_vs_frames(p, f).mean())
    assert np.isclose(m["brier_exp"], ((p - y) ** 2).mean())
