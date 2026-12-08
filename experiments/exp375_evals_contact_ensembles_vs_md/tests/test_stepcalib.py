# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from exp375 import stepcalib as sc


def _rollout(L=20):
    # three statements: <contact> a b ; tokens 0..8; kept flags (64) on all
    lp = np.log(np.array([1.0, 0.1, 0.5, 1.0, 0.2, 0.25, 1.0, 0.5, 0.5], np.float32))
    return dict(lp=lp, ent=np.zeros_like(lp), kind=np.zeros(3, np.uint8), tok=np.array([0, 3, 6]),
                i=np.array([0, 1, 2]), j=np.array([10, 11, 12]), flag=np.full(3, 64, np.uint8), finished=True, idx=0)


def test_contact_pi_formula():
    ro = _rollout()
    codes, pi, stage = sc.contact_pi(ro, 20, 2)
    q = np.array([0.1 * 0.5, 0.2 * 0.25, 0.5 * 0.5])
    np.testing.assert_allclose(pi, 2 * q * np.array([3, 2, 1]), rtol=1e-5)
    assert codes.tolist() == [10, 31, 52] and stage.tolist() == [0, 1, 2]


def test_table_and_prefix_groups():
    L = 20
    ros = []
    for _ in range(2):
        ro = _rollout(L)
        # 7 kept contacts so the 6th/7th have >= MIN_PRIOR prior resolved contacts
        n = 7
        ro["lp"] = np.log(np.full(3 * n, 0.5, np.float32)); ro["tok"] = np.arange(0, 3 * n, 3)
        ro["i"] = np.arange(n); ro["j"] = np.arange(n) + 10; ro["flag"] = np.full(n, 64, np.uint8)
        ro["kind"] = np.zeros(n, np.uint8); ros.append(ro)
    y = np.zeros(L * L, bool); y[[0 * L + 10, 1 * L + 11, 2 * L + 12]] = True   # first 3 real
    univ = np.ones(L * L, bool)
    d = dict(L=L, N=2, ros=ros, y=y, f=y.astype(np.float32), p=np.zeros(L * L), univ=univ)
    R, G, over = sc.per_protein_table(d)
    assert R.shape == (2, len(sc.FACTORS), sc.NS, sc.NB, sc.NF)
    assert R[:, 0, ..., 0].sum() == 14                       # every kept contact counted once per factor
    # contacts 6 and 7: prior precision 3/5 and 3/6 -> group 50-75% (index 2) for both
    assert G[:, 2, :, 0].sum() == 4 and G.sum() == G[:, 2].sum()


def test_two_level_preserves_totals_on_average():
    t = [np.ones((4, 3)), 2 * np.ones((6, 3))]
    reps = sc.two_level(t, 400, 0)
    # expected total: P=2 draws of protein copies, each copy contributes N_p rollouts on average
    assert abs(reps[:, 0].mean() - (4 * 1 + 6 * 2)) < 1.5
