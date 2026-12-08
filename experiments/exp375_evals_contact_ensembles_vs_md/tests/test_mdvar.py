# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from exp375 import mdvar
from exp375.dataset import pack_frames, unpack_frames


def _frames(F=12, L=30, seed=0):
    rng = np.random.default_rng(seed)
    iu, ju = np.triu_indices(L, k=6)
    base = rng.random(len(iu)) < 0.1
    frames = []
    for _ in range(F):
        m = base ^ (rng.random(len(iu)) < 0.05)
        frames.append(iu[m].astype(np.int64) * L + ju[m])
    return frames, L


def test_pack_roundtrip_and_frame_average():
    frames, L = _frames()
    pairs, packed = pack_frames(frames, L)
    M = unpack_frames(packed, len(pairs))
    assert M.shape == (len(frames), len(pairs)) and packed.dtype == np.uint8
    assert (pairs[:, 1] - pairs[:, 0] >= 6).all() and (pairs[:, 0] < pairs[:, 1]).all()
    for f, c in zip(M, frames):
        assert set((pairs[f][:, 0].astype(np.int64) * L + pairs[f][:, 1]).tolist()) == set(c.tolist())
    # frame average == counting directly
    cnt = {}
    for c in frames:
        for x in c.tolist():
            cnt[x] = cnt.get(x, 0) + 1
    code = pairs[:, 0].astype(np.int64) * L + pairs[:, 1]
    np.testing.assert_allclose(M.mean(0), [cnt[c] / len(frames) for c in code])


def test_pack_non_multiple_of_8_and_empty():
    pairs, packed = pack_frames([np.array([6 * 20 + 13], np.int64), np.zeros(0, np.int64)], 20)
    assert unpack_frames(packed, len(pairs)).tolist() == [[True], [False]]


def test_jaccard():
    A = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]], bool)
    J = mdvar.jaccard_matrix(A)
    assert J[0, 0] == 1 and J[0, 1] == pytest.approx(1 / 3) and np.isnan(J[2, 2]) and J[0, 2] == 0
    assert mdvar.offdiag_mean(J[:2, :2]) == pytest.approx(1 / 3)
    B = np.array([[1, 1, 0, 0]], bool)
    assert mdvar.jaccard_matrix(A, B)[:, 0].tolist()[:2] == [1.0, pytest.approx(1 / 3)]


def test_lag_and_within_between():
    rep = np.array([0, 0, 0, 1, 1, 1])
    M = np.array([[1, 0], [1, 0], [0, 1], [1, 0], [0, 1], [0, 1]], bool)
    J = mdvar.jaccard_matrix(M)
    lj = mdvar.lag_jaccard(J, rep, lags=(1, 2, 5))
    assert lj[1] == pytest.approx((1 + 0 + 0 + 1) / 4) and lj[2] == pytest.approx(0.0) and np.isnan(lj[5])
    w, b = mdvar.within_between(J, rep)
    assert 0 <= w <= 1 and 0 <= b <= 1


def test_clusters():
    M = np.zeros((20, 40), bool)
    M[:10, :20] = True
    M[10:, 20:] = True
    J = mdvar.jaccard_matrix(M)
    cl = mdvar.cluster_counts(J, cutoffs=(0.4,))
    assert cl[0.4] == (2, 2)


def test_exp_vs_frames():
    L = 20
    pairs = np.array([[0, 10], [1, 12], [2, 15]], np.int32)
    M = np.array([[1, 1, 0], [0, 0, 1]], bool)
    exp = np.array([[0, 10], [5, 19]], np.int32)
    j = mdvar.exp_vs_frames(M, pairs, exp, L)
    assert j[0] == pytest.approx(1 / 3) and j[1] == 0


def test_partial_spearman_and_boot():
    rng = np.random.default_rng(1)
    z = rng.normal(size=80)
    x = z + 0.1 * rng.normal(size=80)
    y = z + 0.1 * rng.normal(size=80)
    assert mdvar.partial_spearman(x, y) > 0.9
    assert abs(mdvar.partial_spearman(x, y, z)) < 0.4
    pt, lo, hi, n = mdvar.boot_corr(x, y, None, B=100)
    assert lo <= pt <= hi and n == 80
