# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from conftest import make_synth
from exp375 import repro375 as rp
from exp375.report import run_analysis
from exp375 import aggregate as ag


def test_brier_vs_frames_identity_bruteforce():
    rng = np.random.default_rng(0)
    frames = rng.random((600, 50)) < rng.random(50)       # [T frames, pairs]
    f = frames.mean(0); q = rng.random(50)
    brute = ((q[None] - frames) ** 2).mean(0)
    assert np.allclose(rp.brier_vs_frames(q, f), brute, atol=1e-12)
    c = 0.3
    assert np.isclose(rp.const_brier_sum(50, f.sum(), c), ((c - frames) ** 2).mean(0).sum())


def test_climatology_narrow_vs_all_universe():
    # all-pairs base rate tiny -> clim Brier tiny; narrow universe near 0.25
    rng = np.random.default_rng(1)
    U = 5000; f = np.zeros(U); nz = rng.random(U) < 0.04; f[nz] = rng.uniform(0.1, 0.9, nz.sum())
    for mask, lo, hi in ((np.ones(U, bool), 0.0, 0.08), (nz, 0.15, 0.3)):
        c = f[mask].mean(); assert lo < c * (1 - c) < hi


def test_split_59_21():
    s = np.random.default_rng(2).random(80)
    conf, thr = rp.split_confident(s)
    assert conf.sum() == 59 and (~conf).sum() == 21 and s[~conf].max() < thr < s[conf].min()
    c2, _ = rp.split_confident(s, threshold=thr); assert (c2 == conf).all()


def test_bins_edges_and_zero():
    p = np.array([0, 0.004, 0.005, 0.02, 0.1, 0.3, 0.9, 1.0])
    b = rp.edge_bins(p, rp.DEFAULT_EDGES)
    assert b.tolist() == [0, 0, 1, 2, 4, 6, 12, 12] and len(rp.DEFAULT_EDGES) - 1 == 13
    f = np.array([0, 1, 0, 0, 1, 1, 1, 1.0]); S = rp.calib_stats(p, f, f, rp.DEFAULT_EDGES)[None]
    c1 = rp.calibration_curves(S, rp.DEFAULT_EDGES, B=20, include_zero=True)
    c0 = rp.calibration_curves(S, rp.DEFAULT_EDGES, B=20, include_zero=False)
    assert c1.n_raw[0] == 2 and np.isclose(c1.y_md[0], 0.5) and c0.n_w[0] == 1 and np.isclose(c0.y_md[0], 1.0)


def test_jaccard_and_entropy():
    L = 20; iu, ju = ag_u(L)
    sid = np.array([0, 0, 1, 1, 2]); idx = np.array([0, 1, 0, 1, 5])
    j = rp.mean_pairwise_jaccard(sid, idx, 3, len(iu))
    assert np.isclose(j, (1 + 0 + 0) / 3)   # (0,1) identical, others disjoint
    assert rp.mean_entropy_bits(np.array([0, 0.5, 1.0])) == 0.5   # (1 bit)/2 sampled pairs


def ag_u(L):
    return ag.eligible_pairs(L)


def test_conditions_and_repro_pipeline(tmp_path):
    p = make_synth(tmp_path, temps=(0.7, 1.0, 1.3), md=True)
    # temperature-namespaced analysis
    r = run_analysis(p.with_temperature(1.0), "pilot", B=30, rollout_reps=3, make_plots=False)
    assert (tmp_path / "data" / "T1.00" / "REPORT.md").exists() and r["N"] == 64
    res = rp.run_repro(p, "pilot30", B=40, jaccard_max_samples=30)
    out = tmp_path / "data" / "repro375"
    for f in ("REPORT.md", "brier_table.parquet", "universe_diagnostic.parquet", "calibration_curves.parquet", "confidence_scores.parquet"):
        assert (out / f).exists(), f
    assert (tmp_path / "plots" / "repro375" / "calibration_md_pooled.png").exists()
    tab = res["tab"]; t = tab[(tab.split_method == "jaccard") & (tab.group == "all") & (tab.aggregation == "per_protein")]
    clim = t.set_index(["universe", "forecaster"]).value
    assert clim[("md", "clim_protein")] > clim[("all", "clim_protein")]     # narrow universe has higher base rate
    assert set(res["curves"]["T"]) == {0.7, 1.0, 1.3}
    assert "Original vs reproduced" in (out / "REPORT.md").read_text()
    sc = res["scores"]; assert sc.conf_jaccard.sum() + (~sc.conf_jaccard).sum() == 3
