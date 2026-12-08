# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

from exp375 import aggregate as ag
from exp375 import bootstrap as bs
from exp375 import convergence as cv
from exp375 import metrics as mt
from exp375.config import Paths
from exp375.report import run_analysis
from scipy.stats import rankdata


def mk_hist(counts, y, N):
    return ag.hist_from_counts(np.asarray(counts), np.asarray(y), N)


# ---------------------------------------------------------------- indexing / aggregation
def test_eligible_pairs_separation_and_resolved():
    i, j = ag.eligible_pairs(10)
    assert (j - i).min() == 6 and (5 not in (j - i)) and len(i) == 4 + 3 + 2 + 1
    res = np.ones(10, bool); res[0] = False
    i, j = ag.eligible_pairs(10, res)
    assert 0 not in i and len(i) == 6


def test_canonical_pairs_symmetry_duplicates():
    out = ag.canonical_pairs(np.array([[7, 1], [1, 7], [1, 7], [3, 3], [2, 9]]))
    assert out.tolist() == [[1, 7], [2, 9]]


def _raw(samples, L=20):
    con = [np.array(s, np.int32).reshape(-1, 2) for s in samples]
    off = np.concatenate([[0], np.cumsum([len(c) for c in con])])
    return ag.RawSamples(np.arange(len(samples)), off, np.concatenate(con), np.ones(len(samples), bool),
                         np.zeros(len(samples), np.int32))


def test_aggregation_hand_computed_p():
    L = 20
    iu, ju = ag.eligible_pairs(L)
    # sample0: (1,8) twice + reversed (8,1) -> one; (2,7) is sep 5 -> dropped; (0,19)
    raw = _raw([[(1, 8), (8, 1), (1, 8), (2, 7), (0, 19)], [(1, 8)], [], [(0, 19), (3, 12)]], L)
    sid, idx, ndrop = ag.sample_pair_index(raw, L, iu, ju)
    assert ndrop == 1
    c = ag.counts_upto(sid, idx, 4, len(iu))
    code = lambda a, b: int(np.where((iu == a) & (ju == b))[0][0])
    assert c[code(1, 8)] == 2 and c[code(0, 19)] == 2 and c[code(3, 12)] == 1 and c.sum() == 5
    # nested subset: first 2 samples
    c2 = ag.counts_upto(sid, idx, 2, len(iu))
    assert c2[code(1, 8)] == 2 and c2[code(0, 19)] == 1 and c2[code(3, 12)] == 0
    # p over full universe, includes zeros
    df = ag.pairs_frame(iu, ju, c, 4, np.zeros(len(iu)))
    assert len(df) == len(iu) and df.p.max() == 0.5 and (df["count"] == 0).sum() == len(iu) - 3


def test_labels_drop_outside_universe():
    iu, ju = ag.eligible_pairs(20)
    y, dropped = ag.labels_from_reference(np.array([[8, 1], [1, 8], [2, 7], [0, 19]]), iu, ju, 20)
    assert y.sum() == 2 and dropped == 1


def test_sha_verification_flags_incomplete(synth_root):
    p = Paths(synth_root)
    d = p.raw / "syn0_A"
    (d / "batch_00001.json").write_text('{"sha256": "bad"}')
    raw = ag.load_raw(d)
    assert raw.n == 32 and raw.flags["incomplete_batches"] == ["batch_00001.npz"]
    assert ag.load_raw(d, verify=False).n == 64


def test_load_raw_rejects_samples_of_two_run_configs(synth_root):
    d = Paths(synth_root).raw / "syn0_A"
    side = d / "batch_00001.json"
    side.write_text(side.read_text().replace('"abc"', '"other"'))
    with pytest.raises(ValueError, match="2 run configs"):
        ag.load_raw(d)


# ---------------------------------------------------------------- binning / Brier
def test_bin_edges():
    sp = mt.BinSpec("fixed10", 10)
    assert sp.index.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # p=k/10 -> right-closed bins
    sp = mt.BinSpec("fixed10", 20)
    assert sp.index[0] == 0 and sp.index[1] == 1 and sp.index[2] == 1 and sp.index[3] == 2 and sp.index[20] == 10
    sp = mt.BinSpec("fixed10", 1000)
    assert sp.index[100] == 1 and sp.index[101] == 2 and sp.index[1000] == 10 and sp.index[300] == 3


def test_brier_hand_example_and_upstream_formula():
    counts = np.array([0, 0, 2, 4, 1, 4]); y = np.array([0, 1, 1, 1, 0, 0]); N = 4
    p = counts / N
    expected = np.mean((p - y) ** 2)  # same formula as upstream exp368 analyze_candidates (np.mean((p-y)**2))
    r = mt.evaluate(mk_hist(counts, y, N)[None], N, None, "pooled")
    assert np.isclose(r["brier"][0], expected)
    assert np.isclose(r["brier_clim_pooled"][0], 0.5 * 0.5)
    assert np.isclose(r["bss_pooled"][0], 1 - expected / 0.25)


@pytest.mark.parametrize("scheme", ["pooled", "per_protein"])
def test_decomposition_identity(scheme):
    rng = np.random.default_rng(1)
    N = 37
    hist = []
    for _ in range(6):
        U = rng.integers(200, 900); q = rng.beta(0.3, 3, U)
        c = rng.binomial(N, q); y = rng.random(U) < np.clip(q * 1.3, 0, 1)
        hist.append(mk_hist(c, y, N))
    r = mt.evaluate(np.stack(hist), N, None, scheme)
    assert abs(r["brier"][0] - (r["rel_fixed10"][0] - r["res_fixed10"][0] + r["unc"][0] + r["resid_fixed10"][0])) < 1e-12
    # exact bins: no within-bin residual, identity BS = REL - RES + UNC to 1e-12
    assert abs(r["resid_exact"][0]) < 1e-12 if "resid_exact" in r else True
    assert abs(r["brier"][0] - (r["rel_exact"][0] - r["res_exact"][0] + r["unc"][0])) < 1e-12
    assert abs(r["resid_fixed10"][0]) > 1e-9  # binned version really needs the correction term


def test_per_protein_scheme_equals_mean_of_protein_briers():
    rng = np.random.default_rng(2); N = 16
    hs = [mk_hist(rng.binomial(N, rng.random(n) ** 3), rng.random(n) < 0.1, N) for n in (50, 300, 1000)]
    H = np.stack(hs)
    r = mt.evaluate(H, N, None, "per_protein"); t = mt.per_protein_table(H, N, ["a", "b", "c"])
    assert np.isclose(r["brier"][0], t.brier.mean()) and np.isclose(r["auroc"][0], t.auroc.mean())
    assert np.isclose(r["brier_clim_protein"][0], t.brier_clim_protein.mean())
    rp = mt.evaluate(H, N, None, "pooled")
    assert np.isclose(rp["brier"][0], np.average(t.brier, weights=t.n_pairs))


def test_auroc_ap_against_bruteforce():
    rng = np.random.default_rng(3); N = 8
    c = rng.binomial(N, rng.random(400) ** 2); y = (rng.random(400) < c / N * 0.8 + 0.05).astype(int)
    h = mk_hist(c, y, N)
    ranks = rankdata(c); n1, n0 = y.sum(), (1 - y).sum()
    auc = (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    assert np.isclose(mt.auroc_hist(h), auc)
    ap = 0.0; order = np.unique(c)[::-1]; prev_r = 0
    for t in order:
        sel = c >= t; tp = (y[sel] == 1).sum(); r = tp / n1
        ap += (r - prev_r) * tp / sel.sum(); prev_r = r
    assert np.isclose(mt.ap_hist(h), ap)


def test_sharpness_bins():
    N = 20
    c = np.array([0, 0, 1, 2, 19, 20]); y = np.array([0, 1, 0, 1, 1, 1])
    sc = mt.sharpness_counts(mk_hist(c, y, N)[None], N)[0].sum(-1)
    assert sc[0] == 2 and sc[1] == 1 and sc[2] == 1 and sc[19] == 1 and sc[21] == 1 and sc[20] == 0 and sc.sum() == 6


# ---------------------------------------------------------------- calibrated generator, bootstrap
def calibrated_population(P=40, N=20, seed=0):
    """p_hat drawn first, y ~ Bernoulli(p_hat): perfectly calibrated by construction."""
    rng = np.random.default_rng(seed); H = []
    for _ in range(P):
        U = rng.integers(300, 1500)
        k = rng.binomial(N, rng.beta(0.4, 4, U)); y = rng.random(U) < k / N
        H.append(mk_hist(k, y, N))
    return np.stack(H), N


def test_calibrated_generator_rel_near_zero_and_diagonal_in_ci():
    H, N = calibrated_population()
    bt = bs.protein_bootstrap(H, N, "per_protein", B=400, seed=1)
    assert bt["point"]["rel_exact"] < 2e-4 and bt["point"]["bss"] > 0
    T = bt["point"]["T_fixed10"]; n, mp, of = mt.reliability_curve(T, mt.BinSpec("fixed10", N))
    olo_hi, mlo_hi = bs.bin_ci(bt["reps"]["T_fixed10"])
    inside = [(olo_hi[0][b] <= mp[b] <= olo_hi[1][b]) or (olo_hi[0][b] - 0.02 <= mp[b] <= olo_hi[1][b] + 0.02)
              for b in range(11) if n[b] > 0.005 * n.sum()]
    assert len(inside) >= 4
    assert np.mean(inside) >= 0.8


def test_bootstrap_reproducible_and_seed_matters():
    H, N = calibrated_population(P=15)
    a = bs.protein_bootstrap(H, N, "per_protein", B=100, seed=5)["reps"]["brier"]
    b = bs.protein_bootstrap(H, N, "per_protein", B=100, seed=5)["reps"]["brier"]
    c = bs.protein_bootstrap(H, N, "per_protein", B=100, seed=6)["reps"]["brier"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_bootstrap_ci_coverage_sanity():
    """Draw many 'studies' of 30 proteins from a population; 95% CI should cover the population mean ~95%."""
    rng = np.random.default_rng(10); N = 10
    pop_b = rng.beta(2, 20, 5000)  # population of protein-level mean-Brier-like values via synthetic hist
    cover = 0; trials = 120
    pop = []
    for q in pop_b:
        U = 200; k = rng.binomial(N, rng.beta(0.5, 5, U)); y = rng.random(U) < np.clip(q * 5, 0, 1) * k / N
        pop.append(mk_hist(k, y, N))
    pop = np.stack(pop); truth = mt.evaluate(pop, N, None, "per_protein")["brier"][0]
    for t in range(trials):
        s = pop[rng.choice(len(pop), 30)]
        lo, hi = bs.protein_bootstrap(s, N, "per_protein", B=300, seed=t)["ci"]["brier"]
        cover += lo <= truth <= hi
    assert 0.85 <= cover / trials <= 1.0


def test_bca_and_paired():
    H, N = calibrated_population(P=12)
    bt = bs.protein_bootstrap(H, N, "per_protein", B=200, seed=0, bca=True)
    lo, hi = bt["bca"]["brier"]; assert lo < bt["point"]["brier"] < hi
    # B = worse predictions (shrunk toward 0): paired difference significantly nonzero
    H2 = H.copy(); H2[:, :, :] = 0
    for k in range(N + 1):
        H2[:, 0, :] += H[:, k, :] if k == 0 else 0
        H2[:, k // 2, :] += H[:, k, :] if k > 0 else 0
    res = bs.paired_bootstrap(H, H2, N, N, list("abcdefghijkl"), list("abcdefghijkl"), B=300)
    assert res["brier"]["diff"] < 0 and res["brier"]["hi"] < 0 and res["_n_proteins"] == 12
    res2 = bs.paired_bootstrap(H, H, N, N, list("abcdefghijkl"), list("abcdefghijkl"), B=100)
    assert res2["brier"]["diff"] == 0 and res2["brier"]["lo"] == 0


# ---------------------------------------------------------------- convergence
def test_unbiased_brier_correction():
    rng = np.random.default_rng(0); U = 400; n = 8
    q = rng.beta(0.5, 3, U); y = (rng.random(U) < q).astype(float)
    true_bs = np.mean((q - y) ** 2)
    plug, unb = [], []
    for _ in range(4000):
        c = rng.binomial(n, q)
        plug.append(np.mean((c / n - y) ** 2)); unb.append(cv.unbiased_brier(c, y, n))
    bias_theory = np.mean(q * (1 - q)) / n
    assert abs(np.mean(plug) - true_bs - bias_theory) < 5e-4 and bias_theory > 5e-3
    assert abs(np.mean(unb) - true_bs) < 5e-4
    # matches evaluate()
    c = rng.binomial(n, q)
    assert np.isclose(mt.evaluate(mk_hist(c, y, n)[None], n, None, "pooled")["brier_unbiased"][0], cv.unbiased_brier(c, y, n))


def test_nested_subset_consistency(synth_root):
    p = Paths(synth_root)
    raw = ag.load_raw(p.raw / "syn0_A")
    ref = np.load(p.reference / "syn0_A.npz"); L = len(ref["resolved"])
    iu, ju = ag.eligible_pairs(L, ref["resolved"])
    sid, idx, _ = ag.sample_pair_index(raw, L, iu, ju)
    U = len(iu)
    c16, c32, c64 = (ag.counts_upto(sid, idx, n, U).astype(int) for n in (16, 32, 64))
    assert (c16 <= c32).all() and (c32 <= c64).all() and c64.sum() > c32.sum() > 0
    # first 32 from one batch-file == subset of all
    raw1 = ag.load_raw(p.raw / "syn0_A", verify=False)
    assert np.array_equal(raw1.sample_index, np.arange(64))
    rec = cv.protein_convergence(sid, idx, np.zeros(U, np.uint8), U, 64, (16, 32))
    assert set(rec) == {16, 32, 64} and rec[64]["rmse"] == 0 and rec[16]["rmse"] > rec[32]["rmse"] * 0.5
    reps = cv.sample_bootstrap_brier(sid, idx, np.zeros(U, np.uint8), U, 64, R=12, seed=0)
    assert reps.shape == (12,) and reps.std() > 0


# ---------------------------------------------------------------- end to end
def test_full_pipeline_synthetic(synth_root):
    p = Paths(synth_root)
    r = run_analysis(p, "pilot", B=100, rollout_reps=10)
    assert r["N"] == 64 and len(r["ids"]) == 3 and not r["excluded"]
    for f in ("protein_metrics.parquet", "headline_metrics.parquet", "calibration_bins.parquet",
              "bootstrap_replicates.parquet", "convergence.parquet", "sharpness.parquet", "REPORT.md", "provenance.json"):
        assert (p.summaries / f).exists(), f
    for f in ("A_reliability_per_protein.png", "B_prediction_distribution.pdf", "C_brier_bss.png", "D_convergence.png"):
        assert (p.figures / f).exists(), f
    pairs = pd.read_parquet(p.pairs / "syn0_A.parquet")
    assert list(pairs.columns) == ["i", "j", "count", "n_samples", "p", "y"] and (pairs.j - pairs.i >= 6).all()
    h = r["headline"]; b = h[(h.aggregation == "per_protein") & (h.subgroup == "all") & (h.metric == "bss")].iloc[0]
    assert b.estimate > 0.3 and b.lo <= b.estimate <= b.hi  # synthetic sampler is informative and calibrated
    assert (p.summaries / "pairs" / "syn1_A.parquet").exists()
    prov = (p.summaries / "provenance.json").read_text(); assert "rev0" in prov


def test_pipeline_with_fewer_samples_than_available(synth_root):
    r = run_analysis(Paths(synth_root), "pilot", n=32, B=50, rollout_reps=5, make_plots=False)
    assert r["N"] == 32 and len(r["ids"]) == 3 and not r["excluded"]
