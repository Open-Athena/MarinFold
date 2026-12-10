from pathlib import Path

import numpy as np

from analyze import KINDS, fit
from parameter_uncertainty import hessian, parameter_vector
from science_irt import common_scores, load_science, source_folds

HERE = Path(__file__).resolve().parents[1]


def test_science_irt_keeps_observed_panel_mapping_and_missingness() -> None:
    y, g, active, roster = load_science(HERE / "data/science_tools_v4")
    assert y.shape == (31, 14)
    assert list(active) == [0, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    assert np.isfinite(y).sum() == 291
    assert np.nansum(y) == 141
    assert [r["model"] for r in roster if not r["included"]] == [2, 5]
    assert len(np.unique(g)) == 7


def test_full_science_fits_are_identified_and_have_positive_local_curvature() -> None:
    y, _, _, _ = load_science(HERE / "data/science_tools_v4")
    for kind in KINDS:
        point = fit(y, kind)
        np.testing.assert_allclose(point.theta.sum(), 0, atol=1e-12)
        np.testing.assert_allclose(np.log(point.slope).sum(), 0, atol=1e-12)
        np.linalg.cholesky(hessian(parameter_vector(point, kind), y, kind))


def test_every_science_source_is_held_out_exactly_once() -> None:
    _, g, _, _ = load_science(HERE / "data/science_tools_v4")
    folds = source_folds(g)
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(31))
    for train, test in folds:
        assert not set(g[train]) & set(g[test])


def test_paired_scores_exclude_both_methods_probes_and_all_missing_labels() -> None:
    labels = np.array([1.0, 0.0, np.nan, 1.0])
    left = np.array([0.0, 1.0, 0.5, 0.8])
    right = np.array([0.0, 1.0, 0.2, 0.6])
    baseline = np.full(4, 0.5)
    result = common_scores(labels, left, right, baseline, (0,), (1,))
    assert result["n"] == 1
    np.testing.assert_allclose(result["1pl_brier_sum"], 0.04)
    np.testing.assert_allclose(result["model_2pl_brier_sum"], 0.16)
    np.testing.assert_allclose(result["respondent_mean_brier_sum"], 0.25)
    none = common_scores(labels, left, right, baseline, (0, 1), (3,))
    assert none["n"] == 0
