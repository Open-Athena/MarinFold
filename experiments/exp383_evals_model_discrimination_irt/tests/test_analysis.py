import inspect
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from analyze import (
    GRID,
    Instrument,
    evaluate,
    fit,
    grouped_split,
    objective,
    posterior,
    posterior_summary,
    probe,
    rank_metrics,
    resamples,
    select_probe,
    source_bootstrap,
)


def known_instrument() -> Instrument:
    return Instrument(np.array([-3.0, -1.0, 1.0, 3.0]), np.ones(4), np.empty(0), 0.0, 0)


@pytest.mark.parametrize("kind", ["1pl", "model_2pl"])
def test_gradient_matches_independent_numerical_derivative(kind: str) -> None:
    y = np.array([[1.0, 0.0, np.nan, 1.0], [0.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    n = len(y) + y.shape[1] - 1 + (y.shape[1] - 1 if kind == "model_2pl" else 0)
    x = np.random.default_rng(383).normal(0, 0.15, n)
    _, analytic = objective(x, y, kind)
    numeric = approx_fprime(x, lambda z: objective(z, y, kind)[0], 1e-6)
    np.testing.assert_allclose(analytic, numeric, atol=2e-5, rtol=2e-5)


def test_one_pl_common_panel_has_exact_count_sufficiency() -> None:
    a = posterior(known_instrument(), np.array([1.0, 1.0, 0.0, 0.0]))
    b = posterior(known_instrument(), np.array([0.0, 0.0, 1.0, 1.0]))
    assert np.array_equal(a, b)
    easy = posterior_summary(posterior(known_instrument(), np.ones(4)))[0]
    hard = posterior_summary(posterior(known_instrument(), np.zeros(4)))[0]
    assert easy < 0 < hard


def test_one_pl_different_panels_need_ability_adjustment() -> None:
    low = posterior_summary(posterior(known_instrument(), np.array([1.0, 0.0, np.nan, np.nan])))[0]
    high = posterior_summary(posterior(known_instrument(), np.array([np.nan, np.nan, 1.0, 0.0])))[0]
    assert high > low + 2


def test_model_discrimination_uses_weighted_success_not_raw_count() -> None:
    instrument = Instrument(np.zeros(2), np.array([0.5, 2.0]), np.empty(0), 0.0, 0)
    low_weight_success = posterior_summary(posterior(instrument, np.array([1.0, 0.0])))[0]
    high_weight_success = posterior_summary(posterior(instrument, np.array([0.0, 1.0])))[0]
    assert high_weight_success < low_weight_success


@pytest.mark.parametrize("outcome", [0.0, 1.0, np.nan])
def test_extreme_and_missing_posteriors_are_proper(outcome: float) -> None:
    p = posterior(known_instrument(), np.full(4, outcome))
    assert np.isfinite(p).all() and abs(p.sum() - 1) < 1e-12
    mean, low, high = posterior_summary(p)
    assert GRID[0] < low < mean < high < GRID[-1]


@pytest.mark.parametrize("kind", ["1pl", "model_2pl"])
def test_fit_identification_and_signal_recovery(kind: str) -> None:
    rng = np.random.default_rng(98)
    theta = np.linspace(-2, 2, 8)
    b = rng.normal(0, 1.5, 240)
    probability = 1 / (1 + np.exp(-(theta[None, :] - b[:, None])))
    y = rng.binomial(1, probability).astype(float)
    instrument = fit(y, kind)
    assert abs(instrument.theta.sum()) < 1e-12
    assert abs(np.log(instrument.slope).sum()) < 1e-12
    assert (instrument.slope > 0).all()
    assert np.corrcoef(instrument.theta, theta)[0, 1] > 0.95
    assert np.corrcoef(instrument.difficulty, b)[0, 1] > 0.8
    if kind == "1pl":
        assert np.array_equal(instrument.slope, np.ones(8))


def test_unobserved_respondent_is_not_misrepresented_as_calibrated() -> None:
    with pytest.raises(ValueError):
        fit(np.array([[1.0, np.nan], [0.0, np.nan]]), "1pl")


def test_adaptive_selector_cannot_inspect_hidden_responses() -> None:
    assert "truth" not in inspect.signature(select_probe).parameters
    instrument = known_instrument()
    prior = posterior(instrument, np.full(4, np.nan))
    chosen = select_probe(
        instrument, prior, set(), "information_per_dollar", np.array([1.0, 0.01, 1.0, 1.0]), np.random.default_rng(1)
    )
    assert chosen == 1


def test_missing_probe_counts_against_budget_and_never_becomes_zero() -> None:
    rows = probe(known_instrument(), np.full(4, np.nan), np.ones(4), "spanning", (1, 4), 12)
    prior = posterior_summary(posterior(known_instrument(), np.full(4, np.nan)))[0]
    assert rows[1]["missing_probes"] == 4 and rows[1]["observed_probes"] == 0
    assert rows[1]["difficulty"] == prior
    assert rows[1]["prospective_cost"] == 4


def test_withheld_prediction_excludes_all_attempted_respondents() -> None:
    rows = probe(known_instrument(), np.array([1.0, 0.0, 1.0, 0.0]), np.ones(4), "random", (2, 4), 31)
    assert rows[0]["withheld_n"] == 2 and len(rows[0]["used"]) == 2
    assert rows[1]["withheld_n"] == 0 and rows[1]["brier_sum"] == 0
    assert rows[1]["logloss_sum"] == 0


def test_source_split_never_crosses_duplicated_original_groups() -> None:
    groups = np.repeat(np.arange(20), 3)
    sample = source_bootstrap(groups, np.random.default_rng(89))
    train, test = grouped_split(groups[sample], 383)
    assert not set(groups[sample][train]) & set(groups[sample][test])
    assert set(train) | set(test) == set(range(len(sample)))
    assert len(test) >= 0.1 * len(sample)


def test_delete_source_jackknife_removes_whole_cluster() -> None:
    groups = np.repeat(np.arange(5), 4)
    samples = resamples(groups, "jackknife", 30, 383)
    assert len(samples) == 5
    for g, sample in enumerate(samples):
        assert len(sample) == 16 and g not in groups[sample]


def test_rank_metrics_preserve_ties_and_undefined_cases() -> None:
    result = rank_metrics(np.array([1.0, 1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0, 3.0]))
    assert result["kendall_tau_b"] == 1 and result["inversions"] == 0
    assert result["comparable_pairs"] == 5
    assert rank_metrics(np.ones(5), np.arange(5))["spearman"] is None


def test_full_offline_pipeline_uses_paired_splits_and_no_network(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    theta = np.linspace(-2, 2, 8)
    b = rng.normal(0, 1.5, 80)
    y = rng.binomial(1, 1 / (1 + np.exp(-(theta[None, :] - b[:, None])))).astype(float)
    groups = np.repeat(np.arange(20), 4)
    rows, instruments = evaluate(y, groups, np.ones_like(y) * 0.001, 2, 383, "repeated", (2, 4, 8))
    assert len(rows) == 2 * 2 * 3 * 3
    assert len(instruments) == 2 * 2 * 8
    for r in rows:
        if r["budget"] == 8:
            assert r["withheld_n"] == 0 and r["withheld_brier"] is None
            assert r["spearman"] == pytest.approx(1)
        else:
            assert r["withheld_n"] > 0 and r["withheld_logloss"] >= 0
    for rep in range(2):
        subset = [r for r in rows if r["replicate"] == rep]
        assert len({(r["train_items"], r["test_items"], r["train_sources"], r["test_sources"]) for r in subset}) == 1
