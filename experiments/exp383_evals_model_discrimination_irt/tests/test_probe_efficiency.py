import inspect

import numpy as np
import pytest
from scipy.stats import binomtest

from analyze import Instrument, objective
from parameter_uncertainty import hessian, laplace_anchors
from probe_efficiency import (
    CONFIDENCE,
    DESIGN_GRID,
    choose,
    conditioned,
    make_design,
    normalized,
    simulate,
    stopping,
    target_summary,
    trajectory,
)


def design_fixture(prior: str = "bank_matched"):
    theta = np.linspace(-2, 2, 5)
    instrument = Instrument(theta, np.ones(5), np.empty(0), 0.0, 0)
    rng = np.random.default_rng(383)
    b = rng.normal(0, 2, 100)
    p = 1 / (1 + np.exp(-(theta[None, :] - b[:, None])))
    y = rng.binomial(1, p).astype(float)
    return make_design([instrument], y, np.ones(5), prior, DESIGN_GRID)


@pytest.mark.parametrize("kind", ["1pl", "model_2pl"])
def test_exact_hessian_matches_gradient_finite_difference(kind: str) -> None:
    y = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, np.nan], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    size = len(y) + 2 + (2 if kind == "model_2pl" else 0)
    x = np.random.default_rng(5).normal(0, 0.2, size)
    step = 1e-5
    numerical = np.column_stack(
        [
            (objective(x + np.eye(size)[j] * step, y, kind)[1] - objective(x - np.eye(size)[j] * step, y, kind)[1])
            / (2 * step)
            for j in range(size)
        ]
    )
    np.testing.assert_allclose(hessian(x, y, kind), numerical, atol=1e-7, rtol=1e-7)


def test_laplace_retains_parameter_uncertainty_at_a_response_ceiling() -> None:
    draws = laplace_anchors(np.ones((50, 5)), "model_2pl", 32, 383)
    assert np.std([d.theta[0] for d in draws]) > 0
    for draw in draws:
        assert abs(draw.theta.sum()) < 1e-12
        assert abs(np.log(draw.slope).sum()) < 1e-12
        assert np.all(draw.slope > 0)


def test_rank_variance_selector_matches_exact_binary_preposterior_risk() -> None:
    d = design_fixture()
    w = d.prior
    risk = []
    for m in range(len(d.costs)):
        probability = float((w * d.probability[..., m]).sum())
        yes = normalized(np.log(w) + d.log_success[..., m])
        no = normalized(np.log(w) + d.log_failure[..., m])
        risk.append(
            probability * target_summary(d, yes, "rank")["variance"]
            + (1 - probability) * target_summary(d, no, "rank")["variance"]
        )
    selected = choose(d, w, set(), "adaptive_rank", np.random.default_rng(1))
    assert selected == int(np.argmin(risk))
    assert "outcomes" not in inspect.signature(choose).parameters


def test_zero_budget_and_missing_probes_cannot_create_information() -> None:
    d = design_fixture()
    rows = trajectory(d, np.full(5, np.nan), "adaptive_rank", 383)
    assert [r["k"] for r in rows] == list(range(6))
    assert all(r["observed"] == 0 for r in rows)
    for r in rows:
        np.testing.assert_allclose(r["weights"], d.prior, atol=1e-15)
    assert not stopping(rows, "rank")["reached"]
    assert rows[0]["cost"] == 0 and rows[-1]["cost"] == 5


def test_stopping_uses_earliest_sparse_posterior_confidence() -> None:
    d = design_fixture()
    rows = trajectory(d, np.ones(5), "fixed_information", 2)
    stop = stopping(rows, "q")
    eligible = [r["k"] for r in rows if r["summaries"]["q"]["tolerance_mass"] >= CONFIDENCE]
    assert stop["k"] == (eligible[0] if eligible else 5)
    assert stop["reached"] == bool(eligible)
    assert len(set(rows[-1]["used"])) == 5
    assert rows[-1]["withheld_n"] == 0


def test_matched_known_truth_coverage_is_not_significantly_below_nominal() -> None:
    d = design_fixture()
    y, truth = simulate(d, 400, "matched_prior", 383)
    covered = 0
    for row, t in zip(y, truth, strict=True):
        observed = row.copy()
        observed[3:] = np.nan
        summary = target_summary(d, conditioned(d, observed), "q")
        covered += summary["low90"] <= t["q"] <= summary["high90"]
    assert binomtest(covered, len(truth), p=0.9, alternative="less").pvalue > 0.001


def test_prior_and_simulation_population_are_explicit() -> None:
    diffuse = design_fixture("diffuse")
    bank = design_fixture("bank_matched")
    assert not np.allclose(diffuse.prior, bank.prior)
    for population in ("matched_prior", "bank_population", "ability_spanning"):
        y, truth = simulate(bank, 20, population, 4)
        assert y.shape == (20, 5) and np.isin(y, [0, 1]).all()
        assert all(0 <= t["rank"] <= 1 and 0 <= t["q"] <= 1 for t in truth)
    with pytest.raises(ValueError):
        simulate(bank, 2, "unknown", 4)
