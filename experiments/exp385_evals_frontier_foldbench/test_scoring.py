"""Verify the real evaluator's resolved-residue and sparse-ranking behavior."""

import numpy as np
import pandas as pd

from analyze import (
    canonical_metrics,
    paired_inference_attempts,
    rank_matrix,
    tie_expected_r,
)


def test_canonical_scorer_ignores_unresolved_and_short_separation_pairs() -> None:
    cm = canonical_metrics()
    # Two true contacts among 15 resolved residues, with an unresolved position 7.
    truth = cm.true_matrix(16, [[0, 8, .2], [2, 15, .001], [1, 9, .0009], [3, 6, .4]])
    resolved = np.array([i for i in range(16) if i != 7])
    pi, pj, sep = cm.resolved_pairs(resolved)
    score = rank_matrix(16, [[0, 7], [0, 8], [1, 9], [2, 15]])
    rows = cm.metric_rows(score, truth, pi, pj, sep, 16, with_precision=True)
    r = next(row for row in rows if row["range"] == "all" and row["cut"] == "R")
    assert r["n_true"] == 2
    assert r["precision"] == .5
    assert len(rows) == 20


def test_zero_tail_sensitivity_has_analytic_expectation() -> None:
    cm = canonical_metrics()
    truth = cm.true_matrix(10, [[0, 6, .2], [0, 9, .4]])
    pi, pj, sep = cm.resolved_pairs(np.arange(10))
    score = rank_matrix(10, [[0, 6]])
    expected, coverage = tie_expected_r(score, truth, pi, pj, sep, 6)
    # Ten candidate pairs, one correctly ranked positive; one remaining true
    # contact among nine zero-score pairs supplies 1/9 expected second-rank hits.
    assert np.isclose(expected, (1 + 1 / 9) / 2)
    assert coverage == .5


def test_provider_failure_does_not_create_a_model_accuracy_gap() -> None:
    attempts = pd.DataFrame([
        {"stem": "a", "model": "openai", "status": "valid", "error": None},
        {"stem": "a", "model": "anthropic", "status": "gateway_rejected", "error": "402"},
        {"stem": "b", "model": "openai", "status": "valid", "error": None},
        {"stem": "b", "model": "anthropic", "status": "invalid_output", "error": "finish_length"},
    ])
    kept, excluded = paired_inference_attempts(attempts)
    assert kept.stem.tolist() == ["b", "b"]
    assert excluded.stem.tolist() == ["a", "a"]
