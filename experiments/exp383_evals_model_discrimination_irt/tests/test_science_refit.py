"""Source-separated expanded calibration and paired-reference refit checks."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from analyze import Instrument
from science_expansion_analysis import candidate_design, replay_candidates
from science_refit import grouped_folds, load_bank, paired_ranges


def test_grouped_folds_cover_items_once_without_splitting_a_source() -> None:
    groups = np.array([0] * 9 + [1] * 4 + [2, 3, 4, 5, 6, 7, 8, 9])
    folds = grouped_folds(groups, 5, 11)
    assert sorted(np.concatenate([test for _, test in folds])) == list(range(len(groups)))
    for train, test in folds:
        assert set(groups[train]).isdisjoint(groups[test])
        assert set(train) | set(test) == set(range(len(groups)))
    other = grouped_folds(groups, 5, 11)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, other))


def test_expanded_bank_keeps_original_unobserved_respondents_unfitted() -> None:
    base = Path(__file__).resolve().parents[1] / "data"
    y, groups, active = load_bank(base / "science_tools_v4", base / "science_expansion100_v1")
    assert y.shape == (131, 14)
    assert np.isfinite(y).sum() == 1211
    assert len(np.unique(groups)) == 107
    assert not {2, 5}.intersection(active)
    assert set(groups[:31]).isdisjoint(groups[31:])


def test_source_paired_ranges_recover_known_method_loss_difference() -> None:
    rows = []
    for policy in ("fixed_information", "shared_1pl_fixed", "adaptive_rank", "random"):
        for kind, loss in [("1pl", 0.1), ("model_2pl", 0.3)]:
            for k in (0, 1, 2, 4, 8):
                for item in range(3):
                    rows.append(
                        {
                            "prior": "bank_matched",
                            "policy": policy,
                            "fit": kind,
                            "k": k,
                            "item": item,
                            "source_group": item,
                            "reference_n": 1,
                            "brier_sum": loss,
                            "baseline_brier_sum": 0.2,
                        }
                    )
    ranges = paired_ranges(rows, 2, 30)
    for r in ranges:
        if r["contrast"] == "model2pl_minus_1pl":
            assert np.isclose(r["delta_brier"], 0.2)
            assert np.isclose(r["low025"], 0.2) and np.isclose(r["high975"], 0.2)


def test_shared_panel_uses_same_queries_for_distinct_estimators() -> None:
    train = np.tile([0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0], (20, 1))
    first = Instrument(np.linspace(-2, 2, 10), np.ones(10), np.linspace(-1, 1, 20), 0.0, 0)
    second = replace(first, slope=np.linspace(0.5, 2, 10))
    allowed = set(range(9))
    left = candidate_design([first], train, "bank_matched", allowed)
    right = candidate_design([second], train, "bank_matched", allowed)
    shared = replace(right, fixed_order=left.fixed_order)
    outcomes = np.array([0.0, 1.0, 0.0, 1.0, np.nan, 0.0, 1.0, 1.0, 0.0, np.nan])
    a = replay_candidates(left, outcomes, allowed, "fixed_information", 4)
    b = replay_candidates(shared, outcomes, allowed, "fixed_information", 4)
    assert [r["used"] for r in a] == [r["used"] for r in b]
    assert all(9 not in r["used"] for r in a + b)
    assert not np.allclose(a[-1]["predictions"], b[-1]["predictions"])
