import csv
from pathlib import Path

import numpy as np
import pytest

from analyze import Instrument
from probe_efficiency import make_design
from science_expansion_analysis import candidate_design, refit_secondary, replay_candidates, reserved_score


def test_reference_labels_are_rejected_before_any_probe_selection() -> None:
    instrument = Instrument(np.linspace(-3, 3, 10), np.ones(10), np.zeros(4), 0.0, 0)
    train = np.array([[0] * 5 + [1] * 5, [0] * 6 + [1] * 4, [0] * 4 + [1] * 6, [0] * 5 + [1] * 5], dtype=float)
    design = make_design([instrument], train, np.ones(10), "bank_matched")
    candidates = np.array([0.0, np.nan, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, np.nan, np.nan])
    allowed = set(range(8))
    trace = replay_candidates(design, candidates, allowed, "adaptive_rank", 383)
    for r in trace:
        assert set(r["used"]) <= allowed
        assert len(set(r["used"])) == r["k"]
        assert r["observed_probes"] <= r["k"]
    assert trace[-1]["observed_probes"] == 7
    leaked = candidates.copy()
    leaked[8] = 1
    with pytest.raises(ValueError, match="masked BEFORE selection"):
        replay_candidates(design, leaked, allowed, "adaptive_rank", 383)


def test_fixed_design_uses_candidate_only_information_before_reserved_models() -> None:
    instrument = Instrument(np.linspace(-3, 3, 10), np.ones(10), np.zeros(4), 0.0, 0)
    train = np.array([[0] * 5 + [1] * 5, [0] * 6 + [1] * 4, [0] * 4 + [1] * 6, [0] * 5 + [1] * 5], dtype=float)
    allowed = {0, 1, 2, 3, 4, 5, 6, 7}
    design = candidate_design([instrument], train, "bank_matched", allowed)
    assert set(design.fixed_order[:8]) == allowed
    assert set(design.fixed_order[8:]) == {8, 9}


def test_secondary_fit_does_not_invent_difficulty_for_unobserved_item(tmp_path: Path) -> None:
    calibration = np.array([[0.0, 1.0], [1.0, 0.0]])
    refit_secondary(calibration, np.full((1, 2), np.nan), np.arange(2), tmp_path)
    with (tmp_path / "full_fit_items.csv").open() as f:
        rows = list(csv.DictReader(f))
    missing = [r for r in rows if r["item"] == "2"]
    assert len(missing) == 2
    assert all(r["estimate_status"] == "unobserved_item_no_estimate" for r in missing)
    assert all(r["map_b"] == "" and r["conditional_mean_b"] == "" for r in missing)


def test_fixed_reference_scores_do_not_remove_candidate_probes_or_impute_missing() -> None:
    labels = np.array([1.0, 0.0, np.nan, 1.0])
    p = np.array([0.99, 0.99, 0.5, 0.8])
    r = reserved_score(labels, p, [2, 3])
    assert r["n"] == 1
    np.testing.assert_allclose(r["brier_sum"], 0.04)
    assert reserved_score(labels, p, [2])["n"] == 0
