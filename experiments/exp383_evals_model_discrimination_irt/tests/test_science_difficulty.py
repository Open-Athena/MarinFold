"""Offline calibrator safeguards: no zero-filling or reserved-reference queries."""

import json

import numpy as np
import pytest

from analyze import Instrument
from science_difficulty import estimate, unique_labels
from science_expansion_analysis import candidate_design


def test_unavailable_probe_consumes_attempt_without_changing_posterior() -> None:
    active = np.arange(10)
    train = np.tile([0.0, 1.0] * 5, (12, 1))
    point = Instrument(np.linspace(-2, 2, 10), np.ones(10), np.linspace(-1, 1, 12), 0.0, 0)
    allowed = set(range(9))
    design = candidate_design([point], train, "bank_matched", allowed)
    zero = estimate(design, active, allowed, {}, "fixed_information")
    missing = estimate(design, active, allowed, {str(zero["next_model_ordinal"]): None}, "fixed_information")
    assert missing["attempts"] == 1 and missing["observed_grades"] == 0
    assert missing["difficulty_b"] == zero["difficulty_b"]
    assert missing["next_model_ordinal"] != zero["next_model_ordinal"]
    with pytest.raises(ValueError, match="eligible"):
        estimate(design, active, allowed, {"9": 1}, "fixed_information")
    with pytest.raises(ValueError, match="binary"):
        estimate(design, active, allowed, {"0": True}, "fixed_information")


def test_duplicate_labels_are_not_silently_repaired() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"10":0,"10":1}', object_pairs_hook=unique_labels)
