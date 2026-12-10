import concurrent.futures
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from analyze import evaluate, grouped_split
from collect import BudgetStop, Ledger, classify
from prepare import source_components
from tests.test_collection import instrument, item, payload


def test_atomic_reservations_cannot_overbook_from_concurrent_callers(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db", "protocol", Decimal(1))

    def reserve_one(i: int) -> bool:
        try:
            return ledger.reserve(i, 0, Decimal("0.1"), Decimal(0), Decimal(100))
        except BudgetStop:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        admitted = list(executor.map(reserve_one, range(30)))
    assert sum(admitted) == 10
    assert Decimal(ledger.summary()["upper_accounted_usd"]) == 1


def test_overcharge_is_preserved_and_raised_not_hidden(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db", "protocol", Decimal(1))
    ledger.reserve(0, 0, Decimal("0.1"), Decimal(0), Decimal(100))
    with pytest.raises(RuntimeError):
        ledger.complete(0, 0, Decimal("0.2"), "graded", "digest")
    assert Decimal(ledger.summary()["known_cost_usd"]) == Decimal("0.2")


def test_source_aliases_and_exact_passages_form_one_component() -> None:
    mappings = [
        {
            "task_id": "a",
            "source_page_url": "https://fixture.invalid/a",
            "source_page_sha256": "h0",
            "passage_sha256": "p0",
        },
        {
            "task_id": "b",
            "source_page_url": "https://fixture.invalid/b",
            "source_page_sha256": "h0",
            "passage_sha256": "p1",
        },
        {
            "task_id": "c",
            "source_page_url": "https://fixture.invalid/c",
            "source_page_sha256": "h2",
            "passage_sha256": "p1",
        },
        {
            "task_id": "d",
            "source_page_url": "https://fixture.invalid/c#section",
            "source_page_sha256": "h3",
            "passage_sha256": "p3",
        },
        {
            "task_id": "e",
            "source_page_url": "https://fixture.invalid/e",
            "source_page_sha256": "h4",
            "passage_sha256": "p4",
        },
    ]
    components = source_components(mappings)
    assert len({components[key] for key in "abcd"}) == 1
    assert components["a"] != components["e"]
    assert components == source_components(list(reversed(mappings)))


@pytest.mark.parametrize("choice", [None, "not an object", {"finish_reason": "stop", "message": []}])
def test_invalid_response_shapes_are_missing_not_exception_or_zero(choice: object) -> None:
    data = {**payload(instrument()), "choices": [choice]}
    assert classify(data, item(), instrument()) == ("response_invalid", None)


def test_duplicate_json_choice_keys_are_not_accepted() -> None:
    data = payload(instrument(), '{"choice":"A","choice":"D"}')
    assert classify(data, item(), instrument()) == ("format_failure", None)


def test_no_observation_reference_is_excluded_from_rank_metrics() -> None:
    rng = np.random.default_rng(5)
    y = rng.binomial(1, 0.5, (40, 8)).astype(float)
    groups = np.arange(40)
    missing_item = grouped_split(groups, 383)[1][0]
    y[missing_item] = np.nan
    # The first held-out partition deliberately contains an unobserved item.
    rows, _ = evaluate(y, groups, np.ones_like(y), 5, 383, "repeated", (2, 8))
    for row in rows:
        assert row["available_reference_items"] <= row["test_items"]
        assert row["complete_reference_items"] == row["available_reference_items"]
    assert any(row["available_reference_items"] < row["test_items"] for row in rows)
