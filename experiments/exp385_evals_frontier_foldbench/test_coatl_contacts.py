"""Check ranking budgets and malformed-output handling for direct Coatl contacts."""

import json

import pytest

from coatl_contacts import extract_final_pairs, make_contact_request, parse_contacts


def test_contact_budget_does_not_refill_from_excess_output() -> None:
    content = json.dumps({"contacts": [[1, 8], [1, 8], [2, 9], [3, 10], [4, 10], [1, 10]], "recognition": "none"})
    pairs, _, audit = parse_contacts(content, 10)
    assert pairs == [(0, 7), (1, 8), (2, 9), (3, 9)]
    assert audit["duplicate_pairs"] == 1
    assert audit["over_budget_pairs"] == 1


def test_optional_fence_preserves_contact_ranking() -> None:
    pairs, _, _ = parse_contacts('```json\n{"contacts": [[2,10], [1,8]], "recognition": "none"}\n```', 10)
    assert pairs == [(1, 9), (0, 7)]


@pytest.mark.parametrize("content", ['{"contacts": [[1,8]]', 'Use a structure predictor.',
                                    '{"contacts": [[0,8], [3,4]], "recognition": "none"}'])
def test_malformed_contacts_are_not_repaired(content: str) -> None:
    with pytest.raises(ValueError):
        parse_contacts(content, 10)


def test_prompt_contains_only_sequence_and_task_information() -> None:
    request = make_contact_request("ACDEFGHIKL", "cb8")
    user = request["messages"][1]["content"]
    assert "top 5 distinct" in user
    assert "1-10: ACDEFGHIKL" in user
    assert request["tools"] == []
    assert request["max_reasoning_tokens"] > 0


def test_permissive_sensitivity_retains_order_and_does_not_refill_or_repair() -> None:
    # At L=12 only the first six complete pair mentions are eligible. The seventh
    # is valid but must not replace an invalid/duplicate slot in that prefix.
    text = 'Here: {"contacts": [[2,10], [1,2], [2,10], [-1,9], [3,11], [4,20], [1,9], [5,'
    assert extract_final_pairs(text, 12) == ([(1, 9), (2, 10)], 7)
    with pytest.raises(ValueError):
        parse_contacts(text, 12)
