"""Guard leakage boundaries, ranking coordinates, invalid outputs and spend recovery."""

import copy
import json

import pytest

from protocol import (
    MODEL_SPECS,
    charged_or_reserved,
    is_gateway_budget_rejection,
    make_request,
    parse_response,
    reserve_cost,
)

MODEL = "openai/gpt-6.2-astra"


def valid_response() -> dict:
    """Construct a ranked response with known one-based contact coordinates."""
    return {"model": MODEL, "provider": "OpenAI", "choices": [{
        "finish_reason": "stop", "message": {"content": json.dumps({
            "contacts": [[3, 15], [1, 7]], "recognition": "none"})}}]}


def test_rank_and_index_are_preserved() -> None:
    pairs, _, audit = parse_response(valid_response(), MODEL, 20)
    assert pairs == [(2, 14), (0, 6)]
    assert audit["raw_pair_count"] == 2


@pytest.mark.parametrize("pairs", [
    [[0, 6]], [[1, 21]], [[9, 3]], [[1, 6]],
    [[True, 7]], [[1.0, 7]], [[1, 7, 0.8]], [],
])
def test_completely_invalid_predictions_are_rejected(pairs: list) -> None:
    response = valid_response()
    response["choices"][0]["message"]["content"] = json.dumps({"contacts": pairs, "recognition": "none"})
    with pytest.raises(ValueError):
        parse_response(response, MODEL, 20)


def test_invalid_pairs_are_counted_and_valid_ranking_survives() -> None:
    response = valid_response()
    response["choices"][0]["message"]["content"] = json.dumps({
        "contacts": [[3, 15], [0, 8], [1, 6], [3, 15], [True, 9], [1, 7]], "recognition": "none"})
    pairs, _, audit = parse_response(response, MODEL, 20)
    assert pairs == [(2, 14), (0, 6)]
    assert audit == {"raw_pair_count": 6, "out_of_bounds_pairs": 1, "short_separation_pairs": 1,
                     "duplicate_pairs": 1, "noninteger_pairs": 1, "over_budget_pairs": 0}


def test_excess_pairs_cannot_expand_the_rank_budget() -> None:
    response = valid_response()
    pairs = [[i, j] for i in range(1, 21) for j in range(i + 6, 21)][:41]
    response["choices"][0]["message"]["content"] = json.dumps({"contacts": pairs, "recognition": "none"})
    parsed, _, audit = parse_response(response, MODEL, 20)
    assert parsed == [(i - 1, j - 1) for i, j in pairs[:40]]
    assert audit["over_budget_pairs"] == 1 and audit["raw_pair_count"] == 41


@pytest.mark.parametrize("mutation", ["tool", "retrieval", "truncation", "route", "model", "refusal", "error"])
def test_unauditable_responses_are_rejected(mutation: str) -> None:
    response = valid_response()
    message = response["choices"][0]["message"]
    if mutation == "tool":
        message["tool_calls"] = [{"function": {"name": "web_search"}}]
    elif mutation == "retrieval":
        message["annotations"] = [{"type": "url_citation"}]
    elif mutation == "truncation":
        response["choices"][0]["finish_reason"] = "length"
    elif mutation == "route":
        response["provider"] = "Azure"
    elif mutation == "model":
        response["model"] = "openai/other"
    elif mutation == "refusal":
        message["refusal"] = "Cannot comply"
    else:
        response["error"] = {"message": "Provider failed"}
    with pytest.raises(ValueError):
        parse_response(response, MODEL, 20)


def test_interrupted_and_unknown_billing_retain_reservation() -> None:
    intent = {"reservation_usd": 1.5}
    assert charged_or_reserved(intent, None) == 1.5
    assert charged_or_reserved(intent, {"cost_usd": None, "status": "http_error"}) == 1.5
    assert charged_or_reserved(intent, {"cost_usd": 0.25}) == 0.25
    for cost in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            charged_or_reserved(intent, {"cost_usd": cost})


def test_request_has_only_sequence_and_explicit_no_tool_controls() -> None:
    target = {"input_seq": "ACDEFGHIKLMNPQRSTVWY", "stem": "8abc_A",
              "eval_set": "eval-test", "contacts": [[1, 8]], "resolved": [1, 8]}
    original = copy.deepcopy(target)
    for model in MODEL_SPECS:
        request = make_request(target["input_seq"], model)
        text = json.dumps(request)
        assert "8abc" not in text and "eval-test" not in text and "resolved" not in text
        assert request["tools"] == [] and request["tool_choice"] == "none"
        assert request["plugins"] == [] and ":online" not in request["model"]
        assert request["provider"]["allow_fallbacks"] is False
        assert reserve_cost(request, {"prompt": "0.000008", "completion": "0.00004"}) > 32768 * .00004
    assert target == original


def test_only_unambiguous_gateway_rejections_are_safe_to_repeat() -> None:
    error = {"error": {"code": 402, "metadata": {
        "reason": "in_flight_budget_exhausted", "provider_name": None}}}
    assert is_gateway_budget_rejection(402, error)
    assert not is_gateway_budget_rejection(500, error)
    error["error"]["metadata"]["provider_name"] = "OpenAI"
    assert not is_gateway_budget_rejection(402, error)
    error["error"]["metadata"] = {}
    assert not is_gateway_budget_rejection(402, error)
