"""Check frozen native requests and scientific integrity of the two new arms."""

import json

import pytest

from protocol import (
    MODEL_SPECS,
    ROOT,
    digest,
    make_request,
    make_variant_request,
    parse_structure_response,
    read_json,
)


def response(coords: list, **message_fields: object) -> dict:
    """Make a provider-shaped coordinate response for boundary tests."""
    return {"model": "openai/gpt-6.2-astra", "provider": "OpenAI", "choices": [{
        "finish_reason": "stop", "message": {"content": json.dumps({
            "ca_coordinates": coords, "recognition": "none"}), **message_fields}}]}


def test_original_protocol_requests_unchanged() -> None:
    targets = read_json(ROOT / "data/targets.json")
    for stage, filename in (("pilot", "protocol.json"), ("round2", "round2_protocol.json")):
        frozen = read_json(ROOT / "data" / filename)
        for target in (t for t in targets if t["stage"] == stage):
            for model in MODEL_SPECS:
                assert digest(make_request(target["input_seq"], model, frozen["max_tokens"])) == frozen["request_sha256"][target["stem"]][model]


@pytest.mark.parametrize("stage", ["cb8", "structure"])
def test_variants_remain_tool_free_and_anonymous(stage: str) -> None:
    request = make_variant_request("ACDEFGHIKLMN", "openai/gpt-6.2-astra", stage, 65536)
    assert request["tools"] == [] and request["plugins"] == [] and request["tool_choice"] == "none"
    assert not request["provider"]["allow_fallbacks"]
    text = json.dumps(request["messages"])
    assert "pyconfind" not in text and "FoldBench" not in text
    assert "Do not browse" in text and "execute code" in text


def test_coordinate_frame_and_geometry_are_not_repaired() -> None:
    coords = [[1000, -2, 1.3], [0, 0, 0], [0, 0, 0]]
    actual, _, audit = parse_structure_response(response(coords), "openai/gpt-6.2-astra", 3)
    assert actual == coords
    assert audit["strict_coordinate_compliance"]


def test_short_coordinate_array_is_fixed_prefix_not_realigned() -> None:
    coords = [[1, 2, 3], [4, 5, 6]]
    actual, _, audit = parse_structure_response(response(coords), "openai/gpt-6.2-astra", 5)
    assert actual == coords
    assert audit["missing_tail_coordinates"] == 3 and not audit["strict_coordinate_compliance"]


@pytest.mark.parametrize("coords,error", [
    ([], "coordinate_count"),
    ([[0, 0, 0], [1, 2]], "invalid_coordinate"),
    ([[0, 0, 0], [True, 2, 3]], "invalid_coordinate"),
    ([[0, 0, 0], [float("nan"), 2, 3]], "invalid_coordinate"),
])
def test_incomplete_or_nonnumeric_structures_fail(coords: list, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        parse_structure_response(response(coords), "openai/gpt-6.2-astra", 2)


def test_structure_does_not_accept_tool_calls() -> None:
    with pytest.raises(ValueError, match="tool_or_retrieval"):
        parse_structure_response(response([[0, 0, 0]], tool_calls=[{"id": "x"}]), "openai/gpt-6.2-astra", 1)
