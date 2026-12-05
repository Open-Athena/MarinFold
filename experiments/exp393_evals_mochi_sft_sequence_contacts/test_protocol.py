"""Check indexing, unresolved residues, ranking ties, and native tool transport."""

import json
from pathlib import Path

import pytest

from harvest_outputs import select_output
from run_sessions import parse_completion
from score import score_pairs


def test_precision_uses_full_length_and_resolved_candidates() -> None:
    record = {"L": 20, "resolved": [0, 1, 2, 7, 8, 19],
              "contacts": [[0, 7, 0.001], [1, 8, 0.2], [2, 19, 0.5], [0, 19, 0.0009]]}
    # Invalid/unresolved pairs don't consume a slot; duplicate ranks retain the first occurrence.
    pairs = [(3, 20), (4, 20), (1, 8), (1, 8), (2, 9), (1, 20)]
    metrics = score_pairs(pairs, record)
    assert metrics["all_L5"] == 3 / 4
    assert metrics["all_L2"] == 3 / 10


def test_unlisted_zero_ties_are_exp389_semantics() -> None:
    record = {"L": 10, "resolved": list(range(10)), "contacts": [[0, 6, 1.0]]}
    assert score_pairs([], record)["all_L5"] == 0.5
    assert score_pairs([], record, listed_only=True)["all_L5"] == 0.0


def test_native_parser_does_not_execute_calls_inside_reasoning() -> None:
    raw = '<|start_think|>Consider <tool_call>{"name":"bad","arguments":{}}</tool_call><|end_think|>'
    raw += '<tool_call>{"name":"Bash","arguments":{"command":"python -c \\\"print(1)\\\""}}</tool_call><|eom_id|>'
    message = parse_completion(raw, 4)
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0]["function"]["name"] == "Bash"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["command"] == 'python -c "print(1)"'
    assert "bad" in message["reasoning_content"]


def test_unfinished_reasoning_is_not_a_final_answer() -> None:
    with pytest.raises(ValueError, match="Unterminated"):
        parse_completion("<|start_think|>not finished", 0)


def test_collects_files_outside_requested_subdirectory(tmp_path: Path) -> None:
    source = tmp_path / "protein_abc_contacts.txt"
    source.write_text("1 7 0.9\n")
    assert select_output(tmp_path, source.name) == source
    nested = tmp_path / "protein_abc"
    nested.mkdir()
    (nested / source.name).write_text("2 8 0.8\n")
    with pytest.raises(ValueError, match="Conflicting"):
        select_output(tmp_path, source.name)
    assert select_output(tmp_path, source.name, preferred=nested / source.name) == nested / source.name
