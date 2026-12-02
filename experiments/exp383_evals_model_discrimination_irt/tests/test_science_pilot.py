"""Native-engine tests run under the separately pinned science environment."""

import importlib
import json
import threading
from decimal import Decimal

import httpx
import pytest


@pytest.fixture
def science():
    pytest.importorskip("rolloutengine", reason="Requires pinned native science environment")
    return importlib.import_module("science_pilot")


def shell_options() -> dict:
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        ]
    }


def test_text_shell_roundtrip_preserves_command_and_observation(science) -> None:
    text = "```bash\npython3 -c 'print(7*6)'\n```"
    turn = science.parse_turn(text, shell_options(), {"prompt_tokens": 12, "completion_tokens": 8}, "case-1")
    call = turn.message["tool_calls"][0]
    assert call["id"] == "case-1"
    assert json.loads(call["function"]["arguments"])["command"] == "python3 -c 'print(7*6)'"
    converted = science.text_messages((turn.message, {"role": "tool", "tool_call_id": "case-1", "content": "42"}))
    assert converted[-2] == {"role": "assistant", "content": text}
    assert converted[-1] == {"role": "user", "content": "Shell result:\n42"}
    assert turn.usage.prompt_tokens == 12 and turn.stop_reason == "tool_calls"


@pytest.mark.parametrize("text", ['{"answer":42}', "Some prose\n```bash\nwhoami\n```", '```json\n{"answer":42}\n```'])
def test_only_entire_bash_block_executes_no_final_repairs(science, text: str) -> None:
    turn = science.parse_turn(text, shell_options(), {"prompt_tokens": 1, "completion_tokens": 2})
    assert turn.message == {"role": "assistant", "content": text}
    assert turn.stop_reason == "stop"


def test_repeated_command_still_has_distinct_physical_call_identity(science) -> None:
    text = "```bash\npwd\n```"
    a = science.parse_turn(text, shell_options(), {"prompt_tokens": 1, "completion_tokens": 1}, "turn-0")
    b = science.parse_turn(text, shell_options(), {"prompt_tokens": 1, "completion_tokens": 1}, "turn-1")
    assert a.message["tool_calls"][0]["id"] != b.message["tool_calls"][0]["id"]


def test_unsupported_tool_interface_rejected_before_execution(science) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        science.parse_turn("```bash\npwd\n```", {}, {"prompt_tokens": 1, "completion_tokens": 1})


def quoted_model() -> dict:
    return {
        "ordinal": 0,
        "model": "fake/model",
        "provider_name": "fake",
        "provider_tag": "fake/route",
        "completion_parameter": "max_tokens",
        "context_length": 32768,
        "max_tokens": 16384,
        "pricing": {"input_reserve_rate": "0.000001", "prompt": "0.000001", "completion": "0.000002", "request": "0"},
    }


def test_ambiguous_post_is_missing_reserved_and_never_resampled(science, tmp_path) -> None:
    posts = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": {"usage": 0, "limit_remaining": 100}})
        posts.append(request)
        raise httpx.ReadTimeout("ambiguous", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ledger = science.Ledger(tmp_path / "ledger.sqlite3", "test", Decimal(45))
        cell = science.CellModel(tmp_path, 0, quoted_model(), client, ledger, Decimal(0), threading.Event())
        request = science.ModelRequest(({"role": "user", "content": "a task"},), shell_options())
        with pytest.raises(RuntimeError, match="not usable"):
            cell.call(request)
        with pytest.raises(RuntimeError, match="already ended"):
            cell.call(request)
        summary = ledger.summary()
        assert len(posts) == 1 and summary["physical_intents"] == 1
        assert Decimal(summary["known_cost_usd"]) == 0
        assert Decimal(summary["unresolved_reserve_usd"]) > 0
        assert cell.fault == "transport_uncertain"


def test_budget_refusal_precedes_post(science, tmp_path) -> None:
    posts = []

    def handler(request):
        if request.method == "POST":
            posts.append(request)
        return httpx.Response(200, json={"data": {"usage": 0, "limit_remaining": 100}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ledger = science.Ledger(tmp_path / "ledger.sqlite3", "test", Decimal(".001"))
        stop = threading.Event()
        cell = science.CellModel(tmp_path, 0, quoted_model(), client, ledger, Decimal(0), stop)
        request = science.ModelRequest(({"role": "user", "content": "a task"},), shell_options())
        with pytest.raises(science.BudgetStop):
            cell.call(request)
        assert not posts and ledger.summary()["physical_intents"] == 0
        assert stop.is_set()
