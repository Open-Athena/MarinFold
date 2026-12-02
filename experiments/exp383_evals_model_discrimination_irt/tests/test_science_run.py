import asyncio
import importlib
import json
import threading
from decimal import Decimal
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def science():
    pytest.importorskip("rolloutengine", reason="Requires pinned science environment")
    return importlib.import_module("science_run")


def model(transport: str = "native") -> dict:
    return {
        "ordinal": 0,
        "model": "fake/model",
        "provider_name": "fake",
        "provider_tag": "fake/route",
        "tool_transport": transport,
        "completion_parameter": "max_tokens",
        "context_length": 32768,
        "max_tokens": 8192,
        "pricing": {"input_reserve_rate": ".000001", "prompt": ".000001", "completion": ".000002", "request": "0"},
    }


def options() -> dict:
    return {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "shell",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
                },
            }
        ]
    }


def test_cancelled_async_post_keeps_receipt_and_reservation(science, tmp_path: Path) -> None:
    async def scenario():
        posted = asyncio.Event()
        count = 0

        async def handler(request):
            nonlocal count
            if request.method == "GET":
                return httpx.Response(200, json={"data": {"usage": 0, "limit_remaining": 100}})
            count += 1
            posted.set()
            await asyncio.Event().wait()

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            ledger = science.Ledger(tmp_path / "ledger.sqlite3", "test", Decimal(45))
            cell = science.Cell(tmp_path, 0, model(), client, ledger, Decimal(0), threading.Event())
            req = science.ModelRequest(({"role": "user", "content": "a task"},), options())
            task = asyncio.create_task(cell(req))
            await posted.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(RuntimeError, match="Ended episode"):
                await cell(req)
            assert count == 1 and Decimal(ledger.summary()["unresolved_reserve_usd"]) > 0
            receipts = list((tmp_path / "receipts").glob("*.json"))
            assert len(receipts) == 1 and json.loads(receipts[0].read_bytes())["status"] == "transport_uncertain"

    asyncio.run(scenario())


def test_native_tools_and_reasoning_linkage_survive_next_request(science, tmp_path: Path) -> None:
    async def scenario():
        bodies = []

        async def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": {"usage": 0, "limit_remaining": 100}})
            bodies.append(json.loads(request.content))
            answer = {
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "shell", "arguments": '{"command":"pwd"}'}}
                ],
                "reasoning_details": [{"type": "reasoning.text", "text": "private reasoning"}],
            }
            if len(bodies) == 2:
                answer = {"content": '{"answer":42}'}
            return httpx.Response(
                200,
                json={
                    "provider": "fake",
                    "model": "fake/model",
                    "choices": [{"finish_reason": "tool_calls" if len(bodies) == 1 else "stop", "message": answer}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "cost": 0.001},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            ledger = science.Ledger(tmp_path / "ledger.sqlite3", "test", Decimal(45))
            cell = science.Cell(tmp_path, 0, model(), client, ledger, Decimal(0), threading.Event())
            first = await cell(science.ModelRequest(({"role": "user", "content": "task"},), options()))
            second = await cell(
                science.ModelRequest(
                    (
                        {"role": "user", "content": "task"},
                        first.message,
                        {"role": "tool", "tool_call_id": "c1", "content": "/app"},
                    ),
                    options(),
                )
            )
            assert second.message["content"] == '{"answer":42}' and cell.tool_calls == 1
            assert bodies[0]["tools"][:-1] == options()["tools"]
            assert bodies[0]["tools"][-1]["function"]["name"] == "submit_answer"
            assert bodies[0]["tool_choice"] == "required"
            assert bodies[1]["messages"][-2]["reasoning_details"][0]["text"] == "private reasoning"
            assert ledger.summary()["physical_intents"] == 2

    asyncio.run(scenario())


def test_text_submission_tracks_delivered_json_even_for_wrong_values(science, tmp_path: Path) -> None:
    async def scenario():
        async def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": {"usage": 0, "limit_remaining": 100}})
            return httpx.Response(
                200,
                json={
                    "provider": "fake",
                    "model": "fake/model",
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": 'Result:\n```json\n{"answer":0}\n```'}}
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "cost": 0.001},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            ledger = science.Ledger(tmp_path / "ledger.sqlite3", "test", Decimal(45))
            cell = science.Cell(tmp_path, 0, model("text"), client, ledger, Decimal(0), threading.Event())
            turn = await cell(science.ModelRequest(({"role": "user", "content": "task"},), options()))
            assert json.loads(turn.message["content"]) == {"answer": 0}
            assert cell.last_content == turn.message["content"] and cell.fault is None

    asyncio.run(scenario())


def test_carry_import_preserves_original_baseline_and_unknown_cost(science, tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    new = tmp_path / "new"
    new.mkdir()
    old = science.Ledger(parent / "ledger.sqlite3", "old", Decimal(45))
    old.baseline(Decimal("1.23"), "fingerprint")
    old.reserve(0, 0, Decimal(1), Decimal(0), Decimal(100))
    old.reserve(1, 0, Decimal(1), Decimal(0), Decimal(100))
    old.complete(1, 0, Decimal(".3"), "served", "receipt")
    (parent / "operator_pause.json").write_text(json.dumps({"driver_active": False, "owned_active_sandboxes": 0}))
    digest = science.snapshot_parent(parent, new)
    ledger = science.seed_ledger(new, {"parent_ledger_sha256": digest})
    assert ledger.baseline(Decimal(8), "fingerprint") == Decimal("1.23")
    assert ledger.summary()["known_cost_usd"] == "0.3" and ledger.summary()["unresolved_reserve_usd"] == "1"
    with pytest.raises(science.BudgetStop):
        ledger.reserve(0, 0, Decimal(44), Decimal(0), Decimal(100))
    assert all(i < 0 for i, _ in ledger.pairs())
    again = science.seed_ledger(new, {"parent_ledger_sha256": digest})
    assert again.summary() == ledger.summary()
    # A further amendment must not turn existing negative carry rows back into
    # current positive IDs or double-count them.
    (new / "operator_pause.json").write_text(json.dumps({"driver_active": False, "owned_active_sandboxes": 0}))
    third = tmp_path / "third"
    third.mkdir()
    nested = science.snapshot_parent(new, third)
    carried = science.seed_ledger(third, {"parent_ledger_sha256": nested})
    assert carried.summary() == ledger.summary() and all(i < 0 for i, _ in carried.pairs())
    assert carried.baseline(Decimal(9), "fingerprint") == Decimal("1.23")
