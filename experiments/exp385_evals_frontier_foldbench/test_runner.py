"""Test durable accounting and non-execution of model output at the HTTP boundary."""

import asyncio
import json
from pathlib import Path

import httpx

from protocol import read_json, write_json
from run import finish_some, ledger, request_one


def test_archived_empty_response_keeps_full_unknown_cost(tmp_path: Path) -> None:
    failed = tmp_path / "artifacts/service_failures/cb8_round2/example/model-0"
    replay = tmp_path / "artifacts/cb8_round2/example/model"
    write_json(failed / "intent.json", {"reservation_usd": 2.7})
    write_json(failed / "result.json", {"cost_usd": None})
    write_json(replay / "intent.json", {"reservation_usd": 2.7})
    write_json(replay / "result.json", {"cost_usd": .3})
    total, count = ledger("cb8_round2", tmp_path)
    assert total == 3 and count == 2


def test_slow_prediction_does_not_hold_completed_slots() -> None:
    async def run_test() -> None:
        release = asyncio.Event()
        short = asyncio.create_task(asyncio.sleep(0))
        long = asyncio.create_task(release.wait())
        remaining = await finish_some([short, long])
        assert remaining == [long] and short.done() and not long.done()
        release.set()
        await long

    asyncio.run(run_test())


def test_preinference_rejection_is_durable_and_not_retried(tmp_path: Path) -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(402, json={"error": {"code": 402, "metadata": {
            "reason": "in_flight_budget_exhausted", "provider_name": None}}})

    async def run_test() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await request_one(client, {"stem": "anonymous", "L": 20},
                              "openai/gpt-6.2-astra", {"model": "openai/gpt-6.2-astra"}, tmp_path)

    asyncio.run(run_test())
    assert len(requests) == 1
    result = read_json(tmp_path / "result.json")
    assert result["status"] == "gateway_rejected" and result["cost_usd"] == 0
    assert (tmp_path / "response.txt").exists()
    assert not (tmp_path / "prediction.json").exists()


def test_tool_output_is_saved_but_never_executed(tmp_path: Path) -> None:
    output = {"model": "openai/gpt-6.2-astra", "provider": "OpenAI",
              "usage": {"cost": .25}, "choices": [{"finish_reason": "stop", "message": {
                  "tool_calls": [{"function": {"name": "python", "arguments": "raise RuntimeError()"}}],
                  "content": json.dumps({"contacts": [[1, 8]], "recognition": "none"})}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=output)

    async def run_test() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await request_one(client, {"stem": "anonymous", "L": 20},
                              "openai/gpt-6.2-astra", {"model": "openai/gpt-6.2-astra"}, tmp_path)

    asyncio.run(run_test())
    result = read_json(tmp_path / "result.json")
    assert result["status"] == "invalid_output"
    assert result["error"] == "tool_or_retrieval_output"
    assert result["cost_usd"] == .25
    assert read_json(tmp_path / "response.json") == output
    assert not (tmp_path / "prediction.json").exists()
