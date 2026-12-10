import json
from collections import deque
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from collect import BudgetStop, Ledger, collect_one, result_path
from finalize_retry import finalize
from prepare import PROFILE, canonical, sha, write_once
from retry_collect import (
    MAX_ATTEMPTS,
    AttemptLedger,
    backoff,
    critical_failure,
    export_selected,
    next_work,
    read_with_backoff,
    retryable,
    run,
    scheduled_attempt,
)
from tests.test_collection import instrument, item, payload


def legacy(root: Path, status_code: int = 429, n_items: int = 1) -> tuple[dict, dict]:
    model = instrument()
    cohort = canonical([item(i) for i in range(n_items)])
    protocol = {
        "profile": PROFILE,
        "cohort_sha256": sha(cohort),
        "panel": [model],
        "temperature": 0,
        "top_p": 1,
        "dispatch_ceiling_usd": "80",
        "code_sha256": {
            name: sha(Path(__file__).parents[1].joinpath(name).read_bytes()) for name in ("prepare.py", "collect.py")
        },
    }
    write_once(root / "protocol.json", canonical(protocol))
    write_once(root / "cohort.json", cohort)
    ledger = Ledger(root / "ledger.sqlite3", sha(canonical(protocol)), Decimal(80))
    ledger.baseline(Decimal(100), "fixture-key")
    ledger.reserve(0, 0, reservation := Decimal("0.1"), Decimal(0), Decimal(250))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code, json={"error": {"code": status_code}} if status_code != 200 else payload(model)
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = collect_one(client, root, item(), model, protocol)
    path = result_path(root, 0, 0)
    ledger.complete(
        0,
        0,
        None if record["actual_cost_usd"] is None else Decimal(record["actual_cost_usd"]),
        record["status"],
        sha(path.read_bytes()),
    )
    policy = {
        "dispatch_ceiling_usd": "80",
        "original_ledger_sha256": sha((root / "ledger.sqlite3").read_bytes()),
        "collection_protocol_sha256": sha(canonical(protocol)),
    }
    assert reservation == Decimal("0.1")
    return protocol, policy


def test_read_only_metadata_backoff_does_not_retry_auth_failures() -> None:
    waits = []
    calls = []

    def read() -> int:
        calls.append(1)
        if len(calls) < 3:
            response = httpx.Response(429, request=httpx.Request("GET", "https://fixture.invalid/key"))
            response.raise_for_status()
        return 4

    assert read_with_backoff(read, waits.append) == 4
    assert len(calls) == 3 and len(waits) == 2 and max(waits) <= 8

    def denied() -> None:
        httpx.Response(403, request=httpx.Request("GET", "https://fixture.invalid/key")).raise_for_status()

    with pytest.raises(httpx.HTTPStatusError):
        read_with_backoff(denied, waits.append)
    assert len(waits) == 2


def test_isolated_missing_frames_are_not_retried_or_made_global_failures() -> None:
    record = {"status": "response_invalid", "http_status": 200, "payload": None}
    assert not retryable(record) and not critical_failure(record)
    assert retryable({**record, "http_status": 502})
    assert critical_failure({"status": "provider_error", "http_status": 401})
    assert critical_failure({"status": "model_mismatch", "http_status": 200})


def test_explicit_error_with_completion_choices_is_not_resampled() -> None:
    assert not retryable(
        {"status": "provider_error", "http_status": 503, "payload": {"choices": [{"message": {"content": "answer"}}]}}
    )


def test_policy_amendment_preserves_prior_attempts_and_baseline(tmp_path: Path) -> None:
    _, policy = legacy(tmp_path)
    original = AttemptLedger(tmp_path, policy)
    amended = {**policy, "amendment": "explicit 5xx added"}
    with pytest.raises(ValueError):
        AttemptLedger(tmp_path, amended)
    updated = AttemptLedger(tmp_path, amended, authorize_amendment=True)
    assert updated.rows() == original.rows()
    assert updated.baseline("fixture-key") == 100
    assert updated.summary()["unresolved_reserve_usd"] == "0.1"


def test_due_retry_is_not_starved_by_fresh_backlog() -> None:
    fresh = deque([(100, 0, 0), (101, 0, 0)])
    retries = [(2.0, 0, 0, 1)]
    assert next_work(fresh, retries, 1.0) == ("fresh", (100, 0, 0))
    assert next_work(fresh, retries, 2.0) == ("retry", (0, 0, 1))


def test_unparseable_200_is_kept_missing_while_remaining_cells_finish(tmp_path: Path) -> None:
    legacy(tmp_path, 200, n_items=3)
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(request)
            return (
                httpx.Response(200, content=b"") if len(posts) == 1 else httpx.Response(200, json=payload(instrument()))
            )
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"usage": 100, "limit_remaining": 250}})
        return httpx.Response(
            200,
            json={
                "data": {
                    "endpoints": [
                        {
                            "tag": "fixture/provider",
                            "provider_name": "Fixture",
                            "name": "Fixture | frozen-generation",
                            "model_id": "frozen-generation",
                            "quantization": "bf16",
                            "context_length": 32768,
                            "max_completion_tokens": 16384,
                            "supported_parameters": ["max_tokens", "temperature", "top_p"],
                            "pricing": {
                                "prompt": "0.000001",
                                "completion": "0.000002",
                                "input_cache_write": "0.00000125",
                                "request": "0.0001",
                            },
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        final = run(tmp_path, client, "fixture-key", 1)
    assert len(posts) == 2 and final["logical_pairs_attempted"] == 3
    assert final["physical_retries"] == 0 and final["dispatch_stop"] is None
    assert final["selected_status_counts"] == {"graded": 2, "response_invalid": 1}
    assert Decimal(final["unresolved_reserve_usd"]) > 0


def test_backoff_is_exponential_bounded_and_jittered() -> None:
    values = [backoff(a, 0, 0) for a in range(1, MAX_ATTEMPTS)]
    for a, value in enumerate(values, 1):
        base = min(8, 2 ** (a - 1))
        assert 0.75 * base <= value <= base <= 8
    assert backoff(4, 1, 1) != backoff(4, 2, 2)


@pytest.mark.parametrize(
    "status,http_status,expected",
    [
        ("provider_error", 429, True),
        ("transport_uncertain", None, False),
        ("provider_error", 503, True),
        ("provider_error", 521, True),
        ("graded", 200, False),
        ("format_failure", 200, False),
        ("truncation", 200, False),
    ],
)
def test_only_explicit_429_is_retryable(status: str, http_status: int | None, expected: bool) -> None:
    assert retryable({"status": status, "http_status": http_status}) is expected


def test_import_keeps_original_baseline_costs_reservations_and_receipts(tmp_path: Path) -> None:
    _, policy = legacy(tmp_path)
    before = (tmp_path / "ledger.sqlite3").read_bytes()
    receipt = result_path(tmp_path, 0, 0).read_bytes()
    ledger = AttemptLedger(tmp_path, policy)
    assert ledger.baseline("fixture-key") == 100
    assert ledger.summary()["physical_intents"] == 1
    assert ledger.summary()["unresolved_reserve_usd"] == "0.1"
    directory = ledger.reserve(0, 0, 1, Decimal("0.1"), Decimal(0), Decimal(250))
    assert directory != tmp_path
    assert ledger.summary()["unresolved_reserve_usd"] == "0.2"
    assert (tmp_path / "ledger.sqlite3").read_bytes() == before
    assert result_path(tmp_path, 0, 0).read_bytes() == receipt
    with pytest.raises(ValueError):
        ledger.reserve(0, 0, 1, Decimal("0.1"), Decimal(0), Decimal(250))
    # Interrupted intent without a receipt must never be replayed or retried.
    row = ledger.latest()[(0, 0)]
    assert scheduled_attempt(row, ledger.read_record(row), 0, 0, 0) is None


def test_unknown_costs_from_all_attempts_count_against_budget(tmp_path: Path) -> None:
    _, policy = legacy(tmp_path)
    policy["dispatch_ceiling_usd"] = "0.15"
    ledger = AttemptLedger(tmp_path, policy)
    with pytest.raises(BudgetStop):
        ledger.reserve(0, 0, 1, Decimal("0.1"), Decimal(0), Decimal(250))
    assert ledger.summary()["physical_intents"] == 1


def test_successful_pair_is_not_resampled(tmp_path: Path) -> None:
    _, policy = legacy(tmp_path, 200)
    ledger = AttemptLedger(tmp_path, policy)
    with pytest.raises(ValueError):
        ledger.reserve(0, 0, 1, Decimal("0.1"), Decimal(0), Decimal(250))


def test_exhaustion_does_not_schedule_another_attempt() -> None:
    row = (0, 0, MAX_ATTEMPTS - 1, None, None, None, None, None)
    record = {
        "status": "provider_error",
        "http_status": 429,
        "timestamp_utc": "2026-12-01T00:00:00+00:00",
        "elapsed_seconds": 0,
    }
    assert scheduled_attempt(row, record, 0, 0, 0) is None


def test_recovery_preserves_first_intent_and_selects_success_after_429(tmp_path: Path) -> None:
    protocol, policy = legacy(tmp_path)
    ledger = AttemptLedger(tmp_path, policy)
    directory = ledger.reserve(0, 0, 1, Decimal("0.1"), Decimal(0), Decimal(250))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload(instrument()))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        collect_one(client, directory, item(), instrument(), protocol)
    # Completion after process interruption uses the receipt, not another POST.
    resumed = AttemptLedger(tmp_path, policy)
    r = resumed.complete(0, 0, 1)
    assert r["status"] == "graded"
    assert resumed.summary()["physical_intents"] == 2
    assert resumed.summary()["physical_retries"] == 1
    assert Decimal(resumed.summary()["unresolved_reserve_usd"]) == Decimal("0.1")
    output = export_selected(tmp_path, resumed, [item()], protocol, None)
    summary = json.loads((output / "collection_summary.json").read_bytes())
    assert summary["recorded_pairs"] == 1 and summary["paid_retries"] == 1
    assert len((output / "physical_attempts.csv").read_text().splitlines()) == 3
    assert not retryable(r)


def test_full_scheduler_retries_429_and_preserves_all_costs(tmp_path: Path) -> None:
    legacy(tmp_path)
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(request)
            return (
                httpx.Response(429, json={"error": {"code": 429}})
                if len(posts) == 1
                else httpx.Response(200, json=payload(instrument()))
            )
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"usage": 100, "limit_remaining": 250}})
        return httpx.Response(
            200,
            json={
                "data": {
                    "endpoints": [
                        {
                            "tag": "fixture/provider",
                            "provider_name": "Fixture",
                            "name": "Fixture | frozen-generation",
                            "model_id": "frozen-generation",
                            "quantization": "bf16",
                            "context_length": 32768,
                            "max_completion_tokens": 16384,
                            "supported_parameters": ["max_tokens", "temperature", "top_p"],
                            "pricing": {
                                "prompt": "0.000001",
                                "completion": "0.000002",
                                "input_cache_write": "0.00000125",
                                "request": "0.0001",
                            },
                        }
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        final = run(tmp_path, client, "fixture-key", 2)
        assert len(posts) == 2 and final["physical_intents"] == 3
        assert final["physical_retries"] == 2
        assert final["selected_status_counts"] == {"graded": 1}
        assert Decimal(final["unresolved_reserve_usd"]) > Decimal("0.1")
        # A process resume is not a new sample after success.
        run(tmp_path, client, "fixture-key", 2)
    assert len(posts) == 2
    exported = finalize(tmp_path, tmp_path / "terminal_public")
    assert exported["physical_timing_rows"] == 3
    assert exported["physical_retries"] == 2
