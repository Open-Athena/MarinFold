"""Offline tests: every HTTP response is supplied through httpx.MockTransport."""

import csv
import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from collect import BudgetStop, Ledger, classify, collect_one, export, key_budget, request_body, reservation, run
from prepare import PROFILE, canonical, checked, select_items, sha, write_once


def instrument(ordinal: int = 0) -> dict:
    return {
        "ordinal": ordinal,
        "model": f"fixture/model-{ordinal}",
        "provider_tag": "fixture/provider",
        "provider_name": "Fixture",
        "endpoint_name": "Fixture | frozen-generation",
        "endpoint_model_id": "frozen-generation",
        "quantization": "bf16",
        "context_length": 32768,
        "max_tokens": 16384,
        "completion_parameter": "max_tokens",
        "pricing": {
            "prompt": "0.000001",
            "completion": "0.000002",
            "input_reserve_rate": "0.00000125",
            "request": "0.0001",
        },
    }


def item(ordinal: int = 0) -> dict:
    return {
        "ordinal": ordinal,
        "prompt": "PRIVATE_QUESTION_CANARY",
        "key": "D",
        "group": ordinal,
        "task_id": "PRIVATE_ID_CANARY",
    }


def payload(model: dict, content: str = '{"choice":"D"}', finish: str = "stop") -> dict:
    return {
        "provider": "Fixture",
        "model": model["model"],
        "choices": [
            {"finish_reason": finish, "message": {"content": content, "reasoning": "PRIVATE_REASONING_CANARY"}}
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 8,
            "cost": 0.0002,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "id": "PRIVATE_RESPONSE_ID_CANARY",
    }


def protocol() -> dict:
    return {"temperature": 0, "top_p": 1}


@pytest.mark.parametrize("remaining", [None, 100])
def test_budget_never_requires_management_credit_access(remaining: int | None) -> None:
    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        assert request.url.path == "/api/v1/key"
        return httpx.Response(200, json={"data": {"usage": 10, "limit_remaining": remaining}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        if remaining is None:
            with pytest.raises(ValueError):
                key_budget(client)
        else:
            assert key_budget(client) == (Decimal(10), Decimal(100))
    assert requested == ["/api/v1/key"]


def test_request_has_no_reference_or_fallback() -> None:
    body = request_body(item(), instrument(), protocol())
    assert body["messages"] == [{"role": "user", "content": "PRIVATE_QUESTION_CANARY"}]
    assert "key" not in body and "task_id" not in body
    assert body["provider"]["only"] == ["fixture/provider"]
    assert body["provider"]["allow_fallbacks"] is False
    assert body["max_tokens"] == 16384


@pytest.mark.parametrize(
    "content,status,score",
    [
        ('{"choice":"D"}', "graded", 1),
        ('{"choice":"A"}', "graded", 0),
        ("D", "format_failure", None),
        ('```json\n{"choice":"D"}\n```', "format_failure", None),
        ('{"choice":"D","extra":true}', "format_failure", None),
        ('{"choice":["D"]}', "format_failure", None),
        ('{"choice":true}', "format_failure", None),
    ],
)
def test_strict_format(content: str, status: str, score: int | None) -> None:
    assert classify(payload(instrument(), content), item(), instrument()) == (status, score)


@pytest.mark.parametrize(
    "field,value,status",
    [
        ("provider", "Other", "route_mismatch"),
        ("model", "fixture/changed", "model_mismatch"),
        ("usage", {}, "usage_missing"),
        ("choices", [], "response_invalid"),
    ],
)
def test_missing_evidence_never_gets_zero(field: str, value: object, status: str) -> None:
    data = {**payload(instrument()), field: value}
    assert classify(data, item(), instrument()) == (status, None)


def test_truncated_valid_json_is_not_a_scored_response() -> None:
    assert classify(payload(instrument(), finish="length"), item(), instrument()) == ("truncation", None)


def test_durable_ledger_reserves_pending_and_uncertain(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db", "protocol", Decimal(1))
    assert ledger.reserve(0, 0, Decimal("0.6"), Decimal(0), Decimal(10))
    assert not ledger.reserve(0, 0, Decimal("0.6"), Decimal(0), Decimal(10))
    with pytest.raises(BudgetStop):
        ledger.reserve(0, 1, Decimal("0.5"), Decimal(0), Decimal(10))
    ledger.complete(0, 0, None, "transport_uncertain", "digest")
    with pytest.raises(BudgetStop):
        ledger.reserve(0, 1, Decimal("0.5"), Decimal(0), Decimal(10))
    resumed = Ledger(tmp_path / "ledger.db", "protocol", Decimal(1))
    assert resumed.pairs() == {(0, 0)}
    assert resumed.summary()["unresolved_reserve_usd"] == "0.6"


def test_actual_cost_releases_reservation(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db", "protocol", Decimal(1))
    ledger.reserve(0, 0, Decimal("0.8"), Decimal(0), Decimal(10))
    ledger.complete(0, 0, Decimal("0.1"), "graded", "digest")
    assert ledger.reserve(0, 1, Decimal("0.8"), Decimal(0), Decimal(10))
    assert Decimal(ledger.summary()["upper_accounted_usd"]) == Decimal("0.9")
    with pytest.raises(ValueError):
        ledger.complete(0, 0, Decimal("0.1"), "graded", "changed")


def test_shared_key_floor_and_account_credit_are_both_enforced(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db", "protocol", Decimal(1))
    with pytest.raises(BudgetStop):
        ledger.reserve(0, 0, Decimal("0.6"), Decimal("0.5"), Decimal(10))
    with pytest.raises(BudgetStop):
        ledger.reserve(0, 0, Decimal("0.6"), Decimal(0), Decimal("0.5"))
    assert not ledger.pairs()


def test_billing_baseline_is_not_reset_on_resume(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db", "protocol", Decimal(1))
    assert ledger.baseline(Decimal(10), "key1") == 10
    assert ledger.baseline(Decimal(12), "key1") == 10
    with pytest.raises(ValueError):
        ledger.baseline(Decimal(12), "key2")
    with pytest.raises(ValueError):
        Ledger(tmp_path / "ledger.db", "changed", Decimal(1))
    with pytest.raises(ValueError):
        Ledger(tmp_path / "other.db", "protocol", Decimal(101))


def test_reserve_accounts_for_full_context_and_cache_writes() -> None:
    assert reservation(instrument()) == Decimal(32768) * Decimal("0.00000125") + Decimal(16384) * Decimal(
        "0.000002"
    ) + Decimal("0.0001")


def test_one_post_timing_and_allowlisted_export(tmp_path: Path) -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload(instrument()))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = collect_one(client, tmp_path, item(), instrument(), protocol())
    assert len(requests) == 1 and record["score"] == 1
    summary = export(tmp_path, [item()], [instrument()], tmp_path / "public", sha(canonical(protocol())))
    assert summary["recorded_pairs"] == 1
    text = (tmp_path / "public" / "responses.csv").read_text()
    for forbidden in ("PRIVATE_QUESTION", "PRIVATE_ID", "PRIVATE_REASONING", "PRIVATE_RESPONSE_ID", "Authorization"):
        assert forbidden not in text
    with (tmp_path / "public" / "responses.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert float(row["total_seconds"]) >= float(row["elapsed_seconds"]) >= 0
    assert row["model_load_seconds"] == "" and row["gpu_name"] == "" and row["hostname"] == "redacted"


def test_timeout_is_saved_once_without_fabricated_cost_or_score(tmp_path: Path) -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ReadTimeout("PRIVATE_EXCEPTION_CANARY", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        record = collect_one(client, tmp_path, item(), instrument(), protocol())
    assert len(requests) == 1
    assert record["status"] == "transport_uncertain" and record["score"] is None
    assert record["actual_cost_usd"] is None
    assert "PRIVATE_EXCEPTION_CANARY" not in canonical(record).decode()


def test_immutable_artifacts(tmp_path: Path) -> None:
    path = tmp_path / "frozen"
    write_once(path, b"bytes")
    write_once(path, b"bytes")
    with pytest.raises(ValueError):
        write_once(path, b"changed")
    assert checked(path, sha(b"bytes")) == b"bytes"
    with pytest.raises(ValueError):
        checked(path, sha(b"changed"))


def test_selection_is_outcome_free_and_preserves_key_mapping() -> None:
    tasks = [
        {
            "id": str(i),
            "context": {"events": [{"role": "user", "content": f"question-{i}"}]},
            "tags": ["not-training-ready", "rights-unreviewed"],
        }
        for i in range(20)
    ]
    mappings = [
        {
            "task_id": str(i),
            "rights_cleared": False,
            "expert_validated": False,
            "shuffled_to_original_indices": [2, 0, 3, 1],
            "original_correct_index": 3,
            "shuffled_correct_letter": "C",
            "source_page_url": f"https://fixture.invalid/{i // 2}",
            "source_page_sha256": str(i // 2),
            "passage_sha256": "passage-" + str(i // 2),
        }
        for i in range(20)
    ]
    rows = select_items(tasks, mappings, 12, 383)
    assert rows == select_items(list(reversed(tasks)), list(reversed(mappings)), 12, 383)
    assert all(row["key"] == "C" for row in rows)
    by_page = {}
    for row in rows:
        by_page.setdefault(row["source_identity"], set()).add(row["group"])
    assert all(len(v) == 1 for v in by_page.values())
    bad = [{**mapping, "shuffled_correct_letter": "A"} for mapping in mappings]
    with pytest.raises(ValueError):
        select_items(tasks, bad, 12, 383)


def test_full_campaign_resume_does_not_replay_and_uncertain_intent_is_skipped(tmp_path: Path) -> None:
    panel = [instrument(m) for m in range(16)]
    items = [item(i) for i in range(2)]
    cohort = canonical(items)
    folder = Path(__file__).parents[1]
    frozen = {
        **protocol(),
        "profile": PROFILE,
        "cohort_sha256": sha(cohort),
        "panel": panel,
        "dispatch_ceiling_usd": "80",
        "code_sha256": {n: sha((folder / n).read_bytes()) for n in ("prepare.py", "collect.py")},
    }
    write_once(tmp_path / "cohort.json", cohort)
    write_once(tmp_path / "protocol.json", canonical(frozen))
    ledger = Ledger(tmp_path / "ledger.sqlite3", sha(canonical(frozen)), Decimal(80))
    ledger.reserve(0, 0, reservation(panel[0]), Decimal(0), Decimal(100))
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            posts.append(body)
            model = next(m for m in panel if m["model"] == body["model"])
            return httpx.Response(200, json=payload(model))
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"usage": 1, "limit_remaining": 100}})
        model = next(m for m in panel if "/models/" + m["model"] + "/endpoints" in request.url.path)
        return httpx.Response(
            200,
            json={
                "data": {
                    "endpoints": [
                        {
                            "tag": model["provider_tag"],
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
        run(tmp_path, tmp_path / "public", client, "fixture-key-identity", 4)
        assert len(posts) == 31
        run(tmp_path, tmp_path / "public", client, "fixture-key-identity", 4)
    assert len(posts) == 31
    assert (
        Ledger(tmp_path / "ledger.sqlite3", sha(canonical(frozen)), Decimal(80)).summary()["status_counts"]["intent"]
        == 1
    )
