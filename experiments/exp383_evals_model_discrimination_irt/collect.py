"""Collect exactly one physical OpenRouter request per frozen MCQ/model pair.

An fsynced SQLite intent precedes every request. Uncertain/crashed requests are
NEVER replayed: their worst-case reservations remain charged until reconciled.
A single process owns the campaign lock; workers do no HTTP retries or repairs.
Raw replies/IDs remain private. Public exports are an explicit ordinal/scalar
allowlist, not redacted copies of arbitrary provider payloads or exceptions.
"""

import argparse
import concurrent.futures
import csv
import fcntl
import json
import math
import os
import platform
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from prepare import PROFILE, canonical, sha, write_once

API = "https://openrouter.ai/api/v1"
STATUSES = {
    "graded",
    "format_failure",
    "truncation",
    "route_mismatch",
    "model_mismatch",
    "usage_missing",
    "response_invalid",
    "nonterminal_response",
    "provider_error",
    "transport_uncertain",
}


class BudgetStop(RuntimeError):
    """No new physical request can be safely reserved."""


def money(value: Any) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError("Invalid monetary value")
    return result


def reservation(model: dict) -> Decimal:
    """Reserve the whole served context as input, plus the full output allowance.

    This intentionally does not guess proprietary prompt-tokenization overhead.
    Even though our MCQs are small, the input bound is the provider's context cap;
    cache writes and fixed request fees are included at their frozen maximum rate.
    """
    p = model["pricing"]
    return (
        model["context_length"] * money(p["input_reserve_rate"])
        + model["max_tokens"] * money(p["completion"])
        + money(p["request"])
    )


class Ledger:
    """Durable intent/cost ledger. Its amounts never silently reset on resume."""

    def __init__(self, path: Path, protocol_sha: str, ceiling: Decimal):
        self.path = path
        if not Decimal(0) < ceiling <= Decimal(80):
            raise ValueError("Dispatch ceiling must be positive and at most 80 USD")
        self.ceiling = ceiling
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS attempts (item INTEGER, model INTEGER, reserve TEXT NOT NULL, "
                "actual TEXT, status TEXT NOT NULL, result_sha TEXT, PRIMARY KEY(item, model))"
            )
            prior = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
            if prior and prior[0] != protocol_sha:
                raise ValueError("Ledger belongs to a different frozen protocol")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('protocol', ?)", (protocol_sha,))

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    def baseline(self, usage: Decimal, key_fingerprint: str) -> Decimal:
        with self.connect() as db:
            rows = dict(db.execute("SELECT key, value FROM metadata"))
            if "key_fingerprint" in rows and rows["key_fingerprint"] != key_fingerprint:
                raise ValueError("Credential identity changed during a campaign")
            if "usage_baseline" not in rows:
                db.execute("INSERT INTO metadata VALUES ('usage_baseline', ?)", (str(usage),))
                db.execute("INSERT INTO metadata VALUES ('key_fingerprint', ?)", (key_fingerprint,))
            return money(rows.get("usage_baseline", str(usage)))

    def pairs(self) -> set[tuple[int, int]]:
        with self.connect() as db:
            return set(db.execute("SELECT item, model FROM attempts"))

    def reserve(self, item: int, model: int, amount: Decimal, key_delta: Decimal, remaining: Decimal) -> bool:
        """Atomically reserve a never-before-attempted pair against all pending work."""
        money(amount)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM attempts WHERE item=? AND model=?", (item, model)).fetchone():
                return False
            known = Decimal(0)
            unresolved = Decimal(0)
            for reserved, actual in db.execute("SELECT reserve, actual FROM attempts"):
                if actual is None:
                    unresolved += money(reserved)
                else:
                    known += money(actual)
            # Shared-key usage is an additional conservative floor. It may include
            # others' charges or unresolved work, so this can deliberately double count.
            if max(known, key_delta) + unresolved + amount > self.ceiling:
                raise BudgetStop("Dispatch ceiling reached including outstanding reservations")
            if unresolved + amount > remaining:
                raise BudgetStop("Insufficient remaining key/account credit for reserved requests")
            db.execute("INSERT INTO attempts VALUES (?, ?, ?, NULL, 'intent', NULL)", (item, model, str(amount)))
        return True

    def complete(self, item: int, model: int, actual: Decimal | None, status: str, result_sha: str) -> None:
        with self.connect() as db:
            row = db.execute(
                "SELECT reserve, result_sha FROM attempts WHERE item=? AND model=?", (item, model)
            ).fetchone()
            if row is None:
                raise ValueError("Result has no durable physical intent")
            if row[1] is not None:
                if row[1] != result_sha:
                    raise ValueError("Refusing to replace a physical result")
                return
            db.execute(
                "UPDATE attempts SET actual=?, status=?, result_sha=? WHERE item=? AND model=?",
                (None if actual is None else str(actual), status, result_sha, item, model),
            )
        if actual is not None and actual > money(row[0]):
            raise RuntimeError("Billed cost exceeded frozen provider reservation; stop dispatch")

    def summary(self) -> dict:
        with self.connect() as db:
            rows = list(db.execute("SELECT reserve, actual, status FROM attempts"))
        known = sum((money(a) for _, a, _ in rows if a is not None), Decimal(0))
        pending = sum((money(r) for r, a, _ in rows if a is None), Decimal(0))
        counts = {s: sum(status == s for _, _, status in rows) for s in sorted({s for _, _, s in rows})}
        return {
            "physical_intents": len(rows),
            "known_cost_usd": str(known),
            "unresolved_reserve_usd": str(pending),
            "upper_accounted_usd": str(known + pending),
            "status_counts": counts,
        }


def key_budget(client: httpx.Client) -> tuple[Decimal, Decimal]:
    """Read billing metadata, never infer remaining credit from an old run."""
    response = client.get(API + "/key")
    response.raise_for_status()
    data = response.json()["data"]
    usage = money(data["usage"])
    credit_response = client.get(API + "/credits")
    credit_response.raise_for_status()
    credits = credit_response.json()["data"]
    remaining = money(credits["total_credits"]) - money(credits["total_usage"])
    if data.get("limit_remaining") is not None:
        remaining = min(remaining, money(data["limit_remaining"]))
    return usage, max(Decimal(0), remaining)


def validate_routes(client: httpx.Client, panel: list[dict]) -> None:
    """Fail before dispatch if frozen provider rates or capabilities changed."""
    for model in panel:
        response = client.get(API + "/models/" + model["model"] + "/endpoints")
        response.raise_for_status()
        endpoints = [e for e in response.json()["data"]["endpoints"] if e["tag"] == model["provider_tag"]]
        if len(endpoints) != 1:
            raise ValueError("Frozen provider route is no longer available")
        endpoint = endpoints[0]
        supported = endpoint["supported_parameters"]
        if not {model["completion_parameter"], "temperature", "top_p"}.issubset(supported):
            raise ValueError("Provider decoding support changed")
        if endpoint["max_completion_tokens"] < model["max_tokens"]:
            raise ValueError("Provider completion allowance shrank")
        if endpoint["context_length"] != model["context_length"] or endpoint["provider_name"] != model["provider_name"]:
            raise ValueError("Provider identity/context changed")
        if (
            endpoint["name"] != model["endpoint_name"]
            or endpoint["quantization"] != model["quantization"]
            or endpoint["model_id"] != model["endpoint_model_id"]
        ):
            raise ValueError("Advertised served generation/quantization changed")
        p = endpoint["pricing"]
        for key in ("prompt", "completion"):
            if money(p[key]) != money(model["pricing"][key]):
                raise ValueError("Frozen provider billing rate changed")
        input_rates = [money(v) for k, v in p.items() if k == "prompt" or k.startswith("input_cache_write")]
        if max(input_rates) > money(model["pricing"]["input_reserve_rate"]):
            raise ValueError("Provider cache-write rate exceeded frozen reserve")
        if money(p.get("request", 0)) > money(model["pricing"]["request"]):
            raise ValueError("Provider request fee exceeded frozen reserve")


def request_body(item: dict, model: dict, protocol: dict) -> dict:
    """Construct a solver request from the visible prompt, never the private key."""
    return {
        "model": model["model"],
        "messages": [{"role": "user", "content": item["prompt"]}],
        model["completion_parameter"]: model["max_tokens"],
        "temperature": protocol["temperature"],
        "top_p": protocol["top_p"],
        "stream": False,
        "provider": {
            "only": [model["provider_tag"]],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {
                "prompt": float(money(model["pricing"]["prompt"]) * 1000000),
                "completion": float(money(model["pricing"]["completion"]) * 1000000),
            },
        },
    }


def classify(payload: dict, item: dict, model: dict) -> tuple[str, int | None]:
    """Separate evidence/route/length/format failures from decoded key agreement."""
    if payload.get("provider") != model["provider_name"]:
        return "route_mismatch", None
    if payload.get("model") != model["model"]:
        return "model_mismatch", None
    usage = payload.get("usage")
    if not isinstance(usage, dict) or any(
        type(usage.get(k)) is not int or usage[k] < 0 for k in ("prompt_tokens", "completion_tokens")
    ):
        return "usage_missing", None
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return "response_invalid", None
    choice = choices[0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        return "response_invalid", None
    if choice.get("finish_reason") == "length":
        return "truncation", None
    if choice.get("finish_reason") != "stop":
        return "nonterminal_response", None
    content = choice.get("message", {}).get("content")
    if not isinstance(content, str):
        return "format_failure", None
    try:
        value = json.loads(content, object_pairs_hook=list)
    except json.JSONDecodeError:
        return "format_failure", None
    if (
        not isinstance(value, list)
        or len(value) != 1
        or not isinstance(value[0], tuple)
        or value[0][0] != "choice"
        or value[0][1] not in ("A", "B", "C", "D")
    ):
        return "format_failure", None
    return "graded", int(value[0][1] == item["key"])


def result_path(root: Path, i: int, m: int) -> Path:
    return root / "results" / f"i{i:04d}_m{m:02d}.json"


def collect_one(client: httpx.Client, root: Path, item: dict, model: dict, protocol: dict) -> dict:
    """Make one physical request; persist transport uncertainty without retrying it."""
    started = time.monotonic()
    timestamp = datetime.now(UTC).isoformat()
    i, m = item["ordinal"], model["ordinal"]
    actual = None
    payload = None
    status_code = None
    error_class = None
    status, score = "transport_uncertain", None
    request_elapsed = None
    try:
        response = client.post(API + "/chat/completions", json=request_body(item, model, protocol))
        request_elapsed = time.monotonic() - started
        write_once(root / "raw" / f"i{i:04d}_m{m:02d}.json", response.content)
        status_code = response.status_code
        try:
            payload = response.json()
        except json.JSONDecodeError:
            status = "response_invalid"
        else:
            if not isinstance(payload, dict):
                status = "response_invalid"
                payload = None
            else:
                usage = payload.get("usage")
                if isinstance(usage, dict) and usage.get("cost") is not None:
                    actual = money(usage["cost"])
                status, score = classify(payload, item, model) if response.is_success else ("provider_error", None)
    except httpx.HTTPError as error:
        # Outcome of a POST timeout is unknown. Its reservation remains charged;
        # saving a fixed class is intentional control flow, not a zero reward.
        error_class = type(error).__name__
    elapsed = time.monotonic() - started if request_elapsed is None else request_elapsed
    record = {
        "item": i,
        "model": m,
        "profile": PROFILE,
        "protocol_sha256": sha(canonical(protocol)),
        "status": status,
        "score": score,
        "actual_cost_usd": None if actual is None else str(actual),
        "http_status": status_code,
        "error_class": error_class,
        "timestamp_utc": timestamp,
        "elapsed_seconds": elapsed,
        "payload": payload,
    }
    # Raw JSON remains private, including provider response IDs and reasoning.
    path = result_path(root, i, m)
    write_once(path, canonical(record))
    total_seconds = time.monotonic() - started
    write_once(root / "timings" / path.name, canonical({"elapsed_seconds": elapsed, "total_seconds": total_seconds}))
    return record


PUBLIC_FIELDS = [
    "stem",
    "item",
    "model",
    "source_group",
    "status",
    "score",
    "mode",
    "n_residues",
    "n_pairs",
    "elapsed_seconds",
    "model_load_seconds",
    "total_seconds",
    "model_nickname",
    "runner_tag",
    "gpu_name",
    "gpu_total_memory_gb",
    "gpu_compute_capability",
    "hostname",
    "platform",
    "torch_version",
    "timestamp_utc",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
]


def export(root: Path, items: list[dict], panel: list[dict], output: Path, protocol_sha: str) -> dict:
    """Export only fixed labels, anonymous ordinals and measured numeric counters."""
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((root / "results").glob("*.json")):
        r = json.loads(path.read_bytes())
        if r["protocol_sha256"] != protocol_sha or r["profile"] != PROFILE:
            raise ValueError("Foreign result in campaign directory")
        i, m = r["item"], r["model"]
        if not 0 <= i < len(items) or not 0 <= m < len(panel):
            raise ValueError("Out-of-cohort result")
        timing_path = root / "timings" / path.name
        timing = json.loads(timing_path.read_bytes()) if timing_path.exists() else {}
        if r["status"] not in STATUSES:
            raise ValueError("Unknown outcome label; refusing to export arbitrary text")
        if (
            r["status"] == "graded"
            and (type(r["score"]) is not int or r["score"] not in (0, 1))
            or r["status"] != "graded"
            and r["score"] is not None
        ):
            raise ValueError("Invalid score/status attribution")
        raw_usage = (r.get("payload") or {}).get("usage")
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        raw_details = usage.get("completion_tokens_details")
        details = raw_details if isinstance(raw_details, dict) else {}
        numeric = lambda value: value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None
        rows.append(
            {
                "stem": f"i{i:04d}_m{m:02d}",
                "item": i,
                "model": m,
                "source_group": items[i]["group"],
                "status": r["status"],
                "score": r["score"],
                "mode": "one-shot-mcq",
                "n_residues": None,
                "n_pairs": None,
                "elapsed_seconds": r["elapsed_seconds"],
                "model_load_seconds": None,
                "total_seconds": timing.get("total_seconds"),
                "model_nickname": panel[m]["model"],
                "runner_tag": "openrouter",
                "gpu_name": None,
                "gpu_total_memory_gb": None,
                "gpu_compute_capability": None,
                "hostname": "redacted",
                "platform": platform.system(),
                "torch_version": None,
                "timestamp_utc": r["timestamp_utc"],
                "input_tokens": numeric(usage.get("prompt_tokens")),
                "output_tokens": numeric(usage.get("completion_tokens")),
                "reasoning_tokens": numeric(details.get("reasoning_tokens")),
                "cost_usd": r["actual_cost_usd"],
            }
        )
    if len({(r["item"], r["model"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate physical pair in result export")
    with (output / "responses.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=PUBLIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with (output / "items.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["item", "source_group"])
        writer.writeheader()
        writer.writerows({"item": i["ordinal"], "source_group": i["group"]} for i in items)
    summary = {
        "expected_pairs": len(items) * len(panel),
        "recorded_pairs": len(rows),
        "status_counts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        "timing_semantics": "client request wall-time, including network/queue; not pure GPU inference",
        "remote_worker_metadata": "unavailable; not fabricated",
        "paid_retries": 0,
    }
    (output / "collection_summary.json").write_bytes(canonical(summary))
    return summary


def run(root: Path, output: Path, client: httpx.Client, key_fingerprint: str, concurrency: int) -> None:
    protocol_raw = (root / "protocol.json").read_bytes()
    protocol = json.loads(protocol_raw)
    cohort = (root / "cohort.json").read_bytes()
    if sha(cohort) != protocol["cohort_sha256"] or protocol["profile"] != PROFILE:
        raise ValueError("Frozen cohort changed")
    for name, digest in protocol["code_sha256"].items():
        if sha(Path(__file__).with_name(name).read_bytes()) != digest:
            raise ValueError("Collection code changed after protocol freeze")
    items, panel = json.loads(cohort), protocol["panel"]
    if not 1 <= concurrency <= 16:
        raise ValueError("Concurrency must be in [1,16]")
    with (root / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(root / "ledger.sqlite3", sha(protocol_raw), money(protocol["dispatch_ceiling_usd"]))
        # A result can have been fsynced immediately before a process crash and
        # before SQLite completion. Reconcile it locally; never replay the POST.
        for path in sorted((root / "results").glob("*.json")):
            r = json.loads(path.read_bytes())
            if r["protocol_sha256"] != sha(protocol_raw):
                raise ValueError("Foreign result during recovery")
            ledger.complete(
                r["item"],
                r["model"],
                None if r["actual_cost_usd"] is None else money(r["actual_cost_usd"]),
                r["status"],
                sha(path.read_bytes()),
            )
        validate_routes(client, panel)
        usage, remaining = key_budget(client)
        baseline = ledger.baseline(usage, key_fingerprint)
        if usage < baseline:
            raise ValueError("Billing usage moved below frozen campaign baseline")
        existing = ledger.pairs()
        # Rotate panel order by item: if the budget binds, avoid an all-cheap or
        # all-premium prefix. This is not a claim that missingness becomes random.
        pairs = [
            (i, (j + i) % len(panel))
            for i in range(len(items))
            for j in range(len(panel))
            if (i, (j + i) % len(panel)) not in existing
        ]
        pending: dict[concurrent.futures.Future, tuple[int, int]] = {}
        stop = None
        cursor = 0
        last_budget_check = time.monotonic()
        known_at_check = money(ledger.summary()["known_cost_usd"])
        remaining_at_check = remaining
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            while pending or (cursor < len(pairs) and stop is None):
                known_now = money(ledger.summary()["known_cost_usd"])
                if time.monotonic() - last_budget_check >= 10:
                    usage, remaining_at_check = key_budget(client)
                    known_at_check = known_now
                    last_budget_check = time.monotonic()
                remaining = max(Decimal(0), remaining_at_check - (known_now - known_at_check))
                if usage < baseline:
                    raise ValueError("Billing baseline violated")
                while stop is None and cursor < len(pairs) and len(pending) < concurrency:
                    i, m = pairs[cursor]
                    try:
                        admitted = ledger.reserve(i, m, reservation(panel[m]), usage - baseline, remaining)
                    except BudgetStop:
                        # A pending reservation may be released on completion.
                        # Only declare terminal budget stop once pending is empty.
                        if not pending:
                            stop = "budget_stop"
                        break
                    cursor += 1
                    if admitted:
                        pending[pool.submit(collect_one, client, root, items[i], panel[m], protocol)] = (i, m)
                if not pending:
                    break
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    i, m = pending.pop(future)
                    record = future.result()
                    path = result_path(root, i, m)
                    ledger.complete(
                        i,
                        m,
                        None if record["actual_cost_usd"] is None else money(record["actual_cost_usd"]),
                        record["status"],
                        sha(path.read_bytes()),
                    )
                    if record["status"] in {
                        "route_mismatch",
                        "model_mismatch",
                        "provider_error",
                        "transport_uncertain",
                        "response_invalid",
                        "usage_missing",
                    }:
                        stop = "infrastructure_or_route_stop"
                    if record["actual_cost_usd"] is None:
                        stop = "cost_missing_stop"
                state = {**ledger.summary(), "dispatch_stop": stop, "remaining_unattempted": len(pairs) - cursor}
                (root / "state.json").write_bytes(canonical(state))
                print(json.dumps(state), flush=True)
        summary = export(root, items, panel, output, sha(protocol_raw))
        (output / "accounting.json").write_bytes(canonical({**ledger.summary(), "dispatch_stop": stop}))
        print(json.dumps(summary), flush=True)
        if stop is not None:
            raise RuntimeError("Collection stopped safely; inspect private campaign state before any next action")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    os.umask(0o077)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is required; no paid call has been made")
    with httpx.Client(
        headers={"Authorization": "Bearer " + key},
        timeout=httpx.Timeout(1200, connect=30),
        transport=httpx.HTTPTransport(retries=0),
        follow_redirects=False,
    ) as client:
        run(args.campaign, args.export, client, sha(key.encode()), args.concurrency)


if __name__ == "__main__":
    main()
