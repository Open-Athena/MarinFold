"""User-authorized transient-error continuation with attempt-indexed bounded retries.

The original ledger/receipts remain immutable. A separate ledger imports every
original intent, cost, unresolved reservation and the ORIGINAL billing baseline.
Only explicit HTTP429/5xx errors without completions are retried; ambiguous POST outcomes,
format failures, truncation and successful responses are never resampled.
"""

import argparse
import concurrent.futures
import csv
import fcntl
import heapq
import json
import os
import shutil
import sqlite3
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx

from collect import BudgetStop, collect_one, export, key_budget, money, reservation, result_path, validate_routes
from prepare import canonical, sha, write_once

MAX_ATTEMPTS = 8
MAX_BACKOFF = 8.0


def backoff(attempt: int, item: int, model: int) -> float:
    """Return bounded exponential backoff with deterministic de-synchronizing jitter."""
    if not 1 <= attempt < MAX_ATTEMPTS:
        raise ValueError("Invalid retry attempt")
    jitter = int(sha(f"{item}:{model}:{attempt}".encode())[:8], 16) / (2**32 - 1)
    return min(MAX_BACKOFF, 2.0 ** (attempt - 1)) * (0.75 + 0.25 * jitter)


def retryable_status(status: int | None) -> bool:
    return status == 429 or isinstance(status, int) and 500 <= status <= 599


def read_with_backoff(operation: Callable[[], Any], sleeper: Callable[[float], None] = time.sleep) -> Any:
    """Retry read-only metadata safely, with the same finite eight-second ceiling."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return operation()
        except httpx.HTTPStatusError as error:
            if not retryable_status(error.response.status_code) or attempt + 1 == MAX_ATTEMPTS:
                raise
        except httpx.TransportError:
            if attempt + 1 == MAX_ATTEMPTS:
                raise
        sleeper(backoff(attempt + 1, 0, 0))
    raise AssertionError("Unreachable metadata retry state")


def retryable(record: dict) -> bool:
    payload = record.get("payload") or {}
    return (
        record["status"] in {"provider_error", "response_invalid"}
        and retryable_status(record["http_status"])
        and not payload.get("choices")
    )


def critical_failure(record: dict) -> bool:
    """Stop on identity/config/auth/funding failures, not an isolated missing frame."""
    if record["status"] in {"route_mismatch", "model_mismatch"}:
        return True
    return record["http_status"] in {400, 401, 402, 403, 404, 405, 406, 407, 413, 415, 422}


@contextmanager
def database(path: Path) -> Iterator[sqlite3.Connection]:
    db = sqlite3.connect(path, timeout=30)
    try:
        db.execute("PRAGMA synchronous=FULL")
        with db:
            yield db
    finally:
        db.close()


class AttemptLedger:
    """Append-only physical-attempt accounting, including the immutable first pass."""

    def __init__(self, root: Path, policy: dict, authorize_amendment: bool = False):
        self.root = root
        self.protocol_sha = policy["collection_protocol_sha256"]
        self.path = root / "retry_ledger.sqlite3"
        self.ceiling = money(policy["dispatch_ceiling_usd"])
        if not Decimal(0) < self.ceiling <= 80:
            raise ValueError("Unauthorized dispatch ceiling")
        original = root / "ledger.sqlite3"
        if sha(original.read_bytes()) != policy["original_ledger_sha256"]:
            raise ValueError("Original ledger changed after retry authorization")
        with database(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS attempts (item INTEGER, model INTEGER, attempt INTEGER, "
                "reserve TEXT NOT NULL, actual TEXT, status TEXT NOT NULL, result_sha TEXT, "
                "directory TEXT NOT NULL, PRIMARY KEY(item,model,attempt))"
            )
            db.execute("CREATE TABLE IF NOT EXISTS policy_history (digest TEXT PRIMARY KEY, policy TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS attempt_policies (item INTEGER, model INTEGER, attempt INTEGER, "
                "policy_sha TEXT NOT NULL, PRIMARY KEY(item,model,attempt))"
            )
            metadata = dict(db.execute("SELECT key,value FROM metadata"))
            if metadata:
                previous = metadata["retry_policy"]
                initial_policy = (
                    (root / "retry_policy.json").read_bytes() if (root / "retry_policy.json").exists() else None
                )
                if initial_policy is not None and sha(initial_policy) == previous:
                    db.execute("INSERT OR IGNORE INTO policy_history VALUES (?,?)", (previous, initial_policy.decode()))
                db.execute(
                    "INSERT OR IGNORE INTO attempt_policies SELECT item,model,attempt,"
                    "CASE WHEN directory='.' THEN ? ELSE ? END FROM attempts",
                    (self.protocol_sha, previous),
                )
                if previous != sha(canonical(policy)):
                    if not authorize_amendment:
                        raise ValueError("Changed retry policy requires explicit amendment authorization")
                    if db.execute("SELECT 1 FROM policy_history WHERE digest=?", (previous,)).fetchone() is None:
                        raise ValueError("Prior policy evidence missing; cannot amend")
                    db.execute("UPDATE metadata SET value=? WHERE key='retry_policy'", (sha(canonical(policy)),))
                db.execute(
                    "INSERT OR IGNORE INTO policy_history VALUES (?,?)",
                    (sha(canonical(policy)), canonical(policy).decode()),
                )
                self.policy_sha = sha(canonical(policy))
                return
            with sqlite3.connect(f"file:{original}?mode=ro", uri=True) as old:
                old_metadata = dict(old.execute("SELECT key,value FROM metadata"))
                rows = list(old.execute("SELECT item,model,reserve,actual,status,result_sha FROM attempts"))
            if old_metadata["protocol"] != policy["collection_protocol_sha256"]:
                raise ValueError("Wrong original collection ledger")
            for item, model, reserved, actual, status, digest in rows:
                db.execute(
                    "INSERT INTO attempts VALUES (?,?,0,?,?,?,?,?)",
                    (item, model, reserved, actual, status, digest, "."),
                )
            for key in ("usage_baseline", "key_fingerprint"):
                db.execute("INSERT INTO metadata VALUES (?,?)", (key, old_metadata[key]))
            db.execute("INSERT INTO metadata VALUES ('retry_policy',?)", (sha(canonical(policy)),))
            db.execute("INSERT INTO policy_history VALUES (?,?)", (sha(canonical(policy)), canonical(policy).decode()))
            db.execute("INSERT INTO attempt_policies SELECT item,model,attempt,? FROM attempts", (self.protocol_sha,))
            self.policy_sha = sha(canonical(policy))

    def rows(self) -> list[tuple]:
        with database(self.path) as db:
            return list(
                db.execute(
                    "SELECT item,model,attempt,reserve,actual,status,result_sha,directory "
                    "FROM attempts ORDER BY item,model,attempt"
                )
            )

    def latest(self) -> dict[tuple[int, int], tuple]:
        return {(row[0], row[1]): row for row in self.rows()}

    def baseline(self, fingerprint: str) -> Decimal:
        with database(self.path) as db:
            metadata = dict(db.execute("SELECT key,value FROM metadata"))
        if metadata["key_fingerprint"] != fingerprint:
            raise ValueError("Credential changed during continuation")
        return money(metadata["usage_baseline"])

    def read_record(self, row: tuple) -> dict | None:
        i, m, _, _, _, _, digest, directory = row
        if digest is None:
            return None
        path = result_path(self.root / directory, i, m)
        data = path.read_bytes()
        if sha(data) != digest:
            raise ValueError("Physical receipt changed")
        record = json.loads(data)
        if record["item"] != i or record["model"] != m or record["protocol_sha256"] != self.protocol_sha:
            raise ValueError("Physical receipt attribution mismatch")
        return record

    def reserve(self, i: int, m: int, attempt: int, amount: Decimal, key_delta: Decimal, remaining: Decimal) -> Path:
        amount = money(amount)
        directory = f"retry_attempts/i{i:04d}_m{m:02d}/attempt-{attempt}"
        with database(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT item,model,attempt,reserve,actual,status,result_sha,directory "
                "FROM attempts WHERE item=? AND model=? ORDER BY attempt DESC LIMIT 1",
                (i, m),
            ).fetchone()
            if attempt == 0 and previous is not None:
                raise ValueError("Refusing duplicate initial attempt")
            if attempt > 0:
                if previous is None or previous[2] + 1 != attempt or attempt >= MAX_ATTEMPTS:
                    raise ValueError("Invalid physical retry sequence")
                record = self.read_record(previous)
                if record is None or not retryable(record):
                    raise ValueError("Only explicit transient errors without completion choices may be retried")
            rows = list(db.execute("SELECT reserve,actual FROM attempts"))
            known = sum((money(a) for _, a in rows if a is not None), Decimal(0))
            unresolved = sum((money(r) for r, a in rows if a is None), Decimal(0))
            if max(known, key_delta) + unresolved + amount > self.ceiling or unresolved + amount > remaining:
                raise BudgetStop("Retry-inclusive budget/allowance exhausted")
            db.execute(
                "INSERT INTO attempts VALUES (?,?,?,?,NULL,'intent',NULL,?)", (i, m, attempt, str(amount), directory)
            )
            db.execute("INSERT INTO attempt_policies VALUES (?,?,?,?)", (i, m, attempt, self.policy_sha))
        return self.root / directory

    def complete(self, i: int, m: int, attempt: int) -> dict:
        with database(self.path) as db:
            row = db.execute(
                "SELECT reserve,result_sha,directory FROM attempts WHERE item=? AND model=? AND attempt=?",
                (i, m, attempt),
            ).fetchone()
            if row is None:
                raise ValueError("Receipt without physical intent")
            path = result_path(self.root / row[2], i, m)
            data = path.read_bytes()
            digest = sha(data)
            if row[1] is not None and row[1] != digest:
                raise ValueError("Refusing to replace a physical attempt")
            record = json.loads(data)
            if record["item"] != i or record["model"] != m or record["protocol_sha256"] != self.protocol_sha:
                raise ValueError("Receipt identity mismatch")
            actual = None if record["actual_cost_usd"] is None else money(record["actual_cost_usd"])
            db.execute(
                "UPDATE attempts SET actual=?,status=?,result_sha=? WHERE item=? AND model=? AND attempt=?",
                (None if actual is None else str(actual), record["status"], digest, i, m, attempt),
            )
        if actual is not None and actual > money(row[0]):
            raise RuntimeError("Actual cost exceeds reservation; stop dispatch")
        return record

    def summary(self) -> dict:
        rows = self.rows()
        known = sum((money(r[4]) for r in rows if r[4] is not None), Decimal(0))
        unresolved = sum((money(r[3]) for r in rows if r[4] is None), Decimal(0))
        latest = self.latest()
        return {
            "physical_intents": len(rows),
            "logical_pairs_attempted": len(latest),
            "physical_retries": len(rows) - len(latest),
            "known_cost_usd": str(known),
            "unresolved_reserve_usd": str(unresolved),
            "upper_accounted_usd": str(known + unresolved),
            "selected_status_counts": {
                s: sum(r[5] == s for r in latest.values()) for s in sorted({r[5] for r in latest.values()})
            },
        }


def scheduled_attempt(row: tuple | None, record: dict | None, i: int, m: int, now: float) -> tuple[float, int] | None:
    """Never replay an intent without evidence or a non-429 terminal response."""
    if row is None:
        return now, 0
    if record is None or not retryable(record) or row[2] + 1 >= MAX_ATTEMPTS:
        return None
    attempt = row[2] + 1
    finished = datetime.fromisoformat(record["timestamp_utc"]).timestamp() + record["elapsed_seconds"]
    return max(now, finished + backoff(attempt, i, m)), attempt


def next_work(fresh: deque, retries: list, now: float) -> tuple[str, tuple] | None:
    """Prioritize a due retry over the fresh backlog without blocking on future retries."""
    if retries and retries[0][0] <= now:
        return "retry", retries[0][1:]
    if fresh:
        return "fresh", fresh[0]
    return None


def wake_delay(fresh: deque, retries: list, cooldown: float, now: float) -> float:
    due = now if fresh else retries[0][0]
    return min(MAX_BACKOFF, max(0.01, max(due, cooldown) - now))


def export_selected(root: Path, ledger: AttemptLedger, items: list[dict], protocol: dict, stop: str | None) -> Path:
    """Build a separate logical-outcome view and an all-physical-attempt audit."""
    stamp = str(time.time_ns())
    view = root / "retry_views" / stamp
    output = root / "retry_exports" / stamp
    view.mkdir(parents=True)
    write_once(view / "protocol.json", canonical(protocol))
    write_once(view / "cohort.json", (root / "cohort.json").read_bytes())
    audit = []
    with database(ledger.path) as db:
        policies = {
            (i, m, a): p for i, m, a, p in db.execute("SELECT item,model,attempt,policy_sha FROM attempt_policies")
        }
        history = dict(db.execute("SELECT digest,policy FROM policy_history"))
    for row in ledger.rows():
        record = ledger.read_record(row)
        audit.append(
            {
                "item": row[0],
                "model": row[1],
                "attempt": row[2],
                "status": row[5],
                "http_status": None if record is None else record["http_status"],
                "actual_cost_usd": row[4],
                "reserved_cost_usd": row[3],
                "attempt_policy_sha256": policies[(row[0], row[1], row[2])],
            }
        )
    for (i, m), row in ledger.latest().items():
        record = ledger.read_record(row)
        if record is None:
            continue
        source_root = root / row[7]
        for name in ("results", "timings"):
            source = source_root / name / result_path(source_root, i, m).name
            if source.exists():
                target = view / name / source.name
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
    summary = export(view, items, protocol["panel"], output, sha(canonical(protocol)))
    summary.update(
        paid_retries=ledger.summary()["physical_retries"],
        note="logical outcomes select the last authorized attempt; all physical attempts audited separately",
    )
    (output / "collection_summary.json").write_bytes(canonical(summary))
    (output / "accounting.json").write_bytes(canonical({**ledger.summary(), "dispatch_stop": stop}))
    (output / "retry_policy_history.json").write_bytes(
        canonical({digest: json.loads(text) for digest, text in history.items()})
    )
    with (output / "physical_attempts.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    (root / "retry_export_pointer.json").write_bytes(canonical({"view": str(view), "export": str(output)}))
    return output


def run(
    root: Path, client: httpx.Client, fingerprint: str, concurrency: int = 8, authorize_amendment: bool = False
) -> dict:
    if not 1 <= concurrency <= 16:
        raise ValueError("Concurrency outside [1,16]")
    protocol_raw = (root / "protocol.json").read_bytes()
    protocol = json.loads(protocol_raw)
    cohort = (root / "cohort.json").read_bytes()
    if sha(cohort) != protocol["cohort_sha256"]:
        raise ValueError("Cohort changed")
    for name, digest in protocol["code_sha256"].items():
        if sha(Path(__file__).with_name(name).read_bytes()) != digest:
            raise ValueError("Frozen base collector changed")
    policy = {
        "authorization": "user-authorized bounded retries; explicit 429 and 5xx errors without completions; maximum backoff 8 seconds",
        "retryable_http_status": "429 or 500..599; no completion choices",
        "collection_protocol_sha256": sha(protocol_raw),
        "original_ledger_sha256": sha((root / "ledger.sqlite3").read_bytes()),
        "max_attempts_per_pair": MAX_ATTEMPTS,
        "max_backoff_seconds": MAX_BACKOFF,
        "timeout_retries": False,
        "sdk_retries": 0,
        "dispatch_ceiling_usd": protocol["dispatch_ceiling_usd"],
        "runner_code_sha256": sha(Path(__file__).read_bytes()),
        "global_cooldown_on_429": True,
        "isolated_ambiguous_outcomes": "never retry; retain missingness/reservation and continue other cells",
        "critical_stops": "identity mismatch, invalid request/config, authorization, funding, budget",
    }
    with (root / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / "retry_policy.json").exists():
            write_once(root / "retry_policy.json", canonical(policy))
        ledger = AttemptLedger(root, policy, authorize_amendment)
        write_once(root / "retry_policies" / (sha(canonical(policy)) + ".json"), canonical(policy))
        # A saved response may precede an interrupted SQLite completion. Recover
        # its cost/outcome without another POST; an absent response stays unknown.
        for row in ledger.rows():
            if row[6] is None and result_path(root / row[7], row[0], row[1]).exists():
                ledger.complete(row[0], row[1], row[2])
        read_with_backoff(lambda: validate_routes(client, protocol["panel"]))
        usage, remaining = read_with_backoff(lambda: key_budget(client))
        baseline = ledger.baseline(fingerprint)
        items = json.loads(cohort)
        latest = ledger.latest()
        fresh: deque = deque()
        retries = []
        for i in range(len(items)):
            for j in range(len(protocol["panel"])):
                m = (i + j) % len(protocol["panel"])
                row = latest.get((i, m))
                record = None if row is None else ledger.read_record(row)
                schedule = scheduled_attempt(row, record, i, m, time.time())
                if schedule is not None:
                    due, attempt = schedule
                    if attempt:
                        heapq.heappush(retries, (due, i, m, attempt))
                    else:
                        fresh.append((i, m, attempt))
        pending = {}
        stop = None
        cooldown = 0.0
        last_budget_check = time.monotonic()
        known_at_check = money(ledger.summary()["known_cost_usd"])
        allowance_at_check = remaining
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            while pending or ((fresh or retries) and stop is None):
                known = money(ledger.summary()["known_cost_usd"])
                if time.monotonic() - last_budget_check >= 10:
                    usage, allowance_at_check = read_with_backoff(lambda: key_budget(client))
                    known_at_check = known
                    last_budget_check = time.monotonic()
                if usage < baseline:
                    raise ValueError("Original billing baseline violated")
                remaining = max(Decimal(0), allowance_at_check - (known - known_at_check))
                budget_blocked = False
                while stop is None and len(pending) < concurrency and time.time() >= cooldown:
                    candidate = next_work(fresh, retries, time.time())
                    if candidate is None:
                        break
                    source, (i, m, attempt) = candidate
                    try:
                        directory = ledger.reserve(
                            i, m, attempt, reservation(protocol["panel"][m]), usage - baseline, remaining
                        )
                    except BudgetStop:
                        budget_blocked = True
                        if not pending:
                            stop = "retry_inclusive_budget_stop"
                        break
                    if source == "retry":
                        heapq.heappop(retries)
                    else:
                        fresh.popleft()
                    future = pool.submit(collect_one, client, directory, items[i], protocol["panel"][m], protocol)
                    pending[future] = (i, m, attempt)
                if not pending:
                    if stop is not None or not (fresh or retries):
                        break
                    time.sleep(wake_delay(fresh, retries, cooldown, time.time()))
                    continue
                timeout = None
                if stop is None and (fresh or retries) and len(pending) < concurrency and not budget_blocked:
                    timeout = wake_delay(fresh, retries, cooldown, time.time())
                done, _ = concurrent.futures.wait(
                    pending, timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done:
                    i, m, attempt = pending.pop(future)
                    future.result()
                    record = ledger.complete(i, m, attempt)
                    if retryable(record):
                        delay = backoff(min(attempt + 1, MAX_ATTEMPTS - 1), i, m)
                        cooldown = max(cooldown, time.time() + delay)
                        if attempt + 1 < MAX_ATTEMPTS:
                            heapq.heappush(retries, (time.time() + delay, i, m, attempt + 1))
                        # Exhausted transient errors remain missing, reserved and audited. They
                        # do not cause an infinite job/process retry loop.
                        continue
                    if critical_failure(record):
                        stop = "critical_identity_configuration_or_funding_stop"
                state = {
                    **ledger.summary(),
                    "queued_attempts": len(fresh) + len(retries),
                    "queued_retries": len(retries),
                    "in_flight": len(pending),
                    "dispatch_stop": stop,
                    "max_backoff_seconds": MAX_BACKOFF,
                }
                (root / "retry_state.json").write_bytes(canonical(state))
                print(json.dumps(state), flush=True)
        output = export_selected(root, ledger, items, protocol, stop)
        final = {**ledger.summary(), "dispatch_stop": stop, "export": str(output)}
        (root / "retry_final.json").write_bytes(canonical(final))
        if stop is not None:
            raise RuntimeError("Bounded retry collection stopped; evidence/reservations preserved")
        return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--authorize-policy-amendment", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY must be injected privately")
    with httpx.Client(
        headers={"Authorization": "Bearer " + key},
        timeout=httpx.Timeout(1200, connect=30),
        transport=httpx.HTTPTransport(retries=0),
        follow_redirects=False,
    ) as client:
        final = run(args.campaign, client, sha(key.encode()), args.concurrency, args.authorize_policy_amendment)
        print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
