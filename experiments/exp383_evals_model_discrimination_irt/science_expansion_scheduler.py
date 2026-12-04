"""Narrow scheduler admission amendment: isolate reviewed backend-loss trials.

The frozen v4 Cell, native episode/spec/grading code, limits and financial ledger
are unchanged. Every old/new intent is nonreplayable. Exact closed-actor and
OCI-exec126 control-server-refused cases stay infrastructure-missing, never zero.
Exact HTTP200 error-only504 timeout envelopes remain unverified/identity-missing;
served-response identity mismatches, auth/funding and unknown shapes stay fatal.
Only that independently leased trial ends; healthy concurrent trials continue.
All other fatal signals and a high local closure rate still stop globally.
"""

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import httpx
import taskforge
from taskforge.resources.verifier import RoundVerifier

from collect import validate_routes
from prepare import canonical, sha, write_once
from science_continue import assert_no_live_owner
from science_expansion import ACTIVE, episode, validate
from science_run import NATIVE_COMMIT, ToolFactory, engine_for, key_state, seed_ledger


def isolated_backend_failure(record: dict, chain: list[dict]) -> bool:
    """Allow only reviewed typed/signature-matched loss, never generic errors."""
    if (
        record["status"] != "infrastructure_failure"
        or record["failure_class"] != "GradedRolloutInterrupted"
        or record["reward"] is not None
        or record["full_pass"] is not None
        or len(chain) != 2
        or chain[0]["class"] != "GradedRolloutInterrupted"
        or chain[0]["detail"] != "Rollout interrupted during advance"
    ):
        return False
    backend = chain[1]
    if backend["class"] == "MachineTerminated":
        return backend["detail"] == "Machine is closed"
    if backend["class"] != "GuestHelperFailed":
        return False
    detail = backend["detail"]
    return (
        detail.startswith("Iris command failed (126): OCI runtime exec failed:")
        and "connecting to control server at PID " in detail
        and "connection refused" in detail
    )


def isolated_error_only_timeout(record: dict, receipt: dict) -> bool:
    """Quarantine one exact no-completion upstream504, not a served identity error."""
    if (
        record["status"] != "identity_mismatch"
        or record["reward"] is not None
        or record["full_pass"] is not None
        or receipt["status"] != "identity_mismatch"
        or receipt["http_status"] != 200
    ):
        return False
    payload = receipt["payload"]
    if not isinstance(payload, dict) or set(payload) != {"error", "id"} or not isinstance(payload["id"], str):
        return False
    error = payload["error"]
    return (
        isinstance(error, dict)
        and error.get("code") == 504
        and error.get("message") == "The operation was aborted"
        and error.get("metadata") == {"error_type": "timeout"}
    )


def closure_rate_stop(recent: deque[bool]) -> bool:
    """Fail closed on clustered resource failures, not a stream of silent losses."""
    return sum(recent) > 3


async def run_remaining(args: argparse.Namespace) -> None:
    root = args.root
    p, cohort, panel = validate(root)
    if not json.loads((root / "canary_gate.json").read_bytes())["passed"]:
        raise ValueError("Need passed original delivery gate")
    if json.loads((root / "sandbox_check.json").read_bytes())["all_tasks"] != 100:
        raise ValueError("Need full100 control qualification")
    review = json.loads(args.review.read_bytes())
    if review["active_after"] != 0 or not review["owned_only"] or not review["reviewed_scheduler_refinement"]:
        raise ValueError("Review and owned cleanup required")
    pending = [
        tuple(x)
        for x in p["planned_cells"]
        if not (root / "episode_intents" / f"i{x[0]:03d}_m{x[1]:02d}.json").exists()
    ]
    if any(m == 12 for _, m in pending):
        raise ValueError("This amendment starts only after expensive audit completed")
    audit = {
        "coordinator_sha256": sha(Path(__file__).read_bytes()),
        "review_sha256": sha(args.review.read_bytes()),
        "protocol_sha256": sha((root / "protocol.json").read_bytes()),
        "pending_sha256": sha(canonical(pending)),
        "untouched_allocations": len(pending),
        "prior_intents_preserved": len(list((root / "episode_intents").glob("*.json"))),
        "episode_replays": 0,
        "grade_relabeling": False,
        "core_task_mdp_decoding_token_financial_policy_changes": False,
        "admission_refinement": "Only exact closed-actor/OCI-exec126 loss during advance or exact HTTP200 error-only504 with no completion/identity end that trial. No reward/label/replay or identity verification claim. All served identity/auth/billing/unknown events or >3 known losses in recent20 episodes stop globally.",
        "concurrency": args.concurrency,
        "timestamp": time.time(),
    }
    write_once(root / "continuations" / f"{args.name}-scheduler.json", canonical(audit))
    keys = set(re.findall(r"\bsk-or-v1-[A-Za-z0-9_-]+", (Path.home() / ".openrouter").read_text()))
    assert len(keys) == 1
    key = keys.pop()
    ledger = seed_ledger(root, p)
    with httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=30.0) as md:
        validate_routes(md, [panel[m] for m in ACTIVE])
    client = httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, timeout=httpx.Timeout(180.0, connect=15.0), follow_redirects=False
    )
    usage, _ = await key_state(client)
    baseline = ledger.baseline(usage, sha(key.encode()))
    global_stop = threading.Event()
    active_events: set[threading.Event] = set()
    loop = asyncio.get_running_loop()

    def stop_all() -> None:
        global_stop.set()
        for event in tuple(active_events):
            event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop_all)
    factory = ToolFactory(root, args.controller)
    engine = engine_for(factory)
    queue = asyncio.Queue()
    for cell in pending:
        queue.put_nowait(cell)
    recent: deque[bool] = deque(maxlen=20)
    isolated = 0

    async def worker() -> None:
        nonlocal isolated
        verifier = RoundVerifier(engine, 60.0)
        try:
            while not queue.empty() and not global_stop.is_set():
                i, m = queue.get_nowait()
                local_stop = threading.Event()
                active_events.add(local_stop)
                try:
                    r = await episode(
                        root, cohort[i], panel[m], client, ledger, baseline, local_stop, factory, verifier
                    )
                finally:
                    active_events.remove(local_stop)
                closed = False
                if local_stop.is_set() and not global_stop.is_set():
                    path = root / "failures" / f"i{i:03d}_m{m:02d}.json"
                    chain = json.loads(path.read_bytes())["chain"] if path.exists() else []
                    closed = isolated_backend_failure(r, chain)
                    receipt_path = None
                    if r["status"] == "identity_mismatch":
                        receipt_path = root / "receipts" / f"i{i:03d}_m{m:02d}_t{r['turns'] - 1:02d}.json"
                        closed = isolated_error_only_timeout(r, json.loads(receipt_path.read_bytes()))
                    if closed:
                        isolated += 1
                        write_once(
                            root / "isolated_backend_audits" / f"i{i:03d}_m{m:02d}.json",
                            canonical(
                                {
                                    "item": i,
                                    "model": m,
                                    "status_preserved": r["status"],
                                    "reward": None,
                                    "episode_replayed": False,
                                    "failure_sha256": sha(path.read_bytes()),
                                    "receipt_sha256": None if receipt_path is None else sha(receipt_path.read_bytes()),
                                    "other_trials_cancelled": False,
                                }
                            ),
                        )
                        await verifier.close()
                        verifier = RoundVerifier(engine, 60.0)
                    else:
                        stop_all()
                recent.append(closed)
                if closure_rate_stop(recent):
                    stop_all()
                print(
                    json.dumps(
                        {
                            "completed": len(list((root / "episodes").glob("*.json"))),
                            "target": p["logical_cells"],
                            "status": r["status"],
                            "isolated_backend_trials": isolated,
                            "global_stop": global_stop.is_set(),
                            **ledger.summary(),
                        }
                    ),
                    flush=True,
                )
        finally:
            await verifier.close()

    tasks = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        stop_all()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        await client.aclose()
        write_once(
            root / "continuations" / f"{args.name}-final.json",
            canonical(
                {
                    "stopped": global_stop.is_set(),
                    "completed": len(list((root / "episodes").glob("*.json"))),
                    "target": p["logical_cells"],
                    "isolated_backend_trials": isolated,
                    **ledger.summary(),
                }
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_URL"))
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if not args.controller or not re.fullmatch(r"[a-z0-9-]+", args.name) or not 1 <= args.concurrency <= 4:
        raise ValueError("Private controller/safe name/bounded concurrency required")
    native = Path(taskforge.__file__).resolve().parents[4]
    if subprocess.check_output(["git", "-C", str(native), "rev-parse", "HEAD"], text=True).strip() != NATIVE_COMMIT:
        raise ValueError("Native pin changed")
    subprocess.run(["git", "-C", str(native), "diff", "--quiet"], check=True)
    assert_no_live_owner(args.root)
    with (args.root / "continuations" / f"{args.name}.lock").open("x") as f:
        f.write(str(os.getpid()))
        f.flush()
        os.fsync(f.fileno())
        asyncio.run(run_remaining(args))


if __name__ == "__main__":
    main()
