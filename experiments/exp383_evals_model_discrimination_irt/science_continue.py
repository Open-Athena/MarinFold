"""Resume ONLY untouched v4 cells after a diagnosed controller interruption.

The frozen model transport, task/limits/harness, source cohort and budget ledger
are imported unchanged. Prior episode intents are never retried or overwritten.
This scheduler has its own immutable owner/audit record, not a new study budget.
"""

import argparse
import asyncio
import json
import math
import os
import random
import re
import signal
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import taskforge
from taskforge.model.content_hash import pretty_json
from taskforge.resources.verifier import RoundVerifier

from collect import validate_routes
from prepare import canonical, sha, write_once
from science_run import (
    NATIVE_COMMIT,
    Cell,
    ToolFactory,
    engine_for,
    key_state,
    seed_ledger,
    source_task,
    spec_for,
    validate_frozen,
)


def untouched(root: Path, items: int, models: int) -> list[tuple[int, int]]:
    """Return never-started cells, excluding every terminal OR ambiguous episode."""
    return [
        (i, m)
        for i in range(items)
        for m in range(models)
        if not (root / "episode_intents" / f"i{i:03d}_m{m:02d}.json").exists()
    ]


def assert_no_live_owner(root: Path) -> None:
    paths = [root / "owner.lock", *(root / "continuations").glob("*.lock")]
    for path in paths:
        if not path.exists():
            continue
        pid = int(path.read_text())
        if Path(f"/proc/{pid}").exists():
            raise RuntimeError("Existing or reused owner PID needs explicit review")


async def resume(args: argparse.Namespace) -> None:
    """Run untouched cells with original billing baseline and no response replay."""
    root = args.root
    protocol, cohort, panel = validate_frozen(root)
    gate = json.loads((root / "canary_gate.json").read_bytes())
    if not gate["continue"] or not json.loads((root / "api_probe.json").read_bytes())["passed"]:
        raise ValueError("Original qualification gate must have passed")
    cells = untouched(root, len(cohort), len(panel))
    random.Random(protocol["seed"]).shuffle(cells)
    audit = {
        "protocol_sha256": sha(canonical(protocol)),
        "scheduler_sha256": sha(Path(__file__).read_bytes()),
        "reason": args.reason,
        "old_intents_retained": len(list((root / "episode_intents").glob("*.json"))),
        "new_cells": len(cells),
        "cell_list_sha256": sha(canonical(cells)),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "policy_or_budget_changed": False,
        "episode_replays": 0,
    }
    write_once(root / "continuations" / f"{args.name}.json", canonical(audit))
    key_text = (Path.home() / ".openrouter").read_text()
    keys = set(re.findall(r"\bsk-or-v1-[A-Za-z0-9_-]+", key_text))
    if len(keys) != 1:
        raise ValueError("Expected one credential")
    key = keys.pop()
    ledger = seed_ledger(root, protocol)
    with httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=30.0) as metadata:
        validate_routes(metadata, panel)
    client = httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, timeout=httpx.Timeout(180.0, connect=15.0), follow_redirects=False
    )
    usage, _ = await key_state(client)
    baseline = ledger.baseline(usage, sha(key.encode()))
    stop = threading.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    factory = ToolFactory(root, args.controller)
    engine = engine_for(factory)
    verifiers = [RoundVerifier(engine, 60.0) for _ in range(args.concurrency)]
    queue = asyncio.Queue()
    for cell in cells:
        queue.put_nowait(cell)

    async def worker(v: RoundVerifier) -> None:
        while not queue.empty() and not stop.is_set():
            i, m = queue.get_nowait()
            name = f"i{i:03d}_m{m:02d}.json"
            write_once(
                root / "episode_intents" / name,
                canonical(
                    {
                        "item": i,
                        "model": m,
                        "protocol": sha(canonical(protocol)),
                        "continuation": args.name,
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                    }
                ),
            )
            task = source_task(cohort[i]).submission.task
            runtime = (
                "Actual shell working directory: "
                + (task.environment_requirements.working_directory or "/workspace")
                + ". Solver inputs (verified relative paths): "
                + json.dumps([r.path for r in task.resources.worker])
                + ". Use these runtime paths if narrative paths differ."
            )
            call = Cell(root, i, panel[m], client, ledger, baseline, stop, runtime=runtime)
            started = time.monotonic()
            status = "infrastructure_failure"
            reward = None
            score = None
            failure = None
            try:
                result = await v.rollouts.run_task(spec_for(task, factory), call)
                write_once(root / "native" / name, pretty_json(result).encode())
                grade = result.grade
                status = call.fault or (
                    "graded"
                    if str(grade.status) == "graded"
                    and grade.failure is None
                    and grade.reward is not None
                    and math.isfinite(grade.reward)
                    and result.rollout.stop_reason == "stop"
                    else "unscored_native_limit_or_failure"
                )
                if status == "graded" and grade.reward == 0 and call.last_content is not None:
                    try:
                        json.loads(call.last_content)
                    except json.JSONDecodeError:
                        status = "format_failure"
                if status == "graded":
                    reward = grade.reward
                    score = int(
                        grade.passed
                        if grade.passed is not None
                        else math.isclose(reward, grade.score_max, abs_tol=1e-9, rel_tol=1e-9)
                    )
            except (RuntimeError, ValueError, httpx.HTTPError) as error:
                status = call.fault or "infrastructure_failure"
                failure = type(error).__name__
                chain = []
                cause = error
                while cause is not None:
                    chain.append({"class": type(cause).__name__, "detail": str(cause)})
                    cause = cause.__cause__
                write_once(root / "failures" / name, canonical({"chain": chain}))
                if call.fault is None:
                    stop.set()
            record = {
                "item": i,
                "model": m,
                "source_group": cohort[i]["source_group"],
                "status": status,
                "reward": reward,
                "full_pass": score,
                "turns": call.turn,
                "tool_calls": call.tool_calls,
                "tool_transport": panel[m]["tool_transport"],
                "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens,
                "api_seconds": call.api_seconds,
                "elapsed_seconds": time.monotonic() - started,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "failure_class": failure,
            }
            write_once(root / "episodes" / name, canonical(record))
            print(
                json.dumps(
                    {
                        "continuation": args.name,
                        "completed": len(list((root / "episodes").glob("*.json"))),
                        "target": protocol["logical_cells"],
                        "status": status,
                        **ledger.summary(),
                    }
                ),
                flush=True,
            )

    tasks = [asyncio.create_task(worker(v)) for v in verifiers]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        stop.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        await asyncio.gather(*(v.close() for v in verifiers))
        await client.aclose()
        write_once(
            root / "continuations" / f"{args.name}-final.json",
            canonical(
                {
                    "stopped": stop.is_set(),
                    "completed": len(list((root / "episodes").glob("*.json"))),
                    "target": protocol["logical_cells"],
                    **ledger.summary(),
                }
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--reason", choices=("controller_recovered", "upstream_error_envelope_reviewed"), required=True)
    parser.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_URL"))
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+", args.name) or not args.controller or not 1 <= args.concurrency <= 4:
        raise ValueError("Require a safe continuation name, private controller and concurrency 1..4")
    native = Path(taskforge.__file__).resolve().parents[4]
    if subprocess.check_output(["git", "-C", str(native), "rev-parse", "HEAD"], text=True).strip() != NATIVE_COMMIT:
        raise ValueError("Native revision changed")
    subprocess.run(["git", "-C", str(native), "diff", "--quiet"], check=True)
    assert_no_live_owner(args.root)
    (args.root / "continuations").mkdir(exist_ok=True)
    with (args.root / "continuations" / f"{args.name}.lock").open("x") as f:
        f.write(str(os.getpid()))
        f.flush()
        os.fsync(f.fileno())
        asyncio.run(resume(args))


if __name__ == "__main__":
    main()
