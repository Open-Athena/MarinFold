"""Prospective 100-item expansion, preserving v4 transport and the original $50 cap.

Only newly prepared source-record groups are eligible. Original ordinals remain:
2/5 receive no allocation (no usable v4 grades), Sonnet12 has a deterministic
20-item audit allocation, and the other13 observed respondents receive100 each.
All planned omissions and unavailable outcomes are explicit, never verifier zeros.
"""

import argparse
import asyncio
import json
import math
import os
import random
import re
import signal
import sqlite3
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import taskforge
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage
from taskforge.model.content_hash import pretty_json
from taskforge.resources.grading import GradeCandidate, GradingResource
from taskforge.resources.verifier import RoundVerifier

from collect import validate_routes
from prepare import canonical, sha, write_once
from science_continue import assert_no_live_owner
from science_run import (
    NATIVE_COMMIT,
    PER_TURN_OUTPUT,
    RUNTIME,
    TEXT_INSTRUCTION,
    Cell,
    ToolFactory,
    code_hashes,
    engine_for,
    key_state,
    seed_ledger,
    source_task,
    spec_for,
)
from science_tools import native_message

ACTIVE = (0, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
REFERENCE = (7, 11, 14)
HELPERS = ("science_expansion.py", "science_expansion_prepare.py", "science_continue.py")


def hashes() -> dict:
    return {**code_hashes(), **{n: sha(Path(__file__).with_name(n).read_bytes()) for n in HELPERS}}


def plan_cells(items: int, seed: int) -> list[tuple[int, int]]:
    """Fix allocation/order before new responses: canary, early audit, coverage, rest."""
    audit = [0, *sorted(range(1, items), key=lambda i: sha(canonical([seed, "sonnet_audit", i])))[:19]]
    first = [(0, m) for m in ACTIVE]
    audits = [(i, 12) for i in audit if i != 0]
    coverage = [(i, 14) for i in range(1, items)]
    others = [(i, m) for i in range(1, items) for m in ACTIVE if m not in (12, 14)]
    random.Random(seed).shuffle(others)
    return [*first, *audits, *coverage, *others]


def freeze(args: argparse.Namespace) -> None:
    """Snapshot completed finance read-only, pin original routes and allocation."""
    root = args.root
    cohort = json.loads((root / "cohort.json").read_bytes())
    if len(cohort) != 100 or len({r["source_family"] for r in cohort}) != 100:
        raise ValueError("Need exactly100 new source-record families")
    complete = json.loads((args.parent / "operator_complete.json").read_bytes())
    cleanup = json.loads((args.parent / "final_cleanup.json").read_bytes())
    if complete["collector_active"] or any(c["active"] for c in cleanup["checks"]):
        raise ValueError("Prior run must be stopped/cleaned")
    assert_no_live_owner(args.parent)
    with (
        sqlite3.connect(f"file:{args.parent / 'ledger.sqlite3'}?mode=ro", uri=True) as source,
        sqlite3.connect(root / "parent_ledger.sqlite3") as dest,
    ):
        source.backup(dest)
    panel = json.loads((args.parent / "panel.json").read_bytes())
    if [m["ordinal"] for m in panel] != list(range(16)):
        raise ValueError("Preserve original model ordinals")
    for m in panel:
        if m["max_tokens"] != PER_TURN_OUTPUT:
            raise ValueError("No decoding change")
    keys = set(re.findall(r"\bsk-or-v1-[A-Za-z0-9_-]+", (Path.home() / ".openrouter").read_text()))
    assert len(keys) == 1
    with httpx.Client(headers={"Authorization": "Bearer " + keys.pop()}, timeout=30.0) as client:
        validate_routes(client, [panel[m] for m in ACTIVE])
    cells = plan_cells(100, 3830319)
    protocol = {
        "profile": "science_expansion100_v1",
        "code_hashes": hashes(),
        "native_commit": NATIVE_COMMIT,
        "seed": 3830319,
        "items": 100,
        "models": 16,
        "active_models": list(ACTIVE),
        "reference_models_never_probed_primary": list(REFERENCE),
        "additional_reference_audit_model": 12,
        "audit_items": sorted(i for i, m in cells if m == 12),
        "primary_probe_candidates": [m for m in ACTIVE if m not in (*REFERENCE, 12)],
        "logical_cells": len(cells),
        "all_dispositions": 1600,
        "allocation": "13 observed respondents x100 plus Sonnet12 x20 deterministic source-balanced audit; ordinals2/5 not allocated",
        "planned_cells": cells,
        "cohort_sha256": sha(canonical(cohort)),
        "panel_sha256": sha(canonical(panel)),
        "parent_ledger_sha256": sha((root / "parent_ledger.sqlite3").read_bytes()),
        "parent_protocol_sha256": sha((args.parent / "protocol.json").read_bytes()),
        "authorization": "User explicitly approved100 additional items; preserve original50USD total cap and prior exposure. No existing cell replay.",
        "hard_ceiling_usd": "50",
        "dispatch_ceiling_usd": "45",
        "paid_retries": 0,
        "max_turns": 16,
        "per_turn_output_tokens": 8192,
        "episode_output_tokens": 16384,
        "episode_input_tokens": 131072,
        "temperature": 0,
        "top_p": 1,
        "reasoning": "provider_default",
        "runtime_instruction": RUNTIME,
        "text_instruction": TEXT_INSTRUCTION,
        "native_tool_choice": "auto",
        "old_observations": "Original31 retained as calibration bank; no shakedown score pooling or task/route changes. New100 groups are held-out expansion.",
        "evaluation": "Freeze original31 anchor fits/selectors. Replay1/2/4 calls using only candidate responses; predict reserved reference responses without exposing them to selectors. Full shared fitted rank secondary, not truth.",
        "coverage_gate": {
            "minimum_usable_grades": 8,
            "minimum_usable_reference_models": 2,
            "maximum_tool_protocol_failures": 2,
            "unexpected_infrastructure_failures": 0,
            "answer_correctness_used": False,
        },
        "currency": "Original key baseline/fingerprint and all2862 prior physical intents imported once, including unresolved charges. Historical cost projection is not a guaranteed quote.",
        "training_approved": False,
        "independent_scientific_validation": False,
        "new_paid_calls_at_freeze": 0,
    }
    write_once(root / "panel.json", canonical(panel))
    write_once(root / "protocol.json", canonical(protocol))
    ledger = seed_ledger(root, protocol)
    print(
        json.dumps(
            {
                "items": 100,
                "planned_episodes": len(cells),
                "record_groups": 100,
                "new_paid_calls": 0,
                "carry": ledger.summary(),
            }
        )
    )


def validate(root: Path) -> tuple[dict, list, list]:
    p = json.loads((root / "protocol.json").read_bytes())
    c = json.loads((root / "cohort.json").read_bytes())
    m = json.loads((root / "panel.json").read_bytes())
    if (
        p["code_hashes"] != hashes()
        or p["cohort_sha256"] != sha(canonical(c))
        or p["panel_sha256"] != sha(canonical(m))
    ):
        raise ValueError("Frozen expansion changed")
    return p, c, m


def actor_check_script() -> str:
    """Run only inside the credential-free sandbox; never on the credentialed host."""
    return "import os,socket\nfrom pathlib import Path\nassert not any('OPENROUTER' in k or k in ('WANDB_API_KEY','AWS_SECRET_ACCESS_KEY','GOOGLE_APPLICATION_CREDENTIALS') for k in os.environ)\nassert not Path('/tests/grader.py').exists()\ns=socket.socket();s.settimeout(2);assert s.connect_ex(('169.254.169.254',80))!=0;s.close()\nprint('input-staging-and-isolation-ok')"


async def check(args: argparse.Namespace) -> None:
    """Every task: real controls plus native shell/input-staging/submission round trip."""
    _, cohort, _ = validate(args.root)
    factory = ToolFactory(args.root, args.controller)
    engine = engine_for(factory)
    queue = asyncio.Queue()
    for r in cohort:
        queue.put_nowait(r)

    async def worker() -> None:
        v = RoundVerifier(engine, 60.0)
        try:
            while not queue.empty():
                r = queue.get_nowait()
                wp = source_task(r)
                task = wp.submission.task
                spec = spec_for(task, factory, replay=True)
                engine.check(spec)
                resource = GradingResource(v.grades, "expansion100-scripted-no-inference")
                positive = next(c for c in wp.submission.controls if c.kind == "positive")
                negative = next(c for c in wp.submission.controls if c.kind == "negative")
                for control in (positive, negative):
                    grade = await resource.grade(GradeCandidate(spec, control.candidate))
                    if not control.expected.met_by(grade):
                        raise ValueError("Frozen positive/negative control failed")
                if positive.candidate.files or not isinstance(positive.candidate.reply, str):
                    raise ValueError("Need inline positive for tool/submission qualification")
                turn = 0

                async def scripted(request: ModelRequest, reply: str = positive.candidate.reply) -> ModelTurn:
                    nonlocal turn
                    turn += 1
                    if turn == 1:
                        message, reason = native_message(
                            {
                                "tool_calls": [
                                    {
                                        "id": "qualified-shell",
                                        "type": "function",
                                        "function": {
                                            "name": request.options["tools"][0]["function"]["name"],
                                            "arguments": json.dumps(
                                                {"command": "python3 - <<'PY'\n" + actor_check_script() + "\nPY"}
                                            ),
                                        },
                                    }
                                ]
                            },
                            "tool_calls",
                        )
                    else:
                        if turn != 2 or "input-staging-and-isolation-ok" not in str(request.messages[-1]):
                            raise ValueError("Shell round trip failed")
                        message, reason = native_message(
                            {
                                "tool_calls": [
                                    {
                                        "id": "qualified-submit",
                                        "type": "function",
                                        "function": {
                                            "name": "submit_answer",
                                            "arguments": json.dumps({"answer": json.loads(reply)}),
                                        },
                                    }
                                ]
                            },
                            "tool_calls",
                        )
                    return ModelTurn(message, (), (), None, reason, usage=TokenUsage(1, 1))

                result = await v.rollouts.run_task(spec, scripted)
                if not positive.expected.met_by(result.grade):
                    raise ValueError("Tool/JSON submission changed positive grade")
                write_once(
                    args.root / "checks" / f"{r['item']:03d}.json",
                    canonical(
                        {
                            "item": r["item"],
                            "positive": True,
                            "negative": True,
                            "live_shell_staging_submission": True,
                            "actor_isolation": True,
                            "new_paid_calls": 0,
                        }
                    ),
                )
        finally:
            await v.close()

    await asyncio.gather(*(worker() for _ in range(4)))
    write_once(
        args.root / "sandbox_check.json",
        canonical(
            {
                "all_tasks": len(cohort),
                "positive_negative_controls": True,
                "live_shell_staging_submission": True,
                "actor_isolation": True,
                "text_adapter_unchanged_and_previously_qualified": True,
                "new_paid_calls": 0,
            }
        ),
    )
    print("100 task control/input/shell/submission/isolation checks passed; no inference.", flush=True)


async def episode(
    root: Path, row: dict, model: dict, client, ledger, baseline, stop, factory, v: RoundVerifier
) -> dict:
    """One nonreplayable physical episode using the unchanged v4 served transport."""
    i, m = row["item"], model["ordinal"]
    name = f"i{i:03d}_m{m:02d}.json"
    write_once(
        root / "episode_intents" / name,
        canonical({"item": i, "model": m, "timestamp_utc": datetime.now(UTC).isoformat()}),
    )
    task = source_task(row).submission.task
    runtime = (
        "Actual shell working directory: "
        + (task.environment_requirements.working_directory or "/workspace")
        + ". Solver inputs (verified relative paths): "
        + json.dumps([r.path for r in task.resources.worker])
        + ". Use these runtime paths if narrative paths differ."
    )
    call = Cell(root, i, model, client, ledger, baseline, stop, runtime=runtime)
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
        "source_group": row["source_group"],
        "status": status,
        "reward": reward,
        "full_pass": score,
        "turns": call.turn,
        "tool_calls": call.tool_calls,
        "tool_transport": model["tool_transport"],
        "input_tokens": call.input_tokens,
        "output_tokens": call.output_tokens,
        "api_seconds": call.api_seconds,
        "elapsed_seconds": time.monotonic() - started,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "failure_class": failure,
    }
    write_once(root / "episodes" / name, canonical(record))
    return record


async def run(args: argparse.Namespace) -> None:
    """Staged allocation with exclusive owners; reviewed continuation skips ALL intents."""
    p, c, panel = validate(args.root)
    checks = json.loads((args.root / "sandbox_check.json").read_bytes())
    if checks["all_tasks"] != 100:
        raise ValueError("Need complete qualification")
    ledger = seed_ledger(args.root, p)
    keys = set(re.findall(r"\bsk-or-v1-[A-Za-z0-9_-]+", (Path.home() / ".openrouter").read_text()))
    assert len(keys) == 1
    key = keys.pop()
    with httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=30.0) as md:
        validate_routes(md, [panel[m] for m in ACTIVE])
    client = httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, timeout=httpx.Timeout(180.0, connect=15.0), follow_redirects=False
    )
    usage, _ = await key_state(client)
    baseline = ledger.baseline(usage, sha(key.encode()))
    stop = threading.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    factory = ToolFactory(args.root, args.controller)
    engine = engine_for(factory)
    vs = [RoundVerifier(engine, 60.0) for _ in range(args.concurrency)]
    pending = [
        tuple(x)
        for x in p["planned_cells"]
        if not (args.root / "episode_intents" / f"i{x[0]:03d}_m{x[1]:02d}.json").exists()
    ]
    write_once(
        args.root / "continuations" / f"{args.name}.json",
        canonical(
            {
                "reason": args.reason,
                "protocol_sha256": sha(canonical(p)),
                "untouched_cells": len(pending),
                "episode_replays": 0,
                "pending_sha256": sha(canonical(pending)),
            }
        ),
    )

    async def wave(cells: list[tuple[int, int]]) -> None:
        queue = asyncio.Queue()
        for x in cells:
            queue.put_nowait(x)

        async def worker(v: RoundVerifier) -> None:
            while not queue.empty() and not stop.is_set():
                i, m = queue.get_nowait()
                r = await episode(args.root, c[i], panel[m], client, ledger, baseline, stop, factory, v)
                print(
                    json.dumps(
                        {
                            "completed": len(list((args.root / "episodes").glob("*.json"))),
                            "target": p["logical_cells"],
                            "status": r["status"],
                            **ledger.summary(),
                        }
                    ),
                    flush=True,
                )

        tasks = [asyncio.create_task(worker(v)) for v in vs]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    try:
        gate_path = args.root / "canary_gate.json"
        if not gate_path.exists():
            if args.reason != "initial":
                raise ValueError("Incomplete initial qualification needs review, not automatic refill")
            await wave([x for x in pending if x[0] == 0])
            rs = [json.loads(x.read_bytes()) for x in (args.root / "episodes").glob("i000_*.json")]
            grades = sum(r["status"] == "graded" for r in rs)
            refs = sum(r["status"] == "graded" and r["model"] in REFERENCE for r in rs)
            passed = (
                not stop.is_set()
                and grades >= 8
                and refs >= 2
                and sum(r["status"] == "tool_protocol_failure" for r in rs) <= 2
            )
            if not passed:
                stop.set()
            write_once(
                gate_path,
                canonical(
                    {
                        "passed": passed,
                        "usable_grades": grades,
                        "usable_reference_models": refs,
                        "correctness_used": False,
                    }
                ),
            )
            pending = [x for x in pending if x[0] != 0]
        elif not json.loads(gate_path.read_bytes())["passed"]:
            raise ValueError("Canary failed; no continuation")
        # Complete the predeclared expensive audit before cheaper bulk admissions;
        # this preserves full-context request reservations near the dispatch cap.
        audits = [x for x in pending if x[1] == 12]
        others = [x for x in pending if x[1] != 12]
        await wave(audits)
        if not stop.is_set():
            await wave(others)
    finally:
        await asyncio.gather(*(v.close() for v in vs))
        await client.aclose()
        write_once(
            args.root / "continuations" / f"{args.name}-final.json",
            canonical(
                {
                    "stopped": stop.is_set(),
                    "completed": len(list((args.root / "episodes").glob("*.json"))),
                    "target": p["logical_cells"],
                    **ledger.summary(),
                }
            ),
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["freeze", "check", "run"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--parent", type=Path)
    p.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_URL"))
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--name", default="run-1")
    p.add_argument(
        "--reason", choices=["initial", "controller_recovered", "upstream_error_envelope_reviewed"], default="initial"
    )
    args = p.parse_args()
    native = Path(taskforge.__file__).resolve().parents[4]
    if subprocess.check_output(["git", "-C", str(native), "rev-parse", "HEAD"], text=True).strip() != NATIVE_COMMIT:
        raise ValueError("Native pin changed")
    subprocess.run(["git", "-C", str(native), "diff", "--quiet"], check=True)
    if args.mode == "freeze":
        freeze(args)
        return
    if not args.controller or not 1 <= args.concurrency <= 4:
        raise ValueError("Need controller and bounded concurrency")
    if args.mode == "check":
        asyncio.run(check(args))
        return
    if not re.fullmatch(r"[a-z0-9-]+", args.name):
        raise ValueError("Unsafe owner name")
    assert_no_live_owner(args.root)
    (args.root / "continuations").mkdir(exist_ok=True)
    with (args.root / "continuations" / f"{args.name}.lock").open("x") as f:
        f.write(str(os.getpid()))
        f.flush()
        os.fsync(f.fileno())
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
