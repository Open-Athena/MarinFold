"""Bounded evaluation-only science-task pilot with a common text shell interface.

Run with the pinned Marin task-engine environment documented in SCIENCE_PILOT.md.
No generated code runs on the credential-bearing host. Native tasks/graders stay
unchanged; text-to-tool adaptation is explicit and common to every respondent.
Every POST has an independent durable intent. No paid retries or answer repairs.
"""

import argparse
import asyncio
import base64
import csv
import json
import math
import os
import platform
import random
import re
import signal
import subprocess
import threading
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import taskforge
from rolloutengine.models import ModelRequest, ModelTurn, RolloutLimits, TaskRolloutSpec, TokenUsage, TraceMode
from shellbox.backends.iris.machine import IrisMachine, IrisMachineFactory
from shellbox.image import RegistryImage
from shellbox.machine import MachineSpec, NetworkPolicy
from taskcompendium.models import TaskSpec
from taskforge.lowering import MachineLimits, MachineSettings, lower, rollout_engine
from taskforge.model.content_hash import pretty_json
from taskforge.model.workpiece import WORKPIECE
from taskforge.resources.verifier import RoundVerifier

from collect import API, BudgetStop, Ledger, key_budget, money, reservation, validate_routes
from prepare import canonical, make_panel, sha, write_once

NATIVE_COMMIT = "c3288dc50222ea81d94d730bce1cf14e62d15004"
MAX_TURNS = 8
TOTAL_OUTPUT = 16384
TOTAL_INPUT = 32768
OPERATIONAL_CEILING = Decimal(45)
SHELL_PROTOCOL = """You have a credential-free Linux shell with Python. To execute a shell command,
your ENTIRE response must be exactly one fenced bash block:
```bash
<command>
```
The command runs in the task's workspace and its output is returned to you.
Any other response is your FINAL answer, graded exactly under the task's original
answer contract. Do not fence a final JSON answer unless the task allows that.
You have at most 8 responses and 16384 completion tokens TOTAL, including reasoning.
Use commands to inspect the inputs and calculate, then give the requested answer.
No internet is available. Do not change the supplied input files.
"""
# Only pre-inspected cases, not a response-dependent filter on new collection.
HOLDS = {
    18: "missing_output_artifact",
    27: "unresolved_zero",
    35: "last_digit_only",
    80: "sampling_unit_conflict",
    120: "json_failure",
    164: "id_type_failure",
    178: "effect_size_definition",
    214: "unresolved_zero_and_terminology",
    265: "json_failure",
}


def text_messages(messages: tuple[dict, ...]) -> list[dict]:
    """Translate a recorded native conversation to one frozen text-shell protocol."""
    result = [{"role": "user", "content": SHELL_PROTOCOL}]
    for m in messages:
        if m.get("tool_calls"):
            calls = m["tool_calls"]
            if len(calls) != 1:
                raise ValueError("One shell command per turn required")
            args = json.loads(calls[0]["function"]["arguments"])
            result.append({"role": "assistant", "content": "```bash\n" + args["command"] + "\n```"})
        elif m["role"] == "tool":
            result.append({"role": "user", "content": "Shell result:\n" + m["content"]})
        else:
            if not isinstance(m.get("content"), str):
                raise ValueError("Only text conversations supported")
            result.append({"role": "assistant" if m["role"] == "assistant" else "user", "content": m["content"]})
    return result


def parse_turn(content: str, options: dict, usage: dict, call_id: str = "shell-0") -> ModelTurn:
    """Recognize only an entire fenced bash command; never search/repair a final answer."""
    match = re.fullmatch(r"\s*```bash\n(.*?)\n```\s*", content, re.DOTALL)
    message: dict[str, Any] = {"role": "assistant", "content": content}
    stop = "stop"
    if match:
        tools = options.get("tools", [])
        if len(tools) != 1 or "command" not in tools[0]["function"]["parameters"].get("properties", {}):
            raise ValueError("Task must expose exactly one command-based shell")
        message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tools[0]["function"]["name"], "arguments": json.dumps({"command": match[1]})},
                }
            ],
        }
        stop = "tool_calls"
    return ModelTurn(
        message,
        (),
        (),
        None,
        stop,
        text=content,
        metadata={"adapter": "fenced_bash_v1", "evaluation_only": True},
        usage=TokenUsage(usage["prompt_tokens"], usage["completion_tokens"]),
    )


class PilotFactory(IrisMachineFactory):
    """Record exactly this pilot's sandbox identities for bounded cleanup."""

    def __init__(self, root: Path, controller: str):
        super().__init__(controller_url=controller, scheduling_timeout=180, job_ttl=1200, secret_env={})
        self.root = root

    def _submit_sync(self, spec: MachineSpec, source: RegistryImage) -> IrisMachine:
        machine = super()._submit_sync(spec, source)
        job = str(machine.job.job_id)
        write_once(self.root / "sandboxes" / (sha(job.encode()) + ".json"), canonical({"job": job}))
        return machine


def native_spec(task: TaskSpec, factory: IrisMachineFactory, *, replay: bool = False) -> TaskRolloutSpec:
    """Lower an unchanged native task with denied egress and no injected secrets."""
    machine = MachineSettings(NetworkPolicy.DENY, MachineLimits(memory_mb=1024, cpus=1), None, 240.0, 60.0)
    limits = RolloutLimits(
        max_turns=MAX_TURNS,
        max_total_tokens=None if replay else 50000,
        model_turn_timeout=180.0,
        tool_turn_timeout=90.0,
        total_turn_timeout=600.0,
        attempt_timeout=1200.0,
        verifier_timeout=300.0,
        cleanup_timeout=60.0,
    )
    return lower(
        task, task_machine=machine, verifier_machine=machine, limits=limits, factories={factory.backend.value: factory}
    ).model_copy(update={"trace": TraceMode.MESSAGES})


def prepare_campaign(args: argparse.Namespace) -> None:
    """Freeze hash-verified native accepted versions and an explicit exclusion audit."""
    root = args.root
    root.mkdir(parents=True, exist_ok=False)
    source = args.source
    with (source / "native-outcomes.csv").open() as f:
        rows = list(csv.DictReader(f))
    files = {sha(p.read_bytes()): p for p in (source / "terminal-cache").glob("*.json")}
    cohort = []
    audit = []
    groups: dict[str, int] = {}
    for ordinal, row in enumerate(rows):
        if row["terminal"] != "accepted" or row["native_band"] != "in_band":
            continue
        p = files[row["workpiece_sha256"]]
        wp = WORKPIECE.validate_json(p.read_bytes())
        if wp.submission is None or wp.decisions[-1].kind != "accept":
            raise ValueError("Invalid terminal source")
        if wp.submission.digest != wp.evidence[-1].task_digest:
            raise ValueError("Final-version evidence mismatch")
        evidence = wp.evidence[-1]
        reason = HOLDS.get(ordinal)
        if any(t.cause is not None or t.grade is None or str(t.grade.status) != "graded" for t in evidence.solver):
            reason = "ungraded_or_submission_failure"
        if not evidence.controls or any(not c.met for c in evidence.controls):
            reason = "control_failure"
        task = wp.submission.task
        if "shell" not in task.environment_requirements.capabilities:
            reason = "missing_shell_capability"
        if (
            task.final_tools
            or len(task.interaction_tools) > 1
            or task.environment_requirements.environment_variables
            or any(
                binding.kind != "shell" or binding.command_parameter != "command"
                for binding in task.tool_bindings.values()
            )
        ):
            reason = "unsupported_task_interface"
        audit.append({"source_ordinal": ordinal, "included": reason is None, "reason": reason})
        if reason is not None:
            continue
        workspace = json.loads(
            (source / "inputs" / row["bank"] / (row["candidate_id"] + ".workspace.json")).read_bytes()
        )
        prov = next(x for x in workspace if x["path"].endswith("/provenance.json"))
        provenance = json.loads(base64.b64decode(prov["source"]["content_base64"]))
        family = provenance["cell"]["source"]["family"]
        group = groups.setdefault(family, len(groups))
        i = len(cohort)
        write_once(root / "tasks" / f"{i:03d}.json", task.model_dump_json().encode())
        cohort.append(
            {
                "item": i,
                "source_ordinal": ordinal,
                "source_group": group,
                "task_sha256": sha((root / "tasks" / f"{i:03d}.json").read_bytes()),
                "workpiece_sha256": row["workpiece_sha256"],
                "workpiece_path": str(p),
                "old_rewards": [t.grade.reward for t in evidence.solver],
            }
        )
    selection = json.loads(args.selection.read_bytes())
    panel = make_panel(selection, args.quotes)
    protocol = {
        "profile": "science_mixed_glm_text_shell_v1",
        "native_commit": NATIVE_COMMIT,
        "code_sha256": sha(Path(__file__).read_bytes()),
        "helper_sha256": {p: sha(Path(__file__).with_name(p).read_bytes()) for p in ("collect.py", "prepare.py")},
        "items": len(cohort),
        "models": len(panel),
        "logical_cells": len(cohort) * len(panel),
        "max_turns": MAX_TURNS,
        "episode_output_tokens": TOTAL_OUTPUT,
        "episode_input_tokens": TOTAL_INPUT,
        "hard_ceiling_usd": "50",
        "dispatch_ceiling_usd": str(OPERATIONAL_CEILING),
        "paid_retries": 0,
        "temperature": 0,
        "top_p": 1,
        "reasoning": "provider_default",
        "text_shell_instruction": SHELL_PROTOCOL,
        "seed": 3830202,
        "trace": "messages_evaluation_only",
        "exclusion_audit_sha256": sha(canonical(audit)),
        "cohort_sha256": sha(canonical(cohort)),
        "panel_sha256": sha(canonical(panel)),
        "training_approved": False,
        "independent_scientific_validation": False,
    }
    write_once(root / "cohort.json", canonical(cohort))
    write_once(root / "panel.json", canonical(panel))
    write_once(root / "exclusions.json", canonical(audit))
    write_once(root / "protocol.json", canonical(protocol))
    print(json.dumps({"items": len(cohort), "models": len(panel), "cells": len(cohort) * len(panel), "paid_calls": 0}))


class CellModel:
    """One non-replayable physical episode with separately reserved POSTs."""

    def __init__(
        self,
        root: Path,
        item: int,
        model: dict,
        client: httpx.Client,
        ledger: Ledger,
        baseline: Decimal,
        stop: threading.Event,
    ):
        self.root, self.item, self.model, self.client, self.ledger, self.baseline, self.stop = (
            root,
            item,
            model,
            client,
            ledger,
            baseline,
            stop,
        )
        self.turn = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.fault: str | None = None
        self.last_content: str | None = None
        self.api_seconds = 0.0

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        return await asyncio.to_thread(self.call, request)

    def call(self, request: ModelRequest) -> ModelTurn:
        if self.fault is not None:
            raise RuntimeError("Episode already ended; never resample a failed call")
        if self.stop.is_set():
            self.fault = "campaign_stopped"
            raise BudgetStop("Campaign stopped")
        messages = text_messages(request.messages)
        # UTF-8 size + generous framing is a local admission guard, NOT a claim
        # about proprietary tokenization. Financial reservation uses full advertised
        # context instead. Any usage exceeding the episode guard ends further calls.
        bound = len(canonical(messages)) + 4096
        remaining = TOTAL_OUTPUT - self.output_tokens
        if self.turn >= MAX_TURNS or self.input_tokens + bound > TOTAL_INPUT or remaining <= 0:
            self.fault = "episode_token_or_turn_limit"
            raise RuntimeError("Episode admission limit")
        turn = self.turn
        self.turn += 1
        flat = self.item * MAX_TURNS + turn
        m = self.model["ordinal"]
        model = {**self.model, "max_tokens": remaining}
        try:
            usage, credit = key_budget(self.client)
        except (httpx.HTTPError, ValueError):
            self.fault = "billing_metadata_failure"
            self.stop.set()
            raise
        delta = max(Decimal(0), usage - self.baseline)
        with self.ledger.connect() as db:
            previous = db.execute("SELECT value FROM metadata WHERE key='maximum_key_delta'").fetchone()
            floor = max(delta, Decimal(previous[0]) if previous else Decimal(0))
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('maximum_key_delta',?)", (str(floor),))
        amount = reservation(model)
        try:
            reserved = self.ledger.reserve(flat, m, amount, floor, credit)
        except BudgetStop:
            self.fault = "budget_stop"
            self.stop.set()
            raise
        if not reserved:
            self.fault = "existing_physical_intent"
            self.stop.set()
            raise RuntimeError("Never replay a POST")
        body = {
            "model": model["model"],
            "messages": messages,
            model["completion_parameter"]: remaining,
            "temperature": 0,
            "top_p": 1,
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
        path = self.root / "requests" / f"i{self.item:03d}_m{m:02d}_t{turn:02d}.json"
        write_once(path, canonical(body))
        start = time.monotonic()
        actual = None
        payload = None
        status = "transport_uncertain"
        http_status = None
        try:
            response = self.client.post(API + "/chat/completions", json=body)
            http_status = response.status_code
            write_once(self.root / "raw" / path.name, response.content)
            payload = response.json()
            if (
                isinstance(payload, dict)
                and isinstance(payload.get("usage"), dict)
                and payload["usage"].get("cost") is not None
            ):
                try:
                    actual = money(payload["usage"]["cost"])
                except ValueError:
                    self.fault = "invalid_billing_metadata"
                    self.stop.set()
                    raise
            if not response.is_success:
                status = "provider_error"
                if http_status in (400, 401, 402, 403, 404):
                    self.stop.set()
            elif not isinstance(payload, dict):
                status = "response_invalid"
            elif payload.get("provider") != model["provider_name"] or payload.get("model") != model["model"]:
                status = "identity_mismatch"
                self.stop.set()
            elif not isinstance(payload.get("usage"), dict) or any(
                type(payload["usage"].get(k)) is not int or payload["usage"][k] < 0
                for k in ("prompt_tokens", "completion_tokens")
            ):
                status = "usage_missing"
            elif (
                not isinstance(payload.get("choices"), list)
                or len(payload["choices"]) != 1
                or not isinstance(payload["choices"][0], dict)
                or not isinstance(payload["choices"][0].get("message"), dict)
                or not isinstance(payload["choices"][0]["message"].get("content"), str)
            ):
                status = "response_invalid"
            elif payload["choices"][0].get("finish_reason") == "length":
                status = "truncation"
            elif payload["choices"][0].get("finish_reason") != "stop":
                status = "nonterminal_response"
            else:
                status = "served"
        except (httpx.HTTPError, json.JSONDecodeError):
            # An ambiguous POST is missing with its reservation retained, not retried.
            status = "transport_uncertain"
        record = {
            "item": self.item,
            "model": m,
            "turn": turn,
            "status": status,
            "http_status": http_status,
            "cost_usd": None if actual is None else str(actual),
            "elapsed_seconds": time.monotonic() - start,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "payload": payload,
        }
        self.api_seconds += record["elapsed_seconds"]
        receipt = self.root / "receipts" / path.name
        write_once(receipt, canonical(record))
        try:
            self.ledger.complete(flat, m, actual, status, sha(receipt.read_bytes()))
        except (RuntimeError, ValueError):
            self.fault = "ledger_failure"
            self.stop.set()
            raise
        if status != "served":
            self.fault = status
            raise RuntimeError("Physical request not usable")
        self.last_content = payload["choices"][0]["message"]["content"]
        self.input_tokens += payload["usage"]["prompt_tokens"]
        self.output_tokens += payload["usage"]["completion_tokens"]
        return parse_turn(
            payload["choices"][0]["message"]["content"],
            request.options,
            payload["usage"],
            f"shell-{self.item}-{m}-{turn}",
        )


async def check_sandbox(args: argparse.Namespace) -> None:
    """Replay positive/negative controls and probe actor isolation without paid inference."""
    root = args.root
    cohort = json.loads((root / "cohort.json").read_bytes())
    row = next(r for r in cohort if r["source_ordinal"] == 87)
    wp = WORKPIECE.validate_json(Path(row["workpiece_path"]).read_bytes())
    control = next(c for c in wp.submission.controls if c.kind == "positive")
    if control.candidate.files:
        raise ValueError("Self-test expects inline positive control")
    factory = PilotFactory(root, args.controller)
    verifier = RoundVerifier(rollout_engine({factory.backend.value: factory}, command_timeout=60.0), 60.0)
    command = "python3 - <<'PY'\nimport os,socket\nfrom pathlib import Path\nassert not any('OPENROUTER' in k or k in ('WANDB_API_KEY','AWS_SECRET_ACCESS_KEY','GOOGLE_APPLICATION_CREDENTIALS') for k in os.environ)\nassert not Path('/tests/grader.py').exists()\ns=socket.socket();s.settimeout(2);assert s.connect_ex(('169.254.169.254',80))!=0;s.close()\nprint('isolation-ok')\nPY"
    rewards = []
    try:
        for final in (control.candidate.reply, "{}"):
            count = 0

            async def scripted(request: ModelRequest, final: str = final) -> ModelTurn:
                nonlocal count
                text = "```bash\n" + command + "\n```" if count == 0 else final
                count += 1
                if count > 2:
                    raise RuntimeError("Scripted preflight exhausted")
                if count == 2 and "isolation-ok" not in str(request.messages[-1]):
                    raise RuntimeError("Actor isolation probe failed")
                return parse_turn(text, request.options, {"prompt_tokens": 1, "completion_tokens": 1}, f"check-{count}")

            result = await verifier.rollouts.run_task(native_spec(wp.submission.task, factory, replay=True), scripted)
            rewards.append(result.grade.reward)
        if rewards != [1.0, 0.0]:
            raise ValueError("Positive/negative control replay failed")
        write_once(
            root / "sandbox_check.json",
            canonical(
                {
                    "rewards": rewards,
                    "model_calls": 0,
                    "actor_secrets_absent": True,
                    "metadata_egress_denied": True,
                    "grader_hidden_from_actor": True,
                }
            ),
        )
        print("Sandbox and adapter positive/negative control checks passed; paid calls=0")
    finally:
        await verifier.close()


async def run_campaign(args: argparse.Namespace) -> None:
    """Run one frozen matrix, persist every terminal disposition, and close verifiers."""
    root = args.root
    check = json.loads((root / "sandbox_check.json").read_bytes())
    if check["rewards"] != [1.0, 0.0] or not check["metadata_egress_denied"]:
        raise ValueError("Sandbox preflight must pass before paid calls")
    protocol = json.loads((root / "protocol.json").read_bytes())
    if protocol["code_sha256"] != sha(Path(__file__).read_bytes()):
        raise ValueError("Frozen code changed")
    if any(sha(Path(__file__).with_name(p).read_bytes()) != digest for p, digest in protocol["helper_sha256"].items()):
        raise ValueError("Frozen helper code changed")
    cohort = json.loads((root / "cohort.json").read_bytes())
    panel = json.loads((root / "panel.json").read_bytes())
    if protocol["cohort_sha256"] != sha(canonical(cohort)) or protocol["panel_sha256"] != sha(canonical(panel)):
        raise ValueError("Frozen inputs changed")
    key_text = (Path.home() / ".openrouter").read_text()
    keys = re.findall(r"\bsk-or-v1-[A-Za-z0-9_-]+", key_text)
    if len(set(keys)) != 1:
        raise ValueError("Expected one credential")
    key = keys[0]
    client = httpx.Client(
        headers={"Authorization": "Bearer " + key}, timeout=httpx.Timeout(150.0, connect=15.0), follow_redirects=False
    )
    ledger = Ledger(root / "ledger.sqlite3", sha(canonical(protocol)), OPERATIONAL_CEILING)
    validate_routes(client, panel)
    usage, _ = key_budget(client)
    baseline = ledger.baseline(usage, sha(key.encode()))
    stop = threading.Event()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    loop.add_signal_handler(signal.SIGINT, stop.set)
    factory = PilotFactory(root, args.controller)
    engine = rollout_engine({factory.backend.value: factory}, command_timeout=60.0)
    verifiers = [RoundVerifier(engine, 60.0) for _ in range(args.concurrency)]
    cells = [(i, m) for i in range(len(cohort)) for m in range(len(panel))]
    random.Random(protocol["seed"]).shuffle(cells)
    queue = asyncio.Queue()
    for pair in cells:
        queue.put_nowait(pair)

    async def worker(verifier: RoundVerifier) -> None:
        while not queue.empty() and not stop.is_set():
            i, m = queue.get_nowait()
            path = root / "episodes" / f"i{i:03d}_m{m:02d}.json"
            if (root / "episode_intents" / path.name).exists():
                raise RuntimeError("Do not restart/replay an episode owner")
            write_once(
                root / "episode_intents" / path.name,
                canonical({"item": i, "model": m, "protocol": sha(canonical(protocol))}),
            )
            wp = WORKPIECE.validate_json(Path(cohort[i]["workpiece_path"]).read_bytes())
            task = wp.submission.task
            if sha(task.model_dump_json().encode()) != cohort[i]["task_sha256"]:
                raise ValueError("Native task changed")
            call = CellModel(root, i, panel[m], client, ledger, baseline, stop)
            started = time.monotonic()
            status = "infrastructure_failure"
            grade = None
            reward = None
            full_pass = None
            failure = None
            try:
                result = await verifier.rollouts.run_task(native_spec(task, factory), call)
                # Full native trace remains private and has zero training loss masks.
                write_once(root / "native" / path.name, pretty_json(result).encode())
                grade = result.grade
                status = call.fault or (
                    "graded"
                    if (
                        str(grade.status) == "graded"
                        and grade.failure is None
                        and grade.reward is not None
                        and math.isfinite(grade.reward)
                        and result.rollout.stop_reason == "stop"
                    )
                    else "unscored_native_limit_or_failure"
                )
                if status == "graded" and grade.reward == 0 and call.last_content is not None:
                    try:
                        json.loads(call.last_content)
                    except json.JSONDecodeError:
                        status = "format_failure"
                if status == "graded":
                    reward = grade.reward
                    full_pass = int(
                        grade.passed
                        if grade.passed is not None
                        else math.isclose(reward or 0.0, grade.score_max, abs_tol=1e-9, rel_tol=1e-9)
                    )
            except (RuntimeError, ValueError, httpx.HTTPError) as error:
                # Intentionally retain a per-cell missing outcome while other cells
                # continue. Native details never become public arbitrary strings.
                status = call.fault or "infrastructure_failure"
                failure = type(error).__name__
                chain = []
                cause = error
                while cause is not None:
                    chain.append({"class": type(cause).__name__, "detail": str(cause)})
                    cause = cause.__cause__
                write_once(
                    root / "failures" / path.name, canonical({"class": failure, "detail": str(error), "chain": chain})
                )
                if call.turn == 0 and call.fault is None:
                    stop.set()
            write_once(
                path,
                canonical(
                    {
                        "item": i,
                        "model": m,
                        "source_group": cohort[i]["source_group"],
                        "status": status,
                        "reward": reward,
                        "full_pass": full_pass,
                        "turns": call.turn,
                        "input_tokens": call.input_tokens,
                        "output_tokens": call.output_tokens,
                        "elapsed_seconds": time.monotonic() - started,
                        "api_seconds": call.api_seconds,
                        "timestamp_utc": datetime.now(UTC).isoformat(),
                        "failure_class": failure,
                        "runner_tag": "iris_api_host",
                        "model_load_seconds": 0.0,
                        "hostname": platform.node(),
                        "platform": platform.platform(),
                    }
                ),
            )
            print(
                json.dumps(
                    {
                        "completed": len(list((root / "episodes").glob("*.json"))),
                        "target": len(cells),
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
        client.close()
        write_once(
            root / "final.json",
            canonical(
                {
                    "stopped": stop.is_set(),
                    "completed": len(list((root / "episodes").glob("*.json"))),
                    "target": len(cells),
                    **ledger.summary(),
                }
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "run"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--selection", type=Path, default=Path(__file__).with_name("panel_selection.json"))
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_URL"))
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    native_root = Path(taskforge.__file__).resolve().parents[4]
    revision = subprocess.check_output(["git", "-C", str(native_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != NATIVE_COMMIT:
        raise ValueError("Use the frozen native-engine revision")
    subprocess.run(["git", "-C", str(native_root), "diff", "--quiet"], check=True)
    if args.mode != "prepare" and not args.controller:
        raise ValueError("Supply a private --controller or IRIS_CONTROLLER_URL")
    if args.mode == "prepare":
        prepare_campaign(args)
    elif args.mode == "check":
        asyncio.run(check_sandbox(args))
    else:
        if not 1 <= args.concurrency <= 4:
            raise ValueError("Concurrency must be 1..4")
        with (args.root / "owner.lock").open("x") as lock:
            lock.write(str(os.getpid()))
            lock.flush()
            os.fsync(lock.fileno())
            asyncio.run(run_campaign(args))


if __name__ == "__main__":
    main()
