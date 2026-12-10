"""Amended tool-capable science pilot; prior shakedown costs are never reset.

Native function calling is used where advertised. Three pinned routes use the
explicit text-shell adapter. All task code executes in denied-egress sandboxes.
Fresh-run observations never replace, or pool with, the superseded shakedown.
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
from decimal import Decimal
from pathlib import Path

import httpx
import taskforge
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage
from shellbox.backends.iris.machine import IrisMachineFactory
from taskcompendium.runtime.shell import ShellToolConfig, resolve_shell_tool
from taskforge.model.content_hash import pretty_json
from taskforge.model.workpiece import WORKPIECE
from taskforge.resources.grading import GradeCandidate, GradingResource
from taskforge.resources.verifier import RoundVerifier

from collect import API, BudgetStop, Ledger, money, reservation, validate_routes
from prepare import canonical, sha, write_once
from science_pilot import NATIVE_COMMIT, PilotFactory, native_spec, prepare_campaign
from science_tools import (
    RUNTIME,
    SUBMIT_TOOL,
    TEXT_INSTRUCTION,
    ToolProtocolError,
    native_message,
    translated_message,
    wire_messages,
)
from science_workspace import engine_for

MAX_TURNS = 16
TOTAL_OUTPUT = 16384
TOTAL_INPUT = 131072
PER_TURN_OUTPUT = 8192
CEILING = Decimal(45)
HASH_FILES = (
    "science_run.py",
    "science_tools.py",
    "science_workspace.py",
    "science_pilot.py",
    "collect.py",
    "prepare.py",
)


def code_hashes() -> dict:
    return {name: sha(Path(__file__).with_name(name).read_bytes()) for name in HASH_FILES}


class ToolFactory(PilotFactory):
    """Keep native sandbox recording, with TTL covering the amended attempt deadline."""

    def __init__(self, root: Path, controller: str):
        IrisMachineFactory.__init__(
            self, controller_url=controller, scheduling_timeout=180, job_ttl=1800, secret_env={}
        )
        self.root = root


def spec_for(task, factory, *, replay: bool = False):
    """Preserve native task/resources/grader while freezing amended execution limits."""
    old = native_spec(task, factory, replay=replay)
    limits = old.limits.model_copy(
        update={
            "max_turns": MAX_TURNS,
            "max_total_tokens": None if replay else 155648,
            "model_turn_timeout": 300.0,
            "total_turn_timeout": 1000.0,
            "attempt_timeout": 1500.0,
        }
    )
    return old.model_copy(update={"limits": limits})


def snapshot_parent(parent: Path, root: Path) -> str:
    """Snapshot the paused ledger read-only; original baseline/unknown charges survive."""
    pause = json.loads((parent / "operator_pause.json").read_bytes())
    if pause["driver_active"] or pause["owned_active_sandboxes"]:
        raise ValueError("Stop and clean up the prior owner before amending")
    with (
        sqlite3.connect(f"file:{parent / 'ledger.sqlite3'}?mode=ro", uri=True) as source,
        sqlite3.connect(root / "parent_ledger.sqlite3") as dest,
    ):
        source.backup(dest)
    return sha((root / "parent_ledger.sqlite3").read_bytes())


def seed_ledger(root: Path, protocol: dict) -> Ledger:
    """Import old exposure as distinct negative-ID rows, never as new responses."""
    ledger = Ledger(root / "ledger.sqlite3", sha(canonical(protocol)), CEILING)
    if sha((root / "parent_ledger.sqlite3").read_bytes()) != protocol["parent_ledger_sha256"]:
        raise ValueError("Parent ledger changed")
    with ledger.connect() as db:
        imported = db.execute("SELECT value FROM metadata WHERE key='carry_import'").fetchone()
        if imported:
            if imported[0] != protocol["parent_ledger_sha256"]:
                raise ValueError("Wrong carry import")
            return ledger
        with sqlite3.connect(f"file:{root / 'parent_ledger.sqlite3'}?mode=ro", uri=True) as source:
            for index, (flat, m, reserve, actual, status, digest) in enumerate(
                source.execute("SELECT * FROM attempts ORDER BY item,model")
            ):
                db.execute(
                    "INSERT INTO attempts VALUES (?,?,?,?,?,?)", (-1 - index, m, reserve, actual, status, digest)
                )
            metadata = dict(source.execute("SELECT key,value FROM metadata"))
        for key in ("usage_baseline", "key_fingerprint", "maximum_key_delta"):
            if key in metadata:
                db.execute("INSERT INTO metadata VALUES (?,?)", (key, metadata[key]))
        db.execute("INSERT INTO metadata VALUES ('carry_import',?)", (protocol["parent_ledger_sha256"],))
    return ledger


def prepare(args: argparse.Namespace) -> None:
    """Freeze the corrected existing cohort, tool routes and explicit user amendment."""
    args.root.mkdir(parents=True, exist_ok=False)
    intake = argparse.Namespace(**{**vars(args), "root": args.root / "intake"})
    prepare_campaign(intake)
    cohort = json.loads((intake.root / "cohort.json").read_bytes())
    panel = json.loads((intake.root / "panel.json").read_bytes())
    for model in panel:
        quote = args.quotes / ("irt-prices-" + model["model"].replace("/", "--") + ".json")
        endpoints = json.loads(quote.read_bytes())["data"]["endpoints"]
        endpoint = next(e for e in endpoints if e["tag"] == model["provider_tag"])
        model["tool_transport"] = (
            "native" if {"tools", "tool_choice"}.issubset(endpoint["supported_parameters"]) else "text"
        )
        model["max_tokens"] = PER_TURN_OUTPUT
    for name in ("cohort.json", "exclusions.json"):
        write_once(args.root / name, (intake.root / name).read_bytes())
    write_once(args.root / "panel.json", canonical(panel))
    parent_hash = snapshot_parent(args.parent, args.root)
    protocol = {
        "profile": "science_tools_v4",
        "native_tool_choice": "auto",
        "api_capability_probes": "one public synthetic submission per native route; charges included, not task observations",
        "code_sha256": sha(Path(__file__).read_bytes()),
        "code_hashes": code_hashes(),
        "native_commit": NATIVE_COMMIT,
        "parent_ledger_sha256": parent_hash,
        "parent_protocol_sha256": sha((args.parent / "protocol.json").read_bytes()),
        "authorization": "User: fix the tool harness, then finish the new run; total study cap $50 including shakedown.",
        "prior_observations": "separate superseded qualification study; never pooled with new scores",
        "canary_gate": {
            "item": 0,
            "unexpected_infrastructure_failures_stop": 1,
            "tool_protocol_failures_stop": 4,
            "minimum_usable_native_grades": 12,
            "answer_correctness_used": False,
        },
        "items": len(cohort),
        "models": len(panel),
        "logical_cells": len(cohort) * len(panel),
        "max_turns": MAX_TURNS,
        "episode_output_tokens": TOTAL_OUTPUT,
        "episode_input_tokens": TOTAL_INPUT,
        "per_turn_output_tokens": PER_TURN_OUTPUT,
        "temperature": 0,
        "top_p": 1,
        "reasoning": "provider_default",
        "hard_ceiling_usd": "50",
        "dispatch_ceiling_usd": str(CEILING),
        "paid_retries": 0,
        "runtime_instruction": RUNTIME,
        "text_instruction": TEXT_INSTRUCTION,
        "seed": 3830203,
        "cohort_sha256": sha(canonical(cohort)),
        "panel_sha256": sha(canonical(panel)),
        "training_approved": False,
        "independent_scientific_validation": False,
    }
    write_once(args.root / "protocol.json", canonical(protocol))
    ledger = seed_ledger(args.root, protocol)
    print(
        json.dumps(
            {
                "items": len(cohort),
                "cells": len(cohort) * len(panel),
                "native_routes": sum(m["tool_transport"] == "native" for m in panel),
                "text_routes": sum(m["tool_transport"] == "text" for m in panel),
                "new_paid_calls": 0,
                "carry": ledger.summary(),
            }
        )
    )


def validate_frozen(root: Path) -> tuple[dict, list, list]:
    protocol = json.loads((root / "protocol.json").read_bytes())
    if protocol["code_hashes"] != code_hashes():
        raise ValueError("Frozen implementation changed")
    cohort = json.loads((root / "cohort.json").read_bytes())
    panel = json.loads((root / "panel.json").read_bytes())
    if sha(canonical(cohort)) != protocol["cohort_sha256"] or sha(canonical(panel)) != protocol["panel_sha256"]:
        raise ValueError("Frozen inputs changed")
    return protocol, cohort, panel


def source_task(row: dict):
    wp = WORKPIECE.validate_json(Path(row["workpiece_path"]).read_bytes())
    if wp.submission is None or wp.submission.digest != wp.evidence[-1].task_digest:
        raise ValueError("Final accepted version mismatch")
    if sha(wp.submission.task.model_dump_json().encode()) != row["task_sha256"]:
        raise ValueError("Task changed")
    return wp


async def check(args: argparse.Namespace) -> None:
    """Replay every task's controls plus both tool transports without paid requests."""
    _, cohort, _ = validate_frozen(args.root)
    factory = ToolFactory(args.root, args.controller)
    # Each worker owns a verifier lease; no grader state is shared with an actor.
    engine = engine_for(factory)
    queue = asyncio.Queue()
    for row in cohort:
        queue.put_nowait(row)
    results = []

    async def worker() -> None:
        v = RoundVerifier(engine, 60.0)
        try:
            while not queue.empty():
                row = queue.get_nowait()
                wp = source_task(row)
                spec = spec_for(wp.submission.task, factory, replay=True)
                engine.check(spec)
                shell = resolve_shell_tool(wp.submission.task, ShellToolConfig())
                if shell is None:
                    raise ValueError("No actual shell capability")
                resource = GradingResource(v.grades, "scripted-no-provider-calls")
                controls = [
                    next(c for c in wp.submission.controls if c.kind == "positive"),
                    next(c for c in wp.submission.controls if c.kind == "negative"),
                ]
                for control in controls:
                    grade = await resource.grade(GradeCandidate(spec, control.candidate))
                    if not control.expected.met_by(grade):
                        raise ValueError("Frozen control failed")
                result = {"item": row["item"], "positive": True, "negative": True, "interface": True}
                results.append(result)
                write_once(args.root / "checks" / f"{row['item']:03d}.json", canonical(result))
        finally:
            await v.close()

    await asyncio.gather(*(worker() for _ in range(4)))
    # Exercise prose, multiple blocks, Python and working-directory state through a
    # REAL sandbox, then verify final grading. These are scripted, not fresh solves.
    row = next(r for r in cohort if r["source_ordinal"] == 87)
    wp = source_task(row)
    positive = next(c for c in wp.submission.controls if c.kind == "positive")
    if positive.candidate.files:
        raise ValueError("Transport check requires inline control")
    v = RoundVerifier(engine, 60.0)
    probe = "import os,socket\nfrom pathlib import Path\nassert not any('OPENROUTER' in k or k in ('WANDB_API_KEY','AWS_SECRET_ACCESS_KEY','GOOGLE_APPLICATION_CREDENTIALS') for k in os.environ)\nassert not Path('/tests/grader.py').exists()\ns=socket.socket();s.settimeout(2);assert s.connect_ex(('169.254.169.254',80))!=0;s.close()\nassert Path('transport-check').is_dir()\nprint('isolation-and-tools-ok')"
    try:
        for transport in ("native", "text"):
            count = 0

            async def scripted(request: ModelRequest, transport: str = transport) -> ModelTurn:
                nonlocal count
                count += 1
                if count == 1:
                    text = (
                        "I will inspect and calculate.\n```bash\nmkdir transport-check\n```\nThen verify the runtime:\n```python\n"
                        + probe
                        + "\n```"
                    )
                    message, reason = translated_message(text, request.options, "transport-check-1")
                    if transport == "native":
                        message, reason = native_message(message, reason)
                else:
                    if count > 2 or "isolation-and-tools-ok" not in str(request.messages[-1]):
                        raise ValueError("Tool execution / actor-isolation check failed")
                    if transport == "native":
                        message, reason = native_message(
                            {
                                "tool_calls": [
                                    {
                                        "id": "submit-check",
                                        "type": "function",
                                        "function": {
                                            "name": "submit_answer",
                                            "arguments": json.dumps({"answer": json.loads(positive.candidate.reply)}),
                                        },
                                    }
                                ]
                            },
                            "tool_calls",
                        )
                    else:
                        message, reason = translated_message(
                            "Final submission:\n```json\n" + positive.candidate.reply + "\n```",
                            request.options,
                            "submit-check",
                        )
                return ModelTurn(message, (), (), None, reason, usage=TokenUsage(1, 1))

            result = await v.rollouts.run_task(spec_for(wp.submission.task, factory, replay=True), scripted)
            if result.grade.reward != 1:
                raise ValueError("Tool transport changed final grading")
        write_once(
            args.root / "sandbox_check.json",
            canonical(
                {
                    "all_tasks": len(results),
                    "positive_negative_controls": True,
                    "native_transport": True,
                    "text_transport": True,
                    "actor_secrets_absent": True,
                    "metadata_egress_denied": True,
                    "grader_hidden_from_actor": True,
                    "new_paid_calls": 0,
                }
            ),
        )
        print("All task/control and native/text tool-loop checks passed; new paid calls=0", flush=True)
    finally:
        await v.close()


async def key_state(client: httpx.AsyncClient) -> tuple[Decimal, Decimal]:
    response = await client.get(API + "/key")
    response.raise_for_status()
    data = response.json()["data"]
    if data.get("limit_remaining") is None:
        raise ValueError("Finite key allowance required")
    return money(data["usage"]), money(data["limit_remaining"])


class Cell:
    """Async, deadline-bounded paid transport with durable individual POST receipts."""

    def __init__(
        self,
        root: Path,
        item: int,
        model: dict,
        client: httpx.AsyncClient,
        ledger: Ledger,
        baseline: Decimal,
        stop: threading.Event,
        runtime: str = "",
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
        self.api_seconds = 0.0
        self.tool_calls = 0
        self.fault: str | None = None
        self.last_content: str | None = None
        self.reasoning: dict[tuple[str, ...], dict] = {}
        self.runtime = runtime

    async def __call__(self, request: ModelRequest) -> ModelTurn:
        if self.fault:
            raise RuntimeError("Ended episode cannot issue another request")
        if self.stop.is_set():
            self.fault = "campaign_stopped"
            raise BudgetStop("Campaign stopped")
        messages = wire_messages(request.messages, self.model["tool_transport"])
        messages[0]["content"] += "\n" + self.runtime
        if self.model["tool_transport"] == "native":
            for message in messages:
                ids = tuple(c["id"] for c in message.get("tool_calls", []))
                if ids in self.reasoning:
                    message.update(self.reasoning[ids])
        remaining = min(PER_TURN_OUTPUT, TOTAL_OUTPUT - self.output_tokens)
        if (
            self.turn >= MAX_TURNS
            or remaining <= 0
            or self.input_tokens + len(canonical(messages)) + 4096 > TOTAL_INPUT
        ):
            self.fault = "episode_token_or_turn_limit"
            raise RuntimeError("Episode admission limit")
        try:
            usage, credit = await key_state(self.client)
        except (httpx.HTTPError, ValueError):
            self.fault = "billing_metadata_failure"
            self.stop.set()
            raise
        with self.ledger.connect() as db:
            prior = db.execute("SELECT value FROM metadata WHERE key='maximum_key_delta'").fetchone()
            floor = max(Decimal(0), usage - self.baseline, Decimal(prior[0]) if prior else Decimal(0))
            db.execute("INSERT OR REPLACE INTO metadata VALUES ('maximum_key_delta',?)", (str(floor),))
        t = self.turn
        m = self.model["ordinal"]
        flat = self.item * MAX_TURNS + t
        model = {**self.model, "max_tokens": remaining}
        try:
            reserved = self.ledger.reserve(flat, m, reservation(model), floor, credit)
        except BudgetStop:
            self.fault = "budget_stop"
            self.stop.set()
            raise
        if not reserved:
            self.fault = "existing_physical_intent"
            self.stop.set()
            raise RuntimeError("Never replay a POST")
        self.turn += 1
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
        if model["tool_transport"] == "native":
            body["tools"] = [*request.options["tools"], SUBMIT_TOOL]
            body["tool_choice"] = "auto"
        name = f"i{self.item:03d}_m{m:02d}_t{t:02d}.json"
        write_once(self.root / "requests" / name, canonical(body))
        start = time.monotonic()
        payload = None
        actual = None
        status = "transport_uncertain"
        http_status = None
        cancelled = False
        try:
            async with asyncio.timeout(240.0):
                response = await self.client.post(API + "/chat/completions", json=body)
            http_status = response.status_code
            write_once(self.root / "raw" / name, response.content)
            payload = response.json()
            if (
                isinstance(payload, dict)
                and isinstance(payload.get("usage"), dict)
                and payload["usage"].get("cost") is not None
            ):
                actual = money(payload["usage"]["cost"])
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
            ):
                status = "response_invalid"
            elif payload["choices"][0].get("finish_reason") == "length":
                status = "truncation"
            elif payload["choices"][0].get("finish_reason") not in ("stop", "tool_calls"):
                status = "nonterminal_response"
            else:
                status = "served"
        except (httpx.HTTPError, TimeoutError, json.JSONDecodeError):
            status = "transport_uncertain"
        except asyncio.CancelledError:
            status = "transport_uncertain"
            cancelled = True
        except ValueError:
            self.fault = "invalid_billing_metadata"
            self.stop.set()
            raise
        finally:
            elapsed = time.monotonic() - start
            self.api_seconds += elapsed
            record = {
                "item": self.item,
                "model": m,
                "turn": t,
                "status": status,
                "http_status": http_status,
                "cost_usd": None if actual is None else str(actual),
                "elapsed_seconds": elapsed,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "payload": payload,
            }
            receipt = self.root / "receipts" / name
            write_once(receipt, canonical(record))
            try:
                self.ledger.complete(flat, m, actual, status, sha(receipt.read_bytes()))
            except (RuntimeError, ValueError):
                self.fault = "ledger_failure"
                self.stop.set()
                raise
        if cancelled:
            self.fault = "transport_uncertain"
            raise asyncio.CancelledError()
        if status != "served":
            self.fault = status
            raise RuntimeError("Physical request unusable")
        self.input_tokens += payload["usage"]["prompt_tokens"]
        self.output_tokens += payload["usage"]["completion_tokens"]
        answer = payload["choices"][0]["message"]
        finish = payload["choices"][0]["finish_reason"]
        self.last_content = answer.get("content")
        try:
            if model["tool_transport"] == "native":
                message, reason = native_message(answer, finish)
                ids = tuple(c["id"] for c in message.get("tool_calls", []))
                if ids:
                    self.reasoning[ids] = {
                        k: answer[k] for k in ("reasoning_details", "reasoning_content") if k in answer
                    }
            elif isinstance(answer.get("content"), str):
                message, reason = translated_message(answer["content"], request.options, f"shell-{self.item}-{m}-{t}")
            else:
                raise ToolProtocolError("Missing text response")
        except ToolProtocolError:
            self.fault = "tool_protocol_failure"
            raise
        if reason == "stop":
            self.last_content = message["content"]
        self.tool_calls += len(message.get("tool_calls", []))
        return ModelTurn(
            message,
            (),
            (),
            None,
            reason,
            text=answer.get("content") or "",
            usage=TokenUsage(payload["usage"]["prompt_tokens"], payload["usage"]["completion_tokens"]),
            metadata={"evaluation_only": True, "tool_transport": model["tool_transport"]},
        )


async def probe(args: argparse.Namespace) -> None:
    """Qualify actual API tool routing on public dummy data, not private task outcomes."""
    protocol, cohort, panel = validate_frozen(args.root)
    keys = set(re.findall(r"\bsk-or-v1-[A-Za-z0-9_-]+", (Path.home() / ".openrouter").read_text()))
    if len(keys) != 1:
        raise ValueError("Expected one credential")
    key = keys.pop()
    ledger = seed_ledger(args.root, protocol)
    stop = threading.Event()
    rows = []
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key}, timeout=httpx.Timeout(180.0, connect=15.0)
    ) as client:
        usage, _ = await key_state(client)
        baseline = ledger.baseline(usage, sha(key.encode()))
        for model in panel:
            if model["tool_transport"] != "native":
                continue
            i = len(cohort) + model["ordinal"]
            cell = Cell(args.root, i, model, client, ledger, baseline, stop)
            request = ModelRequest(
                (
                    {
                        "role": "user",
                        "content": 'This is a public API capability check. Call submit_answer with answer equal to {"probe":true}. No shell execution is needed.',
                    },
                ),
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "description": "Shell tool",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"command": {"type": "string"}},
                                    "required": ["command"],
                                },
                            },
                        }
                    ]
                },
            )
            failure = None
            try:
                await cell(request)
            except (RuntimeError, ValueError, httpx.HTTPError) as error:
                failure = type(error).__name__
            receipt = json.loads((args.root / "receipts" / f"i{i:03d}_m{model['ordinal']:02d}_t00.json").read_bytes())
            payload = receipt.get("payload") or {}
            error = payload.get("error") or {}
            metadata = error.get("metadata") or {}
            accepted = receipt["http_status"] == 200 or (
                receipt["http_status"] == 429 and metadata.get("limit_source") == "upstream_provider_shared_pool"
            )
            rows.append(
                {
                    "model": model["ordinal"],
                    "http_status": receipt["http_status"],
                    "routing_accepted": accepted,
                    "status": receipt["status"],
                    "failure_class": failure,
                }
            )
            if not accepted or stop.is_set():
                break
    passed = len(rows) == sum(m["tool_transport"] == "native" for m in panel) and all(
        r["routing_accepted"] for r in rows
    )
    write_once(
        args.root / "api_probe.json",
        canonical({"passed": passed, "routes": rows, "task_observations": 0, "charges_included": True}),
    )
    if not passed:
        raise RuntimeError("API capability gate failed; do not dispatch tasks")
    print("Native API route probes accepted; no task observations collected", flush=True)


async def run(args: argparse.Namespace) -> None:
    """Run a staged, fresh amended matrix; stop rather than exceeding shared total cap."""
    protocol, cohort, panel = validate_frozen(args.root)
    checks = json.loads((args.root / "sandbox_check.json").read_bytes())
    if checks["all_tasks"] != len(cohort) or not checks["positive_negative_controls"]:
        raise ValueError("Preflight incomplete")
    if not json.loads((args.root / "api_probe.json").read_bytes())["passed"]:
        raise ValueError("API routing preflight incomplete")
    key_text = (Path.home() / ".openrouter").read_text()
    keys = set(re.findall(r"\bsk-or-v1-[A-Za-z0-9_-]+", key_text))
    if len(keys) != 1:
        raise ValueError("Expected one credential")
    key = keys.pop()
    ledger = seed_ledger(args.root, protocol)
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
    factory = ToolFactory(args.root, args.controller)
    engine = engine_for(factory)
    verifiers = [RoundVerifier(engine, 60.0) for _ in range(args.concurrency)]
    # First one predetermined task per route; these cells are part of, not a
    # repeat of, the new matrix. Never gate on answer correctness.
    canary = [(0, m) for m in range(len(panel))]
    remaining = [(i, m) for i in range(1, len(cohort)) for m in range(len(panel))]
    random.Random(protocol["seed"]).shuffle(remaining)

    async def wave(cells: list[tuple[int, int]]) -> None:
        queue = asyncio.Queue()
        for cell in cells:
            queue.put_nowait(cell)

        async def worker(v: RoundVerifier) -> None:
            while not queue.empty() and not stop.is_set():
                i, m = queue.get_nowait()
                name = f"i{i:03d}_m{m:02d}.json"
                write_once(
                    args.root / "episode_intents" / name,
                    canonical(
                        {
                            "item": i,
                            "model": m,
                            "protocol": sha(canonical(protocol)),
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
                call = Cell(args.root, i, panel[m], client, ledger, baseline, stop, runtime=runtime)
                started = time.monotonic()
                status = "infrastructure_failure"
                reward = None
                score = None
                failure = None
                try:
                    result = await v.rollouts.run_task(spec_for(task, factory), call)
                    write_once(args.root / "native" / name, pretty_json(result).encode())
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
                    write_once(args.root / "failures" / name, canonical({"chain": chain}))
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
                write_once(args.root / "episodes" / name, canonical(record))
                print(
                    json.dumps(
                        {
                            "completed": len(list((args.root / "episodes").glob("*.json"))),
                            "target": protocol["logical_cells"],
                            "status": status,
                            "tool_calls": call.tool_calls,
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

    try:
        await wave(canary)
        rows = [json.loads(p.read_bytes()) for p in (args.root / "episodes").glob("*.json")]
        bad = sum(r["status"] == "infrastructure_failure" for r in rows)
        protocol_bad = sum(r["status"] == "tool_protocol_failure" for r in rows)
        delivered = sum(r["status"] == "graded" for r in rows)
        if bad or protocol_bad >= 4 or delivered < 12:
            stop.set()
        write_once(
            args.root / "canary_gate.json",
            canonical(
                {
                    "completed": len(rows),
                    "setup_failures": bad,
                    "tool_protocol_failures": protocol_bad,
                    "usable_native_grades": delivered,
                    "answer_correctness_used": False,
                    "continue": not stop.is_set(),
                }
            ),
        )
        if not stop.is_set():
            await wave(remaining)
    finally:
        await asyncio.gather(*(v.close() for v in verifiers))
        await client.aclose()
        write_once(
            args.root / "final.json",
            canonical(
                {
                    "stopped": stop.is_set(),
                    "completed": len(list((args.root / "episodes").glob("*.json"))),
                    "target": protocol["logical_cells"],
                    **ledger.summary(),
                }
            ),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check", "probe", "run"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--selection", type=Path, default=Path(__file__).with_name("panel_selection.json"))
    parser.add_argument("--controller", default=os.environ.get("IRIS_CONTROLLER_URL"))
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    native = Path(taskforge.__file__).resolve().parents[4]
    if subprocess.check_output(["git", "-C", str(native), "rev-parse", "HEAD"], text=True).strip() != NATIVE_COMMIT:
        raise ValueError("Wrong native revision")
    subprocess.run(["git", "-C", str(native), "diff", "--quiet"], check=True)
    if args.mode == "prepare":
        prepare(args)
    else:
        if not args.controller or not 1 <= args.concurrency <= 4:
            raise ValueError("Private controller and concurrency 1..4 required")
        if args.mode == "check":
            asyncio.run(check(args))
        elif args.mode == "probe":
            with (args.root / "probe_owner.lock").open("x") as f:
                f.write(str(os.getpid()))
                f.flush()
                os.fsync(f.fileno())
                asyncio.run(probe(args))
        else:
            with (args.root / "owner.lock").open("x") as f:
                f.write(str(os.getpid()))
                f.flush()
                os.fsync(f.fileno())
            asyncio.run(run(args))


if __name__ == "__main__":
    main()
