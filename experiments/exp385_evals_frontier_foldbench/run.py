"""Run one immutable, budgeted OpenRouter attempt per target/model, with no tools."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import platform
import re
import socket
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd

from protocol import (
    MODEL_SPECS,
    ROOT,
    charged_or_reserved,
    digest,
    is_gateway_budget_rejection,
    make_request,
    make_variant_request,
    parse_response,
    parse_structure_response,
    read_json,
    reserve_cost,
    write_json,
)


def utc_now() -> str:
    """Return an explicitly UTC provenance timestamp."""
    return datetime.now(UTC).isoformat()


def load_key(path: Path | None) -> str:
    """Load only the requested credential, without sourcing arbitrary shell code."""
    if path is None:
        return os.environ["OPENROUTER_API_KEY"]
    match = re.search(r"(?:^|\n)(?:export\s+)?OPENROUTER_API_KEY\s*=\s*[\"']?([^\s\"']+)", path.read_text())
    if match is None:
        raise ValueError("Credential file has no OPENROUTER_API_KEY assignment")
    return match.group(1)


def attempt_dir(stage: str, stem: str, model: str) -> Path:
    """Return the unique durable directory for a physical request."""
    return ROOT / "artifacts" / stage / stem / model.replace("/", "--")


def ledger(stage: str, root: Path = ROOT) -> tuple[float, int]:
    """Count completed costs and outstanding/unknown reservations across restarts."""
    total, count = 0.0, 0
    paths = [*(root / "artifacts" / stage).glob("*/*/intent.json"),
             *(root / "artifacts/service_failures" / stage).glob("*/*/intent.json")]
    for path in paths:
        intent = read_json(path)
        result_path = path.with_name("result.json")
        result = read_json(result_path) if result_path.exists() else None
        total += charged_or_reserved(intent, result)
        count += 1
    return total, count


def budget_usage(stage: str) -> float:
    """Share the authorized $100 follow-up budget across all post-pilot arms."""
    stages = ["pilot"] if stage == "pilot" else ["round2", "cb8", "structure", "cb8_round2"]
    return sum(ledger(name)[0] for name in stages)


def infrastructure_blockers(stage: str) -> list[str]:
    """Find service failures that must be resolved before dispatching more work."""
    blockers = []
    for path in (ROOT / "artifacts" / stage).glob("*/*/result.json"):
        result = read_json(path)
        if result["status"] in {"http_error", "gateway_rejected", "transport_error", "non_json_api_response"} or result.get("error") == "in_band_api_error":
            blockers.append(str(path.relative_to(ROOT)))
    return blockers


def outstanding_reservations(stage: str) -> float:
    """Reserve account credit for accepted or ambiguous requests without a result."""
    paths = [*(ROOT / "artifacts" / stage).glob("*/*/intent.json"),
             *(ROOT / "artifacts/service_failures" / stage).glob("*/*/intent.json")]
    return sum(read_json(p)["reservation_usd"] for p in paths
               if not p.with_name("result.json").exists()
               or read_json(p.with_name("result.json")).get("cost_usd") is None)


async def account_available(client: httpx.AsyncClient, stage: str) -> float:
    """Read account funds net of this runner's still-outstanding reservations."""
    response = await client.get("https://openrouter.ai/api/v1/credits")
    response.raise_for_status()
    data = response.json()["data"]
    return float(data["total_credits"]) - float(data["total_usage"]) - outstanding_reservations(stage)


def write_tables() -> None:
    """Materialize per-input timing and audit CSVs from durable request records."""
    rows = []
    for path in sorted((ROOT / "artifacts").glob("*/*/*/intent.json")):
        intent = read_json(path)
        result_path = path.with_name("result.json")
        result = read_json(result_path) if result_path.exists() else {"status": "outstanding_or_interrupted"}
        rows.append({
            **{k: intent[k] for k in ("stage", "stem", "model", "L", "timestamp_utc", "reservation_usd", "request_sha256")},
            **result,
        })
    if not rows:
        return
    audit = pd.DataFrame(rows)
    audit.to_csv(ROOT / "data/attempts.csv", index=False)
    timing = audit.rename(columns={"L": "n_residues", "model": "model_nickname"}).copy()
    timing["n_pairs"] = timing.n_residues * (timing.n_residues - 1) // 2
    timing["mode"] = "single_seq_no_tools/" + timing.stage
    timing["runner_tag"] = "openrouter"
    # Hosted API inference and model-load time are not observable. Missing is honest;
    # zero would incorrectly imply a measured instantaneous model load.
    for col in ("elapsed_seconds", "model_load_seconds", "gpu_name", "gpu_total_memory_gb", "gpu_compute_capability", "torch_version"):
        timing[col] = None
    timing.to_csv(ROOT / "data/timings.csv", index=False)
    rejected = []
    for path in sorted((ROOT / "artifacts/gateway_rejections").glob("*/*/*/result.json")):
        intent = read_json(path.with_name("intent.json"))
        rejected.append({**intent, **read_json(path)})
    if rejected:
        pd.DataFrame(rejected).to_csv(ROOT / "data/gateway_rejections.csv", index=False)
    service = []
    for path in sorted((ROOT / "artifacts/service_failures").glob("*/*/*/result.json")):
        service.append({**read_json(path.with_name("intent.json")), **read_json(path)})
    if service:
        pd.DataFrame(service).to_csv(ROOT / "data/service_failures.csv", index=False)


def recover_gateway_rejections(stage: str) -> None:
    """Archive only verified pre-generation rejections so a later invocation can retry.

    This is an explicit operational recovery, not an automatic content/quality retry.
    All physical requests are preserved, including response text and original intent.
    """
    for path in sorted((ROOT / "artifacts" / stage).glob("*/*/result.json")):
        result = read_json(path)
        if result.get("http_status") != 402:
            continue
        body = json.loads(path.with_name("response.txt").read_text())
        if not is_gateway_budget_rejection(402, body):
            continue
        result.update({"status": "gateway_rejected", "cost_usd": 0.0,
                       "billing_evidence": "402 in_flight_budget_exhausted; provider_name=null"})
        write_json(path, result)
        source = path.parent
        parent = ROOT / "artifacts/gateway_rejections" / stage / source.parent.name
        parent.mkdir(parents=True, exist_ok=True)
        destination = parent / f"{source.name}-{len(list(parent.glob(source.name + '-*')))}"
        source.rename(destination)
    write_tables()


def recover_empty_responses(stage: str) -> None:
    """Allow one explicit replay of an empty HTTP 200, retaining unknown-cost liability.

    A whitespace-only gateway response contains no model output to select on.
    This does not establish that provider inference was free or never started;
    its full original reservation stays in the budget and public service audit.
    """
    for path in sorted((ROOT / "artifacts" / stage).glob("*/*/result.json")):
        result = read_json(path)
        if result["status"] != "non_json_api_response" or result.get("http_status") != 200:
            continue
        if path.with_name("response.txt").read_text().strip():
            continue
        source = path.parent
        parent = ROOT / "artifacts/service_failures" / stage / source.parent.name
        destination = parent / f"{source.name}-0"
        if destination.exists():
            raise ValueError(f"Empty-response retry already used for {stage}/{source.parent.name}/{source.name}")
        parent.mkdir(parents=True, exist_ok=True)
        result["recovery_reason"] = "Whitespace-only HTTP 200; no model output received; full original cost reservation retained"
        write_json(path, result)
        source.rename(destination)
    write_tables()


async def request_one(client: httpx.AsyncClient, target: dict, model: str, request: dict, directory: Path,
                      stage: str = "pilot") -> None:
    """Perform exactly one POST, preserve the raw response, and record all failures."""
    start = time.perf_counter()
    result = {
        "status": "transport_error", "cost_usd": None, "n_contacts": 0,
        "provider": None, "returned_model": None, "finish_reason": None,
        "prompt_tokens": None, "completion_tokens": None, "reasoning_tokens": None,
        "hostname": socket.gethostname(), "platform": platform.platform(),
        "timing_scope": "client API roundtrip; includes provider queue/network",
    }
    try:
        response = await client.post("https://openrouter.ai/api/v1/chat/completions", json=request)
        result["api_roundtrip_seconds"] = time.perf_counter() - start
        result["http_status"] = response.status_code
        (directory / "response.txt").write_text(response.text)
        if response.status_code != 200:
            result["status"] = "http_error"
            result["error"] = f"HTTP {response.status_code}; inspect response.txt"
            try:
                body = response.json()
            except json.JSONDecodeError:
                body = {}
            if is_gateway_budget_rejection(response.status_code, body):
                result.update({"status": "gateway_rejected", "cost_usd": 0.0,
                               "billing_evidence": "402 in_flight_budget_exhausted; provider_name=null"})
        else:
            try:
                raw = response.json()
            except json.JSONDecodeError:
                result["status"] = "non_json_api_response"
            else:
                write_json(directory / "response.json", raw)
                usage = raw.get("usage") or {}
                result.update({
                    "cost_usd": usage.get("cost"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "provider": raw.get("provider"), "returned_model": raw.get("model"),
                    "response_id": raw.get("id"),
                })
                if raw.get("choices"):
                    result["finish_reason"] = raw["choices"][0].get("finish_reason")
                try:
                    if stage == "structure":
                        coords, recognition, coordinate_audit = parse_structure_response(raw, model, target["L"])
                        prediction = {"ca_coordinates": coords, "recognition": recognition}
                        parsed = {"n_coordinates": len(coords), "recognition": recognition,
                                  "parser_version": "ca-v2", **coordinate_audit}
                    else:
                        pairs, recognition, pair_audit = parse_response(raw, model, target["L"])
                        prediction = {"pairs_zero_based": pairs, "recognition": recognition}
                        parsed = {"n_contacts": len(pairs), "recognition": recognition,
                                  "strict_pair_compliance": len(pairs) == pair_audit["raw_pair_count"],
                                  "parser_version": 3, **pair_audit}
                except ValueError as exc:
                    result["status"] = "invalid_output"
                    result["error"] = str(exc)
                else:
                    write_json(directory / "prediction.json", prediction)
                    result.update({"status": "valid", **parsed})
    except httpx.TransportError as exc:
        # Intentionally recover control to finish other independent requests and
        # persist the failed attempt. The reservation remains; there is no retry.
        result["error"] = type(exc).__name__
    finally:
        result["total_seconds"] = time.perf_counter() - start
        result.setdefault("api_roundtrip_seconds", result["total_seconds"])
        result["completed_utc"] = utc_now()
        write_json(directory / "result.json", result)
    output_count = f"{result.get('n_coordinates', 0)} coordinates" if stage == "structure" else f"{result['n_contacts']} pairs"
    print(f"{stage} {target['stem']} {model}: {result['status']}, {output_count}, "
          f"cost={result['cost_usd']}, {result['total_seconds']:.1f}s", flush=True)


async def finish_some(pending: list[asyncio.Task]) -> list[asyncio.Task]:
    """Release completed slots without making short predictions wait for a long one."""
    done, remaining = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
    for task in done:
        task.result()
    return list(remaining)


async def run_stage(stage: str, key: str, concurrency: int, limit_targets: int | None) -> None:
    """Dispatch complete model pairs while retaining outstanding cost reservations."""
    protocol_file = "protocol.json" if stage == "pilot" else f"{stage}_protocol.json"
    protocol = read_json(ROOT / "data" / protocol_file)
    targets = read_json(ROOT / "data/targets.json")
    if digest(targets) != protocol["targets_sha256"]:
        raise ValueError("Frozen targets changed")
    task = "cb8" if stage == "cb8_round2" else stage
    prompt_file = f"{task}_prompt.txt" if task in {"cb8", "structure"} else "system_prompt.txt"
    prompt_hash = hashlib.sha256((ROOT / prompt_file).read_bytes()).hexdigest()
    if prompt_hash != protocol["system_prompt_sha256"]:
        raise ValueError("Frozen system prompt changed")
    target_stage = "round2" if stage == "cb8_round2" else ("pilot" if stage in {"cb8", "structure"} else stage)
    selected = [r for r in targets if r["stage"] == target_stage]
    if stage == "cb8_round2":
        selected = [r for r in selected if r["stem"] in protocol["target_stems"]]
    if stage == "round2":
        pilot_results = list((ROOT / "artifacts/pilot").glob("*/*/result.json"))
        expected = sum(r["stage"] == "pilot" for r in targets) * len(MODEL_SPECS)
        if len(pilot_results) != expected:
            raise ValueError("Finish and audit the pilot before round 2")
        # The pilot is a transport/format gate. Scientific accuracy must not select
        # models, targets or prompts for the main round.
        for model in MODEL_SPECS:
            if not any(read_json(p)["status"] == "valid" for p in pilot_results
                       if p.parent.name == model.replace("/", "--")):
                raise ValueError(f"Pilot has no valid predictions for {model}")
    if limit_targets is not None:
        selected = selected[:limit_targets]
    models = read_json(ROOT / "data/models.json")
    cap = protocol[stage + "_cap_usd"]
    if concurrency < 2 or concurrency % 2:
        raise ValueError("Use an even concurrency >=2 so models dispatch together")
    async with httpx.AsyncClient() as catalog_client:
        current = await catalog_client.get("https://openrouter.ai/api/v1/models", timeout=60)
    current.raise_for_status()
    live_models = {m["id"]: m for m in current.json()["data"]}
    for name in models:
        if any(float(live_models[name]["pricing"][k]) > float(models[name]["pricing"][k])
               for k in ("prompt", "completion")):
            raise ValueError("Model prices increased; revise the budget explicitly")
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"},
                                 timeout=httpx.Timeout(1200, connect=30),
                                 limits=httpx.Limits(max_connections=concurrency)) as client:
        pending = []
        stopped = False
        stop_reason = None
        for target in selected:
            if infrastructure_blockers(stage):
                if pending:
                    await asyncio.gather(*pending)
                    pending = []
                stopped, stop_reason = True, "infrastructure"
                print("Dispatch stopped after a service failure; inspect recorded responses", flush=True)
                break
            group = []
            for model in MODEL_SPECS:
                directory = attempt_dir(stage, target["stem"], model)
                if (directory / "intent.json").exists():
                    continue  # Includes interrupted or failed calls: never repeat silently.
                request = (make_variant_request(target["input_seq"], model, task, protocol["max_tokens"])
                           if task in {"cb8", "structure"}
                           else make_request(target["input_seq"], model, protocol["max_tokens"]))
                if digest(request) != protocol["request_sha256"][target["stem"]][model]:
                    raise ValueError("Frozen request changed")
                reservation = reserve_cost(request, models[model]["pricing"])
                group.append((model, request, directory, reservation))
            while pending and len(pending) + len(group) > concurrency:
                pending = await finish_some(pending)
                write_tables()
                if infrastructure_blockers(stage):
                    stopped, stop_reason = True, "infrastructure"
                    break
            if stopped:
                break
            total = budget_usage(stage)
            if total + sum(item[3] for item in group) > cap:
                while pending and total + sum(item[3] for item in group) > cap:
                    pending = await finish_some(pending)
                    write_tables()
                    total = budget_usage(stage)
                if infrastructure_blockers(stage):
                    stopped, stop_reason = True, "infrastructure"
                    break
                if total + sum(item[3] for item in group) > cap:
                    print(f"Budget stop: {total:.4f} charged/reserved, cap {cap}", flush=True)
                    stopped = True
                    stop_reason = "budget"
                    break
            if group:
                available = await account_available(client, stage)
                needed = sum(item[3] for item in group)
                while available < needed and pending:
                    pending = await finish_some(pending)
                    write_tables()
                    if infrastructure_blockers(stage):
                        stopped, stop_reason = True, "infrastructure"
                        break
                    available = await account_available(client, stage)
                if stopped:
                    break
                if available < needed:
                    stopped, stop_reason = True, "account_funding"
                    print("Dispatch paused: account credit cannot cover the next paired reservation", flush=True)
                    break
            for model, request, directory, reservation in group:
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "request.json", request)
                intent = {"stage": stage, "stem": target["stem"], "L": target["L"], "model": model,
                          "timestamp_utc": utc_now(), "reservation_usd": reservation,
                          "request_sha256": digest(request)}
                # The process lock makes intent creation and reservation atomic with
                # respect to other runner processes; write before the network call.
                write_json(directory / "intent.json", intent)
                pending.append(asyncio.create_task(request_one(client, target, model, request, directory, stage)))
        if pending:
            await asyncio.gather(*pending)
        write_tables()
        if infrastructure_blockers(stage):
            stopped, stop_reason = True, "infrastructure"
        total, count = ledger(stage)
        write_json(ROOT / "data" / f"{stage}_dispatch.json", {
            "stage": stage, "cap_usd": cap, "charged_or_reserved_usd": total,
            "attempts": count, "budget_stopped": stop_reason == "budget",
            "budget_pool_charged_or_reserved_usd": budget_usage(stage),
            "dispatch_stopped": stopped, "stop_reason": stop_reason,
            "infrastructure_blockers": infrastructure_blockers(stage), "updated_utc": utc_now(),
        })
        if budget_usage(stage) > cap:
            raise RuntimeError(f"Provider billing exceeded conservative cap: {budget_usage(stage)} > {cap}")
        print(f"{stage}: {count} attempts, ${total:.4f} charged/reserved of ${cap}", flush=True)


def main() -> None:
    """Run one authorized stage with a process-wide lock and durable accounting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "round2", "cb8", "structure", "cb8_round2"], required=True)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit-targets", type=int)
    parser.add_argument("--retry-gateway-rejections", action="store_true")
    parser.add_argument("--retry-empty-responses", action="store_true")
    args = parser.parse_args()
    (ROOT / "artifacts").mkdir(exist_ok=True)
    with (ROOT / "artifacts/runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.retry_gateway_rejections:
            recover_gateway_rejections(args.stage)
        if args.retry_empty_responses:
            recover_empty_responses(args.stage)
        asyncio.run(run_stage(args.stage, load_key(args.key_file), args.concurrency, args.limit_targets))


if __name__ == "__main__":
    main()
