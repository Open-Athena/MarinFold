"""Allowlisted scalar exports of the private, bounded science pilot; no raw IDs/text."""

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter
from decimal import Decimal
from pathlib import Path

from prepare import canonical, sha

STATUSES = {
    "graded",
    "unattempted",
    "episode_incomplete",
    "infrastructure_failure",
    "format_failure",
    "unscored_native_limit_or_failure",
    "episode_token_or_turn_limit",
    "budget_stop",
    "existing_physical_intent",
    "campaign_stopped",
    "provider_error",
    "identity_mismatch",
    "usage_missing",
    "response_invalid",
    "truncation",
    "nonterminal_response",
    "transport_uncertain",
    "billing_metadata_failure",
    "invalid_billing_metadata",
    "ledger_failure",
    "tool_protocol_failure",
}


def csv_write(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(root: Path, output: Path) -> dict:
    """Export missing explicitly; unknown charges remain financially reserved."""
    cohort = json.loads((root / "cohort.json").read_bytes())
    panel = json.loads((root / "panel.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    observations = []
    timings = []
    for item in cohort:
        for model in panel:
            i, m = item["item"], model["ordinal"]
            path = root / "episodes" / f"i{i:03d}_m{m:02d}.json"
            r = (
                json.loads(path.read_bytes())
                if path.exists()
                else {
                    "status": "episode_incomplete"
                    if (root / "episode_intents" / path.name).exists()
                    else "unattempted",
                    "reward": None,
                    "full_pass": None,
                }
            )
            if r["status"] not in STATUSES:
                raise ValueError("Unknown public status")
            if r["status"] == "graded":
                if r["full_pass"] not in (0, 1) or r["reward"] is None or not math.isfinite(r["reward"]):
                    raise ValueError("Missing grade must not become a zero")
            elif r["reward"] is not None or r["full_pass"] is not None:
                raise ValueError("Unscored episode has a score")
            observations.append(
                {
                    "item": i,
                    "model": m,
                    "source_group": item["source_group"],
                    "status": r["status"],
                    "score": r["full_pass"],
                    "reward": r["reward"],
                    "turns": r.get("turns", 0),
                    "tool_calls": r.get("tool_calls"),
                    "input_tokens": r.get("input_tokens", 0),
                    "output_tokens": r.get("output_tokens", 0),
                }
            )
            if path.exists() or (root / "episode_intents" / path.name).exists():
                timings.append(
                    {
                        "stem": f"item-{i:03d}",
                        "item": i,
                        "model": m,
                        "n_residues": None,
                        "n_pairs": None,
                        "mode": "science_sandbox_episode",
                        "elapsed_seconds": r.get("api_seconds"),
                        "model_load_seconds": None,
                        "total_seconds": r.get("elapsed_seconds"),
                        "model_nickname": f"panel-{m:02d}",
                        "runner_tag": "iris_sandbox_api_host",
                        "gpu_name": None,
                        "gpu_total_memory_gb": None,
                        "gpu_compute_capability": None,
                        "hostname": "api-client-0",
                        "platform": "linux",
                        "torch_version": None,
                        "timestamp_utc": r.get("timestamp_utc"),
                    }
                )
    physical = []
    for path in sorted((root / "receipts").glob("*.json")):
        r = json.loads(path.read_bytes())
        if r["status"] not in STATUSES | {"served"}:
            raise ValueError("Unknown physical status")
        physical.append(
            {
                k: r[k]
                for k in (
                    "item",
                    "model",
                    "turn",
                    "status",
                    "http_status",
                    "cost_usd",
                    "elapsed_seconds",
                    "timestamp_utc",
                )
            }
        )
    receipt_count = len(physical)
    physical_keys = {(r["item"], r["model"], r["turn"]) for r in physical}
    max_turns = json.loads((root / "protocol.json").read_bytes())["max_turns"]
    known = Decimal(0)
    held = Decimal(0)
    floor = Decimal(0)
    intents = 0
    carry_intents = 0
    carry_known = Decimal(0)
    carry_held = Decimal(0)
    ledger = root / "ledger.sqlite3"
    if ledger.exists():
        with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
            row = db.execute("SELECT value FROM metadata WHERE key='maximum_key_delta'").fetchone()
            floor = Decimal(row[0]) if row else Decimal(0)
            for flat, model, reserve, actual in db.execute("SELECT item,model,reserve,actual FROM attempts"):
                if flat < 0:
                    carry_intents += 1
                    if actual is None:
                        carry_held += Decimal(reserve)
                    else:
                        carry_known += Decimal(actual)
                    continue
                item, turn = divmod(flat, max_turns)
                if (item, model, turn) not in physical_keys:
                    physical.append(
                        {
                            "item": item,
                            "model": model,
                            "turn": turn,
                            "status": "intent_without_receipt",
                            "http_status": None,
                            "cost_usd": None,
                            "elapsed_seconds": None,
                            "timestamp_utc": None,
                        }
                    )
                intents += 1
                if actual is None:
                    held += Decimal(reserve)
                else:
                    known += Decimal(actual)
    for attempt in physical:
        attempt["attempt_kind"] = "capability_probe" if attempt["item"] >= len(cohort) else "task_episode"
    probe_intents = sum(r["attempt_kind"] == "capability_probe" for r in physical)
    for timing in timings:
        requests = [r for r in physical if r["item"] == timing["item"] and r["model"] == timing["model"]]
        observed = sum(r["elapsed_seconds"] for r in requests if r["elapsed_seconds"] is not None)
        timing["api_wall_seconds_observed"] = observed
        incomplete = any(r["elapsed_seconds"] is None for r in requests)
        late = timing["total_seconds"] is not None and observed > timing["total_seconds"]
        timing["elapsed_seconds"] = None if incomplete or late else observed
        if late:
            timing["total_seconds"] = None
    summary = {
        "items": len(cohort),
        "models": len(panel),
        "logical_cells": len(observations),
        "physical_intents": intents,
        "physical_receipts": receipt_count,
        "capability_probe_intents": probe_intents,
        "matrix_physical_intents": intents - probe_intents,
        "known_cost_usd": str(known),
        "carry_in_intents": carry_intents,
        "carry_in_known_cost_usd": str(carry_known),
        "carry_in_unknown_reservations_usd": str(carry_held),
        "unknown_reservations_usd": str(held),
        "conservative_local_cost_usd": str(known + held),
        "conservative_total_study_cost_usd": str(known + held + carry_known + carry_held),
        "observed_shared_key_usage_floor_usd": str(floor),
        "conservative_dispatch_accounting_usd": str(max(known + carry_known, floor) + held + carry_held),
        "status_counts": dict(Counter(r["status"] for r in observations)),
        "protocol_sha256": sha((root / "protocol.json").read_bytes()),
        "training_approved": False,
    }
    csv_write(output / "responses.csv", observations)
    csv_write(output / "timings.csv", timings)
    csv_write(output / "physical_timings.csv", physical)
    csv_write(output / "items.csv", [{"item": r["item"], "source_group": r["source_group"]} for r in cohort])
    (output / "summary.json").write_bytes(canonical(summary))
    protocol = json.loads((root / "protocol.json").read_bytes())
    (output / "protocol.json").write_bytes(canonical(protocol))
    print(json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.output)


if __name__ == "__main__":
    main()
