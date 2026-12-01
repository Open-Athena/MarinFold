"""Publish ordinal/scalar exports of a terminal retry run; never publish raw replies."""

import argparse
import csv
import fcntl
import json
import platform
import shutil
import sqlite3
from pathlib import Path

from collect import PUBLIC_FIELDS, result_path
from normalize import normalize
from prepare import canonical, sha


def finalize(root: Path, output: Path) -> dict:
    """Export selected logical outcomes and every captured physical-attempt timing."""
    with (root / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = json.loads((root / "retry_final.json").read_bytes())
        protocol = json.loads((root / "protocol.json").read_bytes())
        cohort = (root / "cohort.json").read_bytes()
        if sha(cohort) != protocol["cohort_sha256"]:
            raise ValueError("Cohort changed")
        items = json.loads(cohort)
        pointer = json.loads((root / "retry_export_pointer.json").read_bytes())
        selected = Path(pointer["export"])
        view = Path(pointer["view"])
        with sqlite3.connect(f"file:{root / 'retry_ledger.sqlite3'}?mode=ro", uri=True) as db:
            attempts = list(
                db.execute(
                    "SELECT item,model,attempt,actual,status,result_sha,directory FROM attempts ORDER BY item,model,attempt"
                )
            )
        if len(attempts) != final["physical_intents"]:
            raise ValueError("Stale final marker; collection has not been finalized")
        output.mkdir(parents=True, exist_ok=False)
        shutil.copytree(selected, output / "strict")
        sensitivity = normalize(view, selected, output / "posthoc_explicit_choice")
        timings = []
        for i, m, a, cost, status, digest, directory in attempts:
            source = root / directory
            receipt = result_path(source, i, m)
            if digest is None:
                continue
            raw = receipt.read_bytes()
            if sha(raw) != digest:
                raise ValueError("Physical receipt changed")
            record = json.loads(raw)
            timing_path = source / "timings" / receipt.name
            timing = json.loads(timing_path.read_bytes()) if timing_path.exists() else {}
            usage = (record.get("payload") or {}).get("usage") or {}
            if not isinstance(usage, dict):
                usage = {}
            detail = usage.get("completion_tokens_details") or {}
            if not isinstance(detail, dict):
                detail = {}
            row = dict.fromkeys(PUBLIC_FIELDS)
            row.update(
                stem=f"i{i:04d}_m{m:02d}_a{a}",
                item=i,
                model=m,
                attempt=a,
                source_group=items[i]["group"],
                status=status,
                score=record["score"],
                mode="one-shot-mcq-physical-attempt",
                elapsed_seconds=record["elapsed_seconds"],
                total_seconds=timing.get("total_seconds"),
                model_nickname=protocol["panel"][m]["model"],
                runner_tag="openrouter",
                hostname="redacted",
                platform=platform.system(),
                timestamp_utc=record["timestamp_utc"],
                cost_usd=cost,
            )
            for target, value in (
                ("input_tokens", usage.get("prompt_tokens")),
                ("output_tokens", usage.get("completion_tokens")),
                ("reasoning_tokens", detail.get("reasoning_tokens")),
            ):
                if type(value) is int and value >= 0:
                    row[target] = value
            timings.append(row)
        with (output / "physical_timings.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=PUBLIC_FIELDS + ["attempt"])
            writer.writeheader()
            writer.writerows(timings)
        summary = {
            k: final[k]
            for k in (
                "physical_intents",
                "logical_pairs_attempted",
                "physical_retries",
                "known_cost_usd",
                "unresolved_reserve_usd",
                "upper_accounted_usd",
                "selected_status_counts",
                "dispatch_stop",
            )
        }
        summary.update(
            physical_timing_rows=len(timings),
            normalization=sensitivity,
            costs="Selected CSV cost is the last response only; full retry-inclusive known/upper charges are above",
            validation="provisional key agreement; not independent scientific validation",
        )
        (output / "final_summary.json").write_bytes(canonical(summary))
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.campaign, args.output)))


if __name__ == "__main__":
    main()
