"""Join the frozen run with extra clients, without repeating a claimed session.

The original dispatcher works forward; this one works backward. run_one's atomic
directory creation arbitrates any overlap before inference. The original CLI may
exit with FileExistsError when its queue reaches already-claimed work; its
ThreadPoolExecutor still drains the queued futures. Outcomes, not CLI exit codes,
are the authoritative 60-attempt ledger, and audit.py checks exact coverage.
"""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from transformers import AutoTokenizer

from prepare import ROOT, sha256
from run_sessions import run_one


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint-file", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--record-name", choices=("additional_dispatch", "final_dispatch"), default="additional_dispatch")
    args = parser.parse_args()
    output = ROOT / "artifacts/mochi"
    config = json.loads((output / "protocol.json").read_text())
    if sha256((ROOT / "run_sessions.py").read_bytes()) != config["runner_sha256"]:
        raise ValueError("The frozen inference runner changed")
    endpoint = args.endpoint_file.read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "artifacts/tokenizer", local_files_only=True)
    rows = list(csv.DictReader((ROOT / "data/targets.csv").open()))
    jobs = [(row, index, run) for index, row in enumerate(rows) for run in range(3)
            if not (output / f"{row['target']}_run{run}").exists()][::-1]
    record = {"timestamp_utc": datetime.now(UTC).isoformat(), "initial_dispatcher_workers": 10,
              "additional_workers": args.workers, "additional_dispatch_order": "reverse manifest/run order",
              "source_sha256": sha256(Path(__file__).read_bytes()),
              "candidate_sessions": [f"{row['target']}_run{run}" for row, _, run in jobs],
              "reason": "Increase throughput on the existing server; no prompt, seed, budget or score change.",
              "outcomes": []}
    record_path = output / f"{args.record_name}.json"
    if record_path.exists():
        raise FileExistsError("Additional dispatcher has already been launched")
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, row, index, run, endpoint, config, output, tokenizer):
                   f"{row['target']}_run{run}" for row, index, run in jobs}
        for future in as_completed(futures):
            session = futures[future]
            try:
                result = future.result()
            except FileExistsError:
                if not (output / session).is_dir():
                    raise
                # Another dispatcher claimed this exact session before inference.
                record["outcomes"].append({"session": session, "dispatch_status": "already_claimed"})
            else:
                record["outcomes"].append({"session": session, "dispatch_status": "ran", "status": result["status"]})
            record_path.write_text(json.dumps(record, indent=2) + "\n")
    (ROOT / f"data/{args.record_name}.json").write_text(record_path.read_text())


if __name__ == "__main__":
    main()
