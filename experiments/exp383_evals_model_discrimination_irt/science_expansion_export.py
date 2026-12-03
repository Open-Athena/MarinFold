"""Allowlisted expansion exports: planned omissions stay distinct from failed trials."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from prepare import canonical
from science_export import csv_write, export


def expansion_export(root: Path, output: Path) -> dict:
    """Preserve all original ordinals and the predeclared sparse allocation mask."""
    protocol = json.loads((root / "protocol.json").read_bytes())
    planned = {tuple(x) for x in protocol["planned_cells"]}
    summary = export(root, output)
    with (output / "responses.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        i, m = int(r["item"]), int(r["model"])
        allocated = (i, m) in planned
        r["allocated"] = allocated
        r["global_item"] = 31 + i
        if not allocated:
            if r["status"] != "unattempted" or r["score"] != "" or r["reward"] != "":
                raise ValueError("An unallocated cell has an observation")
            r["status"] = "not_allocated"
        r["evaluation_role"] = (
            (
                "reference"
                if m in protocol["reference_models_never_probed_primary"]
                else "audit_reference"
                if m == protocol["additional_reference_audit_model"]
                else "candidate_probe"
            )
            if allocated
            else "not_allocated"
        )
    csv_write(output / "responses.csv", rows)
    summary.update(
        planned_episodes=len(planned),
        all_cell_dispositions=len(rows),
        active_models=protocol["active_models"],
        status_counts=dict(Counter(r["status"] for r in rows)),
        new_items=100,
        new_source_record_groups=100,
        not_allocated=sum(not r["allocated"] for r in rows),
        new_paid_retries=0,
        completed_episodes=sum(
            r["allocated"] and r["status"] not in ("unattempted", "episode_incomplete") for r in rows
        ),
        unattempted_allocated=sum(r["allocated"] and r["status"] == "unattempted" for r in rows),
    )
    (output / "summary.json").write_bytes(canonical(summary))
    (output / "protocol.json").write_bytes(canonical(protocol))
    selection = json.loads((root / "selection.json").read_bytes())
    (output / "selection.json").write_bytes(canonical(selection))
    if (root / "sandbox_check.json").exists():
        (output / "sandbox_check.json").write_bytes((root / "sandbox_check.json").read_bytes())
    for name in ("analysis_plan.json", "calibration_anchors.json"):
        if (root / name).exists():
            (output / name).write_bytes((root / name).read_bytes())
    print(json.dumps(summary))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    expansion_export(a.root, a.output)


if __name__ == "__main__":
    main()
