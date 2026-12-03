import csv
import json
from pathlib import Path

from science_expansion_export import expansion_export


def test_planned_omissions_are_not_unattempted_or_failed_calls(tmp_path: Path) -> None:
    root = tmp_path / "private"
    root.mkdir()
    cohort = [{"item": i, "source_group": 7 + i} for i in range(100)]
    panel = [{"ordinal": m} for m in range(16)]
    active = [m for m in range(16) if m not in (2, 5)]
    planned = [(i, m) for i in range(100) for m in active if m != 12 or i < 20]
    protocol = {
        "planned_cells": planned,
        "active_models": active,
        "reference_models_never_probed_primary": [7, 11, 14],
        "additional_reference_audit_model": 12,
        "max_turns": 16,
    }
    for name, data in [("cohort", cohort), ("panel", panel), ("protocol", protocol), ("selection", {"new_items": 100})]:
        (root / (name + ".json")).write_text(json.dumps(data))
    output = tmp_path / "public"
    summary = expansion_export(root, output)
    rows = list(csv.DictReader((output / "responses.csv").open()))
    assert len(rows) == 1600
    assert summary["planned_episodes"] == 1320
    assert summary["not_allocated"] == 280
    assert summary["unattempted_allocated"] == 1320
    assert summary["physical_intents"] == 0
    assert summary["completed_episodes"] == 0
    assert all(r["score"] == "" and r["reward"] == "" for r in rows)
    assert all(r["status"] == "not_allocated" for r in rows if int(r["model"]) in (2, 5))
    assert sum(r["model"] == "12" and r["status"] == "not_allocated" for r in rows) == 80
