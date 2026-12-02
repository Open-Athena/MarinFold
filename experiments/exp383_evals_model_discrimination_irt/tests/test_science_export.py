import csv
import json
import sqlite3
from pathlib import Path

from science_export import export


def test_interrupted_episode_and_receiptless_intent_preserve_unknown_timings(tmp_path: Path) -> None:
    root = tmp_path / "private"
    root.mkdir()
    (root / "cohort.json").write_text(json.dumps([{"item": 0, "source_group": 0}]))
    (root / "panel.json").write_text(json.dumps([{"ordinal": 0}]))
    (root / "protocol.json").write_text(json.dumps({"max_turns": 8}))
    (root / "episode_intents").mkdir()
    (root / "episode_intents/i000_m00.json").write_text("{}")
    (root / "receipts").mkdir()
    (root / "receipts/one.json").write_text(
        json.dumps(
            {
                "item": 0,
                "model": 0,
                "turn": 0,
                "status": "served",
                "http_status": 200,
                "cost_usd": ".1",
                "elapsed_seconds": 2.0,
                "timestamp_utc": "2026-12-02T00:00:00Z",
            }
        )
    )
    with sqlite3.connect(root / "ledger.sqlite3") as db:
        db.execute("CREATE TABLE metadata(key TEXT,value TEXT)")
        db.execute("CREATE TABLE attempts(item INTEGER,model INTEGER,reserve TEXT,actual TEXT)")
        db.executemany("INSERT INTO attempts VALUES (?,?,?,?)", [(0, 0, "1", ".1"), (1, 0, "1", None)])
    output = tmp_path / "public"
    summary = export(root, output)
    assert summary["physical_intents"] == 2 and summary["physical_receipts"] == 1
    assert summary["unknown_reservations_usd"] == "1"
    with (output / "responses.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["status"] == "episode_incomplete" and row["score"] == ""
    with (output / "physical_timings.csv").open() as f:
        physical = list(csv.DictReader(f))
    assert len(physical) == 2 and physical[-1]["status"] == "intent_without_receipt"
    assert physical[-1]["elapsed_seconds"] == ""
    with (output / "timings.csv").open() as f:
        timing = next(csv.DictReader(f))
    assert timing["elapsed_seconds"] == "" and timing["total_seconds"] == ""
    assert float(timing["api_wall_seconds_observed"]) == 2.0
