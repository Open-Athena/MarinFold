# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Build data/timings.csv from the sidecar of each rollout batch.

The runner writes one JSON sidecar per batch with the generation time. This script sums the
batches into one row per (protein, mode), in the timing schema of the root AGENTS.md. A mode is
one sampling condition: `T1.00`, `T0.70`, `T1.30`, `T1.00_steps` (per-token recording on) and
`T1.00_fp32` (float32 weights).

The sidecars do not record the machine, so the machine columns are constants from
docs/BENCHMARK.md. `model_load_seconds` is the load time of the process that wrote the first
batch of the row. A resumed run loads the model again, and this column does not count that.

Usage (from the experiment dir): uv run python scripts/collect_timings.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [("raw_samples", ""), ("raw_samples_steps", "_steps"), ("raw_samples_fp32", "_fp32")]
MACHINE = dict(
    model_nickname="contacts-v1-exp277-m2-p06-full-epoch-1.5B",
    runner_tag="local",
    gpu_name="Apple M5 (MPS)",
    gpu_total_memory_gb=24.0,  # unified memory, shared with the CPU
    gpu_compute_capability="",
    hostname="macbook-air-m5",
    platform="macOS-26.4.1-arm64",
    torch_version="2.15.0",
)


def collect() -> pd.DataFrame:
    rows = []
    for source, suffix in SOURCES:
        for pdir in sorted((ROOT / source).glob("T*/*")):
            sides = [json.loads(f.read_text()) for f in sorted(pdir.glob("batch_*.json"))]
            if not sides:
                continue
            first, n_res = sides[0], sides[0]["timings"]["seq_len"]
            load = first["engine"]["load_timings"]
            rows.append(dict(
                stem=pdir.name, n_residues=n_res, n_pairs=n_res * (n_res - 1) // 2,
                mode=pdir.parent.name + suffix,
                elapsed_seconds=round(sum(s["timings"]["generate_s"] for s in sides), 3),
                model_load_seconds=round(load["load_s"] + load["resolve_s"], 3),
                total_seconds=round(sum(s["timings"]["total_s"] for s in sides), 3),
                **MACHINE,
                timestamp_utc=datetime.fromtimestamp(max(s["written_unix"] for s in sides), timezone.utc)
                .strftime("%Y-%m-%dT%H:%M:%SZ"),
                n_samples=sum(s["n"] for s in sides), batch_size=first["n"],
                temperature=first["temperature"], dtype=first["dtype"], device=first["device"],
                config_hash=first["config_hash"], model_revision=first["model_revision"],
            ))
    return pd.DataFrame(rows).sort_values(["mode", "n_residues", "stem"])


if __name__ == "__main__":
    df = collect()
    df.to_csv(ROOT / "data" / "timings.csv", index=False)
    print(df.groupby("mode").agg(proteins=("stem", "count"), samples=("n_samples", "sum"),
                                 hours=("elapsed_seconds", lambda s: round(s.sum() / 3600, 2))))
