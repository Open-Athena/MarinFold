"""Estimate difficulty from supplied binary grades with the full131 calibrator.

No model/API calls: caller supplies actual verified outcomes. Null consumes a
probe attempt without a label. Percentiles are relative to the calibration bank,
not certified true difficulty. Never use this full-bank calibrator to score its
own calibration items as held-out validation.
"""

import argparse
import csv
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from analyze import Instrument
from probe_efficiency import Design, choose, conditioned, target_summary
from science_expansion_analysis import candidate_design


def load_design(path: Path, kind: str) -> tuple[Design, np.ndarray, set[int]]:
    """Reconstruct reusable respondent draws and the calibration-only prior."""
    raw = json.loads(path.read_bytes())
    active = np.array(raw["model_ordinals"])
    allowed = {j for j, m in enumerate(active) if int(m) in raw["candidate_model_ordinals"]}
    a = raw["anchors"][kind]
    difficulty = np.array(a["calibration_item_map_b"])
    instruments = [Instrument(np.array(d["theta"]), np.array(d["slope"]), difficulty, 0.0, 0) for d in a["draws"]]
    design = candidate_design(instruments, np.array(raw["calibration_binary"], dtype=float), "bank_matched", allowed)
    return design, active, allowed


def estimate(design: Design, active: np.ndarray, allowed: set[int], labels: dict[str, int | None], policy: str) -> dict:
    """Condition only on supplied verified grades; preserve unavailable attempts."""
    local = {str(int(m)): j for j, m in enumerate(active)}
    observed = np.full(len(active), np.nan)
    used = set(range(len(active))) - allowed
    for model, label in labels.items():
        if model not in local or local[model] not in allowed:
            raise ValueError("Supplied model is not an eligible probe respondent")
        if label is not None and (type(label) is not int or label not in (0, 1)):
            raise ValueError("Labels must be native binary grades or null")
        j = local[model]
        used.add(j)
        if label is not None:
            observed[j] = label
    weights = conditioned(design, observed)
    next_model = (
        int(active[choose(design, weights, used, policy, np.random.default_rng(0))])
        if len(used) < len(active)
        else None
    )
    return {
        "attempts": len(labels),
        "observed_grades": int(np.isfinite(observed).sum()),
        "next_model_ordinal": next_model,
        "difficulty_b": target_summary(design, weights, "b"),
        "calibration_percentile": target_summary(design, weights, "rank"),
        "included14_mean_pass_probability": target_summary(design, weights, "q"),
        "interpretation": "Model-conditional local-Laplace summaries, not true-rank/coverage certification. No model calls performed.",
    }


def unique_labels(pairs: list[tuple[str, int | None]]) -> dict[str, int | None]:
    """Reject duplicate input keys rather than silently replacing an outcome."""
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("Duplicate model label")
    return dict(pairs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", type=Path, default=Path("data/science_refit131_v1/deployment_anchors.json"))
    parser.add_argument("--fit", choices=["1pl", "model_2pl"], default="1pl")
    parser.add_argument(
        "--labels", required=True, help="JSON mapping model ordinal to0/1/null; actual verified grades only"
    )
    parser.add_argument("--policy", choices=["fixed_information", "adaptive_rank"], default="fixed_information")
    parser.add_argument("--timings", type=Path, default=Path("../../scratch/exp383/irt-estimate-timings.csv"))
    args = parser.parse_args()
    start = time.perf_counter()
    labels = json.loads(args.labels, object_pairs_hook=unique_labels)
    if not isinstance(labels, dict):
        raise TypeError("Expected a JSON object")
    design, active, allowed = load_design(args.anchors, args.fit)
    ready = time.perf_counter()
    result = estimate(design, active, allowed, labels, args.policy)
    finished = time.perf_counter()
    timing = {
        "stem": "irt-grade-vector",
        "n_residues": None,
        "n_pairs": None,
        "mode": "offline_irt_grade_conditioning",
        "elapsed_seconds": finished - ready,
        "model_load_seconds": ready - start,
        "total_seconds": finished - start,
        "model_nickname": args.fit,
        "runner_tag": "local",
        "gpu_name": None,
        "gpu_total_memory_gb": None,
        "gpu_compute_capability": None,
        "hostname": "private",
        "platform": platform.system(),
        "torch_version": None,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "attempts": len(labels),
        "policy": args.policy,
    }
    args.timings.parent.mkdir(parents=True, exist_ok=True)
    exists = args.timings.exists()
    with args.timings.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(timing), lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow(timing)
    result.update(elapsed_seconds=finished - ready, model_load_seconds=ready - start)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
