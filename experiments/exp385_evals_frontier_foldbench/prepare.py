"""Freeze allowed targets, length-stratified pilot, model catalog and input digests."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from protocol import (
    MODEL_SPECS,
    ROOT,
    SOURCE,
    digest,
    make_request,
    read_json,
    write_json,
)


def select_pilot(targets: pd.DataFrame) -> set[str]:
    """Select six natural lengths spanning the range and two interior design lengths."""
    chosen = set()
    for subset, quantiles in (("eval-val", np.linspace(0, 1, 6)), ("eval-denovo", [0.25, 0.75])):
        ordered = targets[targets.eval_set == subset].sort_values(["L", "stem"])
        for q in quantiles:
            chosen.add(str(ordered.iloc[round(q * (len(ordered) - 1))].stem))
    return chosen


def main() -> None:
    """Prepare immutable target and request specifications without reading ground truth."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args()
    destination = ROOT / "data/protocol.json"
    if destination.exists():
        raise FileExistsError("Protocol is already frozen; use the existing artifacts")
    sets = pd.read_csv(SOURCE / "eval_sets.csv")
    # Filter before touching target sequences. The inference process never opens GT.
    allowed = sets[sets.eval_set.isin(["eval-val", "eval-denovo"]) & (sets.scorable == 1)]
    targets = pd.read_parquet(SOURCE / "eval_targets_foldbench_monomers.parquet")
    targets = targets.merge(allowed[["stem", "eval_set", "designed", "is_viral"]], on="stem", validate="one_to_one")
    if targets.groupby("eval_set").size().to_dict() != {"eval-denovo": 19, "eval-val": 97}:
        raise ValueError("Unexpected allowed target counts")
    if any(len(r.input_seq) != r.L for r in targets.itertuples()):
        raise ValueError("Target length mismatch")
    pilot = select_pilot(targets)
    targets["stage"] = np.where(targets.stem.isin(pilot), "pilot", "round2")
    # Round 2 interleaves length strata by a frozen hash; budget stopping does not
    # selectively drop long proteins or follow scores observed during the pilot.
    targets["dispatch_order"] = targets.stem.map(lambda s: digest([385, s]))
    targets = targets.sort_values(["stage", "dispatch_order"])
    records = targets.to_dict("records")
    write_json(ROOT / "data/targets.json", records)
    targets.drop(columns="input_seq").to_csv(ROOT / "data/targets.csv", index=False)
    if args.catalog:
        catalog = read_json(args.catalog)
    else:
        response = httpx.get("https://openrouter.ai/api/v1/models", timeout=60)
        response.raise_for_status()
        catalog = response.json()
    models = {m["id"]: m for m in catalog["data"] if m["id"] in MODEL_SPECS}
    if set(models) != set(MODEL_SPECS):
        raise ValueError("Models unavailable in catalog")
    write_json(ROOT / "data/models.json", models)
    protocol = {
        "version": 1, "models": MODEL_SPECS, "targets_sha256": digest(records),
        "system_prompt_sha256": hashlib.sha256((ROOT / "system_prompt.txt").read_bytes()).hexdigest(),
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "reasoning_effort": "high", "max_tokens": 32768,
        "pilot_cap_usd": 25, "round2_cap_usd": 100, "n_completions": 1,
        "prompt_inspiration": "https://gist.github.com/sokrypton/3b420e68ad19e24e4a17225b2e2f3cbe",
        "contact_definition": "exp89 native-only pyconfind degree >=0.001, separation >=6",
        "sources": {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() for name in
                    ("eval_sets.csv", "eval_targets_foldbench_monomers.parquet")},
        "request_sha256": {
            r["stem"]: {m: digest(make_request(r["input_seq"], m)) for m in models} for r in records
        },
    }
    write_json(destination, protocol)
    print(targets[targets.stage == "pilot"][["stem", "L", "eval_set"]].to_string(index=False))


if __name__ == "__main__":
    main()
