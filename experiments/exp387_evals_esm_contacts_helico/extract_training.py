"""Cache uniformly sampled pair features from the frozen protein language model."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from esm_head import FrozenESM, eligible_pairs

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Extract 4096 uniform eligible pairs per training/validation protein."""
    records = json.loads((ROOT / "scratch/inputs/train.json").read_text())
    destination = ROOT / "scratch/features"
    destination.mkdir(parents=True, exist_ok=True)
    model = FrozenESM()
    (ROOT / "data/esm_provenance.json").write_text(json.dumps(model.provenance(), indent=2) + "\n")
    for index, row in enumerate(records):
        path = destination / f"{row['stem']}.npz"
        started = time.monotonic()
        features, timing = model.features(row["stem"], row["sequence"])
        i, j = eligible_pairs(dict(enumerate(range(len(row["sequence"])))))
        rng = np.random.default_rng(387 + index)
        chosen = rng.choice(len(i), size=4096, replace=len(i) < 4096)
        i, j = i[chosen], j[chosen]
        truth = {(int(a), int(b)) for a, b, degree in row["contacts"] if degree > 0.001}
        labels = np.array([(int(a), int(b)) in truth for a, b in zip(i, j)], dtype=np.uint8)
        sampled = features[:, torch.as_tensor(i, device="cuda"), torch.as_tensor(j, device="cuda")].T.half().cpu().numpy()
        np.savez(path, x=sampled, y=labels, i=i, j=j)
        timing["total_seconds"] = timing["model_load_seconds"] + time.monotonic() - started
        (path.with_suffix(".json")).write_text(json.dumps(timing) + "\n")
        del features, sampled
        print(f"{index+1}/{len(records)} {row['stem']} L={len(row['sequence'])} {timing['elapsed_seconds']:.2f}s", flush=True)
    pd.DataFrame([json.loads((destination / f"{r['stem']}.json").read_text()) for r in records]).to_csv(
        ROOT / "data/training_feature_timings.csv", index=False)


if __name__ == "__main__":
    main()
