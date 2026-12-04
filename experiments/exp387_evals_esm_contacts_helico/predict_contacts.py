"""Predict exactly L/2 contacts with released and refitted ESM-2 heads."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from esm_head import FrozenESM, top_pairs

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Apply two frozen heads to all 305 proteins, retaining coordinates and timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Downloaded head directory; defaults to the recorded training output")
    args = parser.parse_args()
    training = json.loads((ROOT / "data/training_result.json").read_text())
    checkpoint = args.checkpoint or ROOT / training["checkpoint"]
    saved = np.load(checkpoint / "head.npz")
    # Fold normalization into the linear coefficients, exactly, to avoid
    # materializing a second full attention-feature tensor during evaluation.
    weight = torch.tensor(saved["weight"] / saved["scale"], device="cuda")
    bias = float(saved["bias"] - (saved["weight"] * saved["mean"] / saved["scale"]).sum())
    records = json.loads((ROOT / "scratch/inputs/eval.json").read_text())
    destination = ROOT / "scratch/predictions"
    destination.mkdir(exist_ok=True)
    model = FrozenESM()
    for index, row in enumerate(records):
        path = destination / f"{row['stem']}.json"
        started = time.monotonic()
        features, timing = model.features(row["stem"], row["sequence"])
        released = model.released_scores(features)
        refitted = (torch.einsum("hij,h->ij", features, weight) + bias).sigmoid().cpu().numpy()
        mapping = {int(i): int(j) for i, j in row["mapping"].items()}
        count = len(row["sequence"]) // 2
        truth = {(int(i), int(j)) for i, j, degree in row["truth"] if degree > 0.001 and j - i >= 6}
        predictions = {}
        for arm, matrix in (("esm2_released", released), ("esm2_confind", refitted)):
            pairs = top_pairs(matrix, mapping, count)
            predictions[arm] = {"prompt_pairs": pairs,
                "helico_pairs": [[mapping[i], mapping[j]] for i, j in pairs],
                "scores": [float(matrix[i, j]) for i, j in pairs],
                "precision": sum(tuple(pair) in truth for pair in pairs) / count}
        np.savez_compressed(destination / f"{row['stem']}.npz", released=released, confind=refitted)
        timing["total_seconds"] = timing["model_load_seconds"] + time.monotonic() - started
        path.write_text(json.dumps({"stem": row["stem"], "predictions": predictions, "timing": timing}) + "\n")
        del features
        print(f"{index+1}/305 {row['stem']} L={len(row['sequence'])} {timing['elapsed_seconds']:.2f}s", flush=True)
    outputs = [json.loads((destination / f"{r['stem']}.json").read_text()) for r in records]
    assert len(outputs) == 305 and len({o["stem"] for o in outputs}) == 305
    pd.DataFrame([r["timing"] for r in outputs]).to_csv(ROOT / "data/contact_timings.csv", index=False)
    pd.DataFrame([{"stem": r["stem"], "arm": arm, "n_contacts": len(p["prompt_pairs"]), "precision": p["precision"]}
                  for r in outputs for arm, p in r["predictions"].items()]).to_csv(ROOT / "data/contact_precision.csv", index=False)
    pd.DataFrame([{"stem": r["stem"], "arm": arm, "rank": k+1, "prompt_i": i, "prompt_j": j,
                       "helico_i": a, "helico_j": b, "score": score}
                  for r in outputs for arm, p in r["predictions"].items()
                  for k, ((i,j),(a,b),score) in enumerate(zip(p["prompt_pairs"],p["helico_pairs"],p["scores"]))]).to_csv(
        ROOT / "data/predicted_pairs.csv", index=False)
    (ROOT / "scratch/inputs/rankings.json").write_text(json.dumps({r["stem"]: r["predictions"] for r in outputs}) + "\n")
    print("All 610 maps have exactly floor(L/2) distinct eligible contacts", flush=True)


if __name__ == "__main__":
    main()
