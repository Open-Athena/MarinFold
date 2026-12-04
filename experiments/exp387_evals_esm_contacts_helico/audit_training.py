"""Audit all sampled training labels and replay the selected head deterministically."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pyconfind import analyze

ROOT = Path(__file__).resolve().parent


def check_labels(record: dict) -> dict:
    """Recompute native labels from saved training structures and check cached pairs."""
    structure = gemmi.read_structure(str(ROOT / "scratch/train_structures" / f"{record['stem']}.cif"))
    result = analyze(structure, native_only=True, contact_distance=3.0, dcut=25.0, clash_distance=2.0, assembly=None)
    truth = {(int(c.pos_i), int(c.pos_j)) for c in result.report.contacts if c.degree > 0.001 and c.pos_j-c.pos_i >= 6}
    original = {(i, j) for i, j, d in record["contacts"] if d > 0.001 and j-i >= 6}
    if truth != original:
        raise ValueError(f"{record['stem']}: recomputed training labels differ")
    with np.load(ROOT / "scratch/features" / f"{record['stem']}.npz") as cache:
        i, j, y = cache["i"], cache["j"], cache["y"]
        expected = np.asarray([(int(a), int(b)) in truth for a, b in zip(i, j)], dtype=np.uint8)
        np.testing.assert_array_equal(y, expected)
        if not ((j-i >= 6).all() and (i >= 0).all() and (j < len(record["sequence"])).all()):
            raise ValueError(f"{record['stem']}: invalid sampled pair indices")
        return {"stem": record["stem"], "split": record["split"], "sampled_pairs": len(y),
                "positive_pairs": int(y.sum()), "recomputed_positive_contacts": len(truth),
                "label_disagreements": int((y != expected).sum())}


def main() -> None:
    """Verify labels, scaling, validation-based selection, and the saved parameters."""
    records = json.loads((ROOT / "scratch/inputs/train.json").read_text())
    with ProcessPoolExecutor(max_workers=8) as pool:
        checks = list(pool.map(check_labels, records))
    pd.DataFrame(checks).to_csv(ROOT / "data/audit_training_labels.csv", index=False)
    print(f"Checked {sum(r['sampled_pairs'] for r in checks):,} labels in {len(checks)} proteins", flush=True)
    train_records = [r for r in records if r["split"] == "train"]
    xs, ys = [], []
    for record in train_records:
        with np.load(ROOT / "scratch/features" / f"{record['stem']}.npz") as cache:
            xs.append(cache["x"])
            ys.append(cache["y"])
    x_raw = np.concatenate(xs).astype(np.float32)
    labels = np.concatenate(ys).astype(np.float32)
    del xs, ys
    mean = x_raw.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x_raw.std(axis=0, dtype=np.float64).astype(np.float32).clip(1e-6)
    training = json.loads((ROOT / "data/training_result.json").read_text())
    with np.load(ROOT / training["checkpoint"] / "head.npz") as saved:
        np.testing.assert_array_equal(saved["mean"], mean)
        np.testing.assert_array_equal(saved["scale"], scale)
        saved_weight, saved_bias = saved["weight"], float(saved["bias"])
    curve = pd.read_csv(ROOT / "data/training_curve.csv")
    if int(curve.loc[curve.validation_bce.idxmin(), "step"]) != training["best_step"]:
        raise ValueError("Saved checkpoint is not the minimum independent-validation BCE")
    # This is a replay, with no new trial or checkpoint selection. It reproduces
    # the originally selected parameters from cached inputs and the recorded seed.
    torch.set_num_threads(8)
    torch.manual_seed(387)
    torch.cuda.manual_seed_all(387)
    x = torch.from_numpy((x_raw - mean) / scale).cuda()
    y = torch.from_numpy(labels).cuda()
    del x_raw
    linear = torch.nn.Linear(660, 1, device="cuda")
    torch.nn.init.zeros_(linear.weight)
    torch.nn.init.constant_(linear.bias, float(np.log(labels.mean() / (1-labels.mean()))))
    optimizer = torch.optim.AdamW(linear.parameters(), lr=.01, weight_decay=.01)
    for _ in range(training["best_step"]):
        indices = torch.randint(len(y), (8192,), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(linear(x[indices]).squeeze(-1), y[indices])
        loss.backward()
        optimizer.step()
    actual_weight = linear.weight.detach().cpu().numpy().reshape(-1)
    actual_bias = float(linear.bias.detach().cpu().item())
    np.testing.assert_allclose(actual_weight, saved_weight, rtol=0, atol=1e-6)
    np.testing.assert_allclose(actual_bias, saved_bias, rtol=0, atol=1e-6)
    report = {"proteins": len(checks), "sampled_pairs_checked": sum(r["sampled_pairs"] for r in checks),
              "label_disagreements": sum(r["label_disagreements"] for r in checks),
              "train_only_feature_standardization_exact": True,
              "selected_step": training["best_step"], "selected_step_minimizes_independent_validation_bce": True,
              "replayed_weight_max_abs_error": float(np.max(np.abs(actual_weight-saved_weight))),
              "replayed_intercept_abs_error": abs(actual_bias-saved_bias)}
    (ROOT / "data/audit_training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
