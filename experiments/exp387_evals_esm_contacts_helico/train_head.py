"""Fit only 661 contact-head parameters; select on independent PDB validation."""

import json
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import wandb

ROOT = Path(__file__).resolve().parent


def load_split(records: list[dict], split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load uniformly sampled examples with equal contribution from each protein."""
    xs, ys = [], []
    for row in records:
        if row["split"] != split:
            continue
        with np.load(ROOT / "scratch/features" / f"{row['stem']}.npz") as data:
            xs.append(data["x"])
            ys.append(data["y"])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def main() -> None:
    """Train a regularized logistic readout and save its best validation checkpoint."""
    torch.set_num_threads(8)
    torch.manual_seed(387)
    torch.cuda.manual_seed_all(387)
    np.random.seed(387)
    records = json.loads((ROOT / "scratch/inputs/train.json").read_text())
    protocol = json.loads((ROOT / "data/training_protocol.json").read_text())
    train_x, train_y = load_split(records, "train")
    val_x, val_y = load_split(records, "validation")
    mean = train_x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train_x.std(axis=0, dtype=np.float64).astype(np.float32).clip(1e-6)
    x = torch.from_numpy((train_x - mean) / scale).cuda()
    y = torch.from_numpy(train_y).cuda()
    vx = torch.from_numpy((val_x - mean) / scale).cuda()
    vy = torch.from_numpy(val_y).cuda()
    prevalence = float(train_y.mean())
    del train_x, val_x
    head = torch.nn.Linear(660, 1, device="cuda")
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.constant_(head.bias, float(np.log(prevalence / (1 - prevalence))))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.01)
    run_record = ROOT / "data/wandb_run.json"
    run_id = uuid.uuid4().hex[:8]
    run = wandb.init(entity="open-athena", project="MarinFold", name=f"exp387-esm2-650m-confind-head-seed387-{run_id}",
                     id=run_id,
                     config={**protocol, "train_pairs": len(y), "validation_pairs": len(vy), "parameters": 661})
    canonical_url = f"https://wandb.ai/{run.entity}/{run.project}/runs/{run.id}"
    run_record.write_text(json.dumps({"id": run.id, "url": canonical_url}) + "\n")
    subprocess.run(["uv", "run", "--no-project", "python", str(ROOT.parents[1] / "scripts/history.py"),
        "new", "--wandb-url", canonical_url, "--wandb-name", run.name, "--experiment", ROOT.name,
        "--kind", "evals", "--short", "Frozen ESM2-650M logistic head fitted to native ConFind contacts"], check=True)
    subprocess.run(["uv", "run", "--no-project", "python", str(ROOT.parents[1] / "scripts/history.py"),
                    "update-index"], check=True)
    folder = ROOT / "scratch/checkpoints" / run.name
    started = time.monotonic()
    best, best_step, logs = float("inf"), 0, []
    for step in range(1, 2001):
        indices = torch.randint(len(y), (8192,), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(head(x[indices]).squeeze(-1), y[indices])
        loss.backward()
        optimizer.step()
        if step % 100:
            continue
        with torch.no_grad():
            validation = F.binary_cross_entropy_with_logits(head(vx).squeeze(-1), vy).item()
        log = {"step": step, "train_bce": loss.item(), "validation_bce": validation,
               "elapsed_seconds": time.monotonic() - started}
        logs.append(log)
        run.log(log, step=step)
        print(log, flush=True)
        if validation < best:
            best, best_step = validation, step
            checkpoint = folder / f"step-{step}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            weight = head.weight.detach().cpu().numpy().reshape(-1)
            bias = float(head.bias.detach().cpu().item())
            np.savez(checkpoint / "head.npz", weight=weight, bias=bias, mean=mean, scale=scale)
            provenance = json.loads((ROOT / "data/esm_provenance.json").read_text())
            (checkpoint / "tokenizer.json").write_text(json.dumps({"alphabet": provenance["alphabet"],
                "prepend_bos": True, "append_eos": True, "implementation": "fair-esm 2.0.0 Alphabet"}, indent=2) + "\n")
            (checkpoint / "config.json").write_text(json.dumps({"backbone": provenance,
                "training": protocol, "step": step, "wandb_url": run.url,
                "validation_bce": best, "head_parameters": 661}, indent=2) + "\n")
    torch.cuda.synchronize()
    result = {"wandb_url": run.url, "wandb_run_name": run.name, "best_step": best_step,
                  "validation_bce": best, "elapsed_seconds": time.monotonic() - started,
                  "checkpoint": str((folder / f"step-{best_step}").relative_to(ROOT)), "train_pairs": len(y), "validation_pairs": len(vy)}
    pd.DataFrame(logs).to_csv(ROOT / "data/training_curve.csv", index=False)
    (ROOT / "data/training_result.json").write_text(json.dumps(result, indent=2) + "\n")
    run.summary.update(result)
    run.finish()
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
