"""Fit a native-ConFind contact head on frozen ESM-C attention features.

This arm keeps exp387's independent 256/64 PDB split, sampled residue pairs,
training recipe, and checkpoint selection rule. ESM-C replaces only the frozen
backbone. FoldBench labels are first used after the checkpoint is selected.
"""

import argparse
import datetime as dt
import hashlib
import json
import platform
import shutil
import socket
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoTokenizer, EsmcModel

import wandb
from analyze_contacts import score_head
from esm_head import eligible_pairs, top_pairs

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCRATCH = ROOT / "scratch"
MODEL_REPO = "biohub/ESMC-600M"
MODEL_REVISION = "5e366569e675ad5ae3512f66bf0b53ffe80ee83e"
BACKBONE = SCRATCH / "esmc_backbone"
FEATURES = SCRATCH / "esmc_features"


def digest(path: Path) -> str:
    """Compute a file checksum without loading the entire backbone into RAM."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict | list) -> None:
    """Write a readable, newline-terminated experiment record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def apc_features(attention: torch.Tensor) -> torch.Tensor:
    """Symmetrize residue attention and remove its independent marginal product."""
    symmetric = attention + attention.transpose(-1, -2)
    rows = symmetric.sum(-1, keepdim=True)
    # The symmetrized matrix has identical row and column marginals. Reuse the
    # same reduction so floating-point summation cannot break pair symmetry.
    columns = rows.transpose(-1, -2)
    total = symmetric.sum((-1, -2), keepdim=True)
    if not torch.isfinite(total).all() or (total <= 0).any():
        raise ValueError("Nonfinite or zero attention mass")
    return symmetric - rows * columns / total


class FrozenESMC:
    """Use the official Transformers ESM-C implementation with explicit attention."""

    def __init__(self) -> None:
        started = time.monotonic()
        torch.set_num_threads(8)
        self.tokenizer = AutoTokenizer.from_pretrained(BACKBONE, local_files_only=True)
        self.model = EsmcModel.from_pretrained(
            BACKBONE, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager",
        ).cuda().eval().requires_grad_(False)
        self.channels = self.model.config.num_hidden_layers * self.model.config.num_attention_heads
        props = torch.cuda.get_device_properties(0)
        self.metadata = {
            "model_load_seconds": time.monotonic() - started,
            "gpu_name": props.name, "gpu_total_memory_gb": props.total_memory / 1e9,
            "gpu_compute_capability": f"{props.major}.{props.minor}",
            "hostname": socket.gethostname(), "platform": platform.platform(),
            "torch_version": str(torch.__version__), "runner_tag": "local",
            "model_nickname": "esmc-600m", "transformers_version": transformers.__version__,
        }

    def tokens(self, sequence: str) -> dict[str, torch.Tensor]:
        """Require exactly one token per residue plus BOS and EOS, without truncation."""
        tokens = self.tokenizer(sequence, return_tensors="pt", truncation=False)
        ids = tokens["input_ids"][0]
        if len(ids) != len(sequence) + 2 or (ids == self.tokenizer.unk_token_id).any():
            raise ValueError("Token count mismatch or unknown residue token")
        if ids[0] != self.tokenizer.bos_token_id or ids[-1] != self.tokenizer.eos_token_id:
            raise ValueError("Unexpected boundary tokens")
        return {key: value.cuda() for key, value in tokens.items()}

    @torch.inference_mode()
    def features(self, stem: str, sequence: str) -> tuple[torch.Tensor, dict]:
        """Return all symmetrized/APC attention channels in full-sequence coordinates."""
        tokens = self.tokens(sequence)
        torch.cuda.synchronize()
        started = time.monotonic()
        output = self.model(**tokens, output_attentions=True)
        length = len(sequence)
        features = torch.empty((self.channels, length, length), device="cuda")
        n_heads = self.model.config.num_attention_heads
        for layer, attention in enumerate(output.attentions):
            features[layer * n_heads:(layer + 1) * n_heads] = apc_features(attention[0, :, 1:-1, 1:-1])
        if not torch.isfinite(features).all():
            raise ValueError(f"Nonfinite ESM-C features for {stem}")
        torch.cuda.synchronize()
        timing = {
            "stem": stem, "n_residues": length, "n_pairs": length * (length - 1) // 2,
            "mode": "esmc_attention_features", "elapsed_seconds": time.monotonic() - started,
            "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(), **self.metadata,
        }
        return features, timing

    def provenance(self) -> dict:
        """Record frozen weight/tokenizer hashes and the attention implementation."""
        return {
            "repository": MODEL_REPO, "revision": MODEL_REVISION,
            "files_sha256": {p.name: digest(p) for p in sorted(BACKBONE.iterdir()) if p.is_file()},
            "channels": self.channels, "config": self.model.config.to_dict(), **self.metadata,
        }


def extract() -> None:
    """Cache the same uniformly sampled training/validation pairs as the ESM2 arm."""
    records = json.loads((SCRATCH / "inputs/train.json").read_text())
    model = FrozenESMC()
    provenance = model.provenance()
    write_json(DATA / "esmc_provenance.json", provenance)
    FEATURES.mkdir(exist_ok=True)
    for index, row in enumerate(records):
        started = time.monotonic()
        features, timing = model.features(row["stem"], row["sequence"])
        i, j = eligible_pairs(dict(enumerate(range(len(row["sequence"])))))
        rng = np.random.default_rng(387 + index)
        chosen = rng.choice(len(i), size=4096, replace=len(i) < 4096)
        i, j = i[chosen], j[chosen]
        truth = {(int(a), int(b)) for a, b, degree in row["contacts"] if degree > 0.001}
        labels = np.array([(int(a), int(b)) in truth for a, b in zip(i, j)], dtype=np.uint8)
        with np.load(SCRATCH / "features" / f"{row['stem']}.npz") as original:
            np.testing.assert_array_equal(labels, original["y"])
            np.testing.assert_array_equal(i, original["i"])
            np.testing.assert_array_equal(j, original["j"])
        sampled = features[:, torch.as_tensor(i, device="cuda"), torch.as_tensor(j, device="cuda")].T.half().cpu().numpy()
        path = FEATURES / f"{row['stem']}.npz"
        np.savez(path, x=sampled, y=labels, i=i, j=j)
        timing["total_seconds"] = timing["model_load_seconds"] + time.monotonic() - started
        write_json(path.with_suffix(".json"), timing)
        del features, sampled
        print(f"{index + 1}/320 {row['stem']} {timing['elapsed_seconds']:.2f}s", flush=True)
    pd.DataFrame([json.loads((FEATURES / f"{r['stem']}.json").read_text()) for r in records]).to_csv(
        DATA / "esmc_training_feature_timings.csv", index=False)


def load_split(records: list[dict], split: str) -> tuple[np.ndarray, np.ndarray]:
    """Read cached sampled features for one fixed split."""
    xs, ys = [], []
    for row in records:
        if row["split"] != split:
            continue
        with np.load(FEATURES / f"{row['stem']}.npz") as data:
            xs.append(data["x"])
            ys.append(data["y"])
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def train() -> None:
    """Fit only the contact head and select its checkpoint on independent validation BCE."""
    torch.set_num_threads(8)
    torch.manual_seed(387)
    torch.cuda.manual_seed_all(387)
    records = json.loads((SCRATCH / "inputs/train.json").read_text())
    protocol = json.loads((DATA / "esmc_protocol.json").read_text())
    train_x, train_y = load_split(records, "train")
    val_x, val_y = load_split(records, "validation")
    mean = train_x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train_x.std(axis=0, dtype=np.float64).astype(np.float32).clip(1e-6)
    prevalence = float(train_y.mean())
    channels = train_x.shape[1]
    x, y = torch.from_numpy((train_x - mean) / scale).cuda(), torch.from_numpy(train_y).cuda()
    vx, vy = torch.from_numpy((val_x - mean) / scale).cuda(), torch.from_numpy(val_y).cuda()
    del train_x, val_x, train_y
    head = torch.nn.Linear(channels, 1, device="cuda")
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.constant_(head.bias, float(np.log(prevalence / (1 - prevalence))))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.01)
    run_id = uuid.uuid4().hex[:8]
    run = wandb.init(entity="open-athena", project="MarinFold", id=run_id,
        name=f"exp387-esmc-600m-confind-head-seed387-{run_id}", config=protocol)
    url = f"https://wandb.ai/{run.entity}/{run.project}/runs/{run.id}"
    write_json(DATA / "esmc_wandb_run.json", {"id": run.id, "url": url, "name": run.name})
    subprocess.run(["uv", "run", "--no-project", "python", str(ROOT.parents[1] / "scripts/history.py"),
        "new", "--wandb-url", url, "--wandb-name", run.name, "--experiment", ROOT.name,
        "--kind", "evals", "--short", "Frozen ESM-C 600M contact head trained on native ConFind"], check=True)
    subprocess.run(["uv", "run", "--no-project", "python", str(ROOT.parents[1] / "scripts/history.py"), "update-index"], check=True)
    folder = SCRATCH / "checkpoints" / run.name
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
            np.savez(checkpoint / "head.npz", weight=head.weight.detach().cpu().numpy().reshape(-1),
                     bias=float(head.bias.detach().cpu().item()), mean=mean, scale=scale)
            AutoTokenizer.from_pretrained(BACKBONE, local_files_only=True).save_pretrained(checkpoint)
            shutil.copyfile(BACKBONE / "config.json", checkpoint / "backbone_config.json")
            write_json(checkpoint / "config.json", {"protocol": protocol, "step": step,
                "wandb_url": url, "validation_bce": best, "head_parameters": channels + 1,
                "backbone": json.loads((DATA / "esmc_provenance.json").read_text())})
    torch.cuda.synchronize()
    checkpoint = folder / f"step-{best_step}"
    with np.load(checkpoint / "head.npz") as saved, torch.no_grad():
        scores = (vx @ torch.tensor(saved["weight"], device="cuda") + float(saved["bias"])).sigmoid().cpu().numpy()
    result = {"wandb_url": url, "wandb_run_name": run.name, "best_step": best_step,
              "validation_bce": best, "validation_ap": float(average_precision_score(val_y, scores)),
              "validation_auc": float(roc_auc_score(val_y, scores)),
              "elapsed_seconds": logs[-1]["elapsed_seconds"], "head_parameters": channels + 1,
              "checkpoint": str(checkpoint.relative_to(ROOT)), "train_pairs": len(y), "validation_pairs": len(vy)}
    pd.DataFrame(logs).to_csv(DATA / "esmc_training_curve.csv", index=False)
    write_json(DATA / "esmc_training_result.json", result)
    run.summary.update(result)
    run.finish()
    print(json.dumps(result), flush=True)


def predict() -> None:
    """Apply the independently selected head to the frozen Figure 3 cohort."""
    training = json.loads((DATA / "esmc_training_result.json").read_text())
    checkpoint = ROOT / training["checkpoint"]
    config = json.loads((checkpoint / "config.json").read_text())
    if config["protocol"] != json.loads((DATA / "esmc_protocol.json").read_text()):
        raise ValueError("Evaluation protocol differs from the selected checkpoint")
    with np.load(checkpoint / "head.npz") as saved:
        weight = torch.tensor(saved["weight"] / saved["scale"], device="cuda")
        bias = float(saved["bias"] - (saved["weight"] * saved["mean"] / saved["scale"]).sum())
    records = json.loads((SCRATCH / "inputs/eval.json").read_text())
    reference = pd.read_csv(DATA / "figure3_baseline_per_protein.csv").query("method == 'marinfold'").set_index("stem")
    model = FrozenESMC()
    if model.provenance()["files_sha256"] != config["backbone"]["files_sha256"]:
        raise ValueError("ESM-C backbone or tokenizer changed after training")
    destination = SCRATCH / "esmc_predictions"
    destination.mkdir(exist_ok=True)
    rows, timings, ranked, hashes, conditioning = [], [], [], {}, {}
    for index, row in enumerate(records):
        started = time.monotonic()
        stem, sequence = row["stem"], row["sequence"]
        features, timing = model.features(stem, sequence)
        projection_started = time.monotonic()
        scores = (torch.einsum("hij,h->ij", features, weight) + bias).sigmoid().cpu().numpy()
        timing["elapsed_seconds"] += time.monotonic() - projection_started
        mapping = {int(i): int(j) for i, j in row["mapping"].items()}
        truth = {(int(i), int(j)) for i, j, degree in row["truth"] if degree > 0.001 and j - i >= 6}
        count = len(sequence) // 2
        correct, candidates, pairs = score_head(scores, list(mapping), truth, count)
        if candidates != reference.loc[stem, "n_candidate"] or len(truth) != reference.loc[stem, "n_true"]:
            raise ValueError(f"Figure 3 candidate/truth mismatch: {stem}")
        hel_pairs = top_pairs(scores, mapping, count)
        conditioning[stem] = {"esmc_confind": {"prompt_pairs": hel_pairs,
            "helico_pairs": [[mapping[i], mapping[j]] for i, j in hel_pairs],
            "scores": [float(scores[i, j]) for i, j in hel_pairs],
            "precision": sum(tuple(pair) in truth for pair in hel_pairs) / count}}
        path = destination / f"{stem}.npz"
        np.savez_compressed(path, confind=scores)
        hashes[stem] = digest(path)
        timing["mode"] = "esmc_confind_prediction"
        timing["total_seconds"] = timing["model_load_seconds"] + time.monotonic() - started
        timings.append(timing)
        write_json(destination / f"{stem}.json", timing)
        rows.append({"stem": stem, "method": "esmc_confind", "value": correct / count,
            "L": len(sequence), "n_top": count, "n_correct": correct,
            "n_candidate": candidates, "n_true": len(truth)})
        ranked.extend({"stem": stem, "rank": rank + 1, "i": i, "j": j,
            "score": float(scores[i, j]), "true_contact": (i, j) in truth}
            for rank, (i, j) in enumerate(pairs))
        del features
        print(f"{index + 1}/305 {stem} {timing['elapsed_seconds']:.2f}s", flush=True)
    pd.DataFrame(rows).to_csv(DATA / "esmc_figure3_per_protein.csv", index=False)
    pd.DataFrame(timings).to_csv(DATA / "esmc_contact_timings.csv", index=False)
    pd.DataFrame(ranked).to_csv(destination / "ranked_pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    write_json(DATA / "esmc_prediction_hashes.json", hashes)
    write_json(destination / "rankings.json", conditioning)


def main() -> None:
    """Run one explicit stage; training must finish before benchmark prediction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "train", "predict"])
    args = parser.parse_args()
    {"extract": extract, "train": train, "predict": predict}[args.stage]()


if __name__ == "__main__":
    main()
