"""Run both fixed L/2 contact maps with Figure 5's pinned Helico protocol."""

import csv
import dataclasses
import datetime as dt
import hashlib
import io
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import modal
import numpy as np

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "scratch/inputs" if modal.is_local() else Path("/root/inputs")
HELICO = Path(os.environ.get("HELICO_REPO", "/home/bizon/git/helico")) if modal.is_local() else Path("/root/helico")
HELICO_SHA = "b10385d736673c81b10e70d1099962af6f2573c0"
CHECKPOINT = "/ckpts/contacts-msafree-01/contacts-msafree-01-step-6000.pt"
CHECKPOINT_SHA = "779d540e5bb45cd26bb970188da2f1937ed3079942923a1356c29d06f20fe644"
ARMS = ("esm2_released", "esm2_confind")
TAG = "exp387-esm2-650m-native-confind-v1"


def digest(path: Path) -> str:
    """Hash an input or checkpoint without loading it all into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source() -> None:
    """Require the exact source used in the archived Figure 5 experiment."""
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HELICO, text=True).strip()
    if actual != HELICO_SHA:
        raise ValueError(f"Helico revision {actual} != {HELICO_SHA}")
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "pyproject.toml"], cwd=HELICO):
        raise ValueError("Helico source has local modifications")


def estimate() -> dict:
    """Estimate the complete paired run from exp325's measured inference times."""
    gpu_hours = 2 * 4905.7 / 3600 * 1.7 + 8 * 0.1
    estimate_usd = gpu_hours * 3.95 * 1.75 * 1.1
    value = {"n_targets": 305, "maps": 610, "samples": 1830, "estimated_h100_hours": gpu_hours,
                 "estimated_usd": estimate_usd, "basis": "exp325 measured 4905.7 H100-seconds per 305 L/2 maps; 1.7x margin, startup, us-east premium, CPU allowance"}
    print(json.dumps(value, indent=2), flush=True)
    if estimate_usd >= 100:
        raise ValueError("Full run exceeds the $100 estimated-cost gate")
    return value


IMAGE = (modal.Image.debian_slim(python_version="3.11")
    .apt_install("wget", "curl")
    .pip_install("torch==2.13.0", "cuequivariance-torch>=0.8,<0.9",
        "cuequivariance-ops-torch-cu12>=0.8,<0.9", "biopython>=1.80", "numpy>=2.0",
        "scipy", "pyyaml>=6.0", "huggingface_hub>=0.20", "requests", "tqdm",
        "pyconfind==0.6.0", "tmtools", "pandas")
    .add_local_dir(str(INPUTS), remote_path="/root/inputs")
    .add_local_dir(str(HELICO / "src"), remote_path="/root/helico/src")
    .add_local_file(str(HELICO / "pyproject.toml"), remote_path="/root/helico/pyproject.toml"))
app = modal.App("marinfold-exp387-esm-contact-heads", image=IMAGE)
checkpoints = modal.Volume.from_name("helico-checkpoints", create_if_missing=False)
ccd_cache = modal.Volume.from_name("helico-bench-data", create_if_missing=False)
results = modal.Volume.from_name("marinfold-exp387-results", create_if_missing=True)


@app.cls(gpu="H100", timeout=7200, max_containers=8, region="us-east",
         volumes={"/ckpts": checkpoints, "/cache/helico-data": ccd_cache, "/results": results},
         secrets=[modal.Secret.from_name("helico-hf-modal")])
class Predictor:
    """Reuse one frozen Helico model across paired contact conditions."""

    @modal.enter()
    def setup(self) -> None:
        os.environ["HELICO_DATA_DIR"] = "/cache/helico-data"
        sys.path.insert(0, "/root/helico/src")
        # These dependencies are installed in the remote prediction image.
        import torch
        from helico.data import parse_ccd
        from helico.model import Helico, HelicoConfig
        from helico.train import TrainConfig

        started = time.monotonic()
        if digest(Path(CHECKPOINT)) != CHECKPOINT_SHA:
            raise ValueError("Helico checkpoint checksum differs from Figure 5")
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        if saved.get("step") != 6000:
            raise ValueError("Unexpected checkpoint step")
        keys = {field.name for field in dataclasses.fields(HelicoConfig)}
        unknown = set(saved["config"]) - keys - {field.name for field in dataclasses.fields(TrainConfig)}
        if unknown:
            raise ValueError(f"Unknown checkpoint settings: {unknown}")
        config = HelicoConfig(**{k:v for k,v in saved["config"].items() if k in keys})
        if not config.use_contacts or config.use_msa:
            raise ValueError("Expected contact-conditioned MSA-free checkpoint")
        self.model = Helico(config).cuda().to(torch.bfloat16).eval()
        self.model.load_state_dict(saved["model_state_dict"])
        self.ccd = parse_ccd()
        self.rankings = json.loads((INPUTS / "rankings.json").read_text())
        props = torch.cuda.get_device_properties(0)
        self.worker = {"model_load_seconds": time.monotonic() - started, "gpu_name": props.name,
            "gpu_total_memory_gb": props.total_memory / 1e9, "gpu_compute_capability": f"{props.major}.{props.minor}",
            "hostname": socket.gethostname(), "platform": platform.platform(), "torch_version": str(torch.__version__)}

    @modal.method()
    def predict(self, target: dict) -> dict:
        import torch
        from helico.bench import (
            match_atoms,
            score_monomer,
            single_sequence_msa,
            structure_to_chains,
        )
        from helico.data import parse_mmcif, tokenize_sequences
        from helico.inference import contacts_from_pairs
        from helico.train import run_inference

        stem = target["stem"]
        gt = parse_mmcif(INPUTS / "gt" / f"{stem}.cif.gz", max_resolution=float("inf"))
        if gt is None:
            raise ValueError(f"Cannot parse {stem}")
        chains = structure_to_chains(gt)
        proteins = [c for c in chains if c["type"] == "protein"]
        if len(proteins) != 1 or proteins[0]["sequence"] != target["input_seq"]:
            raise ValueError(f"{stem}: frozen Helico sequence mismatch")
        tokenized = tokenize_sequences(chains, self.ccd)
        chain = proteins[0]["id"]
        length = int(target["L_exp245"])
        output = {"stem": stem, "arms": {}}
        durable = Path("/results") / TAG / stem
        durable.mkdir(parents=True, exist_ok=True)
        for arm in ARMS:
            pairs = self.rankings[stem][arm]["helico_pairs"]
            if len(pairs) != length // 2 or len({tuple(p) for p in pairs}) != length // 2:
                raise ValueError(f"{stem}/{arm}: incorrect contact budget")
            state = contacts_from_pairs([(chain,i,chain,j) for i,j in pairs], tokenized=tokenized, strict=False).numpy()
            if int(np.triu(state == 2, 1).sum()) != length // 2 or np.any(state == 1):
                raise ValueError(f"{stem}/{arm}: final Helico conditioning differs from requested budget")
            state_hash = hashlib.sha256(state.tobytes()).hexdigest()
            result_path = durable / f"{arm}.json"
            raw_path = result_path.with_suffix(".npz")
            if result_path.exists():
                saved = json.loads(result_path.read_text())
                if saved["state_sha256"] != state_hash:
                    raise ValueError(f"{stem}/{arm}: resume map changed")
                output["arms"][arm] = {**saved, "raw": raw_path.read_bytes()}
                continue
            features = tokenized.to_features()
            features["contact_state"] = torch.from_numpy(state)
            batch = {k:v.unsqueeze(0) if isinstance(v,torch.Tensor) else v for k,v in features.items()}
            for key in ("n_tokens", "n_atoms"):
                if not isinstance(batch[key], torch.Tensor):
                    batch[key] = torch.tensor([batch[key]])
            batch["token_mask"] = torch.ones(1, tokenized.n_tokens, dtype=torch.bool)
            batch["atom_mask"] = torch.ones(1, features["n_atoms"], dtype=torch.bool)
            batch.update(single_sequence_msa(batch["restype"]))
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            torch.cuda.synchronize()
            started = time.monotonic()
            prediction = run_inference(self.model, batch, n_samples=3, device="cuda", dtype=torch.bfloat16, n_cycles=6)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - started
            ranks = prediction["all_ranking_score"][0].cpu().float().tolist()
            samples = []
            for sample in range(3):
                coords = prediction["all_coords"][0,sample].cpu().float().numpy()
                matched = match_atoms(tokenized, coords, gt)
                if not len(matched.pred_coords):
                    raise ValueError(f"{stem}: no matched atoms")
                samples.append(dict(stem=stem, eval_set=target["eval_set"], arm=arm,
                    sample_idx=sample, ranking_score=ranks[sample],
                    ptm=float(prediction["all_ptm"][0,sample].cpu()), n_contacts=length//2,
                    n_matched_atoms=len(matched.pred_coords), **score_monomer(matched)))
            buffer = io.BytesIO()
            np.savez_compressed(buffer, coords=prediction["all_coords"][0].cpu().float().numpy(), contact_state=state)
            raw_path.write_bytes(buffer.getvalue())
            timing = dict(stem=stem, n_residues=int(target["L_helico"]),
                n_pairs=tokenized.n_tokens*(tokenized.n_tokens-1)//2, n_contacts=length//2,
                mode=arm, elapsed_seconds=elapsed, total_seconds=self.worker["model_load_seconds"]+time.monotonic()-started,
                model_nickname="helico-contacts-msafree-01-step-6000", runner_tag="modal", n_samples=3,
                n_cycles=6, seed=42, timestamp_utc=dt.datetime.now(dt.UTC).isoformat(), **self.worker)
            saved = {"samples": samples, "timing": timing, "state_sha256": state_hash}
            result_path.write_text(json.dumps(saved))
            results.commit()
            output["arms"][arm] = {**saved, "raw": buffer.getvalue()}
            print(f"{stem} {arm}: {elapsed:.1f}s", flush=True)
        return output


@app.local_entrypoint()
def run(limit: int = 0) -> None:
    """Run resumably and fail if any expected protein/condition is absent."""
    verify_source()
    estimate()
    targets = json.loads((INPUTS / "eval.json").read_text())
    if len(targets) != 305:
        raise ValueError("Expected the frozen 305-protein cohort")
    if limit:
        targets = targets[:limit]
    output = ROOT / "scratch/helico_results"
    output.mkdir(exist_ok=True)
    previous_manifest = ROOT / "data/helico_run.json"
    if any(output.glob("*.json")):
        prior = json.loads(previous_manifest.read_text())
        if (prior["rankings_sha256"] != digest(INPUTS/"rankings.json")
            or prior["helico_source_sha"] != HELICO_SHA or prior["checkpoint_sha256"] != CHECKPOINT_SHA):
            raise ValueError("Existing Helico predictions belong to different inputs or model")
    previous_manifest.write_text(json.dumps({"tag": TAG, "helico_source_sha": HELICO_SHA,
        "checkpoint_sha256": CHECKPOINT_SHA, "rankings_sha256": digest(INPUTS/"rankings.json"),
        "n_targets": len(targets), "n_samples": 0, "status": "running"}, indent=2)+"\n")
    pending = [r for r in targets if not (output / f"{r['stem']}.json").exists()]
    failures = []
    for result in Predictor().predict.map(pending, order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            failures.append(repr(result))
            continue
        stem = result["stem"]
        for arm, payload in result["arms"].items():
            (output / f"{stem}-{arm}.npz").write_bytes(payload.pop("raw"))
        (output / f"{stem}.json").write_text(json.dumps(result) + "\n")
        print(f"Saved {stem}", flush=True)
    if failures:
        raise RuntimeError(f"Failures (completed predictions retained): {failures}")
    records = [json.loads((output / f"{r['stem']}.json").read_text()) for r in targets]
    samples = [s for r in records for arm in ARMS for s in r["arms"][arm]["samples"]]
    timings = [r["arms"][arm]["timing"] for r in records for arm in ARMS]
    if len(samples) != len(targets)*6:
        raise ValueError("Incomplete paired sample table")
    for filename, rows in (("helico_samples.csv",samples),("helico_timings.csv",timings)):
        path = output / filename if limit else ROOT / "data" / filename
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    manifest = {"tag": TAG, "helico_source_sha": HELICO_SHA, "checkpoint": CHECKPOINT,
        "checkpoint_sha256": CHECKPOINT_SHA, "n_targets": len(targets), "n_samples": len(samples),
        "seed_per_map": 42, "recycles": 6, "samples_per_map": 3, "selection": "highest ranking_score",
        "rankings_sha256": digest(INPUTS/"rankings.json"), "msa": False}
    (ROOT / "data/helico_run.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Complete: {len(samples)} structures", flush=True)


if __name__ == "__main__":
    verify_source()
    budget = estimate()
    (ROOT / "data/helico_cost_estimate.json").write_text(json.dumps(budget, indent=2)+"\n")
    if os.environ.get("HELICO_DRY_RUN") == "1":
        sys.exit(0)
    subprocess.run(["modal", "run", str(__file__)], check=True)
