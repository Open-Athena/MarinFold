"""Independently rerun the official ESM API and the canonical exp89 scorer."""

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import platform
import socket
import time
import urllib.request
from pathlib import Path

import esm
import numpy as np
import pandas as pd
import torch
from esm.modules import apc, symmetrize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
AUDIT = ROOT / "scratch/audit"


def digest(path: Path) -> str:
    """Return the SHA-256 of an input or output file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main() -> None:
    """Reproduce released predictions without importing exp387 inference/scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-source", type=Path, default=AUDIT / "reference/compute_metrics.py")
    parser.add_argument("--ground-truth", type=Path, default=AUDIT / "reference/gt_universe_scored.jsonl")
    args = parser.parse_args()
    AUDIT.mkdir(exist_ok=True)
    destination = AUDIT / "official_scores"
    destination.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location("canonical_metrics", args.metric_source)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    records = json.loads((ROOT / "scratch/inputs/eval.json").read_text())
    source = json.loads((DATA / "input_provenance.json").read_text())
    gt_path = args.ground_truth
    source_gt_path = Path(source["source"]) / "scratch/contacts/inputs/gt_universe_scored.jsonl"
    if digest(gt_path) != source["sources_sha256"][str(source_gt_path)]:
        raise ValueError("Frozen ground truth changed")
    truth = {r["stem"]: r for r in map(json.loads, gt_path.read_text().splitlines())}
    old_precision = pd.read_csv(DATA / "figure3_esm_precision.csv").query("method == 'esm2_released'").set_index("stem")
    torch.set_num_threads(8)
    started = time.monotonic()
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().cuda().requires_grad_(False)
    convert = alphabet.get_batch_converter()
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - started
    props = torch.cuda.get_device_properties(0)
    worker = {"model_load_seconds": load_seconds, "gpu_name": props.name,
        "gpu_total_memory_gb": props.total_memory / 1e9,
        "gpu_compute_capability": f"{props.major}.{props.minor}", "hostname": socket.gethostname(),
        "platform": platform.platform(), "torch_version": str(torch.__version__),
        "model_nickname": "esm2_t33_650M_UR50D", "runner_tag": "local"}
    regression = AUDIT / "fresh_official_contact_regression.pt"
    url = "https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t33_650M_UR50D-contact-regression.pt"
    regression.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    expected = torch.load(regression, map_location="cpu", weights_only=True)["model"]
    for key, value in expected.items():
        torch.testing.assert_close(model.state_dict()[key].cpu(), value, rtol=0, atol=0)
    head_path = ROOT / json.loads((DATA / "training_result.json").read_text())["checkpoint"] / "head.npz"
    head = np.load(head_path)
    audits, timings, scored, refit_checks = [], [], [], []
    for index, record in enumerate(records):
        stem, sequence = record["stem"], record["sequence"]
        target = truth[stem]
        if len(sequence) != target["L"] or set(map(int, record["mapping"])) != set(target["resolved"]):
            raise ValueError(f"Frozen input mismatch: {stem}")
        _, _, tokens = convert([(stem, sequence)])
        if tokens.shape != (1, len(sequence) + 2) or tokens[0, 0] != alphabet.cls_idx or tokens[0, -1] != alphabet.eos_idx:
            raise ValueError(f"Tokenizer length/BOS/EOS mismatch: {stem}")
        tokens = tokens.cuda()
        total_started = time.monotonic()
        torch.cuda.synchronize()
        start = time.monotonic()
        prediction = model.predict_contacts(tokens)[0]
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        official = prediction.cpu().numpy()
        with np.load(ROOT / "scratch/predictions" / f"{stem}.npz") as saved:
            archived = saved["released"]
            refitted = saved["confind"]
        np.testing.assert_allclose(official, archived, atol=1e-6, rtol=1e-5)
        tmat = metrics.true_matrix(len(sequence), target["contacts"])
        pairs = metrics.resolved_pairs(np.asarray(target["resolved"]))
        per_protein = metrics.metric_rows(official, tmat, *pairs, len(sequence), with_precision=True)
        selected = next(r for r in per_protein if r["range"] == "all" and r["cut"] == "L/2")
        if abs(selected["precision"] - old_precision.loc[stem, "value"]) > 1e-12:
            raise ValueError(f"Official API + canonical scorer changed Figure 3 precision: {stem}")
        audits.append({"stem": stem, "length": len(sequence), "max_abs_error": float(np.max(np.abs(official - archived))),
            "official_precision": selected["precision"], "archived_precision": old_precision.loc[stem, "value"],
            "unknown_tokens": int((tokens == alphabet.unk_idx).sum()), "resolved": len(target["resolved"])})
        scored.extend({"stem": stem, **row} for row in per_protein)
        np.savez_compressed(destination / f"{stem}.npz", official=official)
        timings.append({"stem": stem, "n_residues": len(sequence), "n_pairs": len(pairs[0]),
            "mode": "official_predict_contacts_audit", "elapsed_seconds": elapsed,
            "total_seconds": load_seconds + time.monotonic() - total_started,
            "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(), **worker})
        # A deterministic length-spanning subset checks the new head via explicit
        # standardization, independently of the folded-weight evaluation algebra.
        if index % 20 == 0:
            torch.cuda.synchronize()
            start = time.monotonic()
            raw = model(tokens, need_head_weights=True)["attentions"][0, :, :, 1:-1, 1:-1]
            feature = apc(symmetrize(raw.reshape(660, len(sequence), len(sequence))))
            torch.cuda.synchronize()
            feature_seconds = time.monotonic() - start
            rng = np.random.default_rng(9837 + index)
            chosen = rng.choice(len(pairs[0]), min(10000, len(pairs[0])), replace=False)
            i, j = pairs[0][chosen], pairs[1][chosen]
            x = feature[:, torch.as_tensor(i, device="cuda"), torch.as_tensor(j, device="cuda")].T.cpu().numpy().astype(np.float64)
            logits = ((x - head["mean"]) / head["scale"]) @ head["weight"].astype(np.float64) + float(head["bias"])
            direct = 1 / (1 + np.exp(-logits))
            error = float(np.max(np.abs(direct - refitted[i, j])))
            np.testing.assert_allclose(direct, refitted[i, j], atol=1e-5, rtol=1e-4)
            refit_checks.append({"stem": stem, "n_pairs_checked": len(chosen), "max_abs_error": error})
            timings.append({"stem": stem, "n_residues": len(sequence), "n_pairs": len(chosen),
                "mode": "official_attention_refit_audit", "elapsed_seconds": feature_seconds,
                "total_seconds": load_seconds + time.monotonic() - start,
                "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(), **worker})
            del raw, feature
        del prediction, tokens
        if (index + 1) % 25 == 0 or index == len(records) - 1:
            print(f"Verified official API + canonical scoring: {index + 1}/{len(records)}", flush=True)
    pd.DataFrame(audits).to_csv(DATA / "audit_official_api.csv", index=False)
    pd.DataFrame(scored).to_csv(DATA / "audit_official_metrics.csv", index=False)
    pd.DataFrame(timings).to_csv(DATA / "audit_predictor_timings.csv", index=False)
    pd.DataFrame(refit_checks).to_csv(DATA / "audit_refit_algebra.csv", index=False)
    report = {"n_targets": len(audits), "official_precision_mean": float(np.mean([r["official_precision"] for r in audits])),
        "maximum_matrix_abs_error": max(r["max_abs_error"] for r in audits),
        "unknown_token_count": sum(r["unknown_tokens"] for r in audits),
        "fresh_regression_url": url, "fresh_regression_sha256": digest(regression),
        "fresh_regression_equals_loaded_head": True, "canonical_metric_source": str(args.metric_source),
        "canonical_metric_source_sha256": digest(args.metric_source), "ground_truth_sha256": digest(gt_path),
        "refit_proteins_checked": len(refit_checks), "refit_max_abs_error": max(r["max_abs_error"] for r in refit_checks)}
    (DATA / "audit_official_api.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
