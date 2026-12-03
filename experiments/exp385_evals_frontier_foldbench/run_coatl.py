"""Run the pinned native Coatl engine on the existing 55 matched proteins.

Use the released engine on PYTHONPATH and ``uv run --extra coatl python run_coatl.py``.
Inference sees sequences only; reference geometry is read only by a separate scorer.
"""

import argparse
import hashlib
import platform
import socket
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from coatl_inference import (
    Engine,
    SamplingConfig,
    load_model,
    load_tokenizer,
    render_prompt,
)
from coatl_inference.structures import StructureVocabulary
from coatl_inference.tokenizer import RETURN, SYSTEM_MESSAGE

from coatl_geometry import CHI_COUNTS, decode_structure
from protocol import ROOT, digest, read_json, write_json

REVISION = "f479fd5eee0bde941bcf6ba5b76d3cc308556dd4"
MODEL = "Recension/Coatl-1"


def request_for(sequence: str) -> dict:
    """Use native chat with no reasoning, the released structure grammar and default sampling."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_MESSAGE + "\nPredict from the supplied sequence alone. "
             "Do not use tools, code execution, internet access, databases, templates, or external prediction services."},
            {"role": "user", "content": "Predict the structure of this protein in your native internal-coordinate format. "
             "Return one residue per line in sequence order, including all positions.\n" + sequence},
        ],
        "reasoning_effort": "none", "tools": [], "tool_choice": "none",
        "structure": sequence, "temperature": 0.6, "top_k": 50, "top_p": 1.0,
        "seed": 42, "max_tokens": 40 * len(sequence) + 32, "n_samples": 1,
    }


def main() -> None:
    """Freeze provenance before predictions and save each raw completion and timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "_scratch/coatl_source")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    attempts = pd.read_csv(ROOT / "data/attempts.csv")
    paired = attempts[attempts.stage.isin(["cb8", "cb8_round2"])].groupby("stem").model.nunique()
    stems = set(paired[paired == 2].index)
    targets = sorted([t for t in read_json(ROOT / "data/targets.json") if t["stem"] in stems],
                     key=lambda t: (t["stage"] != "pilot", t["L"], t["stem"]))
    if len(targets) != 55:
        raise ValueError(f"Matched cohort changed: {len(targets)}")
    files = sorted(p for p in args.model_dir.rglob("*") if p.is_file()
                   and ".cache" not in p.parts and "__pycache__" not in p.parts)
    hashes = {}
    for p in files:
        with p.open("rb") as handle:
            hashes[str(p.relative_to(args.model_dir))] = hashlib.file_digest(handle, "sha256").hexdigest()
    protocol = {
        "model": MODEL, "revision": REVISION, "model_files_sha256": hashes,
        "target_stems": [t["stem"] for t in targets],
        "pilot_stems": [t["stem"] for t in targets if t["stage"] == "pilot"],
        "request_sha256": {t["stem"]: digest(request_for(t["input_seq"])) for t in targets},
        "sampling": {k: v for k, v in request_for("A").items() if k not in {"messages", "structure", "max_tokens"}},
        "token_ceiling": "40*L+32; native grammar; no reasoning tokens",
        "output": "6 backbone torsions/angles followed by residue-specific chi angles; 10-degree bins",
        "reconstruction": "Fixed N-CA/CA-C/C-N lengths 1.458/1.525/1.329 A; pseudo-CB from predicted backbone; no refinement",
        "contact_ranking": "inverse reconstructed CB distance, glycine CA; actual observed CB/gly-CA reference unchanged",
        "failure_policy": "Malformed/incomplete predictions zero bounded accuracy; infrastructure errors stop and are logged",
        "tools_available": False, "network_during_inference": False, "reference_access_during_inference": False,
        "selection": "All 55 existing paired CB8 targets; original eight provide the matched 3D pilot",
    }
    frozen = ROOT / "data/coatl_protocol.json"
    if frozen.exists() and read_json(frozen) != protocol:
        raise ValueError("Frozen Coatl protocol differs")
    write_json(frozen, protocol)
    unknown_targets = [t for t in targets if set(t["input_seq"]) - CHI_COUNTS.keys()]
    amendment = {
        "reason": "Released constraint rejects X; discovered during request setup before generation for this target",
        "targets": [t["stem"] for t in unknown_targets],
        "policy": "Native final-channel chat without structure constraint; same sequence/prompt/sampling; no residue substitution",
        "no_prediction_retries": True,
        "request_sha256": {t["stem"]: digest({**request_for(t["input_seq"]), "structure": None}) for t in unknown_targets},
    }
    amendment_path = ROOT / "data/coatl_protocol_amendment.json"
    if amendment_path.exists() and read_json(amendment_path) != amendment:
        raise ValueError("Frozen Coatl input-support amendment differs")
    write_json(amendment_path, amendment)
    torch.set_num_threads(4)
    started = time.perf_counter()
    model = load_model(args.model_dir, torch.device("cuda"))
    tokenizer = load_tokenizer(args.model_dir, model.config.vocab_size)
    engine = Engine(model, tokenizer, max_sequences=4, max_batch_tokens=512, blocks=512)
    vocabulary = StructureVocabulary(tokenizer)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    props = torch.cuda.get_device_properties(0)
    meta = {"model_nickname": "coatl-1", "model_revision": REVISION, "runner_tag": "local",
            "gpu_name": props.name, "gpu_total_memory_gb": props.total_memory / 1e9,
            "gpu_compute_capability": f"{props.major}.{props.minor}", "hostname": socket.gethostname(),
            "platform": platform.platform(), "torch_version": torch.__version__, "model_load_seconds": load_seconds}
    print(f"Model and engine ready in {load_seconds:.2f}s", flush=True)
    pending = [t for t in targets if not (ROOT / "artifacts/coatl" / t["stem"] / "Recension--Coatl-1/result.json").exists()]
    if args.limit is not None:
        pending = pending[:args.limit]
    while pending:
        batch = [pending.pop(0)]
        while pending and len(batch) < 4 and sum(t["L"] for t in batch) + pending[0]["L"] <= 900:
            batch.append(pending.pop(0))
        active = {}
        for t in batch:
            directory = ROOT / "artifacts/coatl" / t["stem"] / "Recension--Coatl-1"
            request = request_for(t["input_seq"])
            if set(t["input_seq"]) - CHI_COUNTS.keys():
                request["structure"] = None
            write_json(directory / "request.json", request)
            tokens = render_prompt(tokenizer, request["messages"], channel="final")
            constraint = (vocabulary.new_state(t["input_seq"], closing=[tokenizer.encode_special(RETURN)])
                          if request["structure"] is not None else None)
            settings = SamplingConfig(temperature=0.6, top_k=50, top_p=1.0, seed=42, max_tokens=request["max_tokens"])
            torch.cuda.synchronize()
            started = time.perf_counter()
            job = engine.submit(tokens, settings, constraint)
            active[job] = (t, directory, request, tokens, constraint, started)
        print("Batch: " + ", ".join(t["stem"] for t in batch), flush=True)
        with torch.inference_mode():
            while engine.busy:
                engine.step()
                for job in engine.retire():
                    torch.cuda.synchronize()
                    t, directory, request, tokens, constraint, started = active.pop(job)
                    elapsed = time.perf_counter() - started
                    (directory / "response.txt").write_text(tokenizer.decode(job.generated))
                    write_json(directory / "tokens.json", {"prompt": tokens, "generated": job.generated})
                    result = {"status": "valid", "finish_reason": job.finished, "model": MODEL,
                              "request_sha256": digest(request), "n_input_tokens": len(tokens), "n_output_tokens": len(job.generated)}
                    if job.failure is not None:
                        result.update(status="infrastructure_error", error=str(job.failure))
                    else:
                        try:
                            if constraint is None:
                                if job.finished != "stop":
                                    raise ValueError("Unconstrained output did not finish")
                                structure = tokenizer.decode(job.generated[:-1])
                            else:
                                structure = constraint.structure()
                            (directory / "structure.txt").write_text(structure + "\n")
                            coords = decode_structure(structure, t["input_seq"])
                            np.savez_compressed(directory / "coordinates.npz", **coords)
                            write_json(directory / "prediction.json", {"ca_coordinates": coords["ca"].tolist()})
                        except ValueError as exc:
                            result.update(status="invalid_output", error=str(exc))
                    row = {"stem": t["stem"], "n_residues": t["L"], "n_pairs": (t["L"]-6)*(t["L"]-5)//2,
                           "mode": "native_constrained_structure" if constraint is not None else "native_unconstrained_unknown",
                           "elapsed_seconds": elapsed, **meta,
                           "request_total_seconds": time.perf_counter() - started,
                           "total_seconds": load_seconds + time.perf_counter() - started,
                           "timestamp_utc": datetime.now(UTC).isoformat(),
                           "n_samples": 1, "seed": 42, "status": result["status"], "n_output_tokens": len(job.generated),
                           "batch_size": len(batch)}
                    write_json(directory / "timing.json", row)
                    timings = [read_json(p) for p in sorted((ROOT / "artifacts/coatl").glob("*/*/timing.json"))]
                    pd.DataFrame(timings).to_csv(ROOT / "data/coatl_timings.csv", index=False)
                    write_json(directory / "result.json", result)
                    print(f"{t['stem']} L={t['L']} {result['status']} {elapsed:.1f}s {len(job.generated)} tokens", flush=True)
                    if job.failure is not None:
                        raise job.failure


if __name__ == "__main__":
    main()
