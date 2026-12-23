"""Run direct native-packing and CB8 contact prediction on the frozen Coatl cohort."""

import argparse
import fcntl
import platform
import socket
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import torch
from coatl_inference import (
    Engine,
    SamplingConfig,
    load_model,
    load_tokenizer,
    render_prompt,
)
from coatl_inference.reasoning import ReasoningCap
from coatl_inference.tokenizer import StreamParser

from coatl_contacts import make_contact_request, parse_contacts
from protocol import ROOT, digest, read_json, write_json


def main() -> None:
    """Freeze 110 requests, then run each once without coordinates or reference access."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-sequences", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=1024)
    args = parser.parse_args()
    base = read_json(ROOT / "data/coatl_protocol.json")
    targets = {t["stem"]: t for t in read_json(ROOT / "data/targets.json")}
    # All pilot jobs first, then both definitions on the expansion. Ordering
    # depends on membership/length only and is frozen before contact generation.
    ordered = sorted([targets[s] for s in base["target_stems"]],
                     key=lambda t: (t["stem"] not in base["pilot_stems"], t["L"], t["stem"]))
    jobs = [(t, definition) for t in ordered for definition in ("cb8", "native")]
    protocol = {"model": base["model"], "revision": base["revision"],
                "target_stems": base["target_stems"], "pilot_stems": base["pilot_stems"],
                "job_order": [[t["stem"], d] for t, d in jobs],
                "request_sha256": {f"{t['stem']}/{d}": digest(make_contact_request(t["input_seq"], d)) for t, d in jobs},
                "primary_metric": "precision at floor(L/2), sequence separation >=6; separate cb8/native truth",
                "reasoning": "Native analysis channel; author ReasoningCap at 4096 tokens forces final channel if needed",
                "output_cap": "16*L+1024 final tokens; reasoning budget separate",
                "output_format": "JSON contacts + recognition, optional Markdown fence; no contact/JSON grammar",
                "sampling": "temperature 0.6, top_k 50, top_p 1, seed 42, one sample per definition/target",
                "no_tools": True, "no_lookup": True, "no_coordinates_given": True,
                "failure_policy": "Malformed/truncated outputs zero; no quality retries; invalid pairs removed within first L/2 entries",
                "secondary_metric": "returned-only precision with unfilled slots zero, to expose canonical zero-score tie credit"}
    frozen = ROOT / "data/coatl_direct_protocol.json"
    if frozen.exists() and read_json(frozen) != protocol:
        raise ValueError("Frozen direct-contact protocol differs")
    write_json(frozen, protocol)
    if args.prepare_only:
        return
    while args.wait_for_pid is not None and Path(f"/proc/{args.wait_for_pid}").exists():
        time.sleep(10)
    lock = (ROOT / "_scratch/coatl_direct.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    torch.set_num_threads(4)
    started = time.perf_counter()
    directory = ROOT / "_scratch/coatl_source"
    # The author's loader assigns every saved tensor after allocating empty
    # modules. Allocate those temporary tensors in bf16 to avoid a transient
    # fp32 copy. Saved norm/gate tensors are still assigned in float32 by the
    # unchanged loader; restore the global default before inference.
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = load_model(directory, torch.device("cuda"))
    finally:
        torch.set_default_dtype(previous_dtype)
    tokenizer = load_tokenizer(directory, model.config.vocab_size)
    engine = Engine(model, tokenizer, max_sequences=args.max_sequences, max_batch_tokens=512, blocks=args.blocks)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    props = torch.cuda.get_device_properties(0)
    meta = {"model_nickname": "coatl-1", "model_revision": base["revision"], "runner_tag": "local",
            "gpu_name": props.name, "gpu_total_memory_gb": props.total_memory / 1e9,
            "gpu_compute_capability": f"{props.major}.{props.minor}", "hostname": socket.gethostname(),
            "platform": platform.platform(), "torch_version": torch.__version__, "model_load_seconds": load_seconds}
    print(f"Direct-contact model/engine ready in {load_seconds:.2f}s", flush=True)
    pending = [(t, d) for t, d in jobs if not (ROOT / f"artifacts/coatl_direct_{d}" / t["stem"] / "Recension--Coatl-1/result.json").exists()]
    if args.limit is not None:
        pending = pending[:args.limit]
    while pending:
        batch = [pending.pop(0)]
        while (pending and len(batch) < args.max_sequences
               and sum(18*t["L"]+6500 for t, _ in [*batch, pending[0]]) <= min(60000, args.blocks*64-4000)):
            batch.append(pending.pop(0))
        active = {}
        for t, definition in batch:
            path = ROOT / f"artifacts/coatl_direct_{definition}" / t["stem"] / "Recension--Coatl-1"
            request = make_contact_request(t["input_seq"], definition)
            write_json(path / "request.json", request)
            tokens = render_prompt(tokenizer, request["messages"], channel="analysis")
            constraint = ReasoningCap(tokenizer, 4096, opened="analysis")
            settings = SamplingConfig(temperature=.6, top_k=50, top_p=1., seed=42, max_tokens=request["max_output_tokens"])
            torch.cuda.synchronize()
            started = time.perf_counter()
            job = engine.submit(tokens, settings, constraint)
            active[job] = (t, definition, path, request, tokens, constraint, started)
        print("Batch: " + ", ".join(f"{t['stem']}/{d}" for t, d in batch), flush=True)
        with torch.inference_mode():
            while engine.busy:
                engine.step()
                for job in engine.retire():
                    torch.cuda.synchronize()
                    t, definition, path, request, tokens, constraint, started = active.pop(job)
                    elapsed = time.perf_counter() - started
                    (path / "response.txt").write_text(tokenizer.decode(job.generated))
                    write_json(path / "tokens.json", {"prompt": tokens, "generated": job.generated})
                    result = {"status": "valid", "finish_reason": job.finished, "model": base["model"],
                              "request_sha256": digest(request), "n_input_tokens": len(tokens), "n_output_tokens": len(job.generated),
                              "reasoning_tokens": constraint.reasoned, "reasoning_capped": constraint.cut}
                    if job.failure is not None:
                        result.update(status="infrastructure_error", error=str(job.failure))
                    else:
                        try:
                            response_parser = StreamParser(tokenizer, channel="analysis")
                            for token in job.generated:
                                response_parser.feed(token)
                            messages = response_parser.finish()
                            write_json(path / "messages.json", messages)
                            if any(m.get("recipient") for m in messages):
                                raise ValueError("tool_call_output")
                            if job.finished != "stop":
                                raise ValueError("finish_" + job.finished)
                            content = "".join(m["content"] for m in messages if m.get("channel") == "final")
                            pairs, recognition, audit = parse_contacts(content, t["L"])
                            write_json(path / "prediction.json", {"pairs_zero_based": pairs, "recognition": recognition, "audit": audit})
                            result.update(n_valid_pairs=len(pairs), audit=audit)
                        except ValueError as exc:
                            result.update(status="invalid_output", error=str(exc))
                    row = {"stem": t["stem"], "n_residues": t["L"], "n_pairs": (t["L"]-6)*(t["L"]-5)//2,
                           "mode": "direct_" + definition, "elapsed_seconds": elapsed, **meta,
                           "request_total_seconds": time.perf_counter()-started,
                           "total_seconds": load_seconds + time.perf_counter()-started,
                           "timestamp_utc": datetime.now(UTC).isoformat(),
                           "n_samples": 1, "seed": 42, "batch_size": len(batch), "status": result["status"],
                           "n_output_tokens": len(job.generated), "reasoning_tokens": constraint.reasoned}
                    write_json(path / "timing.json", row)
                    pd.DataFrame([read_json(p) for p in sorted(ROOT.glob("artifacts/coatl_direct_*/*/*/timing.json"))]).to_csv(
                        ROOT / "data/coatl_direct_timings.csv", index=False)
                    write_json(path / "result.json", result)
                    print(f"{t['stem']}/{definition} {result['status']} {elapsed:.1f}s {len(job.generated)} tokens", flush=True)
                    if job.failure is not None:
                        raise job.failure


if __name__ == "__main__":
    main()
