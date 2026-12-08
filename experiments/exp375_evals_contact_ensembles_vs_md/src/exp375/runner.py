# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Resumable rollout runner.  Writes raw_samples/T{temp:.2f}/{protein_id}/batch_{k:05d}.{npz,json}.

Batch k holds global sample indices [k*B, min((k+1)*B, N)).  batch_seed = sha256(base_seed|protein|k).
A batch is valid iff: npz + sidecar exist, sidecar["sha256"] == sha256(npz), sidecar config_hash
matches the current config, and its sample_index range equals the expected one.  Otherwise it is
(re)generated.  Errors are logged to logs/runner_errors.log and the run continues.
"""
import argparse, hashlib, io, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import yaml
import pandas as pd
from exp375.inference import RolloutEngine, Sampling

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(path.parent, os.O_RDONLY); os.fsync(fd); os.close(fd)
    except OSError:
        pass


def atomic_write_json(path: Path, obj):
    atomic_write_bytes(path, (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode())


def config_hash(cfg: dict, protein_id: str, sequence: str) -> str:
    """Hash of everything that determines the samples EXCEPT n_samples."""
    keys = ["model_revision", "dtype", "device", "temperature", "top_p", "top_k",
            "repetition_penalty", "min_seq_separation", "batch_size", "base_seed"]
    d = {k: cfg.get(k) for k in keys}
    d["protein_id"] = protein_id
    d["sequence_sha256"] = hashlib.sha256(sequence.encode()).hexdigest()
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def batch_seed(base_seed: int, protein_id: str, k: int) -> int:
    h = hashlib.sha256(f"{base_seed}|{protein_id}|{k}".encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def protein_dir(out_root: Path, temperature: float, protein_id: str) -> Path:
    return Path(out_root) / f"T{temperature:.2f}" / protein_id


def expected_range(k, B, N):
    return k * B, min((k + 1) * B, N)


def batch_valid(d: Path, k, B, N, chash, steps=False) -> bool:
    npz, js = d / f"batch_{k:05d}.npz", d / f"batch_{k:05d}.json"
    try:
        if not (npz.is_file() and js.is_file()):
            return False
        side = json.loads(js.read_text())
        if side.get("sha256") != sha256_file(npz) or side.get("config_hash") != chash:
            return False
        lo, hi = expected_range(k, B, N)
        if (side.get("sample_start"), side.get("sample_stop")) != (lo, hi):
            return False
        with np.load(npz) as z:
            if not np.array_equal(z["sample_index"], np.arange(lo, hi)):
                return False
            if z["offsets"][-1] != len(z["contacts"]):
                return False
            if steps:
                if "tok_offsets" not in z.files or "st_offsets" not in z.files:
                    return False
                if z["tok_offsets"][-1] != len(z["tok_id"]) or z["st_offsets"][-1] != len(z["st_kind"]):
                    return False
        return True
    except Exception:  # any unreadable or malformed batch counts as invalid, and the runner regenerates it
        return False


def write_batch(d: Path, k, res, cfg, chash, bseed, protein_id, extra_side):
    n = len(res.sample_index)
    buf = io.BytesIO()
    extra_arrays = dict(res.steps) if getattr(res, "steps", None) else {}
    np.savez_compressed(
        buf, **extra_arrays, offsets=res.offsets, contacts=res.contacts.astype(np.int32),
        sample_index=res.sample_index, seed=np.full(n, bseed, np.int64),
        n_generated_tokens=res.n_generated_tokens, finished=res.finished,
        n_statements=res.n_statements, n_dropped_near=res.n_dropped_near,
        n_dropped_invalid=res.n_dropped_invalid, n_duplicates=res.n_duplicates)
    npz = d / f"batch_{k:05d}.npz"
    atomic_write_bytes(npz, buf.getvalue())
    side = dict(protein_id=protein_id, batch=k, sample_start=int(res.sample_index[0]),
                sample_stop=int(res.sample_index[-1]) + 1, n=n, config_hash=chash,
                batch_seed=bseed, seed_note="torch.manual_seed(batch_seed) before generate(); one RNG "
                "stream per batch; doc ring-offset seed = sha1(doc_entry_id)",
                doc_entry_ids=res.doc_entry_ids, timings=res.timings,
                temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"],
                model_revision=cfg["model_revision"], dtype=cfg["dtype"], device=cfg["device"],
                written_unix=time.time(), sha256=sha256_file(npz), **extra_side)
    atomic_write_json(d / f"batch_{k:05d}.json", side)


def log_error(logs: Path, msg: str):
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "runner_errors.log", "a") as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n"); f.flush(); os.fsync(f.fileno())


def update_manifest(out_root: Path, temperature, protein_id, N, B, chash, steps=False):
    d = protein_dir(out_root, temperature, protein_id)
    done = 0; nb = 0
    for k in range((N + B - 1) // B):
        if batch_valid(d, k, B, N, chash, steps):
            lo, hi = expected_range(k, B, N); done += hi - lo; nb += 1
    mp = Path(out_root) / "manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {}
    man.setdefault(f"T{temperature:.2f}", {})[protein_id] = dict(
        completed=done, target=N, valid_batches=nb, batch_size=B, config_hash=chash,
        updated=time.strftime("%F %T"))
    atomic_write_json(mp, man)
    return done


def run_protein(protein_id, sequence, n_samples, cfg, generate_fn, out_root, logs=ROOT / "logs",
                extra_side=None, verbose=True) -> dict:
    """generate_fn(protein_id, sequence, sample_indices, base_seed, batch_seed) -> BatchResult"""
    B, N = cfg["batch_size"], n_samples
    chash = config_hash(cfg, protein_id, sequence)
    d = protein_dir(out_root, cfg["temperature"], protein_id)
    steps = bool(cfg.get("record_steps"))
    stats = dict(generated=0, skipped=0, failed=[])
    for k in range((N + B - 1) // B):
        if batch_valid(d, k, B, N, chash, steps):
            stats["skipped"] += 1; continue
        lo, hi = expected_range(k, B, N)
        bs = batch_seed(cfg["base_seed"], protein_id, k)
        t0 = time.perf_counter()
        try:
            res = generate_fn(protein_id, sequence, list(range(lo, hi)), cfg["base_seed"], bs)
            write_batch(d, k, res, cfg, chash, bs, protein_id, extra_side or {})
            stats["generated"] += 1
            if verbose:
                print(f"{protein_id} T{cfg['temperature']:.2f} batch {k} [{lo},{hi}) "
                      f"{time.perf_counter()-t0:.1f}s", flush=True)
        except Exception:  # a multi-hour run continues past one failed batch; the traceback goes to the log
            log_error(logs, f"{protein_id} T{cfg['temperature']} batch {k}: {traceback.format_exc()}")
            stats["failed"].append(k)
        update_manifest(out_root, cfg["temperature"], protein_id, N, B, chash, steps)
    stats["completed"] = update_manifest(out_root, cfg["temperature"], protein_id, N, B, chash, steps)
    return stats


def load_cfg(path) -> dict:
    return yaml.safe_load(open(path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/inference.yaml"))
    ap.add_argument("--proteins"); ap.add_argument("--split")
    ap.add_argument("--protein-id"); ap.add_argument("--sequence")
    ap.add_argument("--n-samples", type=int, required=True)
    ap.add_argument("--batch-size", type=int); ap.add_argument("--temperature", type=float)
    ap.add_argument("--base-seed", type=int); ap.add_argument("--dtype"); ap.add_argument("--device")
    ap.add_argument("--out", default=None)
    ap.add_argument("--record-steps", action="store_true",
                    help="Experiment B: record emission order + per-token logprob/entropy (default --out raw_samples_steps)")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    cfg["record_steps"] = bool(a.record_steps)
    out_root = Path(a.out or (ROOT / ("raw_samples_steps" if a.record_steps else "raw_samples")))
    if a.record_steps and out_root.name == "raw_samples":
        raise SystemExit("--record-steps must not write into raw_samples/")
    for k in ("batch_size", "temperature", "base_seed", "dtype", "device"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.sequence:
        prots = [(a.protein_id or "adhoc", a.sequence)]
    else:
        df = pd.read_parquet(a.proteins)
        if a.split:
            flag = f"in_{a.split}"  # nested sets: parquet 'split' is exclusive, in_<set> flags are cumulative
            df = df[df[flag].astype(bool)] if flag in df.columns else df[df["split"] == a.split]
        prots = list(zip(df["protein_id"], df["sequence"]))
    s = Sampling(cfg["temperature"], cfg["top_p"], cfg["top_k"], cfg["repetition_penalty"],
                 cfg["min_seq_separation"])
    eng = RolloutEngine(cfg["model"], cfg["dtype"], cfg["device"], s, record_steps=a.record_steps)
    cfg["device"] = eng.device
    cfg["model_revision"] = eng.revision()
    eff = ROOT / "configs" / "runs"; eff.mkdir(parents=True, exist_ok=True)
    atomic_write_json(eff / f"T{cfg['temperature']:.2f}_{hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]}.json", cfg)
    failed = 0
    for pid, seq in prots:
        st = run_protein(pid, seq, a.n_samples, cfg, eng.rollout_batch, out_root,
                         extra_side=dict(engine=eng.describe(), **({"steps_schema": 2, "steps_float_dtype": "float16"} if a.record_steps else {})))
        print(pid, st, flush=True); failed += len(st["failed"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
