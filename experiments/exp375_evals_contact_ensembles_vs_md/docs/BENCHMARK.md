# Inference benchmark and provenance

All numbers are measured on this machine unless marked "estimate". Raw numbers: `data/benchmark/*.json`
(`sweep_*`, `big_*`, `ubq_*`, `quick_ubq`, `precision`, `estimates`). Scripts: `scripts/bench.py`, `bench_all.sh`, `bench_big.sh`,
`precision_check.py`, `estimate.py`. Logs: `logs/`.

## Environment
- MacBook Air, Apple M5, 10 CPU cores, 24 GB unified memory, macOS 26.4.1 (Darwin 25.4.0)
- torch 2.15.0 (MPS), transformers 4.57.6, huggingface_hub 0.36.2 (+hf-xet 1.8.0), numpy 2.5.4; marinfold editable at upstream commit
  `45de96d2817cf147758f0606edd293e45ed36e60`. `PYTORCH_ENABLE_MPS_FALLBACK` is NOT set; no op fell back or errored in any run.

## Checkpoint provenance
- Nickname `contacts-v1-exp277-m2-p06-full-epoch-1.5B` (MODELS.yaml default). Qwen3 1.47B, 24 layers, vocab 2845, stop token `<end>` = id 10.
- URL is a Hugging Face **bucket** (flat, no git revisions): `hf://buckets/open-athena/MarinFold/checkpoints/contacts-v1-exp277-m2-p06-full-epoch-1.5B/hf/step-266344`
  (training step 266344, source dtype float32). The bucket has no immutable revision, so the pin is the step directory + sha256s.
- Local copy: `checkpoints/hf_cache/buckets/open-athena/MarinFold/checkpoints/<nickname>/hf/step-266344/` (set `HF_HUB_CACHE=$PWD/checkpoints/hf_cache`,
  `source checkpoints/ENV.sh`). `marinfold.registry.resolve_model(None)` resolves to it with no re-download (it only lists the bucket tree).
- sha256 (all match `publication_manifest.json["files"][*]["sha256"]`; full list in `checkpoints/SHA256SUMS.txt`):
  - model-00001-of-00002.safetensors 4979485528 B `90ef7d19fe258bfa273059b102eb263974895b426cd233d12f4f24552492635b`
  - model-00002-of-00002.safetensors  906042048 B `6c5e340a11e19ddcef3ca10866b90a72d81f3b1c7febb9d4e80403f625f7dbd0`
  - model.safetensors.index.json `ab300748eea954731b85225d41fe452f12c5b812d30655d7741d83e9af43b587`; config.json `03cd68867df12e95cb18cb689c0cbfc3adc96acd9b6eb8b344a28e7ab4e5fc0f`
  - tokenizer.json `72a7023f5196052476fe761205b70288b3219c7462d92e33f708e7b75fb71f24`; tokenizer_config.json `67f4c4f47e107a33f162449497f02298ba8262de21774dfbcb1b08d0d947fe24`
  - bucket xetHashes at download: shard1 `6bb5b011...c5e2a5c42`, shard2 `8882fd77...b39e` (from the bucket tree API).
  - Eval loss in the manifest: 2.9844 (step 266344).
- Download note: the upstream resolver (`_download_bucket_file`, plain `http_get` over the xet redirect) stalled at ~90 MB with huggingface_hub 0.36.2.
  I killed it and fetched the same bucket files with `hf_xet.download_files` using the bucket's public `xet-read-token` (script: `scripts/xet_download_checkpoint.py`;
  same files, same paths), then verified sizes and sha256 against the manifest. Network was ~2 MB/s, the 5.9 GB took ~50 min. The resolver accepts the result as-is.

## Verified sampling semantics vs. issue #375 (T=1, top-p=1, top-k=0, 1000 rollouts, |i-j|>=6, degree>=0.001)
Upstream rollout path (`contacts_v1/inference.py::_rollout_score_matrix`, backend `inference/_transformers.py`):
- Prompt = `build_document(entry_id, residues, [])` truncated at `<begin_statements>`; the **random ring offset** (`n_term_index`) and the shuffled order of
  the sequence section come from `random.Random(sha1(entry_id))`. Upstream uses `entry_id = f"{id}:r{r}"` for rollout r. We use `f"{protein_id}:b{base_seed}:r{sample_index}"`
  (same mechanism; differs per sample, verified: ids and contact sets differ). `exp375.inference.build_prompts` imports `prefix_and_positions`; the format is not reimplemented.
- Budget: `max_new_tokens = min(8192 - len(prefix), 4*L + 64)`; stop token `<end>`; no min-contacts constraint. Identical in our wrapper (imports the constants).
- Parsing: decode, `read.live_contacts` (regex over `<contact> <pA> <pB>`, retractions folded, never emitted in practice), map position token -> sequence index through the ring,
  drop self-pairs / positions not on the sequence ring, drop `hi-lo < min_seq_separation (6)`, dedupe per rollout (set), vote once per rollout. Same in our wrapper;
  we also count what was dropped (`n_dropped_near`, `n_dropped_invalid`, `n_duplicates`, `n_statements` in each npz).
- GT contact definition: degree >= 0.001 (`_MIN_CONTACT_DEGREE`), separation >= 6 (inclusive: `j-i >= 6`). `evaluate()` is the pairwise/rollout-vote scoring path
  (rollout votes + pairwise tie-break); it is not used here, we only need per-sample contacts.

**DISCREPANCIES / TRAPS (important):**
1. **Upstream defaults are T=1.0, top_p=0.95, top_k=50** (`InferenceConfig`, CLI, `sample_completions`). The issue's top-p=1 / top-k=0 must be passed explicitly.
2. **`top_k=0` does NOT disable top-k in the upstream transformers backend.** `TransformersBackend.sample_completions` only adds `top_k` to `generate()` when `top_k > 0`;
   the checkpoint has no `generation_config.json`, so HF's own default `top_k=50` applies. Measured with the real processor builder:
   upstream-as-called (T=1, top_p=1, top_k=0) -> `['TopKLogitsWarper']`; our call with explicit `top_k=0` -> `[]`.
   (The docstring in `core.py` says "top_k <= 0 disables" - true for vLLM, false here.) `exp375.inference` therefore calls `model.generate()` directly
   with `do_sample=True, temperature, top_p=1.0, top_k=0, repetition_penalty=1.0` and asserts at load that no truncating/temperature processors exist.
   If the original #375 run used this backend with `--top-k 0`, it effectively sampled top-50; we cannot tell which backend it used (probably vLLM, where 0 disables).
3. The only logits processor left is `SuppressTokensAtBeginLogitsProcessor` from `begin_suppress_tokens: [0,1]` in config.json (masks token ids 0,1 at the first generated step only).
   Upstream has the same processor; kept for parity.
4. Upstream's rollout never seeds (`seed=None`): not reproducible. Ours is seeded per batch.
5. Upstream's default dtype is bfloat16 (CLI and backend). Kept (see precision). `batch_size` is a speed-only knob upstream (`min(64, 20000//L)`); here it also defines the RNG
   stream grouping (a batch is one `torch.manual_seed(batch_seed)` stream), so the batch size is part of the config hash.
6. Rollouts hit the `4L+64` cap in ~6-12% of 238-aa rollouts (frac_finished 0.88-0.94 for GFP; 1.00 for ubiquitin at T<=1). Unfinished rollouts keep their contacts parsed so far (as upstream);
   they are flagged `finished=False` in the npz so the analysis can drop or keep them.

## Precision (MPS vs CPU) - `data/benchmark/precision.json`
Teacher-forced next-token distributions at 61 positions of a real ubiquitin prompt + 60-token completion, reference = CPU fp32.
| test | max abs logit diff | mean KL(ref||test) nats | max KL | mean TV | argmax agree |
|---|---|---|---|---|---|
| MPS fp32 | 1.6e-4 | 4.8e-9 | 3.0e-7 | 3.0e-6 | 1.00 |
| MPS bf16 | 0.80 | 2.0e-3 | 5.5e-3 | 0.021 | 0.67 |
| CPU bf16 | 0.82 | 2.1e-3 | 5.4e-3 | 0.021 | 0.72 |
MPS does not add error; the bf16 rounding itself costs ~0.002 nats/token (TV 0.02). **Decision: bfloat16 on MPS (upstream default, ~2.2x faster than fp32).**
fp16 not used (upstream notes NaN/overflow risk). fp32 is available via `--dtype float32` if a bf16-vs-fp32 sensitivity check is wanted (ubiquitin: contacts 76 vs 75/sample, Jaccard 0.64 vs 0.64, no visible change).

## Results (bf16, MPS, T=1, load = from-disk to MPS: 4.5-7 s warm cache; first-ever load slightly slower)
Ubiquitin 1UBQ (L=76) and GFP (L=238, GFP sequence in `scripts/bench_all.sh`); n = 2 x batch_size; steady state includes batch padding waste (rows finish early but ride along).
| protein | batch | samples/h | s/sample | agg tok/s | per-seq tok/s | decode steps/s | MPS driver GB | mean tokens | mean contacts | finished |
|---|---|---|---|---|---|---|---|---|---|---|
| ubq | 1 | 405 | 8.9 | 26 | 26 | 26.2 | 3.0 | 232 | 77 | 1.00 |
| ubq | 4 | 1368 | 2.6 | 86 | 22 | 23.2 | 3.1 | 226 | 74 | 1.00 |
| ubq | 16 | 4090 | 0.88 | 256 | 16 | 17.7 | 4.4 | 225 | 75 | 1.00 |
| ubq | 32 | 5003 | 0.72 | 319 | 10 | 11.3 | 5.1 | 229 | 76 | 1.00 |
| ubq | 64 | 6880 | 0.52 | 440 | 6.9 | 7.8 | 6.2 | 230 | 76 | 1.00 |
| ubq | 128 | 10125 | 0.36 | 650 | 5.1 | 5.8 | 9.0 | 231 | 77 | 1.00 |
| gfp | 1 | 111 | 32.4 | 24 | 24 | 23.9 | 3.1 | 774 | 257 | 1.00 |
| gfp | 4 | 289 | 12.5 | 64 | 16 | 19.1 | 3.4 | 800 | 266 | 0.88 |
| gfp | 8 | 406 | 8.9 | 100 | 12.5 | 14.3 | 4.0 | 888 | 294 | 0.88 |
| gfp | 16 | 660 | 5.5 | 157 | 9.8 | 11.4 | 6.0 | 857 | 284 | 0.94 |
| gfp | 32 | 873 | 4.1 | 209 | 6.5 | 7.7 | 8.0 | 861 | 285 | 0.92 |
| gfp | 64 | 1141 | 3.2 | 263 | 4.1 | 5.0 | 13.0 | 831 | 276 | 0.91 |
Throughput had not saturated at the largest batch tried (ubq 128, gfp 64); memory (13 GB driver at gfp bs64; 24 GB total shared with other work) is the limit, not compute.
- Model load 4.5-7 s. Weights 2.74 GB (bf16) on MPS; process RSS only 0.3-0.4 GB (weights live in MPS memory). Peak MPS driver memory as in the table: ~3.0 GB + ~0.08 GB/row (L=76) or ~0.16 GB/row (L=238).
  Memory grows with batch x (prompt + generated tokens) ~ batch x ~6L; use batch <= 32 for L>400 (estimate), and shrink batch as L grows.
- CPU utilization of the process while on MPS: ~10-30% of one core (GPU-bound). GPU utilization without sudo via `ioreg -r -d 1 -c IOAccelerator` "Device Utilization %": 88-95% during ubq/gfp small-batch runs.
- Contacts sanity (first-batch pairwise Jaccard; runner-produced 100 ubq / 32 GFP samples): ubiquitin 0.61 mean (0.33-0.78), 269 distinct pairs in 100 samples, 38 pairs with freq >= 0.9, 74 >= 0.5;
  **GFP only 0.048 mean (0.004-0.146), 5066 distinct pairs in 32 samples, 0 pairs >= 0.9** - model is very uncertain for this 238-aa protein at T=1; this is real model output (valid indices, min |i-j|=6, max idx 237), but it is
  far from the "0.2-0.5" the task suggested, so the calibration will show broad low-frequency mass for such proteins. Worth keeping in mind when judging the calibration curves.
- Validity: all emitted pairs i<j, 0 <= i,j < L, j-i >= 6 (after upstream filtering). Raw model output does contain invalid items that upstream silently drops: pairs with 0<|i-j|<6 and
  positions outside the sequence ring / self-pairs (ubq T=1: ~0-5 per 8-32 samples; GFP bs32: 12 near, 39 invalid per 64 samples; ubq T=1.3: 53 invalid per 32 samples).
- Reproducibility test (real model): deleting a batch sidecar and rerunning regenerated a byte-identical npz (same batch seed, same batch size, same device/dtype).
  Bit-identity across different batch sizes or devices is NOT expected.

### Temperature (ubiquitin, bs16, n=32)
| T | samples/h | mean tokens | mean contacts | Jaccard | invalid dropped |
|---|---|---|---|---|---|
| 0.7 | 4242 | 206 | 68 | 0.69 | 1 |
| 1.0 | 4090 | 225 | 75 | 0.64 | 6 |
| 1.3 | 2603 | 257 | 83 | 0.47 | 53 |
T=1.3 gives longer rollouts (+14% tokens), ~36% lower throughput here, more garbage statements. Throughput factors used below: T0.7 x1.04, T1.3 x0.64 (measured on a 76-aa protein only; may differ on longer proteins where T=1.3 may also raise the truncation rate).

### Other configurations (ubiquitin)
| config | samples/h | note |
|---|---|---|
| MPS bf16 bs16 | 4090 | |
| MPS fp32 bs16 | 1876 | 2.2x slower, 7.5 GB |
| CPU bf16 bs4 | 213 | 3.5 steps/s, RSS 3.2 GB, ~370% CPU |
| CPU fp32 bs4 | 223 | 3.7 steps/s, RSS 6.1 GB |
| MPS bf16 bs4 | 1368 | MPS is ~6x faster than CPU at the same batch |

## Runtime estimates (estimate: power law `samples/h = A * L^-p`, `p = 1.574`, `A = 6.28e6`, anchored to GFP bs64 = 1141/h; exponent from ubq/gfp at bs64)
Length model: tokens/rollout ~ 3 x contacts + overhead with contacts ~ 1.0-1.2 x L (measured), so tokens ~ 3-3.6 L; per-step cost also rises with L and batch
(attention + KV) and memory limits the batch for long proteins, hence p > 1 empirically. Single machine, one process, bs=64 (shrink for L > ~350). Hours for N rollouts of a protein of length L: `N / (A * L^-p) / Tfactor`.
| L | samples/h | s/sample |
|---|---|---|
| 50 | 13300 | 0.27 |
| 76 | 6880 (measured 10125 at bs128) | 0.52 |
| 100 | 4470 | 0.81 |
| 150 | 2360 | 1.5 |
| 200 | 1500 | 2.4 |
| 238 | 1141 (measured) | 3.2 |
| 300 | 790 | 4.5 |
| 400 | 504 | 7.1 |
| 500 | 355 | 10.1 |
| 800 | 169 | 21 (extrapolated; unverified, memory-limited) |

Scenarios with the real length lists (`data/dataset/length_distribution.json`; per-protein hours summed):
| scenario | proteins | rollouts | est. hours |
|---|---|---|---|
| (a) pilot30 x 3 temperatures (0.7/1.0/1.3) | 30 | 90,000 | 57.5 |
| (b) table80 at T=1 | 80 | 80,000 | 51.6 |
| (c1) pilot 10 x 100 | 10 | 1,000 | 0.31 |
| (c2) intermediate 50 x 512 | 50 | 25,600 | 15.0 |
| (c3) full 506 x 512 | 506 | 259,072 | 247.6 |
| (c4) full 506 x 1000 | 506 | 506,000 | 483.6 |
Error bars: +-30% (two measured lengths; 8-12% truncated rollouts at 238 aa; the T=1.3 factor is from a short protein). The estimates are likely mildly conservative for short proteins (ubq measured 10125/h at bs128 vs 6880 in the fit).

## Feasibility notes
- The laptop is GPU-bound at ~90% device utilization; running two model processes at once will not help and 24 GB memory limits batch size. One process, bs 32-64.
- (a)+(b) overlap: table80 and pilot30 nest (`in_pilot30` subset of `in_table80` = same flags in data/proteins.parquet); T=1 rollouts for pilot30 are shared, so the combined plan is
  80x1000 at T=1 (51.6 h) + 30x1000 at 0.7 (15.7 h) and 1.3 (25.5 h) ~ 93 h of continuous generation. That is ~4 days non-stop; not feasible in a normal session; options: lower N (e.g. 100-250
  rollouts/protein: calibration bins at 1/100 resolution are noisy), restrict to short proteins, or accept a multi-day background run. Frequencies from n rollouts have SE <= 0.5/sqrt(n) (0.016 at n=1000, 0.05 at n=100).
- The full 506x1000 (~480 h = 20 days) is not feasible on this machine.
- Speed levers not yet used (would not change the sampling distribution): batching proteins of similar length, dropping finished rows from the batch (HF generate keeps them), larger batch for short proteins (throughput was
  still rising at bs128 for L=76), `torch.compile`/static cache (untested). Runaway rollouts that hit the cap set the batch length; they cannot be cut without changing semantics.
- All samples must use the same batch size, dtype, device for exact resumability (part of the config hash).

## Files / interface
- `src/exp375/inference.py` (`RolloutEngine`, `Sampling`), `src/exp375/runner.py`, `src/exp375/schema.py`, `configs/inference.yaml` (+ `configs/runs/*.json` effective config per run), `tests/test_runner_resume.py` (12 tests, no model).
- Output: `raw_samples/T{temperature:.2f}/{protein_id}/batch_{k:05d}.npz|.json`, `raw_samples/manifest.json` (keys `T1.00 -> protein_id -> completed/target/...`).
  npz: `offsets, contacts, sample_index, seed (=batch seed per sample), n_generated_tokens (incl. <end> when emitted), finished, n_statements, n_dropped_near, n_dropped_invalid, n_duplicates`.
  Sidecar: `sha256` (of the npz), `config_hash` (excludes n_samples), `model_revision` (`step-266344@index-sha256:...`), `dtype`, `device`, `temperature`, `top_p`, `top_k`, `batch_seed`, `sample_start/stop`, `doc_entry_ids`, timings, engine info.
- A batch is valid iff npz+sidecar exist, sha256 matches, config_hash matches, and sample range equals the expected range for the current target N. Anything else is regenerated. Errors go to `logs/runner_errors.log` and the run continues.
- Seeds: `batch_seed = sha256("{base_seed}|{protein_id}|{k}")[:8]`; `torch.manual_seed(batch_seed)` before `generate`; per-sample document seed = sha1(entry_id). Nested subsets: sample_index 0..n-1 = first batches; if N is raised later, only the last partial batch is regenerated (its content changes because the batch changes). Choose batch size dividing the target (e.g. 25/40/50 for 1000, 32/64 for 512, 50/100 for 100).

## Restart commands
```
cd experiments/exp375_evals_contact_ensembles_vs_md && source checkpoints/ENV.sh
# via zmx (do not quote the command):
zmx run ai.exp375.run.T1 -d scripts/run_bg.sh logs/run_T1.00.log uv run python -m exp375.runner --proteins data/proteins.parquet --split table80 --n-samples 1000 --batch-size 50 --temperature 1.0
zmx run ai.exp375.run.T07 -d scripts/run_bg.sh logs/run_T0.70.log uv run python -m exp375.runner --proteins data/proteins.parquet --split pilot30 --n-samples 1000 --batch-size 50 --temperature 0.7
# ad hoc
uv run python -m exp375.runner --sequence MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNLQKESTLHLVLRLRGG --protein-id 1UBQ --n-samples 100 --batch-size 50
```
Re-running the same command resumes (skips verified batches, regenerates missing/corrupt ones). `--split X` uses the cumulative `in_X` flag column when present. Only one process should write at a time.
Benchmark itself: `zmx run ai.exp375.bench.sweep -d scripts/run_bg.sh logs/bench_all.log scripts/bench_all.sh` (+ `bench_big.sh`).
