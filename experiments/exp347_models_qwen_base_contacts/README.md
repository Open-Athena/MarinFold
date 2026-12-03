---
marinfold_experiment:
  issue: 347
  title: 'exp: fine-tune Qwen3.5 base models for protein contacts'
  kind: models
  branch: exp/347-qwen-base-contacts
---

# exp: fine-tune Qwen3.5 base models for protein contacts

**Issue:** [#347](https://github.com/Open-Athena/MarinFold/issues/347) · **Kind:** `models` · **Branch:** `exp/347-qwen-base-contacts`

## Question

Can pretrained Qwen3.5 base language models learn protein contacts more effectively than our models trained from scratch? Does a natural-language instruction and ordinary protein sequence improve learning relative to directly continuing pretraining on contacts-v1 documents?

## Hypothesis

General pretraining may supply useful sequence, indexing, and output-format priors. A plain-language contact-prediction prompt may make those priors easier to use. The effect may vary with model size.

## Approach

- Fine-tune the pretrained **base** checkpoints Qwen/Qwen3.5-0.8B-Base, Qwen/Qwen3.5-2B-Base, and Qwen/Qwen3.5-4B-Base. Pin revisions and retain their pretrained tokenizers.
- Compare two document formats at each size: existing contacts-v1 documents; and a simple natural-language format description followed by the protein sequence and the corresponding contacts.
- Use matched examples from the existing exp225/exp232 decontaminated corpus and document all transformations, tokenization expansion, masking, and truncation decisions. Use text-only model components; train the language model weights, not a randomly initialized replacement.
- User-approved first-pass budget: approximately **1B training tokens per trial**, six trials, at most **48 H100 GPUs** concurrently. Begin with correctness and GPU smoke tests, then batch-priority CoreWeave training. No bulk cross-region data transfers.
- Log to open-athena/MarinFold, record run history, retain resumable checkpoints with tokenizer and pinned configuration, and compare validation contact likelihood, output validity, and contact-prediction metrics. Use eval-val for development; do not tune on eval-test.

## Success criteria

All six training runs complete their declared budget and have recoverable model/tokenizer artifacts. Report data and compute exposure, learning curves, and matched contact-prediction validation results, with honest limits on attribution to pretraining and document format. This initial experiment has no matched random-initialization control, so comparisons against existing models are contextual rather than a causal pretraining ablation.

## Implementation

[`common.py`](common.py) pins the three Hugging Face revisions and defines the
plain-language prompt. [`prepare.py`](prepare.py) selects 512 source shards by a
stable SHA256 ordering from the existing exp232 AFDB mirror. Both formats retain
the complete sequence and complete original contact list. A row is excluded from
both formats when either exceeds 16,384 native Qwen tokens or when it has no
contacts. No document is cropped, split into context-free fragments, or packed
with another protein. The prompted arm decodes cyclic positions to the ordinary
sequence and numbers contact endpoints from 1. Its contact order and orientation
match the original document. Sequence-cluster hashes reserve 1% for validation.
Malformed input aborts preparation.

Both arms optimize all next-token targets, including their prefixes. Equal token
budgets therefore compare the complete formatting treatments: they do not isolate
natural language from position numbering, tokenization efficiency, or protein
exposure. The prompted arm sees more proteins per billion tokens. Training reports
document and contact exposure along with token counts. Token NLL across different
formats is not directly comparable; downstream contact metrics remain necessary.

[`train.py`](train.py) loads the pretrained text backbone with no missing weights,
keeps Qwen's tokenizer, and updates all language-model weights. The vision tower
and unused MTP head are omitted. Eight H100s per trial use DDP, FP32 parameters and
Adam states, BF16 autocast, gradient checkpointing, sharded optimizer states, and
Liger's functional fused vocabulary loss. The DeltaNet fast kernels are required;
there is no silent slow fallback or runtime monkey patch. Learning rate is 2e-5,
with 1% token warmup and cosine decay to 10%; AdamW uses betas (0.9, 0.95), weight
decay 0.1, and gradient clipping at 1.0. Four complete documents per GPU form each
accumulated optimizer step, with a global token-normalized objective. The final
step can exceed 1B by at most one global batch.

Production attempts save after their first update, every two minutes, and at
completion. Each rank saves its optimizer/RNG/data cursor
and rank zero saves the model/tokenizer. A completion marker precedes movement of
the resume pointer; only then can the previous resumable checkpoint be removed.
Resumed production skips a duplicate validation pass at the restored step;
validation still runs every 250 steps and at completion, and smoke recovery
checks still validate the restored state.
The final export also includes BF16 inference weights and tokenizer. Resume keeps
the same run identity and requires the original rank count (eight for pilots). Pilot working artifacts are under
`s3://marin-us-east-02a/MarinFold/exp347_qwen_base_contacts/`. The full-corpus 4B
runs moved to `s3://marin-rno2a/MarinFold/exp347_qwen_base_contacts/` on October 22,
with regional checkpoint and evaluation outputs as described below.

[`launch.py`](launch.py) submits one explicitly chosen trial through the Marin
controller at batch priority, pins the PyTorch container digest, forwards W&B
credentials without recording them, and records the dispatch in sweep SQLite.
The training environment is pinned in [`uv.lock`](uv.lock), with the SHA256-pinned upstream causal-conv1d
1.7.0 CUDA 12 / torch 2.10 wheel in
[`gpu_bootstrap.sh`](gpu_bootstrap.sh). Initial Iris submission used marin commit
`16ed2b63cdf810fc444930138ac3a35f53260e71`.

## Full-corpus 4B continuation and periodic evaluation

On October 5 the user requested full-scale 4B training with periodic eval-val
R-precision. The working default is both document formats, **100B additional
native tokens each**, evaluated every **1B additional tokens**, within the existing
48-H100 cap. This numerical budget and retaining both formats are stated operator
assumptions, not additional user-specified requirements. Each new phase starts
from its corresponding 1B pilot's FP32 weights, with a fresh optimizer and corpus
cursor; the larger corpus makes this a distinct training phase.

The original scale-up was incorrectly described as the full corpus: it used only
exp232's AFDB component (3,717,047 eligible training rows). The user corrected
this on October 5. Both `*-full-100bt-a01` jobs and their waiting evaluation
drivers were stopped; these runs are **superseded AFDB-only continuations**.
Their manifests and initial timings remain as historical artifacts under
`data/full_corpus/` and `data/full_phase_initial_timings/`; they are not the
current full-corpus configuration. No accuracy claim uses the short continuations.

The replacement uses the latest ready pool from
[exp343](https://github.com/Open-Athena/MarinFold/issues/343), incorporating the
four monomer corpora from [exp277](https://github.com/Open-Athena/MarinFold/issues/277):

| Source | Published source documents | Parquet shards |
| --- | ---: | ---: |
| Native AFDB | 3,963,003 | 2,067 |
| Native ESM-Atlas | 65,553,178 | 3,338 |
| MPNN AFDB redesigns | 31,702,680 | 199 |
| MPNN ESM redesigns | 130,872,044 | 3,338 |
| Complex training documents | 3,400,000 | 170 |
| **Total** | **235,490,905** | **9,112** |

These are document counts, including redesign sequences, not unique native
backbones. `corpus_catalog.py` audited every parquet footer and object ETag in
the existing CoreWeave east bucket. The compact
[`source manifest`](data/corpus235m/manifest.json) pins the complete catalog hash.
The data prefix is
`s3://marin-us-east-02a/MarinFold/exp347_qwen_base_contacts/data/corpus235m-v1`.
No cross-region corpus transfer is involved. Exp343's 10,738 complex validation
rows are excluded; exp292's unpublished supplementary sequences are not added.

`corpus_stream.py` reads bounded projected batches and tokenizes online with the
unchanged Qwen tokenizer. Every source is available from the first update. Ranks
have disjoint shuffled shard assignments; each draw selects a source in proportion
to its remaining raw rows. Every assigned source row is visited once per rank
epoch, without replacement, with deterministic 128-row batch shuffling. This is
not a uniform permutation of all individual documents. Exact recovery includes
all source cursors, the catalog hash, rank layout, and cumulative admission counts.

The **235.49M total is before experiment-specific filters**. Both formats exclude
empty-contact documents and any pair of renderings exceeding 16,384 native tokens.
The original 1% sequence-cluster holdout is inherited by native and MPNN sequences;
complexes use their upstream `cluster_key` for the same hash holdout. The 64-document
pilot AFDB likelihood diagnostic is retained. Its lineage holdout covers the four
monomer sources; no additional cross-corpus complex/AFDB diagnostic decontamination
is claimed. The periodic FoldBench eval-val benchmark instead inherits the
published corpus decontamination, including exp294's exclusions on every complex
subunit. Training logs seen, accepted,
validation, empty-contact and over-length counts separately for each source.
Whole-corpus eligible counts and native-token totals are not yet measured; no
number of complete passes is inferred from the old AFDB-only cache.

The converter now preserves multiple disjoint cyclic chain intervals. Complex
prompts expose numbered chains and residue ranges, allowing inter-chain contacts
at any separation while retaining the within-chain separation rule. Monomer
prompts are unchanged. Published upstream contact truncation is retained as-is;
this experiment does not introduce additional cropping. A real eight-rank CPU
sample admitted examples from every source and replayed all next-row cursors.

`torch_launch.py` uses the Iris endpoint registry and Torch's supported rendezvous
options for a fixed gang. Training stages weights once per node and uses local
CUDA ranks; exact optimizer recovery requires the same world size. The full phases use eight H100s per arm plus up to four single-H100
evaluation workers per arm. With the continuing eight-GPU 2B pilot this is at
most 32 GPUs, below the user’s 48-GPU cap. The two-node test passed training
and durable export checks after static rendezvous and explicit selection of
Iris’s routable IPv4 network interface. It reached only 17.6K tokens/s versus
roughly 27–34K for the existing one-node raw profile. Native InfiniBand was
unavailable in the pinned image (`libibverbs.so` missing), so the long runs use
the proven, faster one-node configuration. Their batch remains 32 complete
documents per optimizer update. The two-node profile is not eligible for
production until its image and throughput are validated.

The replacement identities are
`exp347-qwen35-4b-contacts_v1-corpus235m-100bt` and
`exp347-qwen35-4b-prompted-corpus235m-100bt`. They initialize from the original
1B pilot steps 6496 and 22268, respectively, so the mistaken AFDB-only extensions
are not folded into the corrected comparison. Phase token counts are additional
exposure: checkpoint zero is the corresponding 1B pilot. Jobs have a 90-day
execution timeout and retain resumable state; the 100B budget is not a guarantee
of completion within that time. The new source stream passed real 4B training/checkpoint/recovery validation: a01
reached step 7 / 580,695 tokens, a02 reproduced its validation NLL exactly and
committed step 8 / 666,366 tokens. All five sources were admitted; model, tokenizer,
BF16 export, and all eight optimizer shards were verified. `data/corpus235m/`
contains the audit, CPU/GPU checks, and measured validation timings. Thirty-two
local tests passed; Ruff and Pyrefly passed for changed Python files.

The corrected raw and prompted production jobs launched on October 5 as
`/timodonnell/exp347-qwen35-4b-contacts_v1-corpus235m-100bt-a01` and
`/timodonnell/exp347-qwen35-4b-prompted-corpus235m-100bt-a01`. Their curves are in
[contacts-v1 training](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-4b-contacts_v1-corpus235m-100bt)
and [prompted training](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-4b-prompted-corpus235m-100bt).
Both jobs completed updates and saved verified step-1 recovery checkpoints on
October 5 (90,632 raw / 26,189 prompted additional tokens). Each checkpoint
contains the model, tokenizer and all eight optimizer shards. Both have since
advanced and admitted examples from all five sources. The two
persistent evaluation drivers are running and have logged the
reused pilot baselines under
[contacts-v1 eval-val](https://wandb.ai/open-athena/MarinFold/runs/exp347-4b-contacts-v1-corpus235m-eval-val)
and [prompted eval-val](https://wandb.ai/open-athena/MarinFold/runs/exp347-4b-prompted-corpus235m-eval-val).

### October 19 checkpoint recovery

Both corrected training jobs stopped on October 5: contacts-v1 at 204,014,298
additional tokens and prompted at 44,888,932. Neither reached its first 1B-token
evaluation. The latest complete recovery checkpoints remain raw step 2048
(201,217,252 tokens) and prompted step 1602 (43,906,634 tokens), with all model,
tokenizer and optimizer files verified on October 19.

Retained logs show a ten-minute NCCL barrier timeout. The failed checkpoint
prefixes at raw step 2077 and prompted step 1638 contain every optimizer shard
but incomplete rank-zero model uploads; the remaining 2B pilot shows the same
pattern at step 7486. This localizes the failure to checkpoint publication rather
than a gradient collective. The storage configuration permits nested retries
with 120-second reads, exceeding the GPU barrier's timeout. The individual
storage request that first stalled was not captured in the original logs.

`checkpoint_io.py` adds a 90-second outer deadline per storage operation, up to
three attempts for timeouts, and a shared 480-second checkpoint storage budget.
Other exceptions propagate immediately. Complete markers and the recovery
pointer are written only after all uploads finish; prior checkpoints are deleted
only after the new pointer commits. Python stack dumps identify future stalls
before the NCCL watchdog. A separate bounded replay can restore model, optimizer,
RNG and corpus cursors without writing the production checkpoint prefix.

All 36 local tests pass, including injected storage hangs, request cancellation,
retry exhaustion and preservation of the previous pointer. Ruff and Pyrefly pass.
The new put/read/marker/delete path also passed against the actual co-located S3
service. Production resumes are queued as
`/timodonnell/exp347-qwen35-4b-contacts_v1-corpus235m-100bt-a02` and
`/timodonnell/exp347-qwen35-4b-prompted-corpus235m-100bt-a02`, on the existing
validated eight-H100 profile. The east pool currently has no free GPUs, so
first-update checkpoint verification remains pending. The bounded diagnostic
jobs were canceled before allocation; neither used GPUs or produced results.
The resumes restore the full saved optimizer/RNG/data state and retain the
100B-token budgets and periodic evaluation schedule. RNO placement is awaiting
explicit approval for this experiment's cross-region storage traffic.

### October 21 restart memory repair and interim evaluation

Both October 19 resumes advanced and saved complete checkpoints with the new
storage path. Raw reached step 4620 / 498,970,942 additional tokens, then failed
on October 20 during its first backward pass after a preemption. The new error
is NCCL reporting CUDA out of memory, distinct from the storage barrier stall.
Prompted continued past 450M additional tokens. Both runs experienced frequent
preemptions (30 raw and 45 prompted as of October 21, 13:51 UTC).

After constructing DDP, gradients initially have independent storage. Starting
with unsynchronized microbatches retains that extra storage until the last
microbatch, increasing the first-update peak when optimizer moments have already
been restored. `accumulation.py` synchronizes the first microbatch of the first
update to establish gradient bucket views early; subsequent updates retain the
usual accumulation schedule. A two-rank test reconstructs DDP with saved Adam
state and checks buffer sharing, global gradients, and updates against a single
global batch. All 37 tests, Ruff, and Pyrefly pass. Commit `d2836a26` contains the
repair; raw production attempt a03 resumes its existing checkpoint and budget.
Both corrected a03 production jobs passed their first restored update. The raw
run advanced past the previously failing step to 4621; prompted advanced to
12157. Both committed complete model/tokenizer and all eight optimizer shards,
independently verified from S3 on October 21 at 14:15 UTC. Their first-update
peak PyTorch allocations were 76.55 GB raw and 55.62 GB prompted. These are
different batches and should not be treated as a format memory comparison.

For interim eval-val measurements, immutable copies preserve raw step 4620
(498,970,942 tokens) and prompted step 12051 (450,586,475 tokens) independently
of rolling checkpoint pruning. `export_eval_checkpoint.py` converts their FP32
weight shards to BF16 without changing tensor names, shapes, or integer buffers,
and includes the tokenizer. Exports remain in the east-region checkpoint bucket.
The same validated 97-protein, 100-rollout evaluation contract applies below.
Both interim evaluations completed on October 21. Prompted training was briefly
paused to release eight H100s for the queued evaluation workers, then resumed as
`/timodonnell/exp347-qwen35-4b-prompted-corpus235m-100bt-a04` with the same saved
optimizer, data cursor, run identity, and 100B-token target. Raw a03 remained live.
At 14:47 UTC, prompted a04 had advanced to step 12219 and committed a new
20-object recovery checkpoint, including all eight optimizer shards, indexed
model weights, and tokenizer. Raw's step-4839 checkpoint passed the same check.

`eval_contract.py` freezes the **97-protein eval-val set** from exp245's pinned
membership, sequences, and resolved-residue ground truth. It never selects
`eval-test`. The evaluator samples **100 rollouts**, temperature 1, top-p 0.95,
and top-k disabled, then calls the unchanged exp89 metric implementation.
Contacts-v1 prompts resample N-terminal offset and sequence-statement order;
only live, valid contacts vote, once per pair per rollout. Prompted models use
100 independent samples of their fixed natural-language/ordinary-sequence prefix.
Because native Qwen symbols split into multiple tokens, the canonical `6L+128`
protein-token allowance is translated to native tokens with equivalent contact
statement capacity. This vocabulary and fixed-prefix adaptation is explicit;
it is not an identical-tokenizer or identical-resampling comparison.

`eval_worker.py` saves raw completions, symmetric vote matrices, exact checkpoint
and input provenance, and per-protein timings. A Qwen rollout that reaches its initial allowance continues from its exact
sampled token prefix with an independent continuation RNG stream, retaining
already terminated samples. Continuation stops at termination or the 64K context
limit. A still-capped rollout aborts the measurement before its completion marker;
continuation counts are recorded. The fixed E8 reference allowance is unchanged. `aggregate_eval.py` requires every
expected unit and all 20 canonical metric rows before publishing an aggregate.
The new runtime passed the E8 legacy554 reference gate: all R=0.42437655 and
long R=0.36598821 against reference 0.4245291 and 0.3656152 (tolerance 0.005).
All 554 units completed 100 rollouts with no truncation. The metric and timing
tables are committed in [`data/e8_reference`](data/e8_reference).

`periodic_eval.py` runs inside a persistent Iris CPU job and executes the fixed
checkpoint schedule on four GPU children, waiting for every child before scoring.
Training retains periodic BF16 model/tokenizer exports under
`checkpoints/<run>/hf/step-<N>/` independently of rolling optimizer checkpoints.
An immutable request appears only after checkpoint completion; resume repairs a
request interrupted between checkpoint commit and request publication. Evaluation
results log to a dedicated W&B run against checkpoint tokens, including the final
measurement after training exits. The trainer also imports completed all/long
R-precision while running. Iris handles preemption; there is no scheduled agent
that diagnoses or repairs arbitrary failures.

### October 22 startup metadata repair

After further preemptions, both jobs stalled at the first token-count reduction:
seven ranks queued NCCL collective 54 while rank zero remained at 53. Their
last messages were `WANDB_RUN`; neither run-registration object was updated,
and neither published the restored-step W&B log that follows that write.
The control flow and storage timestamps locate the stall in the buffered S3
write between W&B initialization and the training loop. All eight optimizer
shards per arm agree on their checkpoint step, token count, world size, and
stream rank, ruling out inconsistent recovery counters.

Startup registration and evaluation-request publication now use cancellable
`pipe_file` calls with a 60-second total budget and 20-second per-attempt limits.
Stack diagnostics start before startup bookkeeping. Optional replay traces also
enable PyTorch collective mismatch checks and record restored state and batches.
The numerical training path, corpus, budgets, and optimizer state are unchanged.
All 37 tests, Ruff, Pyrefly, and a real storage write/read check passed.

New CoreWeave submissions also require explicit `CW_KEY_ID` and `CW_KEY_SECRET`;
`launch.py` forwards them and redacts their values from its command/output records.
Recovery uses the existing valid local `cw` credential profile. The older
`cw-rno2a.env` credentials failed storage authentication and are not used.
The independently verified recovery points are raw step 5229 / 574,648,070
additional tokens and prompted step 12538 / 476,908,170 tokens.
Corrected production roots are raw
`/timodonnell/exp347-qwen35-4b-contacts_v1-corpus235m-100bt-a04` and prompted
`/timodonnell/exp347-qwen35-4b-prompted-corpus235m-100bt-a05`, accepted at
19:50:47 and 19:51:14 UTC on October 22. At 19:53 UTC they are capacity-pending
in east. Those submissions were subsequently stopped before handoff for the
authorized RNO2A relocation below. Earlier east diagnostic submissions were
retired before GPU admission once the startup write was isolated.

### October 22 relocation to RNO2A

The user approved moving both runs to RNO2A, with the explicit condition that new
checkpoints must stay in the new region. CoreWeave `HeadBucket` verifies
`marin-rno2a` has `BucketRegion=RNO2A`; the original bucket reports `US-EAST-02A`.
All new recovery checkpoints, BF16 evaluation exports, evaluation requests and
results, run metadata, and timing outputs resolve to
`s3://marin-rno2a/MarinFold/exp347_qwen_base_contacts/` on this compute pool.
The two evaluation drivers also move to RNO2A and explicitly place their GPU
children there. Changing compute alone while keeping east checkpoint writes is
not supported by this placement mapping.

`--relocate-from` restores the same run's complete FP32 model, eight optimizer
shards, RNG states, and corpus cursors from its previous recovery point. The first
resumed update saves locally; subsequent attempts prefer that local successor
over the original source. Local pointers are checked against their completion
markers and must remain within the run's regional checkpoint root. Tests cover
recovery after the old source has been removed and reject inconsistent pointers.
The original source is retained during relocation.

The approved source-corpus reads retain their immutable east-region URIs and use
CoreWeave's LOTA read cache. This preserves the catalog hash and URI-dependent
row shuffling exactly. Checkpoint weights cross regions only for initial recovery;
future periodic saves and evaluation exports stay local. No large data passes
through the workstation. All 39 tests, Ruff, and Pyrefly pass.

Both production roots were admitted in RNO2A: contacts-v1 `a05` at 20:35:01 UTC
and prompted `a06` at 20:36:50 UTC. At 20:44 UTC both have completed a restored
optimizer update and committed a full local checkpoint, independently verified
with matching completion/resume markers, all eight optimizer shards, the five
model shards, and the tokenizer (20 objects / 50.49 GB each):

| Format | First verified RNO checkpoint | Additional tokens |
| --- | ---: | ---: |
| contacts-v1 | 5230 | 574,764,731 |
| prompted | 12539 | 476,967,387 |

Both original east checkpoint roots have no new objects written since the
migration. The separate two-update validation run
`exp347-qwen35-4b-rno-recovery-check-20261022` succeeded through step 5231,
with its own full local checkpoint. Both periodic evaluation drivers are live
as `a02` in RNO2A; their next scheduled point remains 1B additional tokens.
The October 21 values below remain the latest completed R-precision measurements.

### October 23 storage credential recovery

After approximately five hours of progress on RNO2A, both training processes and
both evaluation drivers failed when object storage returned `InvalidAccessKeyId`.
The training failures occurred at 01:58 and 02:00 UTC. Worker logs recorded
successful checkpoint commits immediately before the failures. After the user
refreshed credentials, storage reads and writes succeeded and both checkpoints
were independently verified, including matching completion/resume markers,
tokenizers, model shards, and all eight optimizer shards:

| Format | Restored step | Additional tokens saved |
| --- | ---: | ---: |
| contacts-v1 | 7215 | 834,837,040 |
| prompted | 15637 | 678,645,063 |

The replacement training roots are
`/timodonnell/exp347-qwen35-4b-contacts_v1-corpus235m-100bt-a06` and
`/timodonnell/exp347-qwen35-4b-prompted-corpus235m-100bt-a07`, each requesting
eight H100s on RNO2A. They use the existing local resume pointers, with no remote
checkpoint fallback. Both persistent evaluation drivers restart as `a03`, also
on RNO2A. Training configuration, corpus order, run identities, and the 1B-token
evaluation cadence are unchanged. All new checkpoints and evaluation outputs
remain under the `marin-rno2a` prefix above. Submission alone does not establish
successful recovery: both jobs were preempted three times during startup and
retried automatically under the same roots. At 14:52 UTC both had completed a
restored optimizer update and committed a new local checkpoint, independently
verified with all 20 objects present:

| Format | First verified new checkpoint | Additional tokens saved |
| --- | ---: | ---: |
| contacts-v1 | 7216 | 834,955,320 |
| prompted | 15638 | 678,719,739 |

The credential refresh required no training-code change. Both evaluation drivers
are running; the October 21 R-precision values remain the latest completed
measurements while the next 1B-token milestones are pending.

### October 26 progress and evaluation dispatch repair

At 15:52 UTC, both training roots are running on RNO2A. Contacts-v1 has reached
step 36,179 / 5,634,100,907 additional tokens (5.63% of its 100B target), and
prompted has reached step 58,021 / 2,603,830,394 tokens (2.60%). The latest full
local checkpoints independently verified during this observation are steps
36,150 / 5,631,346,541 tokens and 57,986 / 2,602,524,402 tokens, respectively.

Both `a03` evaluation drivers failed when their first 1B request tried to submit
GPU children. The regional driver already connects to the RNO2A controller, but
`target_cluster="cw-rno2a"` on a child requests a further federation hop to that
name. The local controller rejects it as an unconfigured peer. Removing that
child directive keeps execution on the driver's local controller; the root
launcher still pins RNO2A, and checkpoint/output region checks remain enforced.
The first repaired workers exposed a second relocation bug: the worker's
checkpoint guard still hard-coded the east bucket. Driver and worker now share
`validate_eval_locality`, with an explicit cluster argument propagated by both
launch paths. It requires weights in the compute-local bucket and outputs under
this experiment's regional prefix. Same-region reference checkpoints remain
supported. No inference, sampling, or metric implementation changed.

Replacement evaluation drivers are contacts-v1 `a06` and prompted `a05`, each
with four single-H100 children. Both submitted their first four workers, loaded
their local 4B exports, and began producing per-protein scores by 16:05 UTC.
Regional dispatch records were written successfully. The durable backlog is raw steps 8406,
14189, 19807, 27323, and 32437 (1B through 5B tokens) and prompted steps 23470 and
45370 (1B and 2B). Drivers process these requests in token order and then resume
their usual polling. Training was not restarted. All 45 tests pass, including
six regression cases for regional and reference paths. Ruff passes; Pyrefly
passes for the shared helper, launchers, driver, and regression tests. The local
environment lacks the worker's vLLM package, so its execution is checked in the
pinned GPU image. The previous E8 reference gate remains applicable to the
unchanged evaluation implementation.
The October 21 scores remain the latest completed results while this backlog runs.

### October 30 TPU fork preparation

The user requested TPU continuations alongside the existing GPU runs. The
proposed forks retain both 4B formats and the remaining 100B-token schedule,
using new run identities `exp347-qwen35-4b-contacts_v1-corpus235m-tpu-east5`
and `exp347-qwen35-4b-prompted-corpus235m-tpu-east5`. The GPU parents continue
independently. **No TPU training or bulk transfer has been launched.**

The current PyTorch trainer depends on CUDA kernels; changing the Iris hardware
request cannot make it run on TPUs. The candidate backend is
[MaxText's Qwen3.5 implementation at revision 6bd0c68](https://github.com/AI-Hypercomputer/maxtext/blob/6bd0c6834aea8deebd892be9280ef1babc7a96c8/src/maxtext/models/qwen3_5.py).
That revision has dense hybrid attention, but its supplied dense configuration
is 9B. Our text-only 4B model requires hidden size 2560, MLP size 9216, tied
embeddings, and a matching parameter conversion. The exact source configuration
is saved in [`data/tpu_forks/source_model_config.json`](data/tpu_forks/source_model_config.json).
The 4B adapter, optimizer converter, and TPU trainer integration are **not yet
implemented or validated**.

The proposed destination is `us-east5`, with all data, checkpoints, tokenizer,
and evaluation outputs under
`gs://marin-us-east5/protein-structure/MarinFold/exp347_qwen_base_contacts/`.
The available GCS exp232 cache uses the older protein tokenizer; it cannot
replace the raw documents needed by these native-Qwen runs. The audited
[`transfer inventory`](data/tpu_forks/preflight.json) totals **579,867,066,465
bytes (579.87 GB)**: 478.85 GB of source documents, two 50.49 GB full-state
checkpoints, and small validation/catalog artifacts. The proposed approval
ceiling is **590 GB**, copied once into the compute region. The root AGENTS.md
requires explicit approval for a cross-region transfer over 10 GB; the earlier
RNO migration approval did not specify this new CoreWeave-to-GCP transfer.
No repeated cross-region training reads or checkpoint writes are planned.

One prerequisite is implemented: [`mirrored_corpus.py`](mirrored_corpus.py)
resolves a verified physical mirror while retaining original source URIs as
shuffle identities and preserving the checkpoint's catalog hash and data cursor.
It requires complete source coverage, destination object versions, and content
checksums supplied by a verified staging process; it never falls back to remote
sources. Replay tests cross an epoch boundary after deleting all original test
files and reproduce both rows and final cursor state. All **54 tests**, Ruff,
and Pyrefly pass. This validates the data-reader component, not TPU training.

Before admitting production forks, the remaining gates are:

- Implement and validate the 4B backend and full-state conversion. Preserve FP32
  parameters, Adam moments/step, all eight logical data cursors, the absolute
  token counter, and learning-rate schedule. Record CUDA RNG as provenance;
  GPU and TPU RNG streams are not bitwise interchangeable.
- After transfer approval, freeze a complete parent checkpoint per arm and
  verify the regional corpus/model copies. The rolling checkpoints recorded in
  the inventory are size/configuration evidence, not durable fork points.
- Check logits, loss, gradients, and an Adam update against the PyTorch source,
  including padding, tied embeddings, and token normalization. Validate the
  original 32-document global batch without changing model or data semantics.
- Run a bounded TPU save/restore and throughput test before production. Candidate
  placements are `v6e-8` in `us-east5-b` and `v5p-8` in `us-east5-a`: one validation
  slice first, then at most two eight-unit production slices after validation.
  The observed east5 ready slices were occupied; placement is not guaranteed.
- Wire eval-val at the existing 1B-token cadence to region-local inference and
  preserve per-protein timings. Each fork gets its own W&B/history identity and
  explicit parent step/token provenance.

## Results

### Both GPU runs training; new raw 37B evaluation — December 3

Checked at **14:51 UTC (09:51 EST)**. Raw reached **37,526,963,713 tokens /
step 236195** and prompted **13,965,175,437 / step 300742**, advancing
**1.219B / 0.383B tokens** since yesterday. Both tasks are actively running on
eight H100s each, toward unchanged 100B additional-token targets. Preemptions
rose to **172 / 183** (35 / 47 since yesterday), with zero application failures;
both current allocations have lasted about 2 hours 45 minutes. Preserve the
existing progressing dispatches. Today's fleet snapshot succeeds and reports
19 free of 512 H100s; no placement or training-code change was made.

Complete local recovery checkpoints were independently verified at raw
**step 236177 / 37.522201093B** and prompted **step 300732 / 13.964580418B**:
20 nonempty objects each, including tokenizer, indexed model weights and all
eight optimizer shards. Both evaluators are running and caught up.

| Format | Evaluated phase tokens | Step | All R-precision | Long R-precision |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1, new | 37,000,184,826 | 233802 | 0.41568 | 0.38775 |
| Prompted, unchanged | 13,000,034,526 | 281211 | 0.37417 | 0.34410 |
| Current default: exp277 1.5B | — | 266344 | 0.55375 | 0.53802 |

Raw changes by **+0.00223 all / −0.00067 long** from 36B: effectively tied at
the evaluator's approximate 0.005 resolution. Prompted has not reached its 14B
evaluation milestone. Next evaluations are **raw 38B / prompted 14B**. The
default-model dotted reference was rechecked against today's registry.

All **50 periodic checkpoints** validate against the same 97 eval-val proteins
and 100 terminated rollouts per protein: **4,850 timing rows, 97,000 metric rows,
496 worker provenance files**. The updated curve contains 54 total
pilot/interim/periodic points. Raw viral/nonviral all-range means are now
**0.37217 / 0.41855** (6 / 91 proteins); prompted remains **0.29692 / 0.37927**.
Eval-test remains untouched. An exact expanded-corpus sequence-KNN null is still
unavailable, and equal native-token counts do not imply equal protein exposure.

TPU production remains absent from W&B, with no new attempt after the recorded
a10 memory failure. The memory repair and regional periodic evaluator remain
unfinished.

### Both GPU runs advancing; raw 36B and prompted 13B evaluated — December 2

At **13:12 UTC (08:12 EST)**, raw reached **36,307,928,721 tokens / step 229688**
and prompted **13,581,716,598 / step 291922**. Both tasks are running on eight
H100s each, at **36.31% / 13.58%** of their unchanged 100B additional-token
targets. Since November 30 they advanced **2.081B / 0.845B tokens**. Both
current allocations have run about 3 hours 11 minutes after scheduler recovery.
Preemptions are 137 / 136, with zero application failures. Preserve the existing
raw a09 / prompted a11 dispatches.

Complete local checkpoints were independently verified at raw
**step 229683 / 36.307203953B** and prompted **step 291922 / 13.581716598B**:
each has 20 nonempty objects, including indexed model weights, tokenizer and
all eight optimizer shards. Both evaluators are running and caught up.

| Format | Evaluated phase tokens | Step | All R-precision | Long R-precision |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 35,000,067,783 | 219971 | 0.41331 | 0.38800 |
| contacts-v1 | 36,000,002,739 | 227484 | 0.41345 | 0.38842 |
| Prompted | 13,000,034,526 | 281211 | 0.37417 | 0.34410 |
| Current default: exp277 1.5B | — | 266344 | 0.55375 | 0.53802 |

Raw gains **0.00547 all / 0.00320 long** from 34B to 36B; its 35B and 36B
measurements are effectively tied at the evaluator's approximate 0.005 resolution.
Prompted gains **0.01409 / 0.00750** from 12B to 13B. The default reference,
rechecked today, remains higher. Different native-token counts imply different
protein exposure; these comparisons do not isolate a causal prompt effect.

All **49 periodic checkpoints** validate against the same 97 eval-val proteins
and 100 terminated rollouts per protein: **4,753 timing rows, 95,060 metric rows,
484 worker provenance files**. The updated curve contains 53 total
pilot/interim/periodic points. Latest viral/nonviral all-range means are
**0.37837 / 0.41577 raw** and **0.29692 / 0.37927 prompted** (6 / 91 proteins).
Next milestones are **raw 37B / prompted 14B**. Eval-test remains untouched;
the exact expanded-corpus sequence-KNN null remains unavailable.

TPU production remains absent from W&B; no replacement was launched after the
recorded a10 memory failure. Further memory repair and regional evaluation are
unfinished. The fleet-utilization helper also rejected a changed priority-band
record today, so no current free-capacity count is claimed and no placement
change was made. Exact GPU job-state queries succeeded.

### Both GPU runs actively training; nine new evaluations — November 30

At **19:27 UTC (14:27 EST)**, both GPU tasks were running with metrics less than
a minute old. Raw reached **34,227,186,061 tokens / step 216518** and prompted
**12,736,441,847 / step 274070**, or **34.23% / 12.74%** of their respective
100B additional-token targets. Since November 23 they advanced by
**6.305B / 2.586B tokens**. Each current allocation has lasted about 25 hours.
The existing raw a09 / prompted a11 roots have 130 / 129 preemptions and zero
application failures; preserve these progressing dispatches. RNO2A reported
44 free of 512 H100s. Both training runs continue on eight H100s each.

Complete local recovery checkpoints were independently verified at raw
**step 216506 / 34.225012202B** and prompted **step 274058 / 12.736070427B**:
20 nonempty objects each, including indexed model weights, tokenizer and all
eight optimizer shards. Both periodic evaluators are running and caught up.

| Format | Evaluated phase tokens | Step | All R-precision | Long R-precision |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 34,000,005,843 | 215263 | 0.40798 | 0.38522 |
| Prompted | 12,000,004,337 | 258811 | 0.36008 | 0.33660 |
| Current default: exp277 1.5B | — | 266344 | 0.55375 | 0.53802 |

New milestones are raw **28B through 34B** and prompted **11B / 12B**.
Relative to the previous latest scores, raw gains **0.02131 all / 0.02403 long**
(27B to 34B), and prompted gains **0.00784 / 0.01103** (10B to 12B).
The raw curve has intermediate dips; these are endpoint changes, not monotonic
gains at every checkpoint. Both remain below the default-model reference,
rechecked against the registry today. Equal native tokens imply different
protein exposure, so the curves do not isolate a causal prompt effect.

All **46 periodic checkpoints** validate against the same 97 eval-val proteins
and 100 terminated rollouts per protein: **4,462 timing rows, 89,240 metric rows,
448 worker provenance files**. The updated curve contains 50 total
pilot/interim/periodic points. Latest viral/nonviral all-range means are
**0.36057 / 0.41111 raw** and **0.26464 / 0.36638 prompted** (6 / 91 proteins).
Next milestones are **raw 35B / prompted 13B**. Eval-test remains untouched;
the exact expanded-corpus sequence-KNN null remains unavailable.

TPU training remains stopped. Validation a10 is still failed in W&B, and the
production group has no runs. Its old Iris job ID now returns not found; the
November 19 failure receipt preserves the first-microbatch memory error
(81.17G required, 80.05G available). No replacement was launched. Further
memory repair and the regional periodic evaluator remain unfinished.

### Four new evaluations; GPU jobs awaiting allocation — November 23

Checked at **21:01 UTC (16:01 EST)**. Since November 19, raw advanced by
**2.652B tokens** to **27,921,832,470 / step 176970**, and prompted advanced by
**1.167B** to **10,150,877,134 / step 219020**. Their 100B additional-token targets
are unchanged. Both Iris roots are live, but their tasks are **scheduling-gated**
after preemptions: no training computation is currently confirmed. Last metrics
were at **12:14 UTC raw / 09:42 UTC prompted** today. Preemptions are now
**107 / 102**, with zero application failures. RNO2A reports 16 free of 512 H100s;
aggregate free GPUs do not establish availability of the required whole node.
Preserve the existing a09/a11 dispatches for scheduler recovery.

Complete local recovery checkpoints were independently verified at raw
**step 176961 / 27.920506474B** and prompted **step 218988 / 10.148375321B**.
Each has 20 nonempty objects, including indexed model weights, tokenizer and all
eight optimizer shards. Both periodic evaluators are running and caught up.

| Format | Evaluated phase tokens | Step | All R-precision | Long R-precision |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 26,000,089,289 | 165082 | 0.37764 | 0.34959 |
| contacts-v1 | 27,000,104,439 | 169534 | 0.38667 | 0.36119 |
| Prompted | 9,000,008,086 | 195416 | 0.33630 | 0.30508 |
| Prompted | 10,000,061,431 | 216703 | 0.35224 | 0.32557 |
| Current default: exp277 1.5B | — | 266344 | 0.55375 | 0.53802 |

From the previous latest measurements, raw gains **0.01228 all / 0.01628 long**
(25B to 27B), and prompted gains **0.03438 / 0.03838** (8B to 10B). The default
reference remains higher. Equal native-token counts imply different protein
exposure, so these curves do not isolate a causal prompt effect.

All 37 periodic checkpoints were validated against the same 97 eval-val proteins
and 100 terminated rollouts per protein: **3,589 timing rows, 71,780 metric rows,
340 worker provenance files**. The updated plot contains 41 pilot/interim/periodic
points. Latest viral/nonviral all-range means are **0.34422 / 0.38947 raw** and
**0.28160 / 0.35690 prompted** (6 / 91 proteins). The default registry was checked
again today; next milestones are **raw 28B / prompted 11B**. Eval-test remains
untouched, and an exact expanded-corpus sequence-KNN null remains unavailable.

TPU a10 remains terminal failed from the November 19 first-microbatch OOM
(81.17G required, 80.05G available). No TPU production W&B run exists and no
replacement was launched. The further memory repair and regional periodic
evaluator remain unfinished; no TPU training progress is claimed.

### Raw 25B evaluation completed; GPU training advancing — November 19

At **14:10 UTC**, both GPU parents and both periodic evaluators were running.
Raw had reached **25,270,096,093 tokens / step 160442**; prompted had reached
**8,983,973,557 / step 195032**. These are **25.27% / 8.98%** of their respective
100B additional-token targets. Since the November 18 20:17 UTC refresh they
advanced by **428.66M / 186.11M tokens**. The existing raw a09 and prompted a11
dispatches have **44 / 30 preemptions**, respectively, and no application
failures; preserve those progressing dispatches and their local RNO2A outputs.
At 14:14 UTC, complete recovery checkpoints were independently verified at raw
**160442 / 25.270096093B** and prompted **195066 / 8.985432736B**: each has all
20 objects, including indexed model weights, tokenizer and eight optimizer shards.

| Format | Evaluated phase tokens | Step | All R-precision | Long R-precision |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 25,000,025,409 | 158417 | 0.37439 | 0.34490 |
| Prompted | 8,000,027,115 | 172743 | 0.31787 | 0.28719 |
| Current default: exp277 1.5B | — | 266344 | 0.55375 | 0.53802 |

The raw 25B result is new. Its all-range change from 24B is **−0.00104**, below
the evaluator's approximate 0.005 resolution; long-range changes by **−0.00644**.
The prompted 8B result is unchanged; next milestones are raw **26B** and prompted
**9B**. Every checkpoint uses the same 97 eval-val proteins and 100 terminated
rollouts per protein. The collector recomputed all aggregates from their
per-protein evidence and validated **33 periodic checkpoints, 3,201 timing rows,
64,020 metric rows and 292 worker provenance files**. Latest raw viral/nonviral
all-range means are **0.33189 / 0.37720** (6 / 91 proteins). Eval-test remains
untouched, and an exact expanded-corpus sequence-KNN null remains unavailable.
The updated curve contains 37 pilot/interim/periodic points and retains the
default-model dotted reference, rechecked against the registry on November 19.

The TPU continuation did receive hardware, but **a10 failed at 11:32:59 UTC**
during its first microbatch, before any optimizer update. Loading `jit_loss_fn`
required **81.17G with 80.05G available**. Explicit gradient-output sharding
passed the CPU correctness checks but did not establish hardware memory fit.
The validation gate correctly prevented production from starting; neither TPU
fork is training. The terminal job has one application failure and one
preemption. Do not repeat this configuration unchanged: compiler memory must
be reduced and the same two-update/recovery gate passed before continuation.
Evidence: [`validation_a10_failure.json`](data/tpu_forks/validation_a10_failure.json),
source `dd20bb80`, and
[validation W&B](https://wandb.ai/open-athena/MarinFold/runs/debug-exp347-qwen35-4b-contacts_v1-corpus235m-tpu-east5-a10).
The regional TPU periodic evaluator also remains unfinished.

### TPU gradient sharding fixed; gated continuation queued — November 18, 20:26 UTC

The a08 memory failure was reproduced on four emulated CPU devices: JAX's
unconstrained gradient outputs were replicated even though the input parameters
were FSDP-sharded. `tpu_training.py` now explicitly gives the gradient,
accumulator, parameters and Adam moments the original parameter layouts. For
the full 4B model, the retained gradient falls from **16.823 GB to 4.209 GB per
chip**, a **12.614 GB** reduction. This is a layout calculation, not a measured
TPU memory result. The runtime now checks actual gradient layouts and logs
their local byte count.

Four-device gradient/accumulation/Adam tests, the full-batch update reference,
PyTorch loss comparison, and exact checkpoint recovery pass at their original
tolerances. The standalone a09 test was cancelled while still pending, before
any allocation or W&B registration, to attach the continuation to its successful
gate. Replacement `/timodonnell/exp347-tpu-contacts_v1-continue-a10`, source
commit `dd20bb80`, was accepted at **20:25:36 UTC** on v5p-8 in us-east5-a.
`continue_tpu.py` runs the two-update/checkpoint-recovery gate with a hard
two-hour timeout, then starts production on the same slice only if it passes.
It never dispatches another job or changes placement. After a later Iris
preemption it reuses the successful report and restores the latest regional
training checkpoint. The outer dispatch has the approved two-week lifetime.
Allocation is still pending; no TPU optimizer update has yet been verified.

`train_tpu.py` now implements the continuous 100B-token continuation after that
gate. It restores full FP32 state directly from the latest complete regional
checkpoint, preserves all eight logical cursors and the 32-document update,
keeps two recovery generations, and emits regional BF16 HF exports and durable
evaluation requests every 1B tokens. The production update matches an independent
full-batch update on four emulated devices; abstract-state recovery is exact.
In the reduced hybrid-model probe, every inverse HF parameter mapping is exact
before BF16 casting, and a real Transformers reload reproduces the exported
tensors. The regional evaluation
worker remains unfinished; published requests do not imply completed scores.
The evidence is in `data/tpu_forks/cpu_mesh_validation.json` and
`data/tpu_forks/cpu_production_validation.json`.

Both GPU parents remain untouched and advancing. At the 20:17 UTC refresh,
raw had **24,841,432,546 tokens / step 157123** and prompted had
**8,797,865,646 / step 189877**. Latest completed eval-val measurements remain
raw 24B and prompted 8B, as reported below.

### Both GPU runs training; no new evaluation milestone — November 18

Both GPU tasks are running again. At the 19:13 UTC check, contacts-v1 had logged
**24,789,547,553 additional tokens / step 156705**, and prompted
**8,780,460,856 / step 189325**, with fresh metrics at 19:10 UTC. Since November
16 these are gains of **0.706B** and **0.745B** tokens. Both retain their **100B**
targets, eight H100s, original identities and RNO2A outputs. Scheduler preemption
counts are now 39 raw / 24 prompted, but neither root has an application failure.
The current 19:14 UTC fleet snapshot reports 175 free H100s; keep the progressing
jobs in place.

Complete regional recovery checkpoints were independently verified at raw
**step 156705 / 24,789,547,553 tokens** and prompted **step 189290 /
8,779,340,655 tokens**, including all 20 objects, indexed model weights,
tokenizer files and eight optimizer shards.

Both evaluators are running and caught up. **No new R-precision evaluation has
completed since November 16**: the next milestones are raw 25B and prompted 9B.
The latest scores remain raw **24B: 0.37543 all / 0.35135 long**, and prompted
**8B: 0.31787 / 0.28719**, each on 97 eval-val proteins with 100 terminated
rollouts. The dated plot explicitly states that no new measurements were added.
The default registry was rechecked and remains exp277 1.5B step 266344,
**0.55375 / 0.53802**; its dotted reference is unchanged.

TPU validation a08 failed November 17 at 10:39 UTC, with zero preemptions.
Full FP32 parameter/eight-shard Adam conversion completed in 509.5 seconds,
exact converted-state comparison passed, and the first microbatch completed.
Loading the fused `jit_accumulate` program for microbatch two required **70.05G**
with **68.30G** available, producing `RuntimeProgramAllocationFailure` before
any optimizer update. The fusion change did not resolve the hardware memory
limit. Unchanged retries on this profile are paused pending memory/sharding
diagnosis; neither TPU production fork is running. The failed W&B run is
[a08](https://wandb.ai/open-athena/MarinFold/runs/debug-exp347-qwen35-4b-contacts_v1-corpus235m-tpu-east5-a08).
No training-code, objective, placement or priority change was made during that
earlier 19:13 UTC status check.

### More GPU progress and evaluations; capacity waits — November 16

Both GPU arms advanced since November 13. Contacts-v1 reached **24,083,896,081
additional tokens / step 151746**, and prompted reached **8,035,831,376 / step
173832**. Their last W&B training metrics at the 19:37 UTC check were at 18:54
and 16:48 UTC, respectively. Both Iris roots remain live but their GPU tasks
are scheduling-gated after preemptions (23 raw / 17 prompted), with zero
application failures. Preserve the current dispatches for automatic recovery.
The 19:38 UTC fleet snapshot shows 24 free H100s of 512; that aggregate does
not guarantee admission of a whole eight-GPU node. Both retain their 100B-token
targets and regional RNO2A outputs.

Complete recovery checkpoints at raw **step 151745 / 24,083,632,620 tokens**
and prompted **step 173832 / 8,035,831,376 tokens** were verified: each has all
20 objects, including the indexed model weights, tokenizer and eight optimizer
shards. Both evaluators are running and caught up. Three new measurements pass
the full 97-protein, 100-terminated-rollout, timing and provenance checks:

| Format | Additional tokens | Step | All-range R | Long-range R |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 23,000,080,554 | 146419 | 0.36447 | 0.33915 |
| contacts-v1 | 24,000,124,938 | 151437 | **0.37543** | **0.35135** |
| prompted | 8,000,027,115 | 172743 | **0.31787** | **0.28719** |

Compared with the last displayed endpoints, raw gains **0.01423 / 0.01668**
all/long R from 22B to 24B; prompted gains **0.00629 / 0.00714** from 7B to 8B.
Latest viral/nonviral all-range means are **0.32940 / 0.37847** for raw and
**0.27227 / 0.32087** for prompted (6 / 91 proteins); corresponding long-range
means are **0.29575 / 0.35501** and **0.25632 / 0.28923**. Equal native-token
counts imply different protein exposure. The current-default registry was
rechecked and remains exp277 1.5B step 266344, scoring **0.55375 / 0.53802** on
the same 97 eval-val proteins. The dated plot retains that dotted reference.
There are now **36 measured checkpoints**, including **32 periodic milestones,
3,104 timing rows, 62,080 metric rows and 280 worker provenance files**.
Eval-test remains unread; the expanded-corpus sequence-KNN null is unavailable.

TPU validation a06 failed after 11 preemptions: its final attempt received HTTP
500 while fetching the source bundle. An earlier attempt reached optimizer
conversion, but no W&B run or optimizer update completed. The fused accumulation
change therefore remains unvalidated on hardware. Submission a07 was rejected
before creation by the client-date gate. Following the execution skill, only
the local Iris `BUILD_DATE` changed from October 19 to the required October 31;
a CPU canary was accepted at 19:40:16 UTC. Bounded validation
`/timodonnell/exp347-tpu-contacts_v1-validate-a08` was accepted at **19:40:43 UTC**
with the unchanged one-v5p-8, us-east5-a, two-hour profile. TPU production is
still not running. No training-code or objective change was made in this update.

### GPU recoveries advanced; three new evaluations — November 13

Both GPU recoveries have advanced beyond the November 12 resume checkpoints.
At 17:40 UTC, contacts-v1 had reached **22,021,865,569 additional tokens / step
139213**, and prompted **7,261,261,278 tokens / step 157384**. Complete local
checkpoints at raw step 139213 and prompted step 157349 (**7,259,974,363 tokens**)
were independently verified, with all 20 objects including eight optimizer
shards and tokenizer files. Raw a09 is running; prompted a11 is automatically
reacquiring capacity after a scheduler preemption. Neither has an application
failure, and both retain their 100B targets and RNO2A checkpoint destinations.

Both evaluators remain live and caught up. Three new milestones pass the complete
97-protein, 100-terminated-rollout, timing and checkpoint-provenance checks:

| Format | Additional tokens | Step | All-range R | Long-range R |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 21,000,098,154 | 133218 | 0.35716 | 0.32725 |
| contacts-v1 | 22,000,068,018 | 139024 | **0.36121** | **0.33467** |
| prompted | 7,000,047,847 | 151345 | **0.31158** | **0.28005** |

Since the previous displayed endpoints, raw improves **0.01554 / 0.01347**
all/long R from 20B to 22B, and prompted improves **0.01509 / 0.01674** from 6B
to 7B. Raw 22B versus 21B is an all-range practical tie (difference 0.00405),
with a 0.00741 long-range increase. Equal native-token counts still imply unequal
protein exposure. Latest viral/nonviral all-range means are **0.28769 / 0.36606**
for raw and **0.25644 / 0.31522** for prompted (6 / 91 proteins); corresponding
long-range means are **0.28429 / 0.33799** and **0.22811 / 0.28347**.

The dated [curve](plots/eval_val_progress.png), [SVG](plots/eval_val_progress.svg),
and [CSV](data/eval_val_progress.csv) now contain **33 measured checkpoints**.
Periodic evidence totals **29 milestones, 2,813 timing rows, 56,260 metric rows,
and 244 worker provenance files**. The current-default registry was rechecked
November 13 and remains exp277 1.5B step 266344; dotted all/long references remain
**0.55375 / 0.53802**. Eval-test remains unread.

TPU validation a05 passed full-state conversion and exact checkpoint comparison,
then completed its first microbatch before exhausting HBM on the second gradient
computation. No optimizer update completed. Gradient computation and accumulation
are now fused in one JIT with accumulator donation, avoiding a separately returned
second gradient tree. The CPU probe passes the PyTorch loss reference, full-batch
Adam comparison, different microbatch sizes, and exact checkpoint/resumed-update
checks at unchanged tolerances. Bounded validation
`/timodonnell/exp347-tpu-contacts_v1-validate-a06` was accepted at **17:45:17 UTC**
and was running at 17:48 UTC. It tests hardware memory feasibility with the same
four-document microbatch, 32-document global update, 16K context and us-east5
storage, on one v5p-8 with a two-hour limit. TPU production remains unvalidated.

### Storage failure, recovery queue, and unchanged evaluations — November 12

Both GPU parents stopped around **02:00 UTC November 11 (9 p.m. EST November 10)**
when CoreWeave rejected checkpoint multipart uploads: `Account is write suspended
for this availability zone`. Raw a08 last logged **20,864,016,335 tokens / step
132582**; prompted a10 last logged **6,743,234,473 tokens / step 147137**.
Complete recovery checkpoints remain intact at **step 132559 / 20,859,246,064
tokens** and **step 147102 / 6,741,574,856 tokens**, respectively. All 20 objects
per checkpoint, including eight optimizer shards and the tokenizer, were verified.

Current regional PUT/GET and 5 MiB multipart UploadPart probes pass. Recovery
retains eight H100s per arm, the original optimizer/cursors/W&B identities and
100B-token schedules, and all future checkpoint writes stay in RNO2A. Capacity
is constrained: the 19:20 and 19:22 UTC snapshots report only four free H100s.
Recovery roots `exp347-qwen35-4b-contacts_v1-corpus235m-100bt-a09` and
`exp347-qwen35-4b-prompted-corpus235m-100bt-a11` were accepted at **19:23:05** and
**19:25:11 UTC** at batch priority. They await allocation; submission does not
establish resumed training progress.

Both evaluators remain live and caught up. **No new evaluations completed since
November 10**, because neither arm reached its next 1B-token milestone. The latest
scores remain raw **20B: 0.34567 all / 0.32120 long**, prompted **6B: 0.29649 /
0.26331**, each on 97 eval-val proteins with 100 terminated rollouts. The plot now
prints the verification date, explicitly says no new evaluations, and labels each
endpoint with its evaluated token count. The current-default registry was checked
again and still points to exp277 1.5B step 266344; its dotted reference is unchanged.

TPU a04 failed November 11 before W&B registration or training: the Adam-step
counter was on one device while the parameters and moments spanned four. The
counter now uses explicit replication on the model mesh. A new four-device CPU
test verifies exact Orbax recovery and the next Adam update; model/loss and
microbatch parity still pass. Bounded validation **a05** was accepted at
**19:21:47 UTC November 12** on one v5p-8 in us-east5-a. Production TPU training
and the regional periodic evaluation bridge remain unfinished.

### GPU progress and 20B evaluation — November 10

Both CoreWeave parents are training. At 21:42 UTC, contacts-v1 a08 had reached
**20,588,581,468 additional tokens / step 131161**, and prompted a10 had reached
**6,643,721,012 tokens / step 144954**. Each retains its **100B additional-token**
target, eight H100s, original W&B identity, and RNO2A checkpoint destination.
Complete recovery checkpoints at raw step 131161 and prompted step 144933 were
verified, including the tokenizer and all eight optimizer shards.

Both periodic evaluators are live and caught up. The new raw 20B result passes
the full 97-target, 100-terminated-rollout, timing, and checkpoint-provenance
checks; the prompted 7B evaluation is not due yet.

| Format | Evaluated additional tokens | Checkpoint step | All-range R | Long-range R |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 20,000,079,692 | 127506 | **0.34567** | **0.32120** |
| prompted | 6,000,033,097 | 131069 | 0.29649 | 0.26331 |
| Current default: exp277 1.5B | — | 266344 | 0.55375 | 0.53802 |

The raw 20B result improves by **0.00779 / 0.01184** all/long R over 19B.
Compared with 18B, all-range is 0.00136 lower and long-range is 0.00468 higher;
both differences fall within the 0.005 practical-tie threshold. The 20B
viral/nonviral means are **0.27963 / 0.35002** all-range and
**0.24978 / 0.32591** long-range (6 / 91 proteins). Equal native-token budgets
still imply different protein exposure. Eval-test remains unread.

The [PNG](plots/eval_val_progress.png), [SVG](plots/eval_val_progress.svg), and
[CSV](data/eval_val_progress.csv) now cover **30 measured checkpoints**.
The periodic record contains **26 milestones, 2,522 timing rows, 50,440 metric
rows, and 208 worker provenance files**. Dotted lines retain the current default
reference; the model registry was rechecked on November 10 and is unchanged.
Source values and checksums remain pinned in
[data/eval_val_default_reference.json](data/eval_val_default_reference.json).

TPU validation a03 loaded all 426 FP32 parameters and eight optimizer shards,
saved the converted regional checkpoint, and completed one microbatch. It then
exhausted device memory on the second microbatch, before any optimizer update.
The bounded retry reduces the microbatch from eight documents to four, using
eight accumulation steps for the same 32-document global batch, 16K context,
token-weighted objective, eight data cursors, and original optimizer schedule.
The CPU check passes loss and Adam-state parity at the existing 2e-6 tolerances
and exact resumed-update recovery. Validation
`/timodonnell/exp347-tpu-contacts_v1-validate-a04` was accepted at **21:48:38 UTC**
on one v5p-8 slice in us-east5-a, with a two-hour limit and no automatic retries.
Neither TPU production fork is training yet; full hardware update/recovery
validation and the regional periodic evaluation bridge remain required.

### Training and evaluation recovery — November 9

Contacts-v1 continues on the original RNO2A a08 job and reached **19,473,906,821
additional tokens** at step **123,548**, 19.47% of its 100B target. Its complete
step-123534 recovery checkpoint was independently verified in the local bucket.
Prompted a09 failed on November 5 while uploading a model shard: three bounded
storage timeouts ended the process. The previous complete checkpoint, step
**133,790 / 6,166,688,646 tokens**, retains all 20 objects, including all eight
optimizer shards. Current RNO PUT/GET checks pass, and the raw parent continues
writing there. The unchanged prompted configuration was resubmitted as
`/timodonnell/exp347-qwen35-4b-prompted-corpus235m-100bt-a10` at **16:11:35 UTC**;
initial state is pending allocation. Both original W&B identities, 100B-token
budgets, and regional checkpoint roots are retained.

Both periodic evaluation drivers remain live and are caught up. Nine new
contacts-v1 milestones, 11B through 19B, passed the collector's target, rollout,
timing, aggregate, and checkpoint-provenance checks. Each uses 97 eval-val
proteins and 100 terminated rollouts:

| Format | Additional tokens | Checkpoint step | All-range R | Long-range R |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 11,000,027,981 | 69,608 | 0.29209 | 0.25775 |
| contacts-v1 | 12,000,038,417 | 77,453 | 0.30147 | 0.27212 |
| contacts-v1 | 13,000,205,448 | 82,837 | 0.31267 | 0.27641 |
| contacts-v1 | 14,000,057,291 | 89,178 | 0.31194 | 0.27831 |
| contacts-v1 | 15,000,119,442 | 96,226 | 0.31784 | 0.28906 |
| contacts-v1 | 16,000,091,018 | 100,949 | 0.33107 | 0.29403 |
| contacts-v1 | 17,000,014,465 | 108,421 | 0.33411 | 0.30294 |
| contacts-v1 | 18,000,062,164 | 114,806 | **0.34703** | **0.31652** |
| contacts-v1 | 19,000,027,107 | 119,246 | 0.33788 | 0.30936 |
| prompted (unchanged) | 6,000,033,097 | 131,069 | 0.29649 | 0.26331 |

The latest raw score gains **0.05228 / 0.06227** all/long R over 10B, but is
**0.00915 / 0.00716 lower** than the current best at 18B. This one decrease does
not establish convergence. The 19B viral/nonviral all-range means are
**0.25658 / 0.34324** (6 / 91 proteins), and long-range means are
**0.23415 / 0.31432**. Equal native-token budgets still imply different protein
exposure; these measurements do not isolate a prompting effect. Eval-test remains
unread and an exact expanded-corpus sequence-KNN null remains unavailable.

The [curve](plots/eval_val_progress.png), [SVG](plots/eval_val_progress.svg), and
[CSV](data/eval_val_progress.csv) now include 29 measured pilot/interim/periodic
checkpoints. The periodic record has **25 milestones, 2,425 timing rows, 48,500
metric rows, and 196 worker provenance files**.

Dotted horizontal lines mark the current default, **exp277 1.5B, step 266344**:
**0.55375 all-range / 0.53802 long-range R-precision** on the same 97 eval-val
proteins. The registry and original score table were checked on November 9;
[data/eval_val_default_reference.json](data/eval_val_default_reference.json) pins
the model, exact values, source commit, and score-table checksum.

The first TPU hardware gate reached four v5p chips in us-east5-a, then failed
before an optimizer update: Transformers serializes the text weights with a
`model.language_model` prefix, while the live PyTorch parameters and optimizer
use `model`. The converter now maps those names explicitly without changing the
optimizer enumeration. A real small-model `save_pretrained`/safetensors round
trip reproduces every parameter exactly; all **426** frozen 4B index entries
are accounted for. Eight-rank optimizer reconstruction still passes. The bounded
validation retry `exp347-tpu-contacts_v1-validate-a03` was accepted at
**16:13:29 UTC** with the same regional inputs and is pending allocation. **Neither TPU production fork is training yet**; full hardware
save/restore validation and the regional periodic evaluation bridge are still
required.

### Evaluators restarted and learning curves refreshed — November 5

The user explicitly authorized restarting both stopped evaluation drivers.
`/timodonnell/exp347-4b-contacts-v1-corpus235m-eval-val-a07` and
`/timodonnell/exp347-4b-prompted-corpus235m-eval-val-a06` were accepted at
18:54:21 and 18:55:05 UTC, retaining their existing W&B identities and the
1B-additional-token cadence. Each checkpoint uses 12 independent single-H100
workers at batch priority in RNO2A. Together with the two eight-H100 trainers,
this reserves at most 40 H100s, within the approved 48-GPU cap. Checkpoint and
result I/O remains local. Parallelism changes neither per-protein seeds nor the
97-protein, 100-rollout measurement contract.

Three new complete measurements are now verified:

| Format | Additional tokens | Checkpoint step | All-range R | Long-range R |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 10,000,117,732 | 64,544 | 0.28560 | 0.24710 |
| prompted | 5,000,028,978 | 109,481 | 0.28089 | 0.24608 |
| prompted | 6,000,033,097 | 131,069 | 0.29649 | 0.26331 |

Raw gains **0.01396 / 0.01429** all/long R from 9B to 10B. Prompted gains
**0.04876 / 0.05042** from 4B to 6B. At matched 6B native tokens, raw scores
0.24064 / 0.19799, so prompted leads by **0.05585 / 0.06531**. Equal native-token
counts imply different protein exposure; this is a comparison of the complete
formatting treatments, not a causal estimate of natural-language prompting.

Latest all-range viral/nonviral R is 0.23727 / 0.28879 for raw and
0.25471 / 0.29925 for prompted (six / 91 proteins). Long-range values are
0.21495 / 0.24922 and 0.21058 / 0.26678. These cuts are indicative given the
small viral subset. Eval-test remains untouched; the frozen low-MSA FoldBench
cut is outside eval-val. No new expanded-corpus sequence-KNN null is claimed.

The periodic record now has **16 complete checkpoints**, **1,552 timing rows**,
**31,040 metric rows**, and **88 worker provenance files**. Every new protein
completed all 100 rollouts. `collect_periodic_evals.py` verifies target membership,
metric coverage, per-protein timings, matching checkpoint objects across workers,
and agreement of recomputed means with committed results before importing a point.

[`plot_eval_progress.py`](plot_eval_progress.py) renders all 20 measured pilot,
interim, and periodic checkpoints as separate overall/long-range learning curves.
Zero on the x-axis is the corresponding completed 1B-token AFDB pilot; the axis
then tracks additional full-corpus native tokens. The plot includes no estimates
for unscored checkpoints and now scales its y-axis to the observed values.
Download the [PNG](plots/eval_val_progress.png), [SVG](plots/eval_val_progress.svg),
or [CSV with exact checkpoint/token provenance](data/eval_val_progress.csv).

Prompted is caught up through 6B. Contacts-v1 11B is being scored, with 12B and
13B following in the persistent driver's queue. These three checkpoints do not
yet have aggregate values and are not plotted. Both drivers continue watching
for subsequent 1B-token requests. The updated figure and small result artifacts
are published to the public HF bucket; all results remain reproducible from
committed tables. Changed Python files pass Ruff and Pyrefly, and all 11 focused
evaluation contract/aggregation/locality tests pass.

### TPU validation submitted; GPU progress — November 5

The user approved the one-time transfer on November 2. The regional staging job
`/timodonnell/exp347-tpu-east5-input-copy-a01` completed at 16:37:28 UTC that day:
**9,668 objects / 579,867,082,188 bytes**, below the approved 590 GB ceiling.
Every object was checksum-verified before publishing the regional mirror. The
[completion receipt](data/tpu_forks/transfer_complete.json), immutable
[transfer plan](data/tpu_forks/transfer_plan.json), and frozen parent receipts
([contacts-v1](data/tpu_forks/contacts_v1_parent.json),
[prompted](data/tpu_forks/prompted_parent.json)) pin the exact inputs.
The fork points are raw step **59,319 / 9,121,552,680 tokens** and prompted step
**87,360 / 4,026,058,835 tokens**. They are immutable snapshots, separate from
subsequent rolling GPU checkpoints. All future TPU corpus reads, model state,
and evaluation outputs remain under the us-east5 experiment prefix.

The text-only 4B adapter now uses the pinned MaxText implementation through its
public APIs. It maps all 426 unique HF parameters (4,205,751,296 FP32 elements)
and both Adam moments, preserving tied embeddings and the absolute token/LR
schedule. The isolated runtime is locked in `tpu_runtime/uv.lock`.
`validate_tpu_math.py` passed CPU comparisons against PyTorch for padded logits,
loss, gradients, and a clipped update with nonzero saved Adam state. Maximum
absolute logit and gradient errors were 4.77e-7 and 2.24e-8. A real eight-process
PyTorch ZeRO test verified rank-shard reconstruction. `validate_tpu_checkpoint.py`
verified exact Orbax array recovery, the same next update after restoring, and
agreement of accumulated token-weighted loss with the PyTorch reference. The
[math](data/tpu_forks/cpu_math_validation.json) and
[checkpoint](data/tpu_forks/cpu_checkpoint_validation.json) reports preserve these
results. All 61 experiment tests and the new-code Ruff/Pyrefly checks pass.
These are CPU correctness checks, not evidence of full-size TPU feasibility.

`validate_tpu_runtime.py` now loads the entire frozen state, saves a regional
initial conversion, takes two global 32-document updates, verifies replay of all
eight logical cursors, and checks exact save/restore of model and optimizer state.
It uses a separate debug W&B identity and never starts production automatically.
`launch_tpu_validation.py` submitted
[`/timodonnell/exp347-tpu-contacts_v1-validate-a02`](https://iris.oa.dev/#/job/%2Ftimodonnell%2Fexp347-tpu-contacts_v1-validate-a02)
at **16:10:07 UTC November 5**: one `v5p-8` slice (four chips), us-east5-a,
batch priority, two-hour execution limit. At 16:10:33 it was **pending allocation**.
Attempt a01 was rejected before job creation by Iris's client build-date floor;
the prescribed client metadata correction and an accepted CPU canary resolved
that submission gate. Full-state hardware validation, production continuation,
and the regional periodic-evaluation bridge remain unfinished. **Neither TPU
production fork is training yet.**

The GPU parents remain running independently. At approximately 15:46 UTC,
contacts-v1 had **13,560,384,466 tokens / step 85,112**, and prompted had
**5,979,942,174 tokens / step 130,692**. The latest completed eval-val scores
remain raw +9B **0.27164 all-range / 0.23281 long-range**, and prompted +4B
**0.24773 / 0.21288**. The two evaluation drivers now report **Terminated by user**.
Raw 10B–13B and prompted 5B requests await scores; their restart is pending
clarification of that explicit stop. No new R-precision measurement is claimed.

### Full-corpus milestones and recovery — November 2

Four more periodic evaluations completed since October 30. All thirteen
milestones (raw 1B–9B, prompted 1B–4B) now have 97 eval-val proteins with 100
terminated rollouts each and no unfinished samples. The new measurements are:

| Format | Additional tokens | Checkpoint step | All-range R | Long-range R |
| --- | ---: | ---: | ---: | ---: |
| contacts-v1 | 7,000,102,028 | 46,036 | 0.25001 | 0.21102 |
| contacts-v1 | 8,000,223,033 | 50,484 | 0.26617 | 0.22886 |
| contacts-v1 | 9,000,147,334 | 58,458 | 0.27164 | 0.23281 |
| prompted | 4,000,013,818 | 86,491 | 0.24773 | 0.21288 |

Raw improved by 0.03099 all-range / 0.03481 long-range R from 6B to 9B;
the earlier 5B–6B tie did not establish a plateau. Prompted improved by
0.01333 / 0.01521 from 3B to 4B. At matched 4B native tokens, raw scores
0.21607 / 0.17332, so prompted leads by 0.03166 / 0.03956. Unequal protein
exposure still prevents a causal format claim. Both remain below exp232 m2-p06
(0.51980 / 0.50173), and an exact sequence-KNN null over the expanded training
corpus remains unavailable. Eval-test has not been read.

Latest all-range viral / nonviral R is 0.23250 / 0.27422 for raw and
0.21853 / 0.24966 for prompted (six / 91 proteins). Long-range values are
0.19162 / 0.23552 and 0.18675 / 0.21460. The complete periodic record now holds
1,261 timing rows, 25,220 metric rows, and 52 worker provenance files. All new
aggregates were recomputed from the per-protein tables and matched their committed
results. The learning curve includes every completed milestone.

Both training roots stopped again on November 1 at 11:20–11:21 UTC when RNO
object storage rejected writes with `Account is write suspended for this
availability zone`. Last logged progress was raw 9,111,332,532 tokens and
prompted 4,022,572,105 tokens. On November 2, complete local checkpoints were
independently verified at raw step 59,222 / 9,107,670,999 tokens and prompted
step 87,225 / 4,021,851,548 tokens. Each retains all 20 objects: FP32 model,
tokenizer, eight optimizer/cursor shards, and matching completion/resume markers.

Regional PUT/GET and a 5 MiB multipart UploadPart probe now pass. Recovery uses
the same local full states, run identities, 100B-token targets, eight H100s per
arm, and 1B eval-val cadence. Replacement roots
`/timodonnell/exp347-qwen35-4b-contacts_v1-corpus235m-100bt-a08` and
`/timodonnell/exp347-qwen35-4b-prompted-corpus235m-100bt-a09` were accepted on
November 2 at 14:30:26 and 14:32:33 UTC. Both resumed optimizer updates and saved
new complete local checkpoints, independently verified at raw step 59,223 /
9,107,834,590 tokens and prompted step 87,226 / 4,021,881,608 tokens. Both Iris
and W&B report running. Both evaluation drivers remain live and have
completed their request queues. The TPU fork is still in preparation: its
590 GB transfer approval is pending, and the 4B backend/converter remain
unimplemented. No TPU dispatch or bulk transfer has occurred.

### Full-corpus milestones — October 30

All nine periodic requests through raw 6B and prompted 3B additional tokens have
complete eval-val results: 97 proteins, 100 terminated rollouts each, and zero
unfinished samples. The saved tables contain 873 timing rows and 17,460 metric
rows; recomputed means match the committed aggregates and W&B values.

| Additional tokens | contacts-v1 all / long R | Prompted all / long R |
| ---: | ---: | ---: |
| 1B | 0.15271 / 0.11146 | 0.14316 / 0.10781 |
| 2B | 0.18186 / 0.13565 | 0.19661 / 0.15458 |
| 3B | 0.20366 / 0.16031 | 0.23440 / 0.19767 |
| 4B | 0.21607 / 0.17332 | — |
| 5B | 0.24012 / 0.20120 | — |
| 6B | 0.24064 / 0.19799 | — |

Both improve substantially over their pilots. At 3B native tokens prompted leads
by 0.03074 all-range and 0.03737 long-range R, although tokenization and protein
exposure differ between formats. Raw 5B and 6B are tied within the approximately
0.005 evaluation resolution; this is too early to establish a plateau. The latest
scores remain below the existing exp232 m2-p06 result (0.51980 / 0.50173).
The AFDB sequence-KNN result above is context only: it is not an exact null over
the expanded 235M-document training corpus, which has not been computed here.

At the latest checkpoints, all-range viral / nonviral R is 0.19308 / 0.24378
for raw and 0.21119 / 0.23593 for prompted (six / 91 proteins). Long-range values
are 0.15834 / 0.20061 and 0.18088 / 0.19878. The low-MSA-depth FoldBench cut
belongs to eval-test and remains unread. Metrics, timings, four-worker provenance,
dispatches, exact checkpoint identities, and viral splits are saved under
[`data/eval_val_periodic`](data/eval_val_periodic).

Both training roots stopped October 27 at 12:35–12:37 UTC when CoreWeave rejected
checkpoint writes: `Account is write suspended for this availability zone`.
Their final observed token counts were 6,709,343,269 and 3,154,711,265; the last
complete recoverable checkpoints are steps 44,293 / 6,705,498,958 tokens and
67,797 / 3,152,923,970 tokens. Each checkpoint's model, tokenizer, eight optimizer
shards, and matching completion/resume markers were verified on October 30.
RNO read/write and multipart-upload checks now pass. Recovery retains local
checkpoints, the original run identities, 100B-token targets, and 1B eval cadence.
Replacement roots raw `a07` and prompted `a08` were accepted at 20:16 and
20:18 UTC on October 30. Both subsequently resumed training. During TPU-fork
preflight, complete new checkpoints were observed at raw step 44,335 /
6,712,328,231 tokens and prompted step 67,970 / 3,163,472,520 tokens, each with
20 objects totaling 50.49 GB in RNO2A. The TPU fork request leaves these GPU
parents running.
Both persistent evaluation drivers remain live with their current request queues
fully scored. No model-training or evaluation semantics changed for this recovery.

### Pilot results

As of **2026-10-05 13:25 UTC**, five production trials have finished their
approximately 1B-token budgets. Both Iris and W&B report successful completion.
Their final completion markers, eight optimizer shards, model/tokenizer files,
and BF16 inference exports were verified directly in co-located storage on
October 5. Contacts-v1 finishes at step 6496; prompted finishes at step 22268.
The 320 per-protein timing rows from these final validation passes are included
in [`data/timings.csv`](data/timings.csv).
The 2B prompted trial stopped on October 3 after a distributed communication
timeout at step 1809 (79.61M tokens). A replacement attempt was submitted on
October 5, restored step 1773 (78,142,147 retained tokens), and completed its
first resumed update under the same run identity.

Validation below uses the same 64 held-out AFDB documents. Lower contact-token
negative log likelihood (NLL) is better **within each format**. The incomplete
2B prompted result is not a matched-budget comparison.

| Model | Format | Training tokens | Initial NLL | Latest NLL | Training status |
| --- | --- | ---: | ---: | ---: | --- |
| 0.8B | contacts-v1 | 1,000,038,409 | 0.70685 | 0.51342 | Finished |
| 2B | contacts-v1 | 1,000,038,409 | 0.69876 | 0.50577 | Finished |
| 4B | contacts-v1 | 1,000,038,409 | 0.69670 | 0.49301 | Finished |
| 0.8B | prompted | 1,000,005,730 | 1.48312 | 1.15186 | Finished |
| 2B | prompted | 79,608,805 before failure | 1.46629 | 1.22514 at 77.14M tokens | Resumed from 78.14M |
| 4B | prompted | 1,000,005,730 | 1.44411 | 1.06211 | Finished |

The completed trials favor larger models on this likelihood diagnostic.

The two 4B pilots were evaluated on all 97 eval-val proteins on October 5,
with 100 completed rollouts per protein and no unfinished samples:

| 4B format, after 1B tokens | All-range R-precision | Long-range R-precision |
| --- | ---: | ---: |
| contacts-v1 | 0.14010 | 0.10083 |
| prompted | 0.14350 | 0.09894 |

The format differences are below the approximately 0.005 evaluation resolution.
These starting points are substantially below the existing exp232 m2-p06 model
(0.51980 / 0.50173 on the same set). The full decontaminated AFDB sequence-KNN
null is 0.40715 / 0.39211; that is corpus-level context, not an exact null for
the pilots' 512-shard training subset. No pretrained-transfer advantage is
established. Equal native-token budgets also expose the two formats to different
numbers of proteins.

The six viral targets score all-range R=0.12826 / 0.12572 for raw / prompted;
the 91 nonviral targets score 0.14088 / 0.14467. The viral sample is small.
The frozen low-MSA-depth natural FoldBench cut belongs to eval-test, so it is
not read for this eval-val-only experiment. One prompted sample on `7xp9_A`
needed prefix-preserving continuation; all 9,700 final samples per arm terminated.
[`data/eval_val_pilot`](data/eval_val_pilot) contains the complete metric and
timing tables; `summarize_eval_val.py` regenerates the viral split. These tables
and the E8 reference are also in the
[public HF bucket](https://huggingface.co/buckets/open-athena/MarinFold),
published by `publish_to_hf.py`.

### Interim full-corpus evaluation — October 21

Both preserved checkpoints completed **97 proteins × 100 rollouts**, with zero
unfinished samples and all 1,940 metric rows per arm. Token counts below are
**additional full-corpus training**, after the respective approximately 1B-token
AFDB pilots. The 235,490,905-document source pool is before training filters.

| 4B format | Checkpoint step | Additional tokens | All-range R | Long-range R | Change from pilot, all / long |
| --- | ---: | ---: | ---: | ---: | ---: |
| contacts-v1 | 4,620 | 498,970,942 | 0.14481 | 0.10787 | +0.00471 / +0.00704 |
| prompted | 12,051 | 450,586,475 | 0.15239 | 0.10738 | +0.00889 / +0.00844 |

Accuracy remains low, with modest numerical gains over the pilots. The raw
all-range increase is below the approximately 0.005 evaluation resolution.
Long-range scores are tied at that resolution. The two checkpoints have different
native-token exposure, and the formats encode different numbers of proteins per
token; this does not establish a causal format or pretrained-transfer advantage.
These measurements cover only about 0.45–0.50% of each 100B-token continuation.

All-range viral R is 0.13019 raw / 0.12634 prompted (six proteins), and nonviral
R is 0.14578 / 0.15411 (91 proteins). One prompted rollout required two
prefix-preserving continuation rounds; all 9,700 final rollouts per arm
terminated. No raw rollout needed continuation. Eval-test remains untouched.

[`data/eval_val_interim_20261021`](data/eval_val_interim_20261021) contains the
summaries, complete metric and timing CSVs, 12-worker dispatch records, per-worker
checkpoint/code provenance, and viral strata. `summarize_eval_val.py --root
data/eval_val_interim_20261021` regenerates the strata. The same small artifacts
are published under `data/exp347-qwen-base-contacts/data/eval_val_interim_20261021/`
in the public HF bucket. The immutable BF16 model/tokenizer exports remain at
`s3://marin-us-east-02a/MarinFold/exp347_qwen_base_contacts/checkpoints/<training-run>/hf/step-<N>/`.
Results are committed to the existing periodic evaluation queue and W&B runs:
[raw](https://wandb.ai/open-athena/MarinFold/runs/exp347-4b-contacts-v1-corpus235m-eval-val)
and [prompted](https://wandb.ai/open-athena/MarinFold/runs/exp347-4b-prompted-corpus235m-eval-val).
The regular schedule remains one evaluation per additional 1B tokens.

![4B eval-val progression](plots/eval_val_progress.png)

The one-shard data smoke succeeded on 2026-10-02:
`/timodonnell/exp347-data-smoke-a01`. Of 1,887 source rows, 98 exceeded 16K and one
had no contacts. The retained 1,766 training / 22 validation rows preserve all
contact information. Training text contains 11,302,406 contacts-v1 tokens versus
3,244,662 prompted tokens (3.48x expansion for contacts-v1). These numbers describe
the smoke shard, not the complete corpus.

Full preprocessing completed as `/timodonnell/exp347-prepare-a01`; the
per-shard source hashes and counts are committed in [`data/manifest.json`](data/manifest.json).
From 981,860 source rows, it excluded 50,220 over-length rows (5.11%) and 1,794
empty-contact rows. The shared pool has **920,611 training** and **9,235 validation**
documents, containing 151,261,429 training contacts. The native-token totals are
**4,493,121,575 contacts-v1** and **1,289,984,389 prompted**. Each 1B-token arm can
finish without a second corpus pass, although protein exposure differs by format.
The pinned 0.8B and 2B checkpoints were staged successfully by
`/timodonnell/exp347-stage-small-a02` and their tokenizers are exactly equal.
The first GPU attempt was preempted during dependency compilation. The pinned
upstream CUDA wheel removed that build; attempt
`/timodonnell/exp347-qwen35-0p8b-contacts_v1-smoke-a02` then completed successfully.
It processed 137,698 tokens in four optimizer steps, saved all eight optimizer
shards and model/tokenizer artifacts, and reached 45,007 tokens/s in the last step
with 12.53 GB peak allocated GPU memory. The [smoke W&B run](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-0p8b-contacts_v1-smoke)
has initial/final contact-continuation validation metrics. These tiny smoke values
are engineering checks, not contact-accuracy results. Attempt a03 restored that state, exactly reproduced its validation NLL,
performed step 5 (174,050 cumulative smoke tokens), and saved another checkpoint.

The 2B prompted smoke also completed as
`/timodonnell/exp347-qwen35-2b-prompted-smoke-a01`
([W&B](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-2b-prompted-smoke)).
It processed 109,508 tokens in ten steps, used 29.09 GB peak allocated memory,
and saved its model, tokenizer, and eight optimizer shards at step 10.
The 2B contacts-v1 smoke completed as
`/timodonnell/exp347-qwen35-2b-contacts_v1-smoke-a01`
([W&B](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-2b-contacts_v1-smoke)).
Its step-4 checkpoint contains 137,698 training tokens; peak allocated memory
was 28.74 GB. Both 2B checkpoint directories and all rank shards were verified.

Fifteen document/cursor/output-parser/export/distributed-update tests, eight capacity-helper tests, Ruff,
and Pyrefly passed. A two-rank CPU numerical check also confirmed that the
accumulated gradients match a single globally token-weighted reference loss.
Measured per-input validation times are retained in [`data/timings.csv`](data/timings.csv).

## Conclusion

Five of six pilot training trials have completed. Larger models have lower
validation contact-token NLL within each format. The two 4B pilots have similar,
low pilot eval-val R-precision (0.14010 / 0.14350 overall). At 9B / 4B additional
full-corpus tokens, overall R reaches 0.27164 / 0.24773 and long-range R reaches
0.23281 / 0.21288. Prompted leads at the matched 4B native-token point, but unequal
protein exposure prevents isolating a causal format advantage. Both remain below
the existing exp232 model. Both 4B continuations retain their 100B-token
targets and periodic eval-val scoring. The matched-budget 2B prompted result
remains outstanding.

## Production training

The 0.8B contacts-v1 arm was launched as
`/timodonnell/exp347-qwen35-0p8b-contacts_v1-1bt-a01`
([W&B](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-0p8b-contacts_v1-1bt)).
The first 17 steps processed 2.63M tokens; steady early steps reached about
39–53K tokens/s over eight H100s. Validation at initialization uses 64 documents
from the held-out sequence clusters. This is a running experiment, not a final
result. At step 250 (36.92M tokens), contact-continuation validation NLL fell
from 0.70685 to 0.59605. This measures held-out likelihood, not contact accuracy.

The 0.8B prompted and both 2B arms have also been launched with the same
1B-token budget:
[0.8B prompted W&B](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-0p8b-prompted-1bt),
[2B contacts-v1 Iris job](https://iris.oa.dev/#/job/%2Ftimodonnell%2Fexp347-qwen35-2b-contacts_v1-1bt-a01),
[2B prompted W&B](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-2b-prompted-1bt).
The user approved the remaining 4B transfer on 2026-10-02. Job
`/timodonnell/exp347-stage-4b-a01` staged 9,342,808,116 bytes and verified exact
tokenizer equality across all three sizes. The revision and file checksums are
retained in [`data/model_staging_4b.json`](data/model_staging_4b.json).
The 4B training/checkpoint smoke completed as
`/timodonnell/exp347-qwen35-4b-contacts_v1-smoke-a01`
([W&B](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-4b-contacts_v1-smoke)).
It processed 137,698 tokens, used 54.69 GB peak allocated GPU memory, and saved a
step-4 checkpoint. All 29 checkpoint files were verified, including model,
tokenizer, BF16 export, and eight optimizer shards.

![In-progress validation likelihood curves](plots/validation_nll.png)

[`collect_metrics.py`](collect_metrics.py) plots the committed
[`data/learning_curves.csv`](data/learning_curves.csv), and its optional refresh
mode retrieves the latest production histories from W&B. The two formats use
different tokenizations of the contacts, so their token NLLs are not directly
comparable. The refreshed October 5 plot includes final results for five trials
and partial results for 2B prompted. Replayed steps after preemption remain in
the recorded histories.

The 2B prompted root a03 failed at 2026-10-03 00:13 UTC after a 600-second
scalar ALLREDUCE timeout. Ranks 4 and 6 had not enqueued that collective; no
preceding OOM was recorded. The underlying cause is unresolved. Since the other
five trials completed with the same training code, a single controlled resume
was submitted as a04 on October 5. It retains the original budget and settings,
and requests eight H100s at batch priority. A repeated failure requires further
diagnosis before another retry.

The latest Iris roots are `/timodonnell/` followed by:

| Model | contacts-v1 | Prompted |
| --- | --- | --- |
| 0.8B | `exp347-qwen35-0p8b-contacts_v1-1bt-a03` | `exp347-qwen35-0p8b-prompted-1bt-a04` |
| 2B | `exp347-qwen35-2b-contacts_v1-1bt-a03` | `exp347-qwen35-2b-prompted-1bt-a04` |
| 4B | `exp347-qwen35-4b-contacts_v1-1bt-a04` | `exp347-qwen35-4b-prompted-1bt-a04` |

Both 4B W&B identities are registered:
[contacts-v1](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-4b-contacts_v1-1bt)
and [prompted](https://wandb.ai/open-athena/MarinFold/runs/exp347-qwen35-4b-prompted-1bt).
The first 4B raw production attempt saved step one, then exhausted GPU memory
in Liger's weight-gradient allocation on step two. Later NVLink errors were
secondary. Preserving [DDP gradient bucket views](https://docs.pytorch.org/docs/2.10/generated/torch.nn.parallel.DistributedDataParallel.html)
and enabling [expandable allocator segments](https://docs.pytorch.org/docs/2.10/notes/cuda.html)
allowed attempt a02 to reach step 21 at roughly 27-34K tokens/s, before another
preemption. A two-process sharded-AdamW test verifies multiple accumulated
updates against a single global reference.

Repeated short allocations erased work before the original 15-minute and later
five-minute checkpoints. All current bundles save after the first update of
EVERY attempt and every two minutes. Skipping redundant restored-step validation
exposed an accidental dependency on validation to set training mode: the backbone
now explicitly enters training mode at construction, retaining activation
checkpointing. A real HF save/load regression test covers this path. The latest
bundles contain both fixes. Trial identities, data, batch size, objective, and
budgets remain fixed.

The shorter cadence has produced new durable checkpoints for the 0.8B prompted
and 2B raw arms, which had previously kept restarting from zero. W&B high-water
progress can exceed the most recent durable checkpoint, so it must not be read
as retained progress. The 2B prompted validation NLL fell from 1.46629 initially
to about 1.2375 at step 1250; this is held-out likelihood, not contact accuracy.

Read-only node inspection found that aggregate free-GPU counts included cordoned
nodes. The launcher permits a CPU reservation of 32 (four threads per rank), but
this does not resolve admission when no schedulable whole GPU node is available.

The BF16 export now preserves tied embedding/output tensors. Save/reload tests
cover both tied and untied Qwen configurations and exact BF16 values. The initial 0.8B/2B smoke exports predate this correction;
any publication of those exports must re-export their FP32 model with the
corrected exporter. Updated production bundles include the correction.

[`rollout_validation.py`](rollout_validation.py) provides a separate greedy
completion diagnostic on those held-out AFDB documents, retaining each output,
invalid/duplicate pair count, token-cap flag, precision/recall/F1, and timing. It
is explicitly not the established FoldBench rollout-plus-resample benchmark and
its numbers must not be compared to that benchmark's R-precision.
The eight-protein-per-format generation canary,
`/timodonnell/exp347-generation-smoke-a02`, completed using the saved 2B smoke
checkpoints and a deliberately short 256-token cap. All 16 generations hit that
cap and produced zero valid contact pairs (F1 zero): prompted outputs repeated
`100 100`, while raw outputs continued position symbols. The code path runs, but
these approximately 100K-token smoke models do not demonstrate contact prediction.
Results are in [`data/generation_canary_metrics.csv`](data/generation_canary_metrics.csv),
with measured inference times in the timing CSV. Full-budget models need longer
completion evaluation before an accuracy comparison can be made.
