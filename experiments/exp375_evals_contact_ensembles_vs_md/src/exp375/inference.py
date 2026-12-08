# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Batched contacts-v1 rollouts on MPS/CPU, reusing upstream MarinFold code.

Reused from upstream (imported, not reimplemented):
  * model resolution / download:  marinfold.registry.resolve_model
  * model + tokenizer loading:    marinfold.inference._transformers.TransformersBackend
  * document format / prompt:     contacts_v1.inference.prefix_and_positions (build_document,
                                  deterministic in `entry_id`, incl. the random ring offset
                                  and the shuffled sequence-section order)
  * stop token, token budget:     contacts_v1.vocab.END_TOKEN, inference._ROLLOUT_* constants
  * parsing:                      contacts_v1.read.live_contacts (+ the same position->sequence
                                  mapping and |i-j|>=6 / dedup rules as _rollout_score_matrix)

Deliberately NOT reused: TransformersBackend.sample_completions.  With top_k=0 it simply omits
`top_k` from generate(), and transformers' GenerationConfig default is top_k=50 (the checkpoint
ships no generation_config.json), so "top_k=0" there silently still truncates to top-50.  We call
model.generate() ourselves with top_k=0 / top_p=1.0 / T=1.0 / repetition_penalty=1.0 explicit, and
`check_sampling_is_pure()` asserts that the resulting logits-processor list is empty.
"""

import time
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import torch

from exp375.schema import BatchResult
from exp375.stepparse import parse_steps
from transformers import LogitsProcessor, LogitsProcessorList
from marinfold.registry import resolve_model, resolve_model_entry
from marinfold.document_structures.contacts_v1 import inference as up_inf
from marinfold.document_structures.contacts_v1.parse import residues_from_sequence
from marinfold.document_structures.contacts_v1.read import live_contacts, iter_structure_statements
from marinfold.document_structures.contacts_v1.vocab import CONTEXT_LENGTH, END_TOKEN
from marinfold.inference._transformers import TransformersBackend
import copy
from exp375.stepparse import STEP_KEYS
import hashlib

MIN_SEQ_SEP = 6


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 == disabled (HF semantics, verified by check_sampling_is_pure)
    repetition_penalty: float = 1.0
    min_seq_separation: int = MIN_SEQ_SEP


def doc_entry_id(protein_id: str, base_seed: int, sample_index: int) -> str:
    """Seed string for upstream build_document (-> random ring offset + statement order).
    Upstream rollout uses f"{entry_id}:r{r}"; we add base_seed so different base seeds differ."""
    return f"{protein_id}:b{base_seed}:r{sample_index}"


def max_new_tokens_for(seq_len: int, prefix_len: int) -> int:
    # identical to up_inf._rollout_score_matrix with min_new_contacts=None
    return min(
        CONTEXT_LENGTH - prefix_len,
        up_inf._ROLLOUT_TOKENS_PER_RESIDUE * seq_len + up_inf._ROLLOUT_TOKENS_CONSTANT,
    )


class StepObserver(LogitsProcessor):
    """Observe-only: records, per generation step, the entropy of the next-token distribution and
    the log-prob of the token that was then sampled.  Returns `scores` unchanged (same object) and
    consumes no RNG, so sampling is untouched.  The sampled token of step t is only known at call
    t+1 (it is input_ids[:, -1]); `finalize(last_tokens)` closes the last step.
    Everything stays on device (no per-step sync).

    generate() runs a caller's processor before the temperature, top-k and top-p warpers.  The
    scores seen here are thus the sampled distribution only when those warpers are off (T=1,
    top_k=0, top_p=1).  RolloutEngine refuses step recording with other settings."""

    def __init__(self):
        self.ent, self.lps = [], []
        self._prev = None

    def __call__(self, input_ids, scores):
        if self._prev is not None:
            self.lps.append(self._prev.gather(1, input_ids[:, -1:]).squeeze(1))
        lp = torch.log_softmax(scores.float(), dim=-1)
        p = lp.exp()
        self.ent.append(-torch.where(p > 0, p * lp, torch.zeros_like(p)).sum(-1))
        self._prev = lp
        return scores

    def finalize(self, last_tokens):
        self.lps.append(self._prev.gather(1, last_tokens[:, None]).squeeze(1))
        self._prev = None
        # [steps, B] float32 each
        return torch.stack(self.lps), torch.stack(self.ent)


class RolloutEngine:
    def __init__(self, model: str | None = None, dtype: str = "bfloat16",
                 device: str | None = None, sampling: Sampling = Sampling(), record_steps: bool = False):
        if record_steps and (sampling.temperature, sampling.top_p, sampling.top_k) != (1.0, 1.0, 0):
            raise ValueError("record_steps needs temperature=1, top_p=1 and top_k=0: generate() applies those "
                             "warpers after StepObserver, so the recorded log-probs would not be those of the "
                             f"sampled distribution (got {sampling})")
        t0 = time.perf_counter()
        self.entry = None if (model and Path(model).is_dir()) else resolve_model_entry(model)
        self.model_path = resolve_model(model)
        t1 = time.perf_counter()
        self.backend = TransformersBackend(self.model_path, dtype=dtype, device=device)
        t2 = time.perf_counter()
        self.load_timings = {"resolve_s": t1 - t0, "load_s": t2 - t1}
        self.dtype = dtype
        self.device = self.backend.device
        self.tokenizer = self.backend.tokenizer
        self.model = self.backend._model
        self.sampling = sampling
        self.record_steps = record_steps
        self.tok_table = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        self.stop_id = up_inf._token_id(self.tokenizer, END_TOKEN)
        self.check_sampling_is_pure()

    # -- sampling-semantics guard -------------------------------------------------------
    def _gen_kwargs(self, max_new: int) -> dict:
        s = self.sampling
        return dict(do_sample=True, temperature=s.temperature, top_p=s.top_p, top_k=s.top_k,
                    repetition_penalty=s.repetition_penalty, max_new_tokens=max_new,
                    pad_token_id=self.stop_id, eos_token_id=self.stop_id)

    def check_sampling_is_pure(self) -> list:
        """Assert generate() would apply NO logits processors/warpers (pure ancestral sampling)
        when Sampling is T=1, top_p=1, top_k=0, rep_penalty=1.  Returns the processor list."""
        gc = self.model.generation_config
        gc = copy.deepcopy(gc)
        for k, v in self._gen_kwargs(8).items():
            setattr(gc, k, v)
        ids = torch.zeros((1, 4), dtype=torch.long, device=self.device)
        lp = self.model._get_logits_processor(
            gc, input_ids_seq_length=4, encoder_input_ids=ids, prefix_allowed_tokens_fn=None,
            logits_processor=[], device=ids.device)
        names = [type(p).__name__ for p in lp]
        self.processors = names
        pure = self.sampling == Sampling()
        # config.json carries begin_suppress_tokens=[0,1] which becomes a processor that masks
        # token ids 0,1 at the FIRST generated step only. Upstream has the same processor, so it is
        # kept for parity (it just forbids the first generated token being pad/id-1).
        extra = [n for n in names if n != "SuppressTokensAtBeginLogitsProcessor"]
        if pure and extra:
            raise RuntimeError(f"expected no truncating/temperature processors, got {names}")
        return names

    # -- prompts ------------------------------------------------------------------------
    def build_prompts(self, protein_id: str, sequence: str, sample_indices, base_seed: int):
        residues = residues_from_sequence(sequence)
        structure = up_inf.structure_from_sequence(sequence, entry_id=protein_id)
        prefixes, pos_maps, ids = [], [], []
        L = None
        for k in sample_indices:
            eid = doc_entry_id(protein_id, base_seed, int(k))
            built = up_inf.prefix_and_positions(structure, entry_id=eid)
            if built is None:
                raise ValueError(f"{protein_id}: cannot serialize ({len(residues)} residues)")
            prefix, seq_positions, L = built
            prefixes.append(self.tokenizer.encode(prefix, add_special_tokens=False))
            pos_maps.append({pos: i for i, pos in enumerate(seq_positions)})
            ids.append(eid)
        if len({len(p) for p in prefixes}) != 1:
            raise RuntimeError("prefix lengths differ within a batch (unexpected)")
        return prefixes, pos_maps, L, ids

    # -- one batch ----------------------------------------------------------------------
    @torch.inference_mode()
    def rollout_batch(self, protein_id: str, sequence: str, sample_indices, base_seed: int,
                      batch_seed: int) -> BatchResult:
        t0 = time.perf_counter()
        prefixes, pos_maps, L, ids = self.build_prompts(protein_id, sequence, sample_indices, base_seed)
        prefix_len = len(prefixes[0])
        max_new = max_new_tokens_for(L, prefix_len)
        input_ids = torch.tensor(prefixes, dtype=torch.long, device=self.device)
        attn = torch.ones_like(input_ids)
        torch.manual_seed(batch_seed)  # seeds CPU + MPS generators
        t1 = time.perf_counter()
        obs = StepObserver() if self.record_steps else None
        kw = dict(logits_processor=LogitsProcessorList([obs])) if obs else {}
        out = self.model.generate(input_ids, attention_mask=attn, **self._gen_kwargs(max_new), **kw)
        if self.device == "mps":
            torch.mps.synchronize()
        t2 = time.perf_counter()
        gen = out[:, prefix_len:].cpu().numpy()
        if obs is not None:
            lps_t, ent_t = obs.finalize(out[:, -1])
            lps_np = lps_t.T.cpu().numpy(); ent_np = ent_t.T.cpu().numpy()   # [B, steps]
            assert lps_np.shape[1] == gen.shape[1], (lps_np.shape, gen.shape)
            tok_id, tok_lp, tok_ent, tok_off = [], [], [], [0]
            st_acc = {}; st_off = [0]

        n = len(prefixes)
        contacts_all, offsets = [], [0]
        ntok = np.zeros(n, np.int32); fin = np.zeros(n, bool)
        nst = np.zeros(n, np.int32); nnear = np.zeros(n, np.int32)
        ninv = np.zeros(n, np.int32); ndup = np.zeros(n, np.int32)
        for r in range(n):
            row = gen[r].tolist()
            if self.stop_id in row:
                cut = row.index(self.stop_id)
                fin[r] = True
                ntok[r] = cut + 1
                row = row[:cut]
            else:
                ntok[r] = len(row)
            text = self.tokenizer.decode(row, skip_special_tokens=False)
            seen: set = set()
            pm = pos_maps[r]
            raw = sum(1 for k, _, _ in iter_structure_statements(text) if k == "contact")
            live = live_contacts(text)  # folds retractions, collapses (a,b)/(b,a) repeats
            nst[r] = raw
            ndup[r] = raw - len(live)
            for a, b in live:
                ia, ib = pm.get(a), pm.get(b)
                if ia is None or ib is None or ia == ib:
                    ninv[r] += 1
                    continue
                lo, hi = (ia, ib) if ia < ib else (ib, ia)
                if hi - lo < self.sampling.min_seq_separation:
                    nnear[r] += 1
                    continue
                seen.add((lo, hi))
            arr = np.array(sorted(seen), dtype=np.int32).reshape(-1, 2)
            if obs is not None:
                nt = int(ntok[r])
                ids_r = gen[r, :nt]
                tok_id.append(ids_r.astype(np.uint16))
                tok_lp.append(lps_np[r, :nt].astype(np.float16))
                tok_ent.append(ent_np[r, :nt].astype(np.float16))
                tok_off.append(tok_off[-1] + nt)
                sa, final = parse_steps([self.tok_table[i] for i in row], pm, self.sampling.min_seq_separation)
                if final != sorted(seen):
                    raise RuntimeError(f"step parse disagrees with sorted-set parse (rollout {r})")
                for k_, v_ in sa.items():
                    st_acc.setdefault(k_, []).append(v_)
                st_off.append(st_off[-1] + len(sa["st_kind"]))
            contacts_all.append(arr)
            offsets.append(offsets[-1] + len(arr))
        t3 = time.perf_counter()
        steps = None
        if obs is not None:
            cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)
            steps = dict(tok_offsets=np.asarray(tok_off, np.int64), tok_id=cat(tok_id, np.uint16),
                         tok_logprob=cat(tok_lp, np.float16), tok_entropy=cat(tok_ent, np.float16),
                         st_offsets=np.asarray(st_off, np.int64))
            for k_ in STEP_KEYS:
                steps[k_] = np.concatenate(st_acc[k_])
        contacts = np.concatenate(contacts_all) if contacts_all else np.zeros((0, 2), np.int32)
        return BatchResult(
            sample_index=np.asarray(list(sample_indices), np.int64),
            offsets=np.asarray(offsets, np.int64), contacts=contacts.astype(np.int32),
            n_generated_tokens=ntok, finished=fin, n_statements=nst, n_dropped_near=nnear,
            n_dropped_invalid=ninv, n_duplicates=ndup, doc_entry_ids=ids,
            steps=steps,
            timings=dict(prompt_s=t1 - t0, generate_s=t2 - t1, parse_s=t3 - t2, total_s=t3 - t0,
                         prefix_len=prefix_len, max_new_tokens=max_new, seq_len=L,
                         padded_steps=int(gen.shape[1])))

    def revision(self) -> str:
        """Bucket is flat (no git revision): pin = step dir name + safetensors index sha256."""
        idx = Path(self.model_path) / "model.safetensors.index.json"
        h = hashlib.sha256(idx.read_bytes()).hexdigest()[:16] if idx.exists() else "na"
        return f"{Path(self.model_path).name}@index-sha256:{h}"

    def describe(self) -> dict:
        return dict(model_path=str(self.model_path), dtype=self.dtype, device=self.device,
                    sampling=asdict(self.sampling), logits_processors=self.processors,
                    stop_id=self.stop_id, load_timings=self.load_timings)
