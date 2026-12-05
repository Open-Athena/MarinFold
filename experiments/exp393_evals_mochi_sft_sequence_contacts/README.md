---
marinfold_experiment:
  issue: 393
  title: 'exp: Mochi-SFT on Sergey''s 20-protein sequence-only contact benchmark'
  kind: evals
  branch: exp393/mochi-sft-contacts
---

# exp: Mochi-SFT on Sergey's 20-protein sequence-only contact benchmark

**Issue:** [#393](https://github.com/Open-Athena/MarinFold/issues/393) · **Kind:** `evals` · **Branch:** `exp393/mochi-sft-contacts`

## Question

How does Mochi-SFT step 400407 compare with Sergey's five LLM agents on P@L/5 and P@L/2 for the exact 20 test proteins and var_core prompt in PR #392?

## Hypothesis

Mochi-SFT can recover some side-chain contacts from sequence using reasoning and Python, but may fall short of the strongest Claude agent and the archived MarinFold baselines. Report the observed result regardless of direction.

## Background

Sergey's PR #392 (superseding #390) contains exp389's five-model var_core comparison and exp391's prompt ablations. Freeze source revision 017a83f68cd940af5cd521e41d61f7977c68b034. Mochi-SFT is the production 535B-A23B model at step 400407 described in marin's experiments/post_training/mochi_assets.py and experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml; tokenizer marin-community/marin-tokenizer-tools at 3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09.

## Approach

- Freeze the exact 20 test sequences, anonymous IDs, byte-identical var_core prompt and requested N=round(1.9 L); exclude the four orphans and any additional targets.
- Run three independent Mochi-SFT agent sessions per protein, with thinking and Bash/Read/Write capabilities in an isolated Python environment without network, repository files, ground truth or PDB identifiers. Preserve requests, responses, tool traces, generated contacts/scripts, finish reasons and per-session timings. Freeze generation limits before scoring and retain failed or incomplete attempts; no score-driven retries or prompt tuning.
- Reuse an existing matching Mochi server if available; verify served checkpoint identity. Do not rerun Claude, Gemini, MarinFold or any other baseline and do not transfer model weights.
- Score both native-only and full ConFind truth with the exact exp389/exp89 candidate universe, stable ranking, separation >=6 and >=24, full sequence L, and floor(L/5), floor(L/2) budgets. Cross-check against Sergey's archived per-session scores. Report any failures explicitly and count failed Mochi sessions as zero in the primary summary.
- Average sessions within proteins, then weight the 20 proteins equally. Publish per-protein scores, bootstrap intervals and paired differences, comparison plots, README and summary PDF. Keep exp391 prompt variants separately labeled as contextual comparisons.
- Record the authorized read of these 20 eval-test proteins in the exp245 ledger. Archive public prediction artifacts and exact input/protocol hashes for reproducibility.

## Success criteria

All 60 planned Mochi sessions are accounted for; all 20 targets have reported outcomes; source and checkpoint identity are pinned; existing baseline scores reproduce within their published rounding precision; P@L/5 and P@L/2 tables and plots regenerate without inference. The experiment issue remains open for human review.

## Results

_(Fill in after the run completes.)_

## Conclusion

_(Fill in after results are in.)_
