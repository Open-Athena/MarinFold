# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the x2 residue-order correction used by exp375.stepcalib.

For sampled KEPT contacts (i,j) in recorded step rollouts, compute with the model (MPS bf16):
  q_fwd = P(<contact>) P(pos_a=A) P(pos_b=B | A)   (the order actually drawn; recomputed and compared to the record)
  q_rev = P(<contact>) P(pos_a=B) P(pos_b=A | B)   (reverse order, same prefix)
and report the ratio q_rev/q_fwd. If the model is order-symmetric the ratio is ~1 and pair probability = 2 q_fwd.

Usage: uv run python scripts/order_check.py [--proteins 2cc6_A,1lsl_A,4zav_A] [--rollouts 2] [--per 15]
Output: data/stepcalib/order_check.parquet + .json
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from exp375.inference import RolloutEngine
from exp375.steps import load_rollouts

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--proteins", default="2cc6_A,1lsl_A,4zav_A"); ap.add_argument("--rollouts", type=int, default=2)
ap.add_argument("--per", type=int, default=15); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
prot = pd.read_parquet(ROOT / "data/proteins.parquet").set_index("protein_id")
eng = RolloutEngine(None, "bfloat16")
rows = []


@torch.inference_mode()
def logp(ids):
    x = torch.tensor([ids], device=eng.device)
    return torch.log_softmax(eng.model(x).logits[0].float(), -1).cpu()


for pid in a.proteins.split(","):
    seq, L = prot.loc[pid, "sequence"], int(prot.loc[pid, "length"])
    ros = load_rollouts(ROOT / "raw_samples_steps/T1.00" / pid, L)
    # need token ids: reload them alongside
    for ro in ros[: a.rollouts]:
        idx = ro["idx"]
        z = np.load(ROOT / f"raw_samples_steps/T1.00/{pid}/batch_{idx // 32:05d}.npz")
        r = int(np.nonzero(z["sample_index"] == idx)[0][0])
        gen = z["tok_id"][z["tok_offsets"][r]: z["tok_offsets"][r + 1]].astype(int).tolist()
        prefixes, _, _, _ = eng.build_prompts(pid, seq, [idx], 375)
        P = len(prefixes[0]); full = prefixes[0] + gen
        lpf = logp(full)                                       # [len, V]; row k predicts token k+1
        rec = ro["lp"]
        got = np.array([float(lpf[P + t - 1, gen[t]]) for t in range(len(gen))])
        max_diff = float(np.abs(got - rec).max())
        m = (ro["flag"] & 64) > 0
        toks = ro["tok"][m]
        pick = np.sort(rng.choice(len(toks), size=min(a.per, len(toks)), replace=False))
        for k in pick:
            t = int(toks[k]); A, B = gen[t + 1], gen[t + 2]
            lp_c = float(lpf[P + t - 1, gen[t]])
            fwd = lp_c + float(lpf[P + t, A]) + float(lpf[P + t + 1, B])
            alt = logp(full[: P + t + 1] + [B])                # prefix through <contact>, then B
            rev = lp_c + float(lpf[P + t, B]) + float(alt[-1, A])
            rows.append(dict(pid=pid, rollout=idx, rank=int(k), K=int(m.sum()), lp_fwd=fwd, lp_rev=rev,
                             lp_fwd_recorded=float(rec[t] + rec[t + 1] + rec[t + 2]), recompute_max_abs_diff=max_diff))
        print(pid, idx, "recompute max |diff|", round(max_diff, 4), flush=True)

df = pd.DataFrame(rows)
df["log_ratio"] = df.lp_rev - df.lp_fwd
out = ROOT / "data/stepcalib"; out.mkdir(parents=True, exist_ok=True)
df.to_parquet(out / "order_check.parquet")
summ = dict(n=len(df), median_ratio=float(np.exp(df.log_ratio.median())), mean_ratio=float(np.exp(df.log_ratio).mean()),
            q10_ratio=float(np.exp(df.log_ratio.quantile(.1))), q90_ratio=float(np.exp(df.log_ratio.quantile(.9))),
            implied_factor_mean=float((1 + np.exp(df.log_ratio)).mean()),
            implied_factor_median=float(np.median(1 + np.exp(df.log_ratio))),
            max_recompute_diff=float(df.recompute_max_abs_diff.max()))
(out / "order_check.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
