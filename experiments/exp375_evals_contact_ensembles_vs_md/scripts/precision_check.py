# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare next-token distributions at several prompt positions: MPS bf16 / MPS fp32 vs CPU fp32."""
import json, torch
from exp375.inference import RolloutEngine
seq="MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNLQKESTLHLVLRLRGG"
out={}
ref=RolloutEngine(None,"float32","cpu")
pre,pm,L,_=ref.build_prompts("1UBQ",seq,[0],1)
prefix=pre[0]
# prompt + a fixed pseudo-completion: greedy 60 tokens from the cpu fp32 model, so positions are realistic
ids=torch.tensor([prefix])
with torch.inference_mode():
    g=ref.model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=60,pad_token_id=ref.stop_id,eos_token_id=ref.stop_id)
full=g[0].tolist(); print("completion",ref.tokenizer.decode(full[len(prefix):len(prefix)+30]))
def logits(e, ids):
    with torch.inference_mode():
        return e.model(torch.tensor([ids],device=e.device)).logits[0].float().cpu()
ref_l=logits(ref,full)[len(prefix)-1:]
rp=torch.log_softmax(ref_l,-1)
del ref
for dev,dt in [("mps","bfloat16"),("mps","float32"),("cpu","bfloat16")]:
    e=RolloutEngine(None,dt,dev); l=logits(e,full)[len(prefix)-1:]
    lp=torch.log_softmax(l,-1)
    kl=(rp.exp()*(rp-lp)).sum(-1)       # KL(ref || test) per position
    out[f"{dev}_{dt}"]=dict(max_abs_logit_diff=float((l-ref_l).abs().max()),max_abs_logprob_diff=float((lp-rp).abs().max()),
        kl_mean=float(kl.mean()),kl_max=float(kl.max()),tv_mean=float(0.5*(rp.exp()-lp.exp()).abs().sum(-1).mean()),
        argmax_agree=float((l.argmax(-1)==ref_l.argmax(-1)).float().mean()),n_positions=int(l.shape[0]))
    print(dev,dt,out[f"{dev}_{dt}"],flush=True); del e
json.dump(out,open("data/benchmark/precision.json","w"),indent=1)
