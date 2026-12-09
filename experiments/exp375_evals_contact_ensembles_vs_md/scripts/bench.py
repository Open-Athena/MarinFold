# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark: python scripts/bench.py --protein ubq --bs 1,4,8 --n 8 --out data/benchmark/x.json"""
import argparse, json, threading, time, itertools
import numpy as np, psutil, torch
from exp375.inference import RolloutEngine, Sampling

PROTS = {
 "ubq": ("1UBQ", "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNLQKESTLHLVLRLRGG"),
}
class Mon(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.cpu=[]; s.rss=0; s.stop=False
    def run(s):
        p=psutil.Process(); p.cpu_percent(None)
        while not s.stop:
            time.sleep(0.5); s.cpu.append(p.cpu_percent(None)); s.rss=max(s.rss,p.memory_info().rss)

def jaccards(res):
    sets=[set(map(tuple,res.contacts[res.offsets[i]:res.offsets[i+1]].tolist())) for i in range(len(res.sample_index))]
    out=[len(a&b)/max(1,len(a|b)) for a,b in itertools.combinations(sets,2)]
    return out

def run_cfg(eng, pid, seq, bs, n, base_seed=1):
    dev=eng.device; mon=Mon(); mon.start()
    if dev=="mps": torch.mps.empty_cache()
    t0=time.perf_counter(); res=[]
    for k in range(0,n,bs):
        idx=list(range(k,min(n,k+bs)))
        res.append(eng.rollout_batch(pid,seq,idx,base_seed,1000+k))
    wall=time.perf_counter()-t0; mon.stop=True
    toks=sum(int(r.n_generated_tokens.sum()) for r in res)
    steps=sum(r.timings["padded_steps"] for r in res)
    nct=np.concatenate([np.diff(r.offsets) for r in res])
    fin=np.concatenate([r.finished for r in res]); ntok=np.concatenate([r.n_generated_tokens for r in res])
    out=dict(protein=pid,L=len(seq),batch_size=bs,n=n,wall_s=wall,s_per_sample=wall/n,samples_per_hour=3600*n/wall,
      gen_tokens=toks,agg_tok_per_s=toks/wall,decode_steps=steps,steps_per_s=steps/sum(r.timings["generate_s"] for r in res),
      mean_tokens=float(ntok.mean()),mean_contacts=float(nct.mean()),frac_finished=float(fin.mean()),
      dropped_near=int(sum(r.n_dropped_near.sum() for r in res)),dropped_invalid=int(sum(r.n_dropped_invalid.sum() for r in res)),
      dups=int(sum(r.n_duplicates.sum() for r in res)),
      cpu_pct_mean=float(np.mean(mon.cpu)) if mon.cpu else None, rss_peak_gb=mon.rss/2**30,
      temperature=eng.sampling.temperature)
    if dev=="mps":
        out["mps_current_gb"]=torch.mps.current_allocated_memory()/2**30; out["mps_driver_gb"]=torch.mps.driver_allocated_memory()/2**30
    out["per_seq_tok_per_s"]=out["agg_tok_per_s"]/bs
    allres=res
    return out, allres

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--protein",default="ubq"); ap.add_argument("--seq")
    ap.add_argument("--bs",default="1"); ap.add_argument("--n",type=int,default=8); ap.add_argument("--T",type=float,default=1.0)
    ap.add_argument("--dtype",default="bfloat16"); ap.add_argument("--device"); ap.add_argument("--out",required=True)
    a=ap.parse_args()
    pid,seq=(a.protein,a.seq) if a.seq else PROTS[a.protein]
    t0=time.time(); eng=RolloutEngine(None,a.dtype,a.device,Sampling(temperature=a.T))
    load=time.time()-t0
    # warmup
    eng.rollout_batch(pid,seq,[9999],1,1)
    rows=[]
    for bs in map(int,a.bs.split(",")):
        row,res=run_cfg(eng,pid,seq,bs,max(a.n,2*bs) if bs>1 else a.n); row["load_s"]=load; row["dtype"]=a.dtype; row["device"]=eng.device
        j=jaccards(res[0]) if len(res[0].sample_index)>1 else []
        if bs==a.n or True:
            allc=[]; 
        row["jaccard_mean_first_batch"]=float(np.mean(j)) if j else None
        rows.append(row); print(json.dumps(row),flush=True)
        json.dump(dict(engine=eng.describe(),rows=rows),open(a.out,"w"),indent=1)
