# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Runtime estimates from measured samples/hour at two lengths (power law sph = A * L^-p)."""
import json, numpy as np
B = "data/benchmark/"
def best(path):
    rows = json.load(open(B + path))["rows"]
    return max(rows, key=lambda r: r["samples_per_hour"])
u = best("big_ubq.json") if False else None
rows_u = json.load(open(B+"sweep_ubq.json"))["rows"] + json.load(open(B+"big_ubq.json"))["rows"]
rows_g = json.load(open(B+"sweep_gfp.json"))["rows"] + json.load(open(B+"big_gfp.json"))["rows"]
bu = max(rows_u, key=lambda r: r["samples_per_hour"]); bg = max(rows_g, key=lambda r: r["samples_per_hour"])
# like-for-like batch size for the exponent: use the largest batch size measured for both
common = max(set(r["batch_size"] for r in rows_u) & set(r["batch_size"] for r in rows_g))
cu = [r for r in rows_u if r["batch_size"] == common][0]; cg = [r for r in rows_g if r["batch_size"] == common][0]
L1, L2 = cu["L"], cg["L"]
p = np.log(cu["samples_per_hour"] / cg["samples_per_hour"]) / np.log(L2 / L1)
# anchor on the best (largest-batch) measurements, scale exponent p from the common-bs pair
A = bg["samples_per_hour"] * L2 ** p
sph = lambda L: A * np.asarray(L, float) ** (-p)
Tfac = {0.7: 1.04, 1.0: 1.0, 1.3: 0.64}   # ubq bs16 sph ratio vs T=1 (4242/4090, 2603/4090)
ld = json.load(open("data/dataset/length_distribution.json"))
pl = ld["protein_lengths"]; splits = ld["lengths_by_split"]
out = dict(fit=dict(exponent_p=p, A=A, common_bs=common, L_points=[L1, L2], best_ubq=bu["samples_per_hour"], best_gfp=bg["samples_per_hour"],
                    best_bs=[bu["batch_size"], bg["batch_size"]], T_factor=Tfac))
def hours(lengths, n, T=1.0): return float(np.sum(n / (sph(lengths) * Tfac[T])) )/1.0
rep = {L: dict(sph=float(sph(L)), s_per_sample=3600/float(sph(L))) for L in (50, 76, 100, 150, 200, 238, 300, 400, 500, 800)}
out["by_length"] = rep
sc = {}
sc["a_30x1000x3T (pilot30)"] = sum(hours(splits["pilot30"], 1000, T) for T in (0.7, 1.0, 1.3))
sc["b_80x1000_T1 (table80)"] = hours(splits["table80"], 1000)
sc["c1_10x100 (pilot)"] = hours(splits["pilot"], 100)
sc["c2_50x512 (intermediate)"] = hours(splits["intermediate"], 512)
sc["c3_506x512 (full)"] = hours(splits["full"], 512)
sc["c4_506x1000 (full)"] = hours(splits["full"], 1000)
out["scenarios_hours"] = sc
out["scenarios_n_proteins_meanL"] = {k: None for k in sc}
out["split_stats"] = {k: dict(n=len(v), mean_L=float(np.mean(v)), median=float(np.median(v))) for k, v in splits.items()}
json.dump(out, open(B+"estimates.json", "w"), indent=1)
print(json.dumps(out, indent=1))
