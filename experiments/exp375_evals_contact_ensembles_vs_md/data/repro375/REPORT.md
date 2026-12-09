# Issue #375 reproduction (pilot30, 30 proteins, split by jaccard)

All items below not specified by the original are RECONSTRUCTIONS (universe, split, climatology, aggregation, bins, protein list).
Confidence split: `jaccard`; {"threshold": 0.03528669832163384, "n_confident": 22, "n_least_confident": 8, "threshold_on": "mean pairwise Jaccard (rollouts)"}; original was 59 confident / 21 least confident (frac 21/80 used).
AF2 available for all proteins: False. Bootstrap B=1000 seed=0.

## Universe diagnostic (which scored-pair universe reproduces climatology ~0.224?)

- `all`: every eligible pair (j-i>=6, resolved)
- `f_or_p`: pairs with MD freq f>0 or MarinFold p>0
- `f_or_ref`: pairs with f>0 or experimental contact
- `md`: pairs with f>0 (any MD frame in contact)
- `forecast_union`: pairs any forecaster calls a contact (p>0, AF2 or experimental contact)
- `union`: f>0 or p>0 or AF2/experimental contact

| universe | aggregation | clim_variant | base_rate | n_pairs | clim_brier | clim_abs_err_vs_0224 | marinfold | af2 | exp | total_abs_err_all_row | best_clim_match |
|---|---|---|---|---|---|---|---|---|---|---|---|
| f_or_ref | per_protein | clim_pooled | 0.275 | 14798 | 0.201 | 0.023 | 0.174 | nan | 0.147 | 0.095 | False |
| md | per_protein | clim_pooled | 0.275 | 14790 | 0.201 | 0.023 | 0.174 | nan | 0.147 | 0.095 | True |
| md | pooled | clim_pooled | 0.275 | 14790 | 0.200 | 0.024 | 0.179 | nan | 0.149 | 0.100 | False |
| f_or_ref | pooled | clim_pooled | 0.275 | 14798 | 0.199 | 0.025 | 0.179 | nan | 0.150 | 0.100 | False |
| f_or_ref | per_protein | clim_protein | 0.275 | 14798 | 0.191 | 0.033 | 0.174 | nan | 0.147 | 0.105 | False |
| md | per_protein | clim_protein | 0.275 | 14790 | 0.191 | 0.033 | 0.174 | nan | 0.147 | 0.105 | False |
| md | pooled | clim_protein | 0.275 | 14790 | 0.191 | 0.033 | 0.179 | nan | 0.149 | 0.108 | False |
| f_or_ref | pooled | clim_protein | 0.275 | 14798 | 0.191 | 0.033 | 0.179 | nan | 0.150 | 0.109 | False |
| forecast_union | per_protein | clim_pooled | 0.024 | 171263 | 0.042 | 0.182 | 0.024 | nan | 0.024 | 0.387 | False |
| union | per_protein | clim_pooled | 0.024 | 172262 | 0.042 | 0.182 | 0.024 | nan | 0.024 | 0.387 | False |
| f_or_p | per_protein | clim_pooled | 0.024 | 172258 | 0.042 | 0.182 | 0.024 | nan | 0.024 | 0.387 | False |
| forecast_union | per_protein | clim_protein | 0.024 | 171263 | 0.040 | 0.184 | 0.024 | nan | 0.024 | 0.388 | False |
| union | per_protein | clim_protein | 0.024 | 172262 | 0.040 | 0.184 | 0.024 | nan | 0.024 | 0.388 | False |
| f_or_p | per_protein | clim_protein | 0.024 | 172258 | 0.040 | 0.184 | 0.024 | nan | 0.024 | 0.388 | False |
| union | pooled | clim_pooled | 0.024 | 172262 | 0.023 | 0.201 | 0.016 | nan | 0.013 | 0.425 | False |
| f_or_p | pooled | clim_pooled | 0.024 | 172258 | 0.023 | 0.201 | 0.016 | nan | 0.013 | 0.425 | False |
| forecast_union | pooled | clim_pooled | 0.024 | 171263 | 0.023 | 0.201 | 0.016 | nan | 0.013 | 0.425 | False |
| union | pooled | clim_protein | 0.024 | 172262 | 0.023 | 0.201 | 0.016 | nan | 0.013 | 0.425 | False |
| f_or_p | pooled | clim_protein | 0.024 | 172258 | 0.023 | 0.201 | 0.016 | nan | 0.013 | 0.425 | False |
| forecast_union | pooled | clim_protein | 0.024 | 171263 | 0.023 | 0.201 | 0.016 | nan | 0.013 | 0.426 | False |
| all | per_protein | clim_pooled | 0.008 | 488776 | 0.013 | 0.211 | 0.009 | nan | 0.009 | 0.446 | False |
| all | per_protein | clim_protein | 0.008 | 488776 | 0.013 | 0.211 | 0.009 | nan | 0.009 | 0.446 | False |
| all | pooled | clim_pooled | 0.008 | 488776 | 0.008 | 0.216 | 0.006 | nan | 0.005 | 0.458 | False |
| all | pooled | clim_protein | 0.008 | 488776 | 0.008 | 0.216 | 0.006 | nan | 0.005 | 0.458 | False |

Closest climatology match: universe `md`, per_protein, clim_pooled: 0.201 (base rate 0.275).
Best overall match to the 4 'All' numbers: `f_or_ref` / per_protein / clim_pooled.

## Original vs reproduced (Brier vs MD frames)

### universe `all`, aggregation `per_protein` (n=30; 'clim reproduced' column = per-protein-mean-f climatology)

| group | forecaster | original | reproduced |
|---|---|---|---|
| confident | marinfold | 0.083 | 0.009 |
| confident | af2 | 0.104 | nan |
| confident | exp | 0.152 | 0.009 |
| confident | clim (target) | 0.233 | 0.014 |
| confident | clim_pooled-variant | nan | 0.014 |
| least_confident | marinfold | 0.165 | 0.011 |
| least_confident | af2 | 0.097 | nan |
| least_confident | exp | 0.138 | 0.009 |
| least_confident | clim (target) | 0.197 | 0.011 |
| least_confident | clim_pooled-variant | nan | 0.011 |
| all | marinfold | 0.104 | 0.009 |
| all | af2 | 0.102 | nan |
| all | exp | 0.149 | 0.009 |
| all | clim (target) | 0.224 | 0.013 |
| all | clim_pooled-variant | nan | 0.013 |

### universe `all`, aggregation `pooled` (n=30; 'clim reproduced' column = per-protein-mean-f climatology)

| group | forecaster | original | reproduced |
|---|---|---|---|
| confident | marinfold | 0.083 | 0.005 |
| confident | af2 | 0.104 | nan |
| confident | exp | 0.152 | 0.004 |
| confident | clim (target) | 0.233 | 0.008 |
| confident | clim_pooled-variant | nan | 0.008 |
| least_confident | marinfold | 0.165 | 0.008 |
| least_confident | af2 | 0.097 | nan |
| least_confident | exp | 0.138 | 0.005 |
| least_confident | clim (target) | 0.197 | 0.009 |
| least_confident | clim_pooled-variant | nan | 0.009 |
| all | marinfold | 0.104 | 0.006 |
| all | af2 | 0.102 | nan |
| all | exp | 0.149 | 0.005 |
| all | clim (target) | 0.224 | 0.008 |
| all | clim_pooled-variant | nan | 0.008 |

### universe `f_or_ref`, aggregation `per_protein` (n=30; 'clim reproduced' column = per-protein-mean-f climatology)

| group | forecaster | original | reproduced |
|---|---|---|---|
| confident | marinfold | 0.083 | 0.162 |
| confident | af2 | 0.104 | nan |
| confident | exp | 0.152 | 0.153 |
| confident | clim (target) | 0.233 | 0.201 |
| confident | clim_pooled-variant | nan | 0.209 |
| least_confident | marinfold | 0.165 | 0.206 |
| least_confident | af2 | 0.097 | nan |
| least_confident | exp | 0.138 | 0.132 |
| least_confident | clim (target) | 0.197 | 0.161 |
| least_confident | clim_pooled-variant | nan | 0.175 |
| all | marinfold | 0.104 | 0.174 |
| all | af2 | 0.102 | nan |
| all | exp | 0.149 | 0.147 |
| all | clim (target) | 0.224 | 0.191 |
| all | clim_pooled-variant | nan | 0.201 |

### universe `f_or_ref`, aggregation `pooled` (n=30; 'clim reproduced' column = per-protein-mean-f climatology)

| group | forecaster | original | reproduced |
|---|---|---|---|
| confident | marinfold | 0.083 | 0.165 |
| confident | af2 | 0.104 | nan |
| confident | exp | 0.152 | 0.156 |
| confident | clim (target) | 0.233 | 0.203 |
| confident | clim_pooled-variant | nan | 0.209 |
| least_confident | marinfold | 0.165 | 0.209 |
| least_confident | af2 | 0.097 | nan |
| least_confident | exp | 0.138 | 0.136 |
| least_confident | clim (target) | 0.197 | 0.165 |
| least_confident | clim_pooled-variant | nan | 0.177 |
| all | marinfold | 0.104 | 0.179 |
| all | af2 | 0.102 | nan |
| all | exp | 0.149 | 0.150 |
| all | clim (target) | 0.224 | 0.191 |
| all | clim_pooled-variant | nan | 0.199 |

### universe `md`, aggregation `per_protein` (n=30; 'clim reproduced' column = per-protein-mean-f climatology)

| group | forecaster | original | reproduced |
|---|---|---|---|
| confident | marinfold | 0.083 | 0.162 |
| confident | af2 | 0.104 | nan |
| confident | exp | 0.152 | 0.153 |
| confident | clim (target) | 0.233 | 0.202 |
| confident | clim_pooled-variant | nan | 0.209 |
| least_confident | marinfold | 0.165 | 0.206 |
| least_confident | af2 | 0.097 | nan |
| least_confident | exp | 0.138 | 0.132 |
| least_confident | clim (target) | 0.197 | 0.161 |
| least_confident | clim_pooled-variant | nan | 0.175 |
| all | marinfold | 0.104 | 0.174 |
| all | af2 | 0.102 | nan |
| all | exp | 0.149 | 0.147 |
| all | clim (target) | 0.224 | 0.191 |
| all | clim_pooled-variant | nan | 0.201 |

### universe `md`, aggregation `pooled` (n=30; 'clim reproduced' column = per-protein-mean-f climatology)

| group | forecaster | original | reproduced |
|---|---|---|---|
| confident | marinfold | 0.083 | 0.165 |
| confident | af2 | 0.104 | nan |
| confident | exp | 0.152 | 0.156 |
| confident | clim (target) | 0.233 | 0.203 |
| confident | clim_pooled-variant | nan | 0.209 |
| least_confident | marinfold | 0.165 | 0.210 |
| least_confident | af2 | 0.097 | nan |
| least_confident | exp | 0.138 | 0.136 |
| least_confident | clim (target) | 0.197 | 0.165 |
| least_confident | clim_pooled-variant | nan | 0.177 |
| all | marinfold | 0.104 | 0.179 |
| all | af2 | 0.102 | nan |
| all | exp | 0.149 | 0.149 |
| all | clim (target) | 0.224 | 0.191 |
| all | clim_pooled-variant | nan | 0.200 |

## Calibration, T=1 (pooled, p=0 included)

Original bin-mean x for T=1 (read off figure): [0.0, 0.01, 0.03, 0.07, 0.14, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.96]

| bin | lo | hi | n_raw | mean_p | y_md | md_lo | md_hi | y_exp |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.005 | 3.773e+05 | 0.0006175 | 0.0005885 | 0.000289 | 0.001052 | 0.0005646 |
| 1 | 0.005 | 0.02 | 6.98e+04 | 0.0117 | 0.006896 | 0.005574 | 0.008514 | 0.006991 |
| 2 | 0.02 | 0.05 | 2.45e+04 | 0.03177 | 0.01993 | 0.01778 | 0.02253 | 0.01939 |
| 3 | 0.05 | 0.1 | 9740 | 0.06745 | 0.05392 | 0.04899 | 0.05837 | 0.05503 |
| 4 | 0.1 | 0.2 | 3752 | 0.1373 | 0.1327 | 0.1097 | 0.1559 | 0.1407 |
| 5 | 0.2 | 0.3 | 1112 | 0.2448 | 0.2392 | 0.2054 | 0.275 | 0.2509 |
| 6 | 0.3 | 0.4 | 633 | 0.3465 | 0.3369 | 0.2938 | 0.3774 | 0.327 |
| 7 | 0.4 | 0.5 | 372 | 0.4451 | 0.5065 | 0.4537 | 0.5692 | 0.5054 |
| 8 | 0.5 | 0.6 | 323 | 0.5457 | 0.5418 | 0.4644 | 0.6283 | 0.6161 |
| 9 | 0.6 | 0.7 | 258 | 0.6494 | 0.6246 | 0.5681 | 0.6973 | 0.7481 |
| 10 | 0.7 | 0.8 | 222 | 0.7517 | 0.7143 | 0.6562 | 0.7725 | 0.8018 |
| 11 | 0.8 | 0.9 | 277 | 0.8533 | 0.8002 | 0.7551 | 0.8551 | 0.9206 |
| 12 | 0.9 | 1 | 517 | 0.9635 | 0.9178 | 0.8994 | 0.9461 | 0.9594 |
