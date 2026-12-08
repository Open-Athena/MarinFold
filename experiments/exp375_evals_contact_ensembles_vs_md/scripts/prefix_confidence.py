# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Rollout confidence from the first part of a rollout, against the final accuracy of the rollout.

Input: data/steps/prefix_features.parquet (`python -m exp375.steps`), one row per (protein, rollout, m),
where m is the share of the rollout in percent. `lp_mean` is the mean token log-probability over
the first m%, `prec_exp` the final precision against the experimental structure, `K` the number of
contacts in the full rollout.

Output:
  data/steps/prefix_logprob_by_m.csv           mean `lp_mean` and `ent_mean` per m: rollouts, then proteins.
  data/steps/prefix_confidence_quartiles.csv   per protein, the rollouts ranked by `lp_mean` at m=10:
                                               final precision and K of the top and bottom quarter.

Usage (from the experiment dir): uv run python scripts/prefix_confidence.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "steps"
PREFIX_PERCENT = 10


def quartiles(rollouts: pd.DataFrame) -> pd.Series:
    rank = rollouts["lp_mean"].rank(pct=True)
    top, bottom = rollouts[rank > 0.75], rollouts[rank <= 0.25]
    return pd.Series({"precision_top_quarter": top["prec_exp"].mean(), "precision_bottom_quarter": bottom["prec_exp"].mean(),
                      "contacts_top_quarter": top["K"].mean(), "contacts_bottom_quarter": bottom["K"].mean()})


if __name__ == "__main__":
    d = pd.read_parquet(OUT / "prefix_features.parquet")
    by_m = (d.groupby(["m", "pid"])[["lp_mean", "ent_mean"]].mean().groupby("m").mean()
            .rename(columns={"lp_mean": "mean_logprob_nats", "ent_mean": "mean_entropy_nats"}))
    by_m.to_csv(OUT / "prefix_logprob_by_m.csv", float_format="%.4f")
    q = d[d["m"] == PREFIX_PERCENT].groupby("pid")[["lp_mean", "prec_exp", "K"]].apply(quartiles)
    q.to_csv(OUT / "prefix_confidence_quartiles.csv", float_format="%.4f")
    print(by_m.round(3))
    print(q.mean().round(3))
    wins = int((q["precision_top_quarter"] > q["precision_bottom_quarter"]).sum())
    print(f"top quarter more accurate than bottom quarter in {wins} of {len(q)} proteins")
