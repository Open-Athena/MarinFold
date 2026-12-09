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
  data/steps/confidence_selection.csv          one row per m in {10, 100}, means over proteins: within-protein
                                               Spearman of `lp_mean` and of `agree_final` with `prec_exp`;
                                               precision of all rollouts, of the top and bottom quarter by
                                               `lp_mean`, of the most confident rollout and of the best rollout;
                                               percentile of the most confident rollout in the precision
                                               distribution of its protein; K of the top and bottom quarter;
                                               counts of proteins where the top quarter beats the bottom quarter
                                               and where the most confident rollout beats the protein mean.

Usage (from the experiment dir): uv run python scripts/prefix_confidence.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "steps"
PREFIX_PERCENT = 10
SELECTION_PERCENTS = (10, 100)


def quartiles(rollouts: pd.DataFrame) -> pd.Series:
    rank = rollouts["lp_mean"].rank(pct=True)
    top, bottom = rollouts[rank > 0.75], rollouts[rank <= 0.25]
    return pd.Series({"precision_top_quarter": top["prec_exp"].mean(), "precision_bottom_quarter": bottom["prec_exp"].mean(),
                      "contacts_top_quarter": top["K"].mean(), "contacts_bottom_quarter": bottom["K"].mean()})


def selection(rollouts: pd.DataFrame) -> pd.Series:
    """Selection statistics of the rollouts of one protein at one m."""
    prec = rollouts["prec_exp"]
    quarters = quartiles(rollouts)
    best = rollouts.loc[rollouts["lp_mean"].idxmax()]
    return pd.Series({
        "spearman_logprob": rollouts["lp_mean"].corr(prec, method="spearman"),
        "spearman_agreement": rollouts["agree_final"].corr(prec, method="spearman"),
        "precision_all": prec.mean(),
        "precision_top_quarter": quarters["precision_top_quarter"],
        "precision_bottom_quarter": quarters["precision_bottom_quarter"],
        "precision_most_confident": best["prec_exp"],
        "precision_best": prec.max(),
        "percentile_most_confident": (prec < best["prec_exp"]).mean(),
        "contacts_top_quarter": quarters["contacts_top_quarter"],
        "contacts_bottom_quarter": quarters["contacts_bottom_quarter"],
    })


def selection_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for m in SELECTION_PERCENTS:
        per_protein = d[d["m"] == m].groupby("pid")[["lp_mean", "agree_final", "prec_exp", "K"]].apply(selection)
        row = per_protein.mean()
        row["proteins"] = len(per_protein)
        row["proteins_top_beats_bottom"] = int((per_protein["precision_top_quarter"] > per_protein["precision_bottom_quarter"]).sum())
        row["proteins_most_confident_beats_mean"] = int((per_protein["precision_most_confident"] > per_protein["precision_all"]).sum())
        rows[m] = row
    counts = ["proteins", "proteins_top_beats_bottom", "proteins_most_confident_beats_mean"]
    return pd.DataFrame(rows).T.rename_axis("m").astype({c: int for c in counts})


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
    sel = selection_table(d)
    sel.to_csv(OUT / "confidence_selection.csv", float_format="%.4f")
    print(sel.T.round(3))
