"""Summarize offline resample variability, not independent-response uncertainty."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build_summary import save_plot_with_meta
from prepare import canonical

METRICS = (
    "common_full_1pl_spearman",
    "common_full_model2pl_spearman",
    "common_full_model2pl_complete_tau_b",
    "withheld_brier",
    "withheld_logloss",
    "mean_interval_width90",
    "prospective_cost_usd",
)


def summaries(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Describe matched resamples without treating them as independent trials."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["scheme"], row["fit"], row["policy"], int(row["budget"]))].append(row)
    output = []
    for (scheme, fit, policy, budget), entries in sorted(grouped.items()):
        for metric in METRICS:
            values = [float(r[metric]) for r in entries if r[metric] not in ("", None)]
            if not values:
                continue
            low, median, high = np.quantile(values, [0.025, 0.5, 0.975])
            output.append(
                {
                    "scheme": scheme,
                    "fit": fit,
                    "policy": policy,
                    "budget": budget,
                    "metric": metric,
                    "n_defined": len(values),
                    "mean": float(np.mean(values)),
                    "median": float(median),
                    "replicate_p025": float(low),
                    "replicate_p975": float(high),
                }
            )
    matched = {(r["scheme"], r["replicate"], r["policy"], r["budget"], r["fit"]): r for r in rows}
    paired = defaultdict(list)
    for key, model in matched.items():
        scheme, replicate, policy, budget, fit = key
        if fit != "model_2pl":
            continue
        baseline = matched[(scheme, replicate, policy, budget, "1pl")]
        for metric in METRICS:
            if model[metric] in ("", None) or baseline[metric] in ("", None):
                continue
            paired[(scheme, policy, int(budget), metric)].append(float(model[metric]) - float(baseline[metric]))
    deltas = []
    for (scheme, policy, budget, metric), values in sorted(paired.items()):
        low, median, high = np.quantile(values, [0.025, 0.5, 0.975])
        deltas.append(
            {
                "scheme": scheme,
                "policy": policy,
                "budget": budget,
                "metric": metric,
                "contrast": "model_2pl_minus_1pl",
                "n_defined": len(values),
                "mean": float(np.mean(values)),
                "median": float(median),
                "replicate_p025": float(low),
                "replicate_p975": float(high),
            }
        )
    return output, deltas


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No defined metrics to report")
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    with args.metrics.open() as f:
        rows = list(csv.DictReader(f))
    output, paired = summaries(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "replicate_summary.csv", output)
    write_csv(args.output / "paired_deltas.csv", paired)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for fit, color in (("1pl", "tab:blue"), ("model_2pl", "tab:orange")):
        for policy, linestyle in (("random", ":"), ("spanning", "--"), ("information_per_dollar", "-")):
            for ax, metric in zip(axes, ("common_full_model2pl_spearman", "withheld_brier"), strict=True):
                points = sorted(
                    [r for r in output if r["fit"] == fit and r["policy"] == policy and r["metric"] == metric],
                    key=lambda r: r["budget"],
                )
                if not points:
                    continue
                x = [r["budget"] for r in points]
                ax.plot(
                    x,
                    [r["mean"] for r in points],
                    color=color,
                    linestyle=linestyle,
                    marker="o",
                    label=f"{fit}/{policy}",
                )
                ax.fill_between(
                    x,
                    [r["replicate_p025"] for r in points],
                    [r["replicate_p975"] for r in points],
                    color=color,
                    alpha=0.06,
                )
    axes[0].set_ylabel("Spearman vs common full-bank model-2PL reference")
    axes[1].set_ylabel("Brier on unprobed responses (lower is better)")
    for ax in axes:
        ax.set_xlabel("Attempted respondent probes per new item")
        ax.set_xticks([2, 4, 8, 16])
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=6)
    fig.suptitle(
        "Shared-response references are not truth; bands show resample variability, not new-response CIs", fontsize=9
    )
    fig.tight_layout()
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    save_plot_with_meta(
        fig,
        args.plot,
        caption="Matched source-group resampling; shaded 2.5–97.5 percentiles are descriptive replicate ranges, not independent-response confidence intervals.",
    )
    plt.close(fig)
    (args.output / "interpretation.json").write_bytes(
        canonical(
            {
                "bands": "descriptive replicate percentiles",
                "paired_contrast": "model_2pl minus 1pl on identical splits/policy/budget",
                "limitations": [
                    "reference reuses observations",
                    "resamples are dependent",
                    "provisional-key agreement only",
                    "prospective costs use direct selected-response costs; retry accounting is separate",
                ],
            }
        )
    )
    print(json.dumps({"summary_rows": len(output), "paired_rows": len(paired)}))


if __name__ == "__main__":
    main()
