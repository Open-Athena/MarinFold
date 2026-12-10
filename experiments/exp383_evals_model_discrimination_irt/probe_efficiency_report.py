"""Report minimum tested budgets with their explicit posterior target and caveats."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build_summary import save_plot_with_meta
from probe_efficiency import CONFIDENCE, TOLERANCES, write_csv


def summarize(root: Path, plot: Path) -> list[dict]:
    """Summarize outer-split means; do not turn these into latent-truth guarantees."""
    with (root / "error_curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    real = [r for r in rows if r["phase"] == "real_reference"]
    grouped = defaultdict(list)
    for row in real:
        grouped[(row["fit"], row["prior"], row["policy"], int(row["k"]))].append(row)
    minimum = []
    for fit in ("1pl", "model_2pl"):
        for prior in ("diffuse", "bank_matched"):
            for policy in ("random", "fixed_information", "adaptive_rank", "adaptive_rank_per_dollar"):
                for target in TOLERANCES:
                    candidates = []
                    for k in range(17):
                        rs = grouped[(fit, prior, policy, k)]
                        if float(np.mean([float(r[target + "_confidence_fraction"]) for r in rs])) >= 0.9:
                            candidates.append(k)
                    minimum.append(
                        {
                            "fit": fit,
                            "prior": prior,
                            "policy": policy,
                            "target": target,
                            "epsilon": TOLERANCES[target],
                            "posterior_confidence": CONFIDENCE,
                            "population_fraction_target": 0.9,
                            "minimum_tested_fixed_budget": min(candidates) if candidates else None,
                            "interpretation": "descriptive crossing of mean posterior attainment, not a validated error guarantee",
                        }
                    )
    write_csv(root / "minimum_tested_budgets.csv", minimum)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    for row_idx, prior in enumerate(("diffuse", "bank_matched")):
        for col_idx, target in enumerate(("rank", "q")):
            ax = axes[row_idx, col_idx]
            for fit, color in (("1pl", "tab:blue"), ("model_2pl", "tab:orange")):
                for policy, style in (("fixed_information", "--"), ("adaptive_rank", "-")):
                    values = [
                        float(
                            np.mean(
                                [float(r[target + "_confidence_fraction"]) for r in grouped[(fit, prior, policy, k)]]
                            )
                        )
                        for k in range(17)
                    ]
                    ax.plot(range(17), values, color=color, linestyle=style, label=fit + "/" + policy)
            ax.axhline(0.9, color="black", alpha=0.3, linestyle=":")
            ax.set_title(f"{prior}: {target}, tolerance {TOLERANCES[target]}")
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([0, 2, 4, 8, 12, 16])
            ax.grid(alpha=0.2)
            ax.set_xlabel("Attempted model outputs")
            ax.set_ylabel("Mean fraction meeting 90% posterior confidence")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Difficulty rank precision is not the same as knowing that an item is probably easy", fontsize=11)
    fig.tight_layout()
    plot.parent.mkdir(parents=True, exist_ok=True)
    save_plot_with_meta(
        fig,
        plot,
        caption="Exploratory five source-grouped outer splits; local Laplace anchor mixture. Curves show posterior confidence, NOT real latent-truth coverage. Zero-query and full-panel baselines included.",
    )
    plt.close(fig)
    return minimum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.results, args.plot)


if __name__ == "__main__":
    main()
