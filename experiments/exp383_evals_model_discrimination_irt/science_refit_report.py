"""Plot cached expanded-bank refit comparisons without rerunning any fits."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from build_summary import save_plot_with_meta
from prepare import canonical


def report(results: Path, sensitivity: Path, plots: Path) -> None:
    """Show primary fixed panels, adaptive panels and actual HTTP counts."""
    rows = list(csv.DictReader((results / "metrics.csv").open()))
    other = list(csv.DictReader((sensitivity / "metrics.csv").open()))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, policy in zip(axes[:2], ["fixed_information", "adaptive_rank"]):
        for fit, color in [("1pl", "C0"), ("model_2pl", "C1")]:
            selected = [r for r in rows if (r["prior"], r["policy"], r["fit"]) == ("bank_matched", policy, fit)]
            repeat = [r for r in other if (r["prior"], r["policy"], r["fit"]) == ("bank_matched", policy, fit)]
            ax.plot(
                [int(r["k"]) for r in selected], [float(r["brier"]) for r in selected], "o-", color=color, label=fit
            )
            ax.plot([int(r["k"]) for r in repeat], [float(r["brier"]) for r in repeat], ":", color=color, alpha=0.6)
        ax.axhline(float(selected[0]["baseline_brier"]), color="gray", ls="--", label="respondent means")
        ax.set(
            title=policy.replace("_", " "),
            xlabel="Respondent-episode attempts",
            ylabel="Brier on same348 reserved labels",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    for fit in ["1pl", "model_2pl"]:
        selected = [
            r for r in rows if (r["prior"], r["policy"], r["fit"]) == ("bank_matched", "fixed_information", fit)
        ]
        axes[2].plot(
            [int(r["k"]) for r in selected], [float(r["mean_http_requests"]) for r in selected], "o-", label=fit
        )
    axes[2].set(
        title="Fixed-panel request burden",
        xlabel="Respondent-episode attempts",
        ylabel="Mean observed physical HTTP requests",
    )
    axes[2].grid(alpha=0.2)
    axes[2].legend(fontsize=8)
    fig.suptitle("Expanded131 refit: retrospective five-fold source-group cross-validation")
    plots.mkdir(parents=True, exist_ok=True)
    save_plot_with_meta(
        fig,
        plots / "science_refit131.png",
        caption="Train104-105/test26-27items; same348 reserved reference grades across fits/budgets. Solid seed38304, dotted38305partition/draw sensitivity. Conditional cross-validation, not the earlier prospective experiment or latent truth. Few respondents are multiple HTTP turns.",
        script="science_refit_report.py",
        args=["--results", str(results), "--sensitivity", str(sensitivity), "--plots", str(plots)],
        dpi=160,
    )
    plt.close(fig)
    summary = {
        "evaluation": "Retrospective grouped cross-validation, original prospective experiment preserved.",
        "primary_four_episode": [
            r
            for r in rows
            if r["prior"] == "bank_matched"
            and r["k"] == "4"
            and r["policy"] in ["fixed_information", "shared_1pl_fixed", "adaptive_rank"]
        ],
        "sensitivity_four_episode": [
            r
            for r in other
            if r["prior"] == "bank_matched" and r["k"] == "4" and r["policy"] in ["fixed_information", "adaptive_rank"]
        ],
        "primary_four_episode_ranges": [
            r
            for r in csv.DictReader((results / "paired_ranges.csv").open())
            if r["k"] == "4" and r["policy"] in ["fixed_information", "shared_1pl_fixed", "adaptive_rank"]
        ],
        "deployment_candidates": list(csv.DictReader((results / "deployment_panels.csv").open())),
    }
    (results / "report.json").write_bytes(canonical(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--sensitivity", type=Path, required=True)
    parser.add_argument("--plots", type=Path, default=Path("plots"))
    args = parser.parse_args()
    report(args.results, args.sensitivity, args.plots)


if __name__ == "__main__":
    main()
