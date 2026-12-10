"""Plot and summarize the exploratory science IRT rerun without fresh inference."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build_summary import save_plot_with_meta
from prepare import canonical
from probe_efficiency import write_csv


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def paired_ranges(root: Path, seed: int = 38303, draws: int = 2000) -> list[dict]:
    """Conditional source-resampling ranges, not a new-response or workflow CI."""
    curves = [
        r
        for r in read_csv(root / "item_curves.csv")
        if r["uncertainty"] == "laplace" and r["prior"] == "bank_matched" and r["policy"] == "adaptive_rank"
    ]
    out = []
    for k in (0, 2, 4, 8):
        left = {int(r["item"]): r for r in curves if r["fit"] == "1pl" and int(r["k"]) == k}
        right = {int(r["item"]): r for r in curves if r["fit"] == "model_2pl" and int(r["k"]) == k}
        ids = sorted(left)
        groups = np.array([int(left[i]["source_group"]) for i in ids])
        sources = np.unique(groups)
        denominator = np.array([int(left[i]["paired_n"]) for i in ids])
        delta = np.array([float(right[i]["paired_brier_sum"]) - float(left[i]["paired_brier_sum"]) for i in ids])
        assert all(left[i]["paired_n"] == right[i]["paired_n"] for i in ids)
        rng = np.random.default_rng(seed)
        differences = []
        for _ in range(draws):
            selection = np.concatenate(
                [np.flatnonzero(groups == g) for g in rng.choice(sources, len(sources), replace=True)]
            )
            n = denominator[selection].sum()
            if n:
                differences.append(float(delta[selection].sum() / n))
        out.append(
            {
                "k": k,
                "paired_n": int(denominator.sum()),
                "delta_brier_model2pl_minus_1pl": float(delta.sum() / denominator.sum()),
                "source_resample_low025": float(np.quantile(differences, 0.025)),
                "source_resample_high975": float(np.quantile(differences, 0.975)),
                "resamples": len(differences),
                "range_kind": "conditional on already fitted cross-source predictions; seven sources, not calibrated fresh-response CI",
            }
        )
    return out


def report(root: Path, sensitivity: Path, plots: Path) -> None:
    """Display the 64-draw check alongside the initial eight-draw analysis."""
    rows = read_csv(root / "metrics.csv")
    small = read_csv(sensitivity / "metrics.csv")
    models = read_csv(root / "full_fit_models.csv")
    filtered = [
        r
        for r in rows
        if r["uncertainty"] == "laplace" and r["prior"] == "bank_matched" and r["policy"] == "adaptive_rank"
    ]
    ranges = paired_ranges(root)
    write_csv(root / "paired_source_ranges.csv", ranges)
    comparison = []
    for source, data in [("eight_draws", small), ("sixty_four_draws", rows)]:
        for r in data:
            if (
                r["uncertainty"] == "laplace"
                and r["prior"] == "bank_matched"
                and r["policy"] == "adaptive_rank"
                and int(r["k"]) in (0, 2, 4, 8, 14)
            ):
                comparison.append({"anchor_mixture": source, **r})
    write_csv(root / "draw_sensitivity.csv", comparison)
    plots.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for kind, color in [("1pl", "#3177b5"), ("model_2pl", "#cb6632")]:
        data = sorted([r for r in filtered if r["fit"] == kind], key=lambda r: int(r["k"]))
        k = np.array([int(r["k"]) for r in data])
        axes[0].plot(
            k,
            [float(r["common_full_model2pl_spearman"]) if r["common_full_model2pl_spearman"] else np.nan for r in data],
            label=kind,
            color=color,
        )
        axes[1].plot(
            k, [float(r["paired_brier"]) if r["paired_brier"] else np.nan for r in data], label=kind, color=color
        )
        axes[2].plot(k, [float(r["rank_confidence_fraction"]) for r in data], label=kind, color=color)
    baseline = sorted([r for r in filtered if r["fit"] == "1pl"], key=lambda r: int(r["k"]))
    axes[1].plot(
        [int(r["k"]) for r in baseline],
        [float(r["paired_baseline_brier"]) if r["paired_baseline_brier"] else np.nan for r in baseline],
        color="grey",
        linestyle="--",
        label="respondent mean (0 item probes)",
    )
    axes[0].set_ylabel("Spearman vs shared full-bank reference")
    axes[0].set_title("Optimistic rank agreement (NOT truth)")
    axes[1].set_ylabel("Brier on identical unprobed labels")
    axes[1].set_title("Paired out-of-source prediction")
    axes[2].set_ylabel("Fraction meeting rank confidence")
    axes[2].set_title("90% posterior mass within +/-10 percentiles")
    axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.set_xlabel("Query attempts (including missing results)")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.suptitle("Science IRT: 31 items / 14 observed respondents / 7 held-out source groups; 64-draw local Laplace")
    fig.tight_layout()
    save_plot_with_meta(
        fig,
        plots / "science_irt_sparse.png",
        caption="Observed14 sensitivity, calibration-only bank-matched prior and adaptive rank-variance probing. All items tested once by source group; rank reference reuses outcomes, not truth. Prediction masks match across fits and exclude either method's probes. Baseline curve uses different remaining label sets as k changes, not new baseline queries. No dollar savings or calibrated real coverage claim.",
    )
    plt.close(fig)
    m2 = [r for r in models if r["fit"] == "model_2pl"]
    x = np.arange(len(m2))
    a = np.array([float(r["slope"]) for r in m2])
    low = np.array([float(r["slope_low90_laplace"]) for r in m2])
    high = np.array([float(r["slope_high90_laplace"]) for r in m2])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.errorbar(x, a, yerr=[a - low, high - a], fmt="o", capsize=3)
    ax.axhline(1, color="grey", linestyle="--")
    ax.set_xticks(x, [r["model"] for r in m2])
    ax.set_xlabel("Original anonymous model ordinal (2 and 5 excluded: no grades)")
    ax.set_ylabel("Positive respondent discrimination")
    ax.set_title("All respondent slope intervals include 1 (joint local-Laplace 90%)")
    fig.tight_layout()
    save_plot_with_meta(
        fig,
        plots / "science_irt_slopes.png",
        caption="Full-bank regularized MAP model-discrimination slopes and joint local-Laplace marginal 90% intervals, not MCMC or evidence that true slopes equal1. Proper fixed Gaussian priors; all-zero response vectors are prior-regularized. Full-bank fits are evaluation/reference artifacts, never probe selectors.",
    )
    plt.close(fig)
    agree = json.loads((root / "summary.json").read_bytes())["full_bank_rank_agreement"]
    selected = [
        {
            k: r[k]
            for k in (
                "fit",
                "k",
                "common_full_model2pl_spearman",
                "paired_brier",
                "paired_baseline_brier",
                "paired_withheld_n",
                "rank_confidence_fraction",
                "q_confidence_fraction",
                "rank_mean_width90",
            )
        }
        for r in filtered
        if int(r["k"]) in (0, 2, 4, 8, 14)
    ]
    result = {
        "new_paid_calls": 0,
        "bank_items": 31,
        "observed_respondents": 14,
        "unobserved_original_ordinals": [2, 5],
        "display_anchor_draws": 64,
        "initial_anchor_draws": 8,
        "full_fit_rank_agreement": agree,
        "all_slope_intervals_include_one": bool(np.all((low <= 1) & (high >= 1))),
        "slope_map_min": float(a.min()),
        "slope_map_max": float(a.max()),
        "selected_metrics": selected,
        "paired_prediction_ranges": ranges,
        "conclusion": "More response variation, but no robust model2PL advantage or precise rank guarantee. 8->64 draws changes selectors and apparent four-query ordering. Common-reference ranks optimistic; small source count and nonignorable missingness remain.",
    }
    (root / "report.json").write_bytes(canonical(result))
    print(json.dumps(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--eight-draws", type=Path, required=True)
    parser.add_argument("--plots", type=Path, required=True)
    args = parser.parse_args()
    report(args.results, args.eight_draws, args.plots)


if __name__ == "__main__":
    main()
