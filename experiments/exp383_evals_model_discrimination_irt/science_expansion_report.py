"""Coverage-aware expansion reports: planned omissions and missing are not failures."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build_summary import save_plot_with_meta
from prepare import canonical
from probe_efficiency import write_csv


def describe_allocated(rows: list[dict]) -> dict:
    """Summarize only actually allocated cells; expose every other denominator."""
    allocated = [r for r in rows if r["allocated"] == "True"]
    scored = [r for r in allocated if r["status"] == "graded"]
    passes = sum(int(r["score"]) for r in scored)
    return {
        "allocated": len(allocated),
        "not_allocated": len(rows) - len(allocated),
        "graded": len(scored),
        "full_passes": passes,
        "graded_not_full_pass": len(scored) - passes,
        "allocated_unscored": len(allocated) - len(scored),
        "unattempted_allocated": sum(r["status"] == "unattempted" for r in allocated),
        "incomplete_allocated": sum(r["status"] == "episode_incomplete" for r in allocated),
        "conditional_full_pass_rate": passes / len(scored) if scored else None,
        "conditional_mean_reward": float(np.mean([float(r["reward"]) for r in scored])) if scored else None,
        "allocated_status_counts": dict(Counter(r["status"] for r in allocated)),
    }


def report(results: Path, plots: Path, analysis: Path | None) -> dict:
    """Build anonymous tables and diagrams; never mistake partial work for completion."""
    with (results / "responses.csv").open() as f:
        rows = list(csv.DictReader(f))
    protocol = json.loads((results / "protocol.json").read_bytes())
    summary = json.loads((results / "summary.json").read_bytes())
    roster = json.loads(Path(__file__).with_name("panel_selection.json").read_bytes())
    models = []
    items = []
    for m in range(16):
        d = describe_allocated([r for r in rows if int(r["model"]) == m])
        d.pop("allocated_status_counts")
        models.append({"model": m, "name": roster[m]["model"], **d})
    for i in range(100):
        subset = [r for r in rows if int(r["item"]) == i]
        d = describe_allocated(subset)
        d.pop("allocated_status_counts")
        d["primary_reference_graded"] = sum(
            r["evaluation_role"] == "reference" and r["status"] == "graded" for r in subset
        )
        d["candidate_probe_graded"] = sum(
            r["evaluation_role"] == "candidate_probe" and r["status"] == "graded" for r in subset
        )
        d["audit_reference_graded"] = sum(
            r["evaluation_role"] == "audit_reference" and r["status"] == "graded" for r in subset
        )
        items.append({"item": i, "global_item": 31 + i, "source_group": int(subset[0]["source_group"]), **d})
    write_csv(results / "model_outcomes.csv", models)
    write_csv(results / "item_outcomes.csv", items)
    d = describe_allocated(rows)
    complete = d["unattempted_allocated"] == 0 and d["incomplete_allocated"] == 0
    d.update(
        items=100,
        new_source_record_groups=100,
        active_model_ordinals=protocol["active_models"],
        collection_complete=complete,
        primary_reference_observations=sum(r["primary_reference_graded"] for r in items),
        items_with_any_primary_reference=sum(r["primary_reference_graded"] > 0 for r in items),
        items_with_all_three_primary_references=sum(r["primary_reference_graded"] == 3 for r in items),
        costs=summary,
        interpretation="Conditional native-grader agreement and coverage, not scientific correctness or a fair direct model ranking.100 source records, not certified independent studies. Planned omissions and unscored outcomes are not zeros.",
    )
    (results / "report.json").write_bytes(canonical(d))
    plots.mkdir(parents=True, exist_ok=True)
    x = np.arange(16)
    fig, ax = plt.subplots(figsize=(12, 5))
    passed = np.array([r["full_passes"] for r in models])
    wrong = np.array([r["graded_not_full_pass"] for r in models])
    missing = np.array([r["allocated_unscored"] for r in models])
    not_alloc = np.array([r["not_allocated"] for r in models])
    ax.bar(x, passed, color="#3b9b73", label="Verified full pass")
    ax.bar(x, wrong, bottom=passed, color="#dca35f", label="Graded, not full pass")
    ax.bar(x, missing, bottom=passed + wrong, color="#bcc2ca", label="Allocated, unscored (NOT zero)")
    ax.bar(
        x,
        not_alloc,
        bottom=passed + wrong + missing,
        facecolor="white",
        edgecolor="#666",
        hatch="///",
        label="Planned omission (NOT failure)",
    )
    ax.set_xticks(x, [r["name"].split("/")[-1] for r in models], rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("New task/model cells")
    ax.set_title("100-source expansion: " + ("complete allocation" if complete else "IN PROGRESS: coverage is partial"))
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_plot_with_meta(
        fig,
        plots / "science_expansion100_outcomes.png",
        caption="100 new source records;13 respondents allocated100 episodes each, Sonnet20audit, ordinals2/5not allocated. Planned omissions/unscored differ from verified non-pass. Conditional grade fractions use different observed task subsets and do not give an unbiased model ranking. All raw task/reference/ID content stays private.",
    )
    plt.close(fig)
    if analysis is not None:
        with (analysis / "metrics.csv").open() as f:
            metrics = list(csv.DictReader(f))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for kind, color in [("1pl", "#3177b5"), ("model_2pl", "#cb6632")]:
            rs = sorted(
                [
                    r
                    for r in metrics
                    if (r["fit"], r["uncertainty"], r["prior"], r["policy"])
                    == (kind, "laplace", "bank_matched", "adaptive_rank")
                ],
                key=lambda r: int(r["k"]),
            )
            k = [int(r["k"]) for r in rs]
            axes[0].plot(k, [float(r["reference_brier"]) for r in rs], marker="o", label=kind, color=color)
            axes[1].plot(
                k, [float(r["median_reference_only_rank_error"]) for r in rs], marker="o", label=kind, color=color
            )
            if kind == "1pl":
                axes[0].axhline(float(rs[0]["zero_query_brier"]), color=color, linestyle=":", label="1PL zero-query")
                axes[0].axhline(
                    float(rs[0]["simple_baseline_brier"]),
                    color="grey",
                    linestyle="--",
                    label="respondent mean baseline",
                )
        axes[0].set_ylabel("Brier on fixed independent reference labels")
        axes[0].set_title("Prospective held-out100-source validation")
        axes[1].set_ylabel("Median calibration-percentile discrepancy")
        axes[1].set_title("Noisy disjoint-reference posterior, NOT truth")
        for ax in axes:
            ax.set_xlabel("Respondent-episode attempts (not HTTP turns)")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
        fig.tight_layout()
        save_plot_with_meta(
            fig,
            plots / "science_expansion100_sparse.png",
            caption="Original31 instruments frozen before new100 labels. Reference Mistral/Haiku/GLM never queried by selectors; exact same available reference labels at every budget/fit. Brier is independent predictive evidence; reference-only posterior percentile errors are not true latent-rank errors. Source-record independence not certified study-level independence; failures/missingness remain explicit. Secondary whole131 refits not primary selectors.",
        )
        plt.close(fig)
    print(json.dumps({k: v for k, v in d.items() if k not in ("costs", "interpretation")}))
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--plots", type=Path, required=True)
    p.add_argument("--analysis", type=Path)
    a = p.parse_args()
    report(a.results, a.plots, a.analysis)


if __name__ == "__main__":
    main()
