"""Descriptive science outcomes: never count a missing grade as a verifier zero."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build_summary import save_plot_with_meta
from prepare import canonical


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(rows: list[dict]) -> dict:
    """Separate graded conditional full passes, partial credit, and missing coverage."""
    scored = [r for r in rows if r["status"] == "graded"]
    passed = sum(int(r["score"]) for r in scored)
    return {
        "assigned": len(rows),
        "graded": len(scored),
        "full_passes": passed,
        "graded_not_full_pass": len(scored) - passed,
        "missing": len(rows) - len(scored),
        "conditional_full_pass_rate": passed / len(scored) if scored else None,
        "conditional_mean_reward": float(np.mean([float(r["reward"]) for r in scored])) if scored else None,
        "status_counts": dict(Counter(r["status"] for r in rows)),
    }


def report(root: Path, plots: Path) -> dict:
    """Build scalar tables/plots from already-collected anonymous observations."""
    with (root / "responses.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "items.csv").open() as f:
        items = list(csv.DictReader(f))
    roster = json.loads(Path(__file__).with_name("panel_selection.json").read_bytes())
    models = []
    for m in range(len(roster)):
        subset = [r for r in rows if int(r["model"]) == m]
        d = describe(subset)
        d.pop("status_counts")
        d["shell_calls"] = sum(int(r["tool_calls"]) for r in subset if r["tool_calls"] != "")
        d["tool_using_episodes"] = sum(int(r["tool_calls"]) > 0 for r in subset if r["tool_calls"] != "")
        models.append({"model": m, "name": roster[m]["model"], **d})
    by_item = []
    for item in items:
        d = describe([r for r in rows if r["item"] == item["item"]])
        d.pop("status_counts")
        by_item.append({"item": int(item["item"]), "source_group": int(item["source_group"]), **d})
    summary = {
        **describe(rows),
        "items": len(items),
        "models": len(roster),
        "models_without_grades": [r["model"] for r in models if r["graded"] == 0],
        "complete_panels": sum(r["graded"] == len(roster) for r in by_item),
        "items_with_both_verified_outcomes": sum(
            r["full_passes"] > 0 and r["graded_not_full_pass"] > 0 for r in by_item
        ),
        "source_groups": len({r["source_group"] for r in items}),
        "costs": json.loads((root / "summary.json").read_bytes()),
        "interpretation": "Frozen native-grader agreement conditional on usable grades. Purposively GLM-selected provisional tasks, not independently validated science. Missingness is nonignorable; no cross-MCQ-format quality or latent-difficulty claim.",
    }
    write_csv(root / "model_outcomes.csv", models)
    write_csv(root / "item_outcomes.csv", by_item)
    (root / "report.json").write_bytes(canonical(summary))
    if summary["models_without_grades"]:
        (root / "full_panel_irt_unavailable.json").write_bytes(
            canonical(
                {
                    "reason": "No usable observations for some frozen respondents. Do not invent parameters or silently drop them.",
                    "unobserved_model_ordinals": summary["models_without_grades"],
                    "format_failure_zeros_imputed": False,
                    "primary_full_panel_fit": False,
                    "missingness": "Model/provider/interface dependent; conditional model rates use different item subsets.",
                }
            )
        )
    plots.mkdir(exist_ok=True, parents=True)
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(12, 5))
    passed = np.array([r["full_passes"] for r in models])
    wrong = np.array([r["graded_not_full_pass"] for r in models])
    missing = np.array([r["missing"] for r in models])
    ax.bar(x, passed, label="Verified full pass", color="#3b9b73")
    ax.bar(x, wrong, bottom=passed, label="Graded, not full pass", color="#dca35f")
    ax.bar(x, missing, bottom=passed + wrong, label="Missing/unscored (NOT zero)", color="#bcc2ca")
    ax.set_xticks(x, [r["name"].split("/")[-1] for r in models], rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("Assigned task/model cells")
    ax.set_title("Tool-capable science pilot: verified outcomes and measurement coverage")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_plot_with_meta(
        fig,
        plots / "science_tools_v4_outcomes.png",
        caption="Per-model assigned-cell outcomes. Missing is separate from graded non-pass. One response episode per task/model; seven source-record groups and nonignorable missingness, so no iid confidence bars or direct conditional-rate ranking. Raw questions and provider IDs stay private.",
    )
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("costs", "interpretation")}))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--plots", type=Path, required=True)
    args = parser.parse_args()
    report(args.results, args.plots)


if __name__ == "__main__":
    main()
