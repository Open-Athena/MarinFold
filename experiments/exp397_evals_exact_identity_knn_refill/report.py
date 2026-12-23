"""Render the completed comparison from saved validation-only score tables."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import pandas as pd

from build_summary import save_plot_with_meta

HERE = Path(__file__).resolve().parent
LABELS = {"original":"Original full corpus", "query_deletion_only":"Delete matches to this query",
          "global_deletion_only":"Delete globally excluded documents", "global_refilled":"Global filter + refill",
          "refilled_without_fragments":"Refilled, broad alignments only"}


def main() -> None:
    """Build figures and the summary PDF without rerunning prediction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full-a01")
    args = parser.parse_args()
    data = HERE / "data" / args.run
    validation = json.loads((data / "validation.json").read_text())
    assert validation["validation_proteins"] == 95 and validation["scored_test_proteins"] == 0
    summary = pd.read_csv(data / "summary.csv")
    deltas = pd.read_csv(data / "paired_deltas.csv")
    run = json.loads((data / "run.json").read_text())
    main_rows = summary[summary.truth.eq("native") & summary.separation.eq(6) & summary.divisor.eq(2)].set_index("variant").loc[list(LABELS)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios":[2,1]})
    colors = ["#758492", "#a6aeb5", "#b7c1c9", "#237d9a", "#65a8bb"]
    axes[0].barh(range(5), main_rows["mean"] * 100, color=colors)
    axes[0].set_yticks(range(5), list(LABELS.values()))
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Native-contact P@L/2 (%)")
    for i, (_, row) in enumerate(main_rows.iterrows()):
        axes[0].text(row["mean"] * 100 + 1, i, f'{row["mean"] * 100:.1f}', va="center")
    per = pd.read_csv(data / "per_protein.csv")
    pivot = per[per.truth.eq("native") & per.separation.eq(6) & per.divisor.eq(2)].pivot(index="stem", columns="variant", values="value")
    axes[1].scatter(pivot.original, pivot.global_refilled, s=17, alpha=.7, color="#237d9a")
    axes[1].plot([0,1], [0,1], color="#888888", lw=1)
    axes[1].set(xlim=(0,1), ylim=(0,1), xlabel="Original P@L/2", ylabel="Filtered + refilled P@L/2")
    fig.suptitle("Exact-identity filtering with replacement neighbors · 95 validation proteins", fontsize=13)
    fig.subplots_adjust(left=.28, bottom=.20, right=.98, top=.86, wspace=.35)
    fig.text(.02, .035, "Global rule: identity ≥30% and either coverage ≥50%. Each selected replacement is checked against all protection sequences.\nThe global MMseqs search remains heuristic. The last row deletes fragments without another refill.", fontsize=9)
    plots = HERE / "plots"
    plots.mkdir(exist_ok=True)
    save_plot_with_meta(fig, plots / "comparison.png", caption="Validation-only native-contact scores; paired per-protein comparison on the right.")
    plt.close(fig)
    chosen = deltas[deltas.truth.eq("native") & deltas.separation.eq(6) & deltas.divisor.eq(2)].set_index("comparison")
    original_delta = chosen.loc["global_refilled minus original"]
    global_delta = chosen.loc["global_refilled minus global_deletion_only"]
    rows = [f'{LABELS[name]}: {main_rows.loc[name,"mean"]*100:.2f}%; mean neighbors {main_rows.loc[name,"mean_neighbors"]:.2f}.' for name in LABELS]
    narrative = [
        "# Exact-identity filtering and refilled sequence KNN",
        "## Result on the fixed validation set\n\n" + "\n".join(rows),
        "## Paired comparisons\n\n" +
        f'Refill minus original: {original_delta.mean_delta*100:+.2f} percentage points (95% CI {original_delta.ci_low*100:+.2f}, {original_delta.ci_high*100:+.2f}).\n' +
        f'Refill minus global deletion only: {global_delta.mean_delta*100:+.2f} points (95% CI {global_delta.ci_low*100:+.2f}, {global_delta.ci_high*100:+.2f}).\n' +
        "Intervals bootstrap 95 proteins in pairs, 5,000 draws. Test contact scores were not read.",
        "## Scope and checks\n\n" +
        f'{run["corpus_documents"]:,} actual training documents; {run["reference_sequences"]:,} distinct protection sequences.\n' +
        f'{run["final_excluded"]:,} documents globally excluded. Largest prefilter list: {run["prefilter_max_candidates"]:,} of {run["prefilter_limit"]:,}.\n' +
        "Counted aligned identity, integer boundary checks, exact spans. Sensitive global search plus exhaustive selected-neighbor checks.\n" +
        "Fixed contact definitions, resolved positions and budgets; 570 archived validation scores reproduced.\n" +
        "This measures retrieval after filtering. It does not measure retraining MarinFold or prove absence of structural homology.",
    ]
    (HERE / "summary_narrative.md").write_text("\n\n".join(narrative) + "\n")
    subprocess.run([sys.executable, str(HERE / "build_summary.py")], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
