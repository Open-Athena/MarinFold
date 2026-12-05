"""Build comparison plots from saved score CSVs, without model inference."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_summary import save_plot_with_meta
from prepare import ROOT

ORDER = ["mochi-sft", "mochi-sft-saved", "mochi-sft-available", "claude-fable-5-2", "claude-opus-5-5", "claude-opus-5",
         "gemini-4-neon-high", "gemini-4-carbon-high", "marinfold-single", "marinfold-consensus"]
LABELS = {"mochi-sft": "Mochi · normal finish /60", "mochi-sft-saved": "Mochi · saved files /60", "mochi-sft-available": "Mochi · available files", "claude-fable-5-2": "Claude Fable 5.2", "claude-opus-5-5": "Claude Opus 5.5",
          "claude-opus-5": "Claude Opus 5", "gemini-4-neon-high": "Gemini 4 Neon",
          "gemini-4-carbon-high": "Gemini 4 Carbon", "marinfold-single": "MarinFold · 1 rollout",
          "marinfold-consensus": "MarinFold · 100 rollouts"}
COLORS = ["#007F86", "#73B6B8", "#B7D8D5", "#C75B39", "#D68063", "#E6AB90", "#8260A5", "#AF98C4", "#738497", "#3D4B5B"]


def finish(fig: plt.Figure, name: str, caption: str) -> None:
    """Save a figure and its reproduction metadata."""
    save_plot_with_meta(fig, ROOT / f"plots/{name}.png", caption=caption,
                        script="plot.py", args=[])
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180, "figure.facecolor": "white"})
    summary = pd.read_csv(ROOT / "data/summary.csv")
    paired = pd.read_csv(ROOT / "data/paired_differences.csv")
    per = pd.read_csv(ROOT / "data/per_protein.csv")
    targets = pd.read_csv(ROOT / "data/targets.csv").sort_values("L")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True, layout="constrained")
    for row, truth in enumerate(("native", "full")):
        for col, cut in enumerate(("L5", "L2")):
            ax = axes[row, col]
            table = summary[summary.metric == f"{truth}_all_{cut}"].set_index("model").loc[ORDER]
            values = table["mean"].to_numpy() * 100
            y = np.arange(len(ORDER))
            ax.barh(y, values, color=COLORS, height=0.68)
            ax.errorbar(values, y, xerr=[values - table.ci_low * 100, table.ci_high * 100 - values],
                        fmt="none", color="#222222", capsize=3, linewidth=1)
            for i, value in enumerate(values):
                ax.text(max(value + 1, table.ci_high.iloc[i] * 100 + 1), i, f"{value:.1f}", va="center", fontsize=10)
            ax.set_yticks(y, [LABELS[model] for model in ORDER])
            ax.invert_yaxis()
            ax.set_xlim(0, 106)
            ax.set_title(f"{'Native-only' if truth == 'native' else 'Full ConFind'} · P@L/{'5' if cut == 'L5' else '2'}", loc="left", fontweight="bold")
            ax.set_xlabel("Precision (%) · sequence separation ≥6")
            ax.grid(axis="x", alpha=0.15)
            ax.set_axisbelow(True)
    fig.suptitle("Sequence-only contact prediction on Sergey's 20 proteins\n"
                 "Exact var_core task prompt; protein means with 95% bootstrap intervals", fontsize=16)
    finish(fig, "model_comparison", "All 20 proteins equally weighted. Mochi /60 rows retain three attempts per protein with failures zero; "
           "available files averages only saved nonempty predictions within each protein (zero for any uncovered protein). "
           "Other LLMs and MarinFold are frozen exp389 results. Intervals resample proteins, not sessions; compute and agent harnesses differ.")

    comparators = ORDER[3:]
    saved_paired = pd.read_csv(ROOT / "data/saved_paired_differences.csv")
    available_paired = pd.read_csv(ROOT / "data/available_paired_differences.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True, layout="constrained")
    for row, truth in enumerate(("native", "full")):
        for col, cut in enumerate(("L5", "L2")):
            ax = axes[row, col]
            table = paired[paired.metric == f"{truth}_all_{cut}"].set_index("reference").loc[comparators]
            values = table.mochi_minus_reference.to_numpy() * 100
            y = np.arange(len(comparators))
            ax.errorbar(values, y - 0.22, xerr=[values - table.ci_low * 100, table.ci_high * 100 - values],
                        fmt="o", color="#007F86", capsize=4, label="Normal finish /60")
            saved_table = saved_paired[saved_paired.metric == f"{truth}_all_{cut}"].set_index("reference").loc[comparators]
            saved_values = saved_table.mochi_minus_reference.to_numpy() * 100
            ax.errorbar(saved_values, y, xerr=[saved_values - saved_table.ci_low * 100, saved_table.ci_high * 100 - saved_values],
                        fmt="s", color="#73B6B8", capsize=3, label="Saved files /60")
            available_table = available_paired[available_paired.metric == f"{truth}_all_{cut}"].set_index("reference").loc[comparators]
            available_values = available_table.mochi_minus_reference.to_numpy() * 100
            ax.errorbar(available_values, y + 0.22, xerr=[available_values - available_table.ci_low * 100,
                                                        available_table.ci_high * 100 - available_values],
                        fmt="^", color="#4D9B80", capsize=3, label="Available files")
            ax.axvline(0, color="gray", linestyle="--", linewidth=1)
            ax.set_yticks(y, [LABELS[model] for model in comparators])
            ax.invert_yaxis()
            ax.set_title(f"{truth.capitalize()} · P@L/{'5' if cut == 'L5' else '2'}", loc="left")
            ax.set_xlabel("Mochi − reference (percentage points)")
            ax.grid(axis="x", alpha=0.15)
            ax.legend(fontsize=9, loc="lower left")
    fig.suptitle("Paired differences on the same 20 proteins\n95% protein-bootstrap intervals", fontsize=16)
    finish(fig, "paired_differences", "Each bootstrap sample uses the same protein indices for both predictors. "
           "Negative values favor the archived reference; intervals do not measure repeat-session uncertainty.")

    fig, axes = plt.subplots(2, 2, figsize=(17, 16), layout="constrained")
    for row, truth in enumerate(("native", "full")):
        for col, cut in enumerate(("L5", "L2")):
            ax = axes[row, col]
            table = per.pivot(index="target", columns="model", values=f"{truth}_all_{cut}").loc[targets.target, ORDER]
            im = ax.imshow(table.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(len(ORDER)), [LABELS[model] for model in ORDER], rotation=45, ha="right", fontsize=9)
            ax.set_yticks(range(20), [f"{r.target}  L={r.L}" for r in targets.itertuples()], fontsize=9)
            ax.set_title(f"{truth.capitalize()} · P@L/{'5' if cut == 'L5' else '2'}", loc="left")
            for i in range(20):
                for j in range(len(ORDER)):
                    value = table.iloc[i, j]
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if value > 0.6 else "black")
    fig.colorbar(im, ax=axes, shrink=0.4, label="Precision")
    fig.suptitle("Per-protein precision · proteins ordered by length", fontsize=17)
    finish(fig, "per_protein", "Means over each model's archived sessions. Mochi /60 rows use three attempts per protein; "
           "available files averages nonempty predictions, with zero for any uncovered protein. "
           "MarinFold single is the archived mean of 100 individual rollouts. No baselines were rerun.")


if __name__ == "__main__":
    main()
