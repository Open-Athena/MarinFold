"""Compare fixed ESM predictions under ConFind and conventional Cβ definitions."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_ground_truth import idealized_cb
from build_summary import save_plot_with_meta

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "scratch/audit"
DATA = ROOT / "data"


def validate_notebook_geometry() -> None:
    """Compare the geometry with the reviewed, frozen official notebook function."""
    path = AUDIT / "official_contact_prediction.ipynb"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "5db1d059c6e9f296779c9ee67bd71c48c6775dcfbc10f7d935f3723929c70810":
        raise ValueError("Official reference notebook differs from the reviewed snapshot")
    notebook = json.loads(path.read_text())
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if "def extend" in "".join(c.get("source", [])))
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "extend")
    context = {"np": np}
    # Execute only the reviewed geometry function from the hash-pinned reference.
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<official-esm-notebook>", "exec"), context)  # noqa: S102
    n, ca, c = np.random.default_rng(387).normal(size=(3, 1000, 3))
    actual = idealized_cb(n, ca, c)
    expected = context["extend"](c, n, ca, 1.522, 1.927, -2.143)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
    report = {"official_notebook_url": "https://github.com/facebookresearch/esm/blob/main/examples/contact_prediction.ipynb",
              "notebook_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "random_backbones_checked": 1000,
              "maximum_coordinate_difference": float(np.max(np.abs(actual - expected)))}
    (DATA / "audit_cb_geometry.json").write_text(json.dumps(report, indent=2) + "\n")


def interval(values: np.ndarray) -> tuple[float, float, float]:
    """Return protein-macro mean and a seeded 95% bootstrap interval."""
    rng = np.random.default_rng(325)
    sampled = values[rng.integers(len(values), size=(5000, len(values)))].mean(axis=1)
    return float(values.mean()), *np.quantile(sampled, [0.025, 0.975]).tolist()


def score_all() -> None:
    """Score each fixed head on archived and independently reconstructed truth."""
    records = json.loads((ROOT / "scratch/inputs/eval.json").read_text())
    rows, selected_pairs = [], []
    for record in records:
        stem, sequence = record["stem"], record["sequence"]
        length = len(sequence)
        original = np.zeros((length, length), dtype=bool)
        for i, j, d in record["truth"]:
            original[i, j] = d > 0.001
        with np.load(AUDIT / "ground_truth" / f"{stem}.npz") as gt:
            resolved = np.sort(gt["resolved"])
            common = resolved[np.isfinite(gt["idealized_cb"][resolved]).all(axis=1)]
            observed = resolved[np.isfinite(gt["observed_cb"][resolved]).all(axis=1)]
            confind = np.zeros((length, length), dtype=bool)
            confind[tuple(gt["confind"].T)] = True
            distance = np.linalg.norm(gt["idealized_cb"][:, None, :] - gt["idealized_cb"][None, :, :], axis=-1)
            actual_distance = np.linalg.norm(gt["observed_cb"][:, None, :] - gt["observed_cb"][None, :, :], axis=-1)
        definitions = {
            "archived_confind": (np.array(sorted(map(int, record["mapping"]))), original),
            "corrected_confind": (resolved, confind),
            "matched_confind": (common, confind),
            "idealized_cb8": (common, distance < 8),
            "observed_cb8": (observed, actual_distance < 8),
        }
        with np.load(ROOT / "scratch/predictions" / f"{stem}.npz") as predictions:
            for method in ("released", "confind"):
                scores = predictions[method]
                for definition, (positions, truth) in definitions.items():
                    a, b = np.triu_indices(len(positions), 1)
                    i, j = positions[a], positions[b]
                    for region, minsep in (("all", 6), ("long", 24)):
                        keep = j - i >= minsep
                        x, y = i[keep], j[keep]
                        order = np.argsort(-scores[x, y], kind="stable")
                        for cut, divisor in (("L", 1), ("L/2", 2), ("L/5", 5)):
                            count = min(length // divisor, len(order))
                            chosen = order[:count]
                            value = truth[x[chosen], y[chosen]].mean()
                            rows.append({"stem": stem, "eval_set": record["eval_set"], "method": method,
                                         "definition": definition, "range": region, "cut": cut,
                                         "precision": value, "n_top": count, "n_candidate": len(order),
                                         "n_true": int(truth[x, y].sum()), "length": length})
                            if definition == "idealized_cb8" and cut == "L/2" and region == "all":
                                for rank, index in enumerate(chosen):
                                    u, v = int(x[index]), int(y[index])
                                    selected_pairs.append({"stem": stem, "method": method, "rank": rank + 1,
                                        "i": u, "j": v, "aa_i": sequence[u], "aa_j": sequence[v],
                                        "score": float(scores[u, v]), "confind": bool(confind[u, v]),
                                        "cb8": bool(distance[u, v] < 8), "cb_distance": float(distance[u, v]),
                                        "includes_gly_ala": sequence[u] in "GA" or sequence[v] in "GA"})
    pd.DataFrame(rows).to_csv(DATA / "audit_contact_metrics.csv", index=False)
    pd.DataFrame(selected_pairs).to_csv(AUDIT / "ranked_contact_diagnostics.csv.gz", index=False)


def summarize() -> None:
    """Summarize target-definition effects and draw an auditable comparison."""
    metrics = pd.read_csv(DATA / "audit_contact_metrics.csv")
    rows = []
    for keys, group in metrics.groupby(["method", "definition", "range", "cut"]):
        for subset, frame in (("all305", group), ("eval-val", group[group.eval_set == "eval-val"]),
                              ("eval-test", group[group.eval_set == "eval-test"])):
            mean, low, high = interval(frame.sort_values("stem").precision.to_numpy())
            rows.append(dict(zip(("method", "definition", "range", "cut"), keys)) |
                        {"subset": subset, "n": len(frame), "mean": mean, "ci_low": low, "ci_high": high})
    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / "audit_contact_summary.csv", index=False)
    comparisons = []
    for region in ("all", "long"):
        frame = metrics[(metrics["range"] == region) & (metrics.cut == "L/2")]
        pivot = frame.pivot(index="stem", columns=["method", "definition"], values="precision").sort_index()
        for name, a, b in (
            ("released_cb8_minus_confind", ("released", "idealized_cb8"), ("released", "matched_confind")),
            ("refit_minus_released_cb8", ("confind", "idealized_cb8"), ("released", "idealized_cb8")),
            ("released_corrected_minus_archived", ("released", "corrected_confind"), ("released", "archived_confind")),
        ):
            mean, low, high = interval((pivot[a] - pivot[b]).to_numpy())
            comparisons.append({"comparison": name, "range": region, "n": len(pivot),
                                "mean": mean, "ci_low": low, "ci_high": high})
    pd.DataFrame(comparisons).to_csv(DATA / "audit_paired_deltas.csv", index=False)
    selected = pd.read_csv(AUDIT / "ranked_contact_diagnostics.csv.gz")
    diagnostics = []
    for method, frame in selected.groupby("method"):
        false = frame[~frame.confind]
        counts = {"method": method, "selected_pairs": len(frame), "confind_false_positives": len(false),
                  "false_but_cb8_true": int(false.cb8.sum()),
                  "fraction_confind_false_that_are_cb8_true": float(false.cb8.mean()),
                  "false_but_cb8_true_gly_ala": int((false.cb8 & false.includes_gly_ala).sum()),
                  "cb8_and_confind": int((frame.cb8 & frame.confind).sum()),
                  "confind_not_cb8": int((~frame.cb8 & frame.confind).sum()),
                  "neither": int((~frame.cb8 & ~frame.confind).sum())}
        diagnostics.append(counts)
    pd.DataFrame(diagnostics).to_csv(DATA / "audit_definition_diagnostics.csv", index=False)
    selected_summary = summary[(summary.subset == "all305") & (summary.cut == "L/2")]
    print(selected_summary.to_string(index=False), flush=True)
    print(pd.DataFrame(diagnostics).to_string(index=False), flush=True)


def render_figure() -> None:
    """Render the audit figure from its committed summary table."""
    summary = pd.read_csv(DATA / "audit_contact_summary.csv")
    selected_summary = summary[(summary.subset == "all305") & (summary.cut == "L/2")]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), sharey=True)
    definitions = ["matched_confind", "idealized_cb8", "observed_cb8"]
    labels = ["Native ConFind\n>0.001", "Idealized Cβ\n<8 Å (ESM example)", "Observed Cβ\n<8 Å (glycine: Cα)"]
    for axis, region, title in zip(axes, ("all", "long"), ("Sequence separation ≥6", "Long range: separation ≥24")):
        for method, color, offset, name in (("released", "#378b9d", -.18, "ESM-2 released head"),
                                           ("confind", "#db7840", .18, "ConFind-trained head")):
            frame = selected_summary[(selected_summary.method == method) & (selected_summary.range == region)].set_index("definition").loc[definitions]
            x = np.arange(3) + offset
            axis.bar(x, 100 * frame["mean"], width=.34, color=color, label=name)
            axis.errorbar(x, 100 * frame["mean"], yerr=100 * np.array([frame["mean"]-frame.ci_low, frame.ci_high-frame["mean"]]), fmt="none", color="#333333", capsize=3)
            for pos, value in zip(x, frame["mean"]):
                axis.text(pos, 100 * value + 3.6, f"{value:.1%}", ha="center", fontsize=10)
        axis.set_xticks(np.arange(3), labels)
        axis.set_title(title)
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Mean precision among top floor(L/2) pairs (%)")
    handles, labels_legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc="upper center", bbox_to_anchor=(.5, .94), ncol=2, frameon=False)
    fig.suptitle("ESM-2 contact audit • same 305 natural FoldBench proteins", y=.99, fontweight="bold")
    fig.text(.5, .015, "Fixed predictions; deposited mmCIF residue mapping. L = full input length. Bars: protein means; whiskers: 95% bootstrap CI.\nConFind and idealized Cβ use identical candidates. Distance analyses exclude residues missing the required atoms.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .91))
    for extension in ("png", "pdf", "svg"):
        path = ROOT / "plots" / f"audit_contact_definitions.{extension}"
        save_plot_with_meta(fig, path,
                            caption="Audit of fixed ESM head precision under native ConFind and two 8 Å Cβ targets.")
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def main() -> None:
    """Compute and plot the definition audit from frozen scores and rebuilt labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if not args.render_only:
        validate_notebook_geometry()
        score_all()
        summarize()
    render_figure()


if __name__ == "__main__":
    main()
