"""Add both ESM heads to the blog's Figure 3 using its exact contact metric."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import subsets
from build_summary import save_plot_with_meta

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARMS = {"released": "esm2_released", "confind": "esm2_confind"}
LABELS = {
    "af3": "AlphaFold3 + MSA",
    "af2": "AlphaFold2 + MSA",
    "boltz2": "Boltz-2 + MSA",
    "protenix_msa": "Protenix v2 + MSA",
    "esmfold2": "ESMFold2",
    "esmfold": "ESMFold",
    "marinfold": "MarinFold",
    "knn": "Sequence KNN",
    "esm2_released": "ESM-2 released contact head",
    "esm2_confind": "ESM-2 ConFind contact head",
    "protenix_ss": "Protenix v2, no MSA",
}
COLORS = {"esm2_released": "#378b9d", "esm2_confind": "#db7840", "marinfold": "#7a4878"}


def digest(path: Path) -> str:
    """Return the SHA-256 of a frozen input or generated artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_baselines(blog_data: Path) -> None:
    """Copy the current Figure 3 rows after validating their published hashes."""
    cohort = json.loads((blog_data / "cohort-305.json").read_text())
    targets = pd.read_csv(DATA / "targets.csv")
    if set(cohort["stems"]) != set(targets.stem) or len(targets) != 305:
        raise ValueError("Figure 3 and exp387 cohorts differ")
    raw_path = blog_data / "poster_product_figure_rows.csv"
    summary_path = blog_data / "contact-summary-305.csv"
    for path, expected in (
        (raw_path, cohort["inputs"][raw_path.name]),
        (summary_path, cohort["outputs"][summary_path.name]),
    ):
        if digest(path) != expected:
            raise ValueError(f"Published Figure 3 input changed: {path}")
    raw = pd.read_csv(raw_path, float_precision="round_trip")
    raw = raw[raw.stem.isin(targets.stem)].copy()
    if set(raw.metric) != {"p_at_l2"} or set(raw.figure) != {"04_contacts_pl2_neff"}:
        raise ValueError("Unexpected Figure 3 metric")
    columns = ["stem", "method", "value", "L", "n_candidate", "n_true", "n_top",
               "eval_set", "tier", "ranking", "source", "source_row", "upstream_row"]
    raw[columns].to_csv(DATA / "figure3_baseline_per_protein.csv", index=False)
    pd.read_csv(summary_path, float_precision="round_trip").to_csv(
        DATA / "figure3_baseline_summary.csv", index=False)
    provenance = {
        "source": str(blog_data), "upstream_revision": cohort["read_revision"],
        "sources_sha256": {str(p): digest(p) for p in (raw_path, summary_path, blog_data / "cohort-305.json")},
        "frozen_files_sha256": {name: digest(DATA / name) for name in (
            "figure3_baseline_per_protein.csv", "figure3_baseline_summary.csv")},
    }
    (DATA / "figure3_input_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def score_head(scores: np.ndarray, resolved: list[int], truth: set[tuple[int, int]], count: int) -> tuple[int, int, list[tuple[int, int]]]:
    """Rank resolved pairs at separation >=6 in original sequence coordinates."""
    positions = np.asarray(sorted(resolved), dtype=np.int64)
    a, b = np.triu_indices(len(positions), 1)
    i, j = positions[a], positions[b]
    keep = j - i >= 6
    i, j = i[keep], j[keep]
    if len(i) < count or not np.isfinite(scores[i, j]).all():
        raise ValueError("Insufficient candidates or nonfinite ESM scores")
    order = np.argsort(-scores[i, j], kind="stable")[:count]
    pairs = [(int(i[k]), int(j[k])) for k in order]
    return len(set(pairs) & truth), len(i), pairs


def score_saved_predictions(baseline: pd.DataFrame) -> pd.DataFrame:
    """Rescore saved ESM matrices, checking the exact Figure 3 candidate counts."""
    reference = baseline[baseline.method == "marinfold"].set_index("stem")
    records = json.loads((ROOT / "scratch/inputs/eval.json").read_text())
    previous = json.loads((ROOT / "scratch/inputs/rankings.json").read_text())
    rows, rankings, pins = [], [], {}
    for record in records:
        stem = record["stem"]
        resolved = sorted(map(int, record["mapping"]))
        truth = {(int(i), int(j)) for i, j, degree in record["truth"] if degree > 0.001 and j - i >= 6}
        if any(degree == 0.001 for _, _, degree in record["truth"]):
            raise ValueError("Strict > and Figure 3's >= threshold differ on this input")
        length = len(record["sequence"])
        if reference.loc[stem, "L"] != length:
            raise ValueError(f"Figure 3 sequence length differs: {stem}")
        count = length // 2
        path = ROOT / "scratch/predictions" / f"{stem}.npz"
        pins[stem] = digest(path)
        with np.load(path) as matrices:
            for key, method in ARMS.items():
                scores = matrices[key]
                correct, candidates, pairs = score_head(scores, resolved, truth, count)
                if candidates != reference.loc[stem, "n_candidate"] or len(truth) != reference.loc[stem, "n_true"]:
                    raise ValueError(f"Figure 3 candidate/truth universe differs: {stem}")
                old_pairs = set(map(tuple, previous[stem][method]["prompt_pairs"]))
                rows.append({"stem": stem, "method": method, "value": correct / count,
                    "L": length, "n_top": count, "n_correct": correct, "n_candidate": candidates,
                    "n_true": len(truth), "changed_pairs_from_helico": len(set(pairs) - old_pairs)})
                rankings.extend({"stem": stem, "method": method, "rank": rank + 1, "i": i, "j": j,
                    "score": float(scores[i, j]), "true_contact": (i, j) in truth}
                    for rank, (i, j) in enumerate(pairs))
    destination = ROOT / "scratch/figure3"
    destination.mkdir(exist_ok=True)
    pd.DataFrame(rankings).to_csv(destination / "ranked_pairs.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0})
    (DATA / "figure3_prediction_hashes.json").write_text(json.dumps(pins, indent=2) + "\n")
    return pd.DataFrame(rows)


def bootstrap(values: np.ndarray) -> tuple[float, float, float]:
    """Match the blog's 5,000 protein draws, seed 325, and percentile interval."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite values")
    rng = np.random.default_rng(325)
    means = values[rng.integers(len(values), size=(5000, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [.025, .975])
    return float(values.mean()), float(low), float(high)


def plot(summary: pd.DataFrame, cohort: str, filename: str, *, native_head_only: bool = False) -> None:
    """Render the original Figure 3 baselines with the requested ESM heads."""
    colors = {**COLORS, "esmc_confind": "#297b58"}
    rows = summary[summary.cohort == cohort].sort_values("mean").reset_index(drop=True)
    if native_head_only:
        rows = rows[rows.method != "esm2_released"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 7.2), layout="constrained")
    fig.patch.set_facecolor("#faf8f5")
    ax.set_facecolor("#faf8f5")
    for index, row in enumerate(rows.itertuples()):
        color = colors.get(row.method, "#777573")
        ax.errorbar(row.mean, index, xerr=[[row.mean - row.ci_low], [row.ci_high - row.mean]],
                    fmt="o", color=color, capsize=3, markersize=8 if row.method in colors else 6, elinewidth=2)
        ax.text(1.025, index, f"{row.mean:.3f}", ha="left", va="center", fontsize=11, color=color)
    labels = {**LABELS, "esm2_confind": "ESM-2, native-ConFind-trained head"} if native_head_only else LABELS
    labels = {**labels, "esmc_confind": "ESM-C 600M, native-ConFind-trained head"}
    ax.set_yticks(range(len(rows)), [labels[m] for m in rows.method], fontsize=11)
    if native_head_only:
        for label, method in zip(ax.get_yticklabels(), rows.method):
            if method in {"esm2_confind", "esmc_confind"}:
                label.set_color(colors[method])
                label.set_fontweight("bold")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Contact precision at L/2  (higher is better)", fontsize=12)
    ax.grid(axis="x", alpha=.18)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    title = "305 natural FoldBench monomers" if cohort == "all" else f"Low-depth natural monomers: Neff <10 (n={int(rows.n.iloc[0])})"
    comparison = "Figure 3 · native ConFind contact prediction" if native_head_only else "Contact prediction: Figure 3 with both ESM-2 heads"
    ax.set_title(f"{title}\n{comparison}", loc="left", fontsize=15, pad=18)
    fig.supxlabel("Native ConFind >0.001 · sequence separation ≥6 · 95% protein-bootstrap intervals", fontsize=9)
    for extension in ("png", "pdf", "svg"):
        path = save_plot_with_meta(fig, ROOT / "plots" / f"{filename}.{extension}", dpi=200,
            caption=f"{title}. Exact Figure 3 resolved pair universe, original-sequence separation >=6, floor(L/2) denominator. Structural baselines rank by pLDDT_i × pLDDT_j × ConFind degree; ESM uses its head scores. Equal protein weights; 5,000 bootstrap draws, seed 325.")
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def main() -> None:
    """Freeze optional source inputs, score saved predictions, and plot comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blog-data", type=Path, help="Freeze Figure 3 baseline inputs from this directory")
    parser.add_argument("--render-only", action="store_true", help="Use committed per-protein scores; no raw predictions needed")
    parser.add_argument("--native-head-only", action="store_true",
                        help="Show the nine original baselines and only the native-ConFind-trained ESM head")
    args = parser.parse_args()
    if args.blog_data:
        freeze_baselines(args.blog_data)
    provenance = json.loads((DATA / "figure3_input_provenance.json").read_text())
    for name, expected in provenance["frozen_files_sha256"].items():
        if digest(DATA / name) != expected:
            raise ValueError(f"Frozen Figure 3 baseline changed: {name}")
    baseline = pd.read_csv(DATA / "figure3_baseline_per_protein.csv", float_precision="round_trip")
    if args.render_only:
        frame = pd.read_csv(DATA / "figure3_per_protein.csv", float_precision="round_trip")
    else:
        new = score_saved_predictions(baseline)
        new.to_csv(DATA / "figure3_esm_precision.csv", index=False)
        frame = pd.concat([baseline[["stem", "method", "value"]], new[["stem", "method", "value"]]], ignore_index=True)
        frame.to_csv(DATA / "figure3_per_protein.csv", index=False)
    targets = pd.read_csv(DATA / "targets.csv")
    cohorts = subsets(targets)
    published = pd.read_csv(DATA / "figure3_baseline_summary.csv", float_precision="round_trip")
    for tier, group in published.groupby("tier"):
        if tier != "All depths":
            cohorts[f"Neff:{tier}"] = set(group.iloc[0].stems.split("|"))
    summaries, deltas = [], []
    for cohort, stems in cohorts.items():
        part = frame[frame.stem.isin(stems)]
        if set(part.method) != set(LABELS):
            raise ValueError("Missing Figure 3 method")
        for method, group in part.groupby("method"):
            if set(group.stem) != stems or group.stem.duplicated().any():
                raise ValueError(f"Incomplete cohort: {cohort}/{method}")
            mean, low, high = bootstrap(group.sort_values("stem").value.to_numpy())
            summaries.append({"cohort": cohort, "method": method, "n": len(stems), "mean": mean, "ci_low": low, "ci_high": high})
        wide = part.pivot(index="stem", columns="method", values="value").sort_index()
        for arm, reference in [("esm2_confind", "esm2_released"), ("marinfold", "esm2_released"),
                               ("marinfold", "esm2_confind"), ("knn", "esm2_released"), ("knn", "esm2_confind")]:
            mean, low, high = bootstrap((wide[arm] - wide[reference]).to_numpy())
            deltas.append({"cohort": cohort, "arm": arm, "reference": reference, "n": len(stems),
                "delta": mean, "ci_low": low, "ci_high": high})
    summary = pd.DataFrame(summaries)
    for row in published.itertuples():
        cohort = "all" if row.tier == "All depths" else f"Neff:{row.tier}"
        got = summary[(summary.cohort == cohort) & (summary.method == row.method)].iloc[0]
        if not np.allclose(got[["mean", "ci_low", "ci_high"]].astype(float),
                           [row.mean, row.ci_low, row.ci_high], atol=1e-12, rtol=0):
            raise ValueError(f"Published Figure 3 statistics did not reproduce: {row.method}/{row.tier}")
    summary.to_csv(DATA / "figure3_summary.csv", index=False)
    pd.DataFrame(deltas).to_csv(DATA / "figure3_paired_deltas.csv", index=False)
    if args.native_head_only:
        plot(summary, "all", "figure3_native_confind_head", native_head_only=True)
        plot(summary, "Neff<10", "figure3_native_confind_head_low_neff", native_head_only=True)
    else:
        plot(summary, "all", "figure3_esm_contact_accuracy")
        plot(summary, "Neff<10", "figure3_esm_contact_accuracy_low_neff")
    protocol = {"cohort": "Exact 305 natural Figure 3 proteins", "metric": "Precision at floor(L_full/2)",
        "eligibility": "Both residues resolved; separation >=6 in original full sequence only",
        "truth": "Native ConFind degree >0.001; no exact-threshold ties, so identical to archived >=0.001",
        "ranking": "ESM head probabilities descending; stable (i,j) ties; no use of correctness labels",
        "intervals": "5000 protein-bootstrap draws, seed325, sorted stems; differences paired within protein",
        "validation": "All 45 original baseline means AND intervals reproduce within 1e-12; every ESM candidate and truth count matches Figure 3",
        "scores_sha256": digest(DATA / "figure3_per_protein.csv")}
    (DATA / "figure3_analysis_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(summary[summary.cohort == "all"].sort_values("mean", ascending=False).to_string(index=False))
    print(pd.DataFrame(deltas).query("cohort == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
