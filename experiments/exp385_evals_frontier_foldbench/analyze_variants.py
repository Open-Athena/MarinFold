"""Compare Cβ8 predictions and direct structures on matched original pilot targets."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import (
    LABELS,
    bootstrap,
    canonical_metrics,
    paired_inference_attempts,
    rank_matrix,
    tie_expected_r,
)
from build_summary import save_plot_with_meta
from protocol import REPO, ROOT, SOURCE, read_json, write_json

MF = "MarinFold exp277 native-contact scores"


def cb_truth(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return observed CB/gly-CA indices and inclusive 8 Å contact labels."""
    resolved = np.flatnonzero(np.isfinite(coords).all(axis=1))
    distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    return distances <= 8.0, resolved


def score_contacts() -> None:
    """Score both prompt definitions against geometric truth without looking up answers."""
    cm = canonical_metrics()
    audit = pd.read_csv(ROOT / "data/attempts.csv")
    cb, excluded = paired_inference_attempts(audit[audit.stage == "cb8"])
    excluded.to_csv(ROOT / "data/cb8_infrastructure_excluded.csv", index=False)
    if cb.empty:
        return
    targets = {t["stem"]: t for t in read_json(ROOT / "data/targets.json") if t["stage"] == "pilot"}
    native = {r["stem"]: r for r in map(json.loads, (SOURCE / "gt_universe_scored.jsonl").read_text().splitlines())
              if r["stem"] in targets}
    rows, sensitivities = [], []
    for stem in cb.stem.unique():
        target = targets[stem]
        directory = ROOT / "artifacts/references/geometry"
        with np.load(directory / f"{stem}_geometry.npz") as ref:
            tmat, resolved = cb_truth(ref["cb"])
        pi, pj, sep = cm.resolved_pairs(resolved)
        with np.load(directory / f"foldbench_monomer__{stem}.npz") as scores:
            mf_score = scores["score"].astype(np.float64)
        predictions = [(MF, "frozen_baseline", mf_score, "native-contact training")]
        paired = audit[(audit.stem == stem) & audit.stage.isin(["pilot", "cb8"])]
        for attempt in paired.to_dict("records"):
            stage, model = attempt["stage"], attempt["model"]
            valid = attempt["status"] == "valid"
            path = ROOT / "artifacts" / stage / stem / model.replace("/", "--") / "prediction.json"
            pairs = read_json(path)["pairs_zero_based"] if valid else []
            name = LABELS[model] + (" Cβ8 prompt" if stage == "cb8" else " native prompt (32k)")
            predictions.append((name, attempt["status"], rank_matrix(target["L"], pairs), stage))
        for model, status, score, arm in predictions:
            valid = status in {"valid", "frozen_baseline"}
            metrics = cm.metric_rows(score, tmat, pi, pj, sep, target["L"], with_precision=True)
            for row in metrics:
                if not valid:
                    row = {**row, "precision": float("nan") if row["cut"] == "AUC" else 0.0}
                rows.append({"stem": stem, "eval_set": target["eval_set"], "L": target["L"],
                             "model": model, "status": status, "arm": arm, "truth": "cb8", **row})
            for ran, minimum in (("all", 6), ("long", 24)):
                expected, coverage = tie_expected_r(score, tmat, pi, pj, sep, minimum)
                sensitivities.append({"stem": stem, "model": model, "range": ran,
                                      "tie_expected_r": expected if valid else 0.0,
                                      "positive_r_coverage": coverage if valid else 0.0,
                                      "random_rank_expected_precision": float(tmat[pi[sep >= minimum], pj[sep >= minimum]].mean())})
            # Cross-score the new prompt against the original definition as a
            # diagnostic; do not confuse changing truth with improving predictions.
            if arm == "cb8":
                rec = native[stem]
                ni, nj, ns = cm.resolved_pairs(np.asarray(rec["resolved"]))
                for row in cm.metric_rows(score, cm.true_matrix(rec["L"], rec["contacts"]), ni, nj, ns, rec["L"], with_precision=True):
                    if not valid:
                        row = {**row, "precision": float("nan") if row["cut"] == "AUC" else 0.0}
                    rows.append({"stem": stem, "eval_set": target["eval_set"], "L": target["L"],
                                 "model": model, "status": status, "arm": arm, "truth": "native", **row})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "data/cb8_per_protein.csv", index=False)
    pd.DataFrame(sensitivities).to_csv(ROOT / "data/cb8_tie_sensitivity.csv", index=False)
    summaries, deltas = [], []
    for key, group in table.groupby(["truth", "eval_set", "model", "range", "cut"]):
        truth, subset, model, ran, cut = key
        if cut == "AUC":
            continue
        mean, low, high = bootstrap(group.precision.to_numpy())
        summaries.append({"truth": truth, "eval_set": subset, "model": model, "range": ran, "cut": cut,
                          "precision": mean, "ci_low": low, "ci_high": high, "n": len(group)})
    headline = pd.DataFrame(summaries)
    headline.to_csv(ROOT / "data/cb8_headline.csv", index=False)
    primary = table[(table.truth == "cb8") & (table.cut == "R")]
    for (subset, ran), group in primary.groupby(["eval_set", "range"]):
        pivot = group.pivot(index="stem", columns="model", values="precision")
        for model in LABELS.values():
            name = model + " Cβ8 prompt"
            for reference in (MF, model + " native prompt (32k)"):
                paired = pivot[[name, reference]].dropna()
                mean, low, high = bootstrap((paired[name] - paired[reference]).to_numpy())
                deltas.append({"eval_set": subset, "range": ran, "model": name, "reference": reference,
                               "delta": mean, "ci_low": low, "ci_high": high, "n": len(paired)})
    pd.DataFrame(deltas).to_csv(ROOT / "data/cb8_paired_deltas.csv", index=False)
    plot_comparison(headline[(headline.truth == "cb8") & (headline.cut == "R") & (headline["range"] == "all")],
                    "precision", "Cβ8 contact R-precision", "cb8_comparison", "Cβ8 within 8 Å; glycine Cα; separation ≥6. Same observed-residue pairs for every predictor. Native-prompt outputs used a smaller token ceiling; comparison is exploratory.")
    plot_comparison(headline[(headline.truth == "cb8") & (headline.cut == "L") & (headline["range"] == "all")],
                    "precision", "Cβ8 precision at L", "cb8_precision_at_l", "Conventional top-L Cβ8 contact precision on identical target-specific resolved pairs. Models return up to 2L ranked pairs; no reranking using ground truth.")
    write_json(ROOT / "data/cb8_scoring_provenance.json", {
        "metric_source_sha256": hashlib.sha256(Path(cm.__file__).read_bytes()).hexdigest(),
        "geometry_manifest_sha256": hashlib.sha256((ROOT / "data/geometry_manifest.json").read_bytes()).hexdigest(),
        "failure_policy": "zero precision on paired served targets", "n_targets": cb.stem.nunique(),
        "definition": "CB distance <=8 A, CA for glycine, separation >=6, observed atoms only",
        "marinfold_note": "Frozen native-contact score matrix re-scored against CB8; no CB-trained MarinFold run",
    })


def summarize_structures() -> None:
    """Summarize geometry metrics, keeping CA-only lDDT distinct from all-atom metrics."""
    path = ROOT / "data/structure_per_protein.csv"
    if not path.exists():
        return
    rows = pd.read_csv(path)
    records, deltas = [], []
    for metric in ("gdt_ts", "tm_score", "ca_lddt", "ca_rmsd_angstrom"):
        for (subset, model), group in rows.groupby(["eval_set", "model"]):
            values = group[metric].dropna().to_numpy()
            if not len(values):
                continue
            mean, low, high = bootstrap(values)
            records.append({"eval_set": subset, "model": LABELS.get(model, model), "metric": metric,
                            "value": mean, "ci_low": low, "ci_high": high, "n": len(values)})
        if metric == "ca_lddt":
            continue
        for subset, group in rows.groupby("eval_set"):
            pivot = group.pivot(index="stem", columns="model", values=metric)
            for model in LABELS:
                for reference in ("MarinFold+Helico top-L", "MarinFold+Helico confidence sweep"):
                    paired = pivot[[model, reference]].dropna()
                    mean, low, high = bootstrap((paired[model] - paired[reference]).to_numpy())
                    deltas.append({"eval_set": subset, "metric": metric, "model": model, "reference": reference,
                                   "delta": mean, "ci_low": low, "ci_high": high, "n": len(paired)})
    summary = pd.DataFrame(records)
    summary.to_csv(ROOT / "data/structure_headline.csv", index=False)
    pd.DataFrame(deltas).to_csv(ROOT / "data/structure_paired_deltas.csv", index=False)
    for metric in ("gdt_ts", "tm_score"):
        plot_comparison(summary[summary.metric == metric], "value", metric, f"structure_{metric}",
                        "Direct tool-free Cα coordinates against matching MarinFold+Helico references. Identical Helico scoring implementation and resolved CA coverage; failures count as zero. Confidence selection does not use ground truth.")


def plot_comparison(rows: pd.DataFrame, value: str, title: str, filename: str, caption: str) -> None:
    """Draw matched natural/design comparisons from saved protein-level results."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for axis, subset in zip(axes, ("eval-val", "eval-denovo"), strict=True):
        group = rows[rows.eval_set == subset]
        values = group[value].to_numpy()
        colors = ["#1775a5" if ("GPT" in m or "Claude" in m) else "#8a989c" for m in group.model]
        axis.barh(range(len(group)), values, color=colors)
        axis.errorbar(values, range(len(group)), xerr=np.maximum(0, np.array([values - group.ci_low, group.ci_high - values])), fmt="none", color="#303030", capsize=3)
        axis.set_yticks(range(len(group)), group.model)
        axis.invert_yaxis()
        axis.set_xlim(0, 1)
        axis.set_xlabel(title)
        axis.set_title(f"{subset}, n={int(group.n.max()) if len(group) else 0}")
    fig.suptitle("Original eight-protein pilot • no tools or lookup • 95% protein-bootstrap intervals")
    fig.tight_layout()
    save_plot_with_meta(fig, ROOT / f"plots/{filename}.png", caption=caption)
    plt.close(fig)


def main() -> None:
    """Produce separate contact-definition and direct-structure comparisons."""
    score_contacts()
    summarize_structures()
    low = pd.read_csv(REPO / "experiments/exp260_evals_msa_depth_stratified/data/low_msa_depth_set.csv")
    metadata = pd.DataFrame(read_json(ROOT / "data/targets.json"))
    metadata = metadata[metadata.stage == "pilot"].copy()
    metadata["low_msa_frozen"] = metadata.stem.isin(set(low.stem))
    metadata[["stem", "eval_set", "is_viral", "low_msa_frozen"]].to_csv(ROOT / "data/variant_strata_members.csv", index=False)


if __name__ == "__main__":
    main()
