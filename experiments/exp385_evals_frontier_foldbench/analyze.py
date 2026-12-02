"""Score frozen API outputs with exp89 and compare identical FoldBench targets."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_summary import save_plot_with_meta
from protocol import MODEL_SPECS, REPO, ROOT, SOURCE, read_json, write_json

BASELINE = "MarinFold exp277 step266344 (Helico contact source)"
LABELS = {"openai/gpt-6.2-astra": "GPT-6.2 Astra", "anthropic/claude-fable-5.2": "Claude Fable 5.2"}


def canonical_metrics() -> ModuleType:
    """Import the actual exp89 measurement implementation without copying it."""
    path = REPO / "experiments/exp89_evals_contacts_v1_model_on_eval_set/compute_metrics.py"
    spec = importlib.util.spec_from_file_location("exp89_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rank_matrix(length: int, pairs: list[list[int]]) -> np.ndarray:
    """Encode strictly ordered pairs as positive ranks; all unspecified pairs tie at zero."""
    score = np.zeros((length, length), dtype=np.float64)
    for rank, (i, j) in enumerate(pairs):
        score[i, j] = score[j, i] = len(pairs) - rank
    return score


def bootstrap(values: np.ndarray) -> tuple[float, float, float]:
    """Return a protein-mean and fixed-seed 95% percentile bootstrap interval."""
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(385)
    samples = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(samples, .025)), float(np.quantile(samples, .975))


def paired_inference_attempts(audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep both models on served targets, retaining model failures but not service errors."""
    if audit.duplicated(["stem", "model"]).any():
        raise ValueError("Duplicate model/target results")
    complete = audit[audit.status.isin(["valid", "invalid_output"])].copy()
    if "error" in complete:
        complete = complete[complete.error != "in_band_api_error"]
    served_counts = complete.groupby("stem").model.nunique()
    common = set(served_counts[served_counts == len(MODEL_SPECS)].index)
    keep = audit.stem.isin(common)
    return audit[keep].copy(), audit[~keep].copy()


def tie_expected_r(score: np.ndarray, truth: np.ndarray, pi: np.ndarray, pj: np.ndarray,
                   sep: np.ndarray, minimum: int) -> tuple[float, float]:
    """Report R-precision under uniform zero-tail ties and positive-score coverage.

    This is a sensitivity diagnostic only. The headline remains exp89's stable
    sort, including its deterministic ordering of unspecified pairs.
    """
    keep = sep >= minimum
    s, g = score[pi[keep], pj[keep]], truth[pi[keep], pj[keep]]
    r = int(g.sum())
    if r == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    positive = int((s > 0).sum())
    k = min(r, positive)
    hits = float(g[order[:k]].sum())
    if k < r:
        hits += (r - k) * float(g[order[k:]].mean())
    return hits / r, min(positive / r, 1.0)


def main() -> None:
    """Produce canonical per-protein scores, explicit completeness and paired summaries."""
    cm = canonical_metrics()
    targets = pd.DataFrame(read_json(ROOT / "data/targets.json"))
    audit = pd.read_csv(ROOT / "data/attempts.csv")
    audit = audit[audit.stage.isin(["pilot", "round2"])].copy()
    audit, excluded = paired_inference_attempts(audit)
    excluded.to_csv(ROOT / "data/infrastructure_excluded.csv", index=False)
    if audit.empty:
        raise ValueError("No paired completed generations yet; infrastructure attempts are not model accuracy")
    attempted = set(audit.stem)
    allowed = targets[targets.stem.isin(attempted)].copy()
    # Do not score or analyze held-out proteins. GT is opened only by this scorer,
    # never by the predictor, and nothing from this process is returned to a model.
    gt = {r["stem"]: r for r in map(json.loads, (SOURCE / "gt_universe_scored.jsonl").read_text().splitlines())
          if r["stem"] in set(allowed.stem)}
    rows, sensitivity = [], []
    for attempt in audit.to_dict("records"):
        stem, model = attempt["stem"], attempt["model"]
        rec = gt[stem]
        directory = ROOT / "artifacts" / attempt["stage"] / stem / model.replace("/", "--")
        valid = attempt["status"] == "valid"
        pairs = read_json(directory / "prediction.json")["pairs_zero_based"] if valid else []
        score = rank_matrix(rec["L"], pairs)
        tmat = cm.true_matrix(rec["L"], rec["contacts"])
        pi, pj, sep = cm.resolved_pairs(np.asarray(rec["resolved"], dtype=np.int64))
        metrics = cm.metric_rows(score, tmat, pi, pj, sep, rec["L"], with_precision=True)
        for metric in metrics:
            # Failures are explicit zeros in the intent-to-predict headline, not a
            # fabricated zero matrix that would get lucky deterministic-tail hits.
            if not valid and metric["cut"] != "AUC" and metric["n_top"]:
                metric = {**metric, "precision": 0.0}
            if not valid and metric["cut"] == "AUC":
                metric = {**metric, "precision": float("nan")}
            rows.append({"stem": stem, "model": LABELS[model], "status": attempt["status"], **metric})
        for name, minimum in (("all", 6), ("long", 24)):
            value, coverage = tie_expected_r(score, tmat, pi, pj, sep, minimum)
            sensitivity.append({"stem": stem, "model": LABELS[model], "range": name,
                                "tie_expected_r": value if valid else 0.0,
                                "positive_r_coverage": coverage if valid else 0.0})
        if valid:
            np.savez_compressed(directory / "scores.npz", score=score)
    frontier = pd.DataFrame(rows)
    baseline_path = REPO / "experiments/exp277_models_single_mpnn_pilot/data/eval_rollout_v2/contact_precision_all.csv"
    baseline = pd.read_csv(baseline_path)
    baseline = baseline[(baseline.dataset == "foldbench_monomer") & baseline.stem.isin(attempted)].copy()
    if set(baseline.stem) != attempted:
        raise ValueError("Exp277 baseline missing a matched target")
    baseline["model"] = BASELINE
    baseline["status"] = "frozen_baseline"
    baseline = baseline[["stem", "model", "status", "range", "cut", "precision", "n_candidate", "n_true", "n_top"]]
    old = pd.read_csv(SOURCE / "per_protein.csv.gz").rename(columns={"predictor": "model"})
    old = old[old.stem.isin(attempted)].copy()
    old["status"] = "frozen_baseline"
    all_rows = pd.concat([frontier, baseline, old], ignore_index=True)
    metadata = allowed[["stem", "eval_set", "stage", "L", "is_viral"]]
    all_rows = all_rows.merge(metadata, on="stem", validate="many_to_one")
    if all_rows.duplicated(["stem", "model", "range", "cut"]).any():
        raise ValueError("Duplicate predictor metric rows")
    all_rows.to_csv(ROOT / "data/per_protein.csv", index=False)
    pd.DataFrame(sensitivity).merge(metadata, on="stem").to_csv(ROOT / "data/tie_sensitivity.csv", index=False)
    overview, deltas = [], []
    scopes = ("pilot", "round2") if (ROOT / "data/round2_protocol.json").exists() else ("pilot", "round2", "combined")
    for scope in scopes:
        selected = all_rows if scope == "combined" else all_rows[all_rows.stage == scope]
        primary = selected[(selected.cut == "R") & selected["range"].isin(["all", "long"])]
        for (subset, model, ran), group in primary.groupby(["eval_set", "model", "range"]):
            mean, low, high = bootstrap(group.precision.to_numpy())
            overview.append({"scope": scope, "eval_set": subset, "model": model, "range": ran,
                             "r_precision": mean, "ci_low": low, "ci_high": high,
                             "n": int(group.precision.notna().sum()),
                             "n_invalid": int((~group.status.isin(["valid", "frozen_baseline"])).sum())})
        for (subset, ran), group in primary.groupby(["eval_set", "range"]):
            pivot = group.pivot(index="stem", columns="model", values="precision")
            for model in LABELS.values():
                if model not in pivot:
                    continue
                for reference in (BASELINE, "seq-KNN (decontaminated corpus)", "Protenix-v2 single-seq", "ESMFold2"):
                    paired = pivot[[model, reference]].dropna()
                    mean, low, high = bootstrap((paired[model] - paired[reference]).to_numpy())
                    deltas.append({"scope": scope, "eval_set": subset, "range": ran, "model": model,
                                   "reference": reference, "delta": mean, "ci_low": low, "ci_high": high, "n": len(paired)})
    headline = pd.DataFrame(overview)
    headline.to_csv(ROOT / "data/headline.csv", index=False)
    pd.DataFrame(deltas).to_csv(ROOT / "data/paired_deltas.csv", index=False)
    # Frozen low-MSA cut: no natural eval-val members. Explicitly report lack of
    # natural coverage rather than spending held-out reads to fill this table.
    low = pd.read_csv(REPO / "experiments/exp260_evals_msa_depth_stratified/data/low_msa_depth_set.csv")
    low_stems = set(low.stem)
    cuts = []
    primary = all_rows[(all_rows.cut == "R") & (all_rows["range"] == "all")]
    for (scope, subset, model), group in primary.groupby(["stage", "eval_set", "model"]):
        for label, subset_rows in (("viral", group[group.is_viral == 1]),
                                   ("nonviral", group[group.is_viral == 0]),
                                   ("low_msa_frozen", group[group.stem.isin(low_stems)])):
            cuts.append({"scope": scope, "eval_set": subset, "model": model, "cut": label,
                         "r_precision": subset_rows.precision.mean(), "n": len(subset_rows)})
    pd.DataFrame(cuts).to_csv(ROOT / "data/strata.csv", index=False)
    audit.merge(metadata, on="stem", suffixes=("", "_target")).groupby(
        ["stage", "eval_set", "model", "status"], dropna=False).size().rename("n").reset_index().to_csv(
            ROOT / "data/completeness.csv", index=False)
    write_json(ROOT / "data/scoring_provenance.json", {
        "ground_truth_sha256": hashlib.sha256((SOURCE / "gt_universe_scored.jsonl").read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        "exp245_baseline_sha256": hashlib.sha256((SOURCE / "per_protein.csv.gz").read_bytes()).hexdigest(),
        "metric_source_sha256": hashlib.sha256(Path(cm.__file__).read_bytes()).hexdigest(),
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parser_source_sha256": hashlib.sha256((ROOT / "protocol.py").read_bytes()).hexdigest(),
        "n_paired_served_targets": len(attempted), "n_allowed_targets": len(targets),
        "n_infrastructure_excluded_targets": int(excluded.stem.nunique()),
        "held_out_scored": 0, "failure_policy": "zero precision; separate success-only rows available by status",
        "tie_policy": "canonical exp89 stable mergesort; uniform zero-tail R diagnostic separate",
    })
    for scope in ("pilot", "round2"):
        if scope in headline.scope.values:
            plot(headline, scope)
    reporting_scope = "round2" if "round2" in headline.scope.values else "pilot"
    print(headline[(headline.scope == reporting_scope) & (headline["range"] == "all")].to_string(index=False))


def plot(headline: pd.DataFrame, scope: str) -> None:
    """Plot matched contact accuracy for the two sets with protein bootstrap intervals."""
    order = [*LABELS.values(), BASELINE, "#232 m2-p06 (decontaminated)",
             "seq-KNN (decontaminated corpus)", "Protenix-v2 single-seq", "ESMFold2"]
    short = {BASELINE: "MarinFold exp277", "#232 m2-p06 (decontaminated)": "MarinFold exp232",
             "seq-KNN (decontaminated corpus)": "Sequence-KNN (decontam.)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, subset in zip(axes, ["eval-val", "eval-denovo"], strict=True):
        part = headline[(headline.scope == scope) & (headline.eval_set == subset) & (headline["range"] == "all")].set_index("model")
        part = part.reindex([m for m in order if m in part.index])
        values = part.r_precision.to_numpy()
        colors = ["#1565a2" if m in LABELS.values() else "#8798a4" for m in part.index]
        ax.barh(np.arange(len(part)), values, color=colors)
        ax.errorbar(values, np.arange(len(part)), xerr=np.maximum(0, np.array([values - part.ci_low, part.ci_high - values])),
                    fmt="none", color="#25333e", capsize=3)
        ax.set_yticks(np.arange(len(part)), [short.get(m, m) for m in part.index])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"{subset}: matched targets, n={int(part.n.max()) if len(part) else 0}")
        ax.set_xlabel("All-range contact R-precision")
    fig.suptitle(f"Sequence-only frontier models ({scope}): no tools or lookup\nInvalid outputs count as zero; 95% protein-bootstrap intervals")
    fig.tight_layout()
    save_plot_with_meta(fig, ROOT / f"plots/{scope}_contact_comparison.png",
                        caption="Canonical exp89 R-precision on identical attempted targets. Single frontier response versus published 100-rollout MarinFold. Unknown frontier training exposure; contact accuracy, not 3D folding accuracy.")
    plt.close(fig)


if __name__ == "__main__":
    main()
