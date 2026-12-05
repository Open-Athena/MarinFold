"""Reproduce exp389 scoring, audit frozen baselines, and score Mochi without inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import ROOT

METRICS = [f"{truth}_{span}_{cut}" for truth in ("native", "full")
           for span in ("all", "long") for cut in ("L5", "L2", "L")]


def read_contacts(path: Path) -> list[tuple[int, int]]:
    """Use exp389's parser, retaining duplicates and order until matrix construction."""
    pairs = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].isdigit() and fields[1].isdigit():
            pairs.append(tuple(sorted((int(fields[0]), int(fields[1])))))
    return pairs


def score_pairs(pairs: list[tuple[int, int]], record: dict, listed_only: bool = False) -> dict:
    """Rank resolved candidate pairs exactly as exp389/exp89, with stable zero ties.

    The primary score pads a short list with zero-score candidates, reproducing
    Sergey's scorer. The optional diagnostic counts unlisted selected pairs as
    wrong while retaining the same full-length denominator.
    """
    length = record["L"]
    truth = {(int(i), int(j)) for i, j, degree in record["contacts"]
             if degree >= 0.001 and j - i >= 6 and 0 <= i < j < length}
    ranks = {}
    for rank, (i, j) in enumerate(pairs):
        i, j = sorted((i - 1, j - 1))
        if 0 <= i < j < length and (i, j) not in ranks:
            ranks[i, j] = len(pairs) - rank
    resolved = np.array(record["resolved"], dtype=int)
    a, b = np.triu_indices(len(resolved), k=1)
    pi, pj = resolved[a], resolved[b]
    scores = np.array([ranks.get((i, j), 0) for i, j in zip(pi, pj, strict=True)])
    labels = np.array([(i, j) in truth for i, j in zip(pi, pj, strict=True)])
    if listed_only:
        labels &= scores > 0
    out = {}
    for span, separation in (("all", 6), ("long", 24)):
        selected = pj - pi >= separation
        order = np.argsort(-scores[selected], kind="mergesort")
        ranked = labels[selected][order]
        for cut, budget in (("L5", max(1, length // 5)), ("L2", max(1, length // 2)), ("L", length)):
            n = min(budget, len(ranked))
            out[f"{span}_{cut}"] = float(ranked[:n].sum() / n) if n else float("nan")
    return out


def load_truth() -> dict:
    """Load the two frozen 20-protein label files."""
    return {mode: {rec["stem"]: rec for rec in map(json.loads, (ROOT / f"data/truth_{mode}.jsonl").read_text().splitlines())}
            for mode in ("native", "full")}


def audit_baselines(truth: dict, directory: Path) -> None:
    """Re-score all archived test sessions and require published four-digit equality."""
    sessions = pd.read_csv(ROOT / "data/baseline_sessions.csv")
    errors = []
    n = 0
    for row in sessions.to_dict("records"):
        if row["status"] != "ok":
            raise ValueError("Unexpected failed archived test session")
        path = directory / "exp389_predictions" / "var_core" / row["model"] / "test" / f"{row['target']}_run{row['run']}" / "contacts.txt"
        pairs = read_contacts(path)
        for mode in ("native", "full"):
            metrics = score_pairs(pairs, truth[mode][row["target"]])
            for key, value in metrics.items():
                errors.append(abs(round(value, 4) - row[f"{mode}_{key}"]))
                n += 1
    report = {"sessions": len(sessions), "precision_values_checked": n,
              "max_abs_error_after_published_rounding": max(errors),
              "all_match": bool(max(errors) < 1e-12)}
    (ROOT / "data/baseline_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["all_match"]:
        raise ValueError(f"Baseline score mismatch: {report}")
    print(report)


def bootstrap(values: np.ndarray, draws: np.ndarray) -> tuple[float, float]:
    """Return a protein-level percentile interval using shared bootstrap draws."""
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def summarize(per_protein: pd.DataFrame, focal: str = "mochi-sft", suffix: str = "") -> None:
    """Report equal-protein means and paired differences, never pooled sessions."""
    targets = sorted(pd.read_csv(ROOT / "data/targets.csv").target)
    draws = np.random.default_rng(393).integers(0, 20, size=(20000, 20))
    summaries, paired = [], []
    mochi = per_protein[per_protein.model == focal].set_index("target").loc[targets]
    for model, group in per_protein.groupby("model", sort=False):
        if sorted(group.target) != targets:
            raise ValueError(f"Incomplete model: {model}")
        group = group.set_index("target").loc[targets]
        for metric in METRICS:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap(values, draws)
            summaries.append({"model": model, "metric": metric, "proteins": 20,
                              "mean": values.mean(), "ci_low": low, "ci_high": high})
            if model != focal:
                difference = mochi[metric].to_numpy(dtype=float) - values
                low, high = bootstrap(difference, draws)
                paired.append({"reference": model, "metric": metric, "mochi_minus_reference": difference.mean(),
                               "ci_low": low, "ci_high": high, "wins": int((difference > 1e-8).sum()),
                               "ties": int((abs(difference) <= 1e-8).sum()), "proteins": 20})
    if not suffix:
        pd.DataFrame(summaries).to_csv(ROOT / "data/summary.csv", index=False)
    pd.DataFrame(paired).to_csv(ROOT / f"data/{suffix}paired_differences.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", type=Path, default=ROOT / "artifacts/baselines")
    parser.add_argument("--mochi-dir", type=Path, default=ROOT / "artifacts/mochi")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    truth = load_truth()
    audit_baselines(truth, args.baseline_dir)
    if args.audit_only:
        return
    targets = pd.read_csv(ROOT / "data/targets.csv")
    scores, timings = [], []
    server_metadata = json.loads((ROOT / "data/server_metadata.json").read_text())
    for row in targets.to_dict("records"):
        for run in range(3):
            directory = args.mochi_dir / f"{row['target']}_run{run}"
            outcome = json.loads((directory / "outcome.json").read_text())
            collection = json.loads((directory / "collection.json").read_text())
            outcome = {**outcome, **{key: collection[key] for key in ("status", "contacts_present", "script_present")}}
            events = list(map(json.loads, (directory / "trace.jsonl").read_text().splitlines()))
            responses = [event["body"] for event in events if event["event"] == "response"]
            timing = dict(outcome)
            timing["request_count"] = sum(event["event"] == "request" for event in events)
            timing["response_count"] = len(responses)
            timing["server_timing_complete"] = timing["request_count"] == timing["response_count"]
            timing["api_elapsed_seconds"] = outcome["elapsed_seconds"]
            timing["elapsed_seconds"] = sum((response["metrics"]["time_to_first_token_ms"]
                                              + response["metrics"]["generation_time_ms"]) / 1000 for response in responses)
            timing["queue_seconds"] = sum(response["metrics"]["queue_time_ms"] / 1000 for response in responses)
            timing["timing_definition"] = "sum(server TTFT + generation), scheduling to last token, completed responses only"
            timing.update({key: server_metadata[key] for key in
                           ("gpu_name", "gpu_total_memory_gb", "gpu_compute_capability", "torch_version")})
            timing["client_hostname"] = outcome["hostname"]
            timing["client_platform"] = outcome["platform"]
            timing["hostname"] = server_metadata["hostname"]
            timing["platform"] = server_metadata["platform"]
            timing["worker_metadata_scope"] = "observed serving gang head task; inference uses distributed expert parallelism"
            timings.append(timing)
            pairs = read_contacts(directory / "contacts.txt") if outcome["contacts_present"] else []
            valid = {(i, j) for i, j in pairs if 1 <= i < j <= row["L"] and j - i >= 6}
            score = {"model": "mochi-sft", "target": row["target"], "run": run,
                     "status": outcome["status"], "L": row["L"], "requested_pairs": round(1.9 * row["L"]),
                     "parsed_pairs": len(pairs), "unique_valid_pairs": len(valid),
                     "script_present": outcome["script_present"]}
            for mode in ("native", "full"):
                for key, value in score_pairs(pairs, truth[mode][row["target"]]).items():
                    score[f"{mode}_{key}"] = value if outcome["status"] == "completed" else 0.0
                    score[f"saved_{mode}_{key}"] = value if pairs else 0.0
                for key, value in score_pairs(pairs, truth[mode][row["target"]], listed_only=True).items():
                    score[f"listed_{mode}_{key}"] = value if outcome["status"] == "completed" else 0.0
            scores.append(score)
    sessions = pd.DataFrame(scores)
    sessions.to_csv(ROOT / "data/mochi_sessions.csv", index=False)
    pd.DataFrame(timings).to_csv(ROOT / "data/timings.csv", index=False)
    mochi = sessions.groupby(["model", "target"], as_index=False)[METRICS].mean()
    mochi["sessions"] = 3
    saved = sessions.groupby("target", as_index=False)[[f"saved_{m}" for m in METRICS]].mean()
    saved = saved.rename(columns={f"saved_{m}": m for m in METRICS})
    saved["model"] = "mochi-sft-saved"
    saved["sessions"] = 3
    nonempty = sessions[sessions.parsed_pairs > 0]
    available = nonempty.groupby("target")[[f"saved_{m}" for m in METRICS]].mean()
    available = available.rename(columns={f"saved_{m}": m for m in METRICS})
    available["sessions"] = nonempty.groupby("target").size()
    available = available.reindex(targets.target.to_list()).fillna(0).reset_index()
    available["sessions"] = available.sessions.astype(int)
    available["model"] = "mochi-sft-available"
    sensitivities = []
    for label, prefix in (("primary_completed_sessions", ""), ("saved_files_including_failed_sessions", "saved_"),
                          ("listed_pairs_only_completed_sessions", "listed_")):
        for metric in METRICS:
            values = sessions.groupby("target")[f"{prefix}{metric}"].mean()
            sensitivities.append({"analysis": label, "metric": metric, "mean": values.mean(), "proteins": 20})
    for metric in METRICS:
        sensitivities.append({"analysis": "available_files_per_protein", "metric": metric,
                              "mean": available[metric].mean(), "proteins": 20})
    pd.DataFrame(sensitivities).to_csv(ROOT / "data/sensitivity.csv", index=False)
    baseline = pd.read_csv(ROOT / "data/baseline_per_protein.csv")
    reference = pd.read_csv(ROOT / "data/marinfold_reference.csv").rename(columns={"predictor": "model"})
    reference["sessions"] = 100
    columns = ["model", "target", "sessions", *METRICS]
    combined = pd.concat([mochi[columns], saved[columns], available[columns], baseline[columns], reference[columns]], ignore_index=True)
    combined.to_csv(ROOT / "data/per_protein.csv", index=False)
    summarize(combined)
    summarize(combined, focal="mochi-sft-saved", suffix="saved_")
    summarize(combined, focal="mochi-sft-available", suffix="available_")
    print(sessions.groupby("status").size().to_string())


if __name__ == "__main__":
    main()
