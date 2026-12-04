"""Retrospective source-group cross-validation of expanded-bank 1PL/2PL panels.

All calibration, priors, availability and panel selection exclude test sources.
Reserved reference outcomes never enter test-item probe selection. This refit
is not a replacement for the earlier prospective original31-anchor experiment.
"""

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from analyze import KINDS, fit
from parameter_uncertainty import laplace_anchors
from prepare import canonical, sha
from probe_efficiency import conditioned, target_summary, write_csv
from science_expansion_analysis import BUDGETS, candidate_design, load_public, replay_candidates, reserved_score
from science_irt import full_tables, load_science

POLICIES = ("fixed_information", "shared_1pl_fixed", "adaptive_rank", "random")
CANDIDATES = (0, 1, 3, 4, 6, 8, 9, 10, 13, 15)
REFERENCES = (7, 11, 14)


def grouped_folds(groups: np.ndarray, count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Balance group sizes without reading responses; test every item once."""
    unique, sizes = np.unique(groups, return_counts=True)
    if not 2 <= count <= len(unique):
        raise ValueError("Invalid number of source-group folds")
    shuffled = np.random.default_rng(seed).permutation(len(unique))
    order = sorted(shuffled, key=lambda j: -int(sizes[j]))
    bins: list[list[int]] = [[] for _ in range(count)]
    loads = np.zeros(count, dtype=int)
    for j in order:
        k = int(np.argmin(loads))
        bins[k].append(int(unique[j]))
        loads[k] += sizes[j]
    return [(np.flatnonzero(~np.isin(groups, gs)), np.flatnonzero(np.isin(groups, gs))) for gs in bins]


def load_bank(original: Path, expansion: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine anonymous matrices while keeping nonoverlapping source labels."""
    old, old_groups, active, _ = load_science(original)
    new, new_groups, _ = load_public(expansion)
    if old.shape != (31, 14) or np.isfinite(old).sum() != 291 or np.isfinite(new).sum() != 920:
        raise ValueError("Expected unchanged completed science matrices")
    groups = np.concatenate([old_groups, new_groups + old_groups.max() + 1])
    y = np.concatenate([old, new[:, active]])
    if y.shape != (131, 14) or len(np.unique(groups)) != 107:
        raise ValueError("Expanded-bank/source contract changed")
    return y, groups, active


def request_counts(original: Path, expansion: Path) -> dict[tuple[int, int], dict]:
    """Describe observed episode costs/HTTPs, not inference-free price guarantees."""
    result = {}
    for root, offset in [(original, 0), (expansion, 31)]:
        for r in csv.DictReader((root / "physical_timings.csv").open()):
            if r["attempt_kind"] != "task_episode":
                continue
            key = (int(r["item"]) + offset, int(r["model"]))
            entry = result.setdefault(key, {"requests": 0, "known_usd": 0.0, "unknown": 0})
            entry["requests"] += 1
            if r["cost_usd"]:
                entry["known_usd"] += float(r["cost_usd"])
            else:
                entry["unknown"] += 1
    return result


def aggregate(rows: list[dict]) -> list[dict]:
    """Aggregate all test folds using fixed reference denominators."""
    out = []
    for prior in ("bank_matched", "diffuse"):
        for policy in POLICIES:
            for kind in KINDS:
                for k in BUDGETS:
                    rs = [r for r in rows if (r["prior"], r["policy"], r["fit"], r["k"]) == (prior, policy, kind, k)]
                    n = sum(r["reference_n"] for r in rs)
                    errors = [r["reference_rank_error"] for r in rs if r["reference_n"]]
                    out.append(
                        {
                            "prior": prior,
                            "policy": policy,
                            "fit": kind,
                            "k": k,
                            "items": len(rs),
                            "reference_n": n,
                            "brier": sum(r["brier_sum"] for r in rs) / n,
                            "logloss": sum(r["logloss_sum"] for r in rs) / n,
                            "baseline_brier": sum(r["baseline_brier_sum"] for r in rs) / n,
                            "mean_observed_probes": float(np.mean([r["observed_probes"] for r in rs])),
                            "mean_http_requests": float(np.mean([r["http_requests"] for r in rs])),
                            "mean_known_usd": float(np.mean([r["known_usd"] for r in rs])),
                            "unknown_requests": sum(r["unknown_requests"] for r in rs),
                            "median_reference_rank_error": float(np.median(errors)),
                            "large_reference_rank_error_fraction": float(np.mean(np.array(errors) > 0.25)),
                            "mean_rank_width90": float(np.mean([r["rank_width90"] for r in rs])),
                            "mean_replay_ms_all_budgets": float(np.mean([r["replay_ms_all_budgets"] for r in rs])),
                        }
                    )
    return out


def paired_ranges(rows: list[dict], seed: int, replicates: int = 2000) -> list[dict]:
    """Paired source resampling on fixed cross-fitted losses, not workflow CIs."""
    result = []
    primary = [r for r in rows if r["prior"] == "bank_matched"]
    groups = sorted({r["source_group"] for r in primary})
    index = {g: j for j, g in enumerate(groups)}
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(groups), (replicates, len(groups)))
    lookup = {(r["policy"], r["fit"], r["k"], r["item"]): r for r in primary}
    for policy in POLICIES:
        for k in BUDGETS:
            a = sorted(
                [r for r in primary if (r["policy"], r["fit"], r["k"]) == (policy, "1pl", k)], key=lambda r: r["item"]
            )
            for contrast in ("model2pl_minus_1pl", "1pl_minus_zero", "model2pl_minus_zero", "1pl_minus_baseline"):
                numerator = np.zeros(len(groups))
                denominator = np.zeros(len(groups))
                for r in a:
                    i = r["item"]
                    right = lookup[policy, "model_2pl", k, i]
                    if right["reference_n"] != r["reference_n"]:
                        raise ValueError("Unequal reference masks")
                    if contrast == "model2pl_minus_1pl":
                        delta = right["brier_sum"] - r["brier_sum"]
                    elif contrast == "1pl_minus_baseline":
                        delta = r["brier_sum"] - r["baseline_brier_sum"]
                    else:
                        kind = "1pl" if contrast == "1pl_minus_zero" else "model_2pl"
                        delta = lookup[policy, kind, k, i]["brier_sum"] - lookup[policy, kind, 0, i]["brier_sum"]
                    j = index[r["source_group"]]
                    numerator[j] += delta
                    denominator[j] += r["reference_n"]
                boot = numerator[samples].sum(1) / denominator[samples].sum(1)
                result.append(
                    {
                        "policy": policy,
                        "k": k,
                        "contrast": contrast,
                        "delta_brier": float(numerator.sum() / denominator.sum()),
                        "low025": float(np.quantile(boot, 0.025)),
                        "high975": float(np.quantile(boot, 0.975)),
                        "replicates": replicates,
                    }
                )
    return result


def run(original: Path, expansion: Path, output: Path, folds: int, draws: int, seed: int) -> None:
    """Refit on train sources, replay cheap panels and score reserved test labels."""
    if draws < 1:
        raise ValueError("Need positive anchor draws")
    y, groups, active = load_bank(original, expansion)
    local = {int(m): j for j, m in enumerate(active)}
    allowed = {local[m] for m in CANDIDATES}
    references = [local[m] for m in REFERENCES]
    splits = grouped_folds(groups, folds, seed)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "stage": "retrospective_expanded_bank_refit_grouped_cross_validation",
        "items": 131,
        "source_record_groups": 107,
        "grades": 1211,
        "folds": folds,
        "seed": seed,
        "anchor_draws": draws,
        "new_paid_calls": 0,
        "model": "sigmoid(a_m*(theta_m-b_i)); identified Gaussian MAP; theta SD2, item SD2.5, log-slope SD.35",
        "primary_policy": "fixed_information",
        "primary_budgets": [0, 1, 2, 4],
        "secondary_budget": 8,
        "candidate_model_ordinals": CANDIDATES,
        "reserved_reference_model_ordinals": REFERENCES,
        "included_model_ordinals": active.tolist(),
        "unobserved_original_models": [2, 5],
        "priors": ["bank_matched", "diffuse"],
        "policies": POLICIES,
        "leakage_guard": "All train sources excluded from test; test reference labels used only after selection. Training-source reference labels allowed for calibration.",
        "missingness": "Missing/not-allocated never zero; each unavailable probe consumes an attempt.",
        "shared_1pl_fixed": "Same fold-train 1PL fixed panel for BOTH estimators, isolates estimator from panel choice.",
        "uncertainty": f"{draws}-draw local Laplace, not MCMC; source resampling conditional on fitted folds/losses, not fresh-response/latent/study-level coverage. No integrated prior/rank-map learning uncertainty.",
        "not_prospective": "Responses already collected. Original prospective31-anchor experiment preserved separately.",
        "input_code_hashes": {
            str(p): sha(p.read_bytes())
            for p in [
                original / "responses.csv",
                original / "items.csv",
                expansion / "responses.csv",
                expansion / "items.csv",
                Path(__file__),
                Path(__file__).with_name("science_expansion_analysis.py"),
                Path(__file__).with_name("analyze.py"),
                Path(__file__).with_name("probe_efficiency.py"),
                Path(__file__).with_name("parameter_uncertainty.py"),
            ]
        },
    }
    (output / "protocol.json").write_bytes(canonical(protocol))
    prices = request_counts(original, expansion)
    curves, panels, parameters, fold_rows = [], [], [], []
    for f, (train, test) in enumerate(splits):
        calibration = y[train]
        if not np.isfinite(calibration).any(0).all():
            raise ValueError("A respondent has no train-source observations")
        fold_rows.extend(
            {"fold": f, "item": int(i), "source_group": int(groups[i]), "partition": "test" if i in test else "train"}
            for i in range(len(y))
        )
        points = {kind: fit(calibration, kind) for kind in KINDS}
        ensembles = {kind: laplace_anchors(calibration, kind, draws, seed + f) for kind in KINDS}
        for kind, point in points.items():
            parameters.extend(
                {
                    "fold": f,
                    "fit": kind,
                    "model": int(m),
                    "theta": float(point.theta[j]),
                    "slope": float(point.slope[j]),
                    "train_graded": int(np.isfinite(calibration[:, j]).sum()),
                }
                for j, m in enumerate(active)
            )
        baseline = (1 + np.nansum(calibration, axis=0)) / (2 + np.isfinite(calibration).sum(0))
        for prior in ("bank_matched", "diffuse"):
            designs = {kind: candidate_design(ensembles[kind], calibration, prior, allowed) for kind in KINDS}
            for kind, design in designs.items():
                panels.append(
                    {
                        "fold": f,
                        "fit": kind,
                        "prior": prior,
                        "ordered_model_ordinals": ",".join(
                            str(int(active[j])) for j in design.fixed_order if j in allowed
                        ),
                    }
                )
                for i in test:
                    candidates = np.full(len(active), np.nan)
                    candidates[list(allowed)] = y[i, list(allowed)]
                    ref = np.full(len(active), np.nan)
                    ref[references] = y[i, references]
                    ref_rank = target_summary(design, conditioned(design, ref), "rank")
                    for policy in POLICIES:
                        used_design = (
                            replace(design, fixed_order=designs["1pl"].fixed_order)
                            if policy == "shared_1pl_fixed"
                            else design
                        )
                        start = time.perf_counter()
                        trace = replay_candidates(
                            used_design,
                            candidates,
                            allowed,
                            "fixed_information" if policy == "shared_1pl_fixed" else policy,
                            seed + int(i),
                        )
                        elapsed = (time.perf_counter() - start) * 1000
                        for row in trace:
                            score = reserved_score(y[i], row["predictions"], references)
                            base = reserved_score(y[i], baseline, references)
                            selected = [int(active[j]) for j in row["used"]]
                            resources = [
                                prices.get((int(i), m), {"requests": 0, "known_usd": 0.0, "unknown": 0})
                                for m in selected
                            ]
                            curves.append(
                                {
                                    "fold": f,
                                    "item": int(i),
                                    "source_group": int(groups[i]),
                                    "fit": kind,
                                    "prior": prior,
                                    "policy": policy,
                                    "k": row["k"],
                                    "used_models": ",".join(map(str, selected)),
                                    "observed_probes": row["observed_probes"],
                                    "reference_n": score["n"],
                                    "brier_sum": score["brier_sum"],
                                    "logloss_sum": score["logloss_sum"],
                                    "baseline_brier_sum": base["brier_sum"],
                                    "rank_mean": row["summaries"]["rank"]["mean"],
                                    "rank_width90": row["summaries"]["rank"]["width90"],
                                    "reference_rank_error": abs(row["summaries"]["rank"]["mean"] - ref_rank["mean"])
                                    if score["n"]
                                    else None,
                                    "http_requests": sum(r["requests"] for r in resources),
                                    "known_usd": sum(r["known_usd"] for r in resources),
                                    "unknown_requests": sum(r["unknown"] for r in resources),
                                    "replay_ms_all_budgets": elapsed,
                                }
                            )
        print(f"Completed fold{f + 1}/{folds}: train{len(train)}, test{len(test)}", flush=True)
    write_csv(output / "folds.csv", fold_rows)
    write_csv(output / "fold_models.csv", parameters)
    write_csv(output / "fixed_panels.csv", panels)
    write_csv(output / "item_curves.csv", curves)
    write_csv(output / "metrics.csv", aggregate(curves))
    write_csv(output / "paired_ranges.csv", paired_ranges(curves, seed + 100))
    points = full_tables(y, active, output)
    deployment = []
    anchors = {
        "model_ordinals": active.tolist(),
        "candidate_model_ordinals": list(CANDIDATES),
        "calibration_binary": [[None if np.isnan(v) else float(v) for v in row] for row in y],
        "interpretation": "Full131 deployment calibrator, not out-of-sample validation or latent coverage. Correlated local Laplace; no API calls.",
        "anchors": {},
    }
    for kind in KINDS:
        ensemble = laplace_anchors(y, kind, draws, seed)
        d = candidate_design(ensemble, y, "bank_matched", allowed)
        point = points[kind]
        anchors["anchors"][kind] = {
            "theta_map": point.theta.tolist(),
            "slope_map": point.slope.tolist(),
            "calibration_item_map_b": point.difficulty.tolist(),
            "draws": [{"theta": a.theta.tolist(), "slope": a.slope.tolist()} for a in ensemble],
        }
        deployment.append(
            {
                "fit": kind,
                "model_ordinals": ",".join(str(int(active[j])) for j in d.fixed_order if j in allowed),
                "evaluation": "Full-bank deployment candidate only; use grouped CV for quality estimates.",
            }
        )
    write_csv(output / "deployment_panels.csv", deployment)
    (output / "deployment_anchors.json").write_bytes(canonical(anchors))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path("data/science_tools_v4"))
    p.add_argument("--expansion", type=Path, default=Path("data/science_expansion100_v1"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--draws", type=int, default=64)
    p.add_argument("--seed", type=int, default=38304)
    args = p.parse_args()
    run(args.original, args.expansion, args.output, args.folds, args.draws, args.seed)


if __name__ == "__main__":
    main()
