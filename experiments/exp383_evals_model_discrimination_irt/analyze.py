"""Compare anchored 1PL and model-discrimination 2PL without new solver calls.

P(y_im=1)=sigmoid(a_m*(theta_m-b_i)). Thresholds sum to zero; model
log-slopes sum to zero (geometric mean slope one), fixing location and scale.
The 1PL is nested at a_m=1. Gaussian-regularized MAP fits are NOT MCMC
posteriors. New-item grid intervals condition on fitted respondent parameters;
source-cluster resampling separately measures fit/split sensitivity.

The full-bank fit is an evaluation reference only, never an adaptive-probe
input. Full-panel agreement shares observations with probes and is optimistic;
withheld-response log loss/Brier explicitly exclude every attempted probe.
"""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import kendalltau, spearmanr

from prepare import canonical

GRID = np.linspace(-12, 12, 1201)
KINDS = ("1pl", "model_2pl")
POLICIES = ("random", "spanning", "information_per_dollar")
STATUS = {
    "graded",
    "format_failure",
    "truncation",
    "route_mismatch",
    "model_mismatch",
    "usage_missing",
    "response_invalid",
    "nonterminal_response",
    "provider_error",
    "transport_uncertain",
}


@dataclass(frozen=True)
class Instrument:
    """Frozen respondent parameters, on an identified logit scale."""

    theta: np.ndarray
    slope: np.ndarray
    difficulty: np.ndarray
    objective: float
    iterations: int


def objective(x: np.ndarray, y: np.ndarray, kind: str) -> tuple[float, np.ndarray]:
    """Evaluate Gaussian-regularized Bernoulli loss and its analytic gradient."""
    n, m = y.shape
    basis = helmert(m, full=False).T
    theta = basis @ x[: m - 1]
    b = x[m - 1 : m - 1 + n]
    log_a = basis @ x[m - 1 + n :] if kind == "model_2pl" else np.zeros(m)
    a = np.exp(log_a)
    valid = np.isfinite(y)
    z = (theta[None, :] - b[:, None]) * a[None, :]
    observed = np.where(valid, y, 0)
    loss = np.where(valid, np.logaddexp(0, z) - observed * z, 0).sum()
    loss += (theta @ theta) / (2 * 2.0**2) + (b @ b) / (2 * 2.5**2) + (log_a @ log_a) / (2 * 0.35**2)
    error = np.where(valid, expit(z) - observed, 0)
    grad_theta = (error * a).sum(axis=0) + theta / 2.0**2
    grad_b = -(error * a).sum(axis=1) + b / 2.5**2
    parts = [basis.T @ grad_theta, grad_b]
    if kind == "model_2pl":
        grad_log_a = (error * z).sum(axis=0) + log_a / 0.35**2
        parts.append(basis.T @ grad_log_a)
    return float(loss), np.concatenate(parts)


def fit(y: np.ndarray, kind: str) -> Instrument:
    """Fit only the supplied calibration observations, never a held-out response."""
    if kind not in KINDS or y.ndim != 2 or y.shape[1] < 2 or y.shape[0] < 2:
        raise ValueError("Invalid fit specification")
    if np.any(np.isfinite(y) & ~np.isin(y, [0, 1])) or np.any(np.isinf(y)):
        raise ValueError("Expected binary observations or missing NaN")
    if np.any(np.isfinite(y).sum(axis=0) == 0):
        raise ValueError("A respondent has no calibration observations; do not silently fit its prior")
    n, m = y.shape
    size = n + m - 1 + (m - 1 if kind == "model_2pl" else 0)
    result = minimize(
        objective,
        np.zeros(size),
        args=(y, kind),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 2000, "ftol": 1e-11, "gtol": 1e-6},
    )
    if not result.success:
        raise RuntimeError("IRT MAP optimization failed; inspect convergence before reporting")
    basis = helmert(m, full=False).T
    theta = basis @ result.x[: m - 1]
    b = result.x[m - 1 : m - 1 + n]
    a = np.exp(basis @ result.x[m - 1 + n :]) if kind == "model_2pl" else np.ones(m)
    return Instrument(theta, a, b, float(result.fun), int(result.nit))


def posterior(instrument: Instrument, observed: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    """Return a proper new-item posterior, including all-success/all-failure cases.

    Using the weighted-success sufficient statistic removes irrelevant likelihood
    constants. In 1PL this preserves exact count ties for a common complete panel;
    which respondent passed cannot spuriously break ties through roundoff.
    """
    if observed.shape != instrument.theta.shape:
        raise ValueError("Observed panel shape mismatch")
    valid = np.isfinite(observed)
    if np.any(valid & ~np.isin(observed, [0, 1])):
        raise ValueError("Nonbinary item observation")
    a = instrument.slope[valid]
    theta = instrument.theta[valid]
    z = (theta[None, :] - grid[:, None]) * a[None, :]
    weighted_successes = a @ observed[valid]
    logp = -0.5 * (grid / 2.5) ** 2 - grid * weighted_successes - np.logaddexp(0, z).sum(axis=1)
    return np.exp(logp - logsumexp(logp))


def posterior_summary(p: np.ndarray) -> tuple[float, float, float]:
    cdf = np.cumsum(p)
    return float(p @ GRID), float(np.interp(0.05, cdf, GRID)), float(np.interp(0.95, cdf, GRID))


def predictions(instrument: Instrument, p: np.ndarray) -> np.ndarray:
    return p @ expit((instrument.theta[None, :] - GRID[:, None]) * instrument.slope[None, :])


def select_probe(
    instrument: Instrument, p: np.ndarray, used: set[int], policy: str, costs: np.ndarray, rng: np.random.Generator
) -> int:
    """Select using calibration parameters and observed probes only; no truth vector."""
    candidates = [m for m in range(len(instrument.theta)) if m not in used]
    if not candidates:
        raise ValueError("No unattempted respondent remains")
    if policy == "random":
        return int(rng.choice(candidates))
    if policy == "spanning":
        if not used:
            return min(candidates, key=lambda m: (abs(instrument.theta[m]), m))
        return max(candidates, key=lambda m: (min(abs(instrument.theta[m] - instrument.theta[j]) for j in used), -m))
    if policy != "information_per_dollar":
        raise ValueError("Unknown probe policy")
    if np.any(~np.isfinite(costs)) or np.any(costs <= 0):
        raise ValueError("Expected strictly positive prospective respondent costs")
    probability = expit((instrument.theta[None, :] - GRID[:, None]) * instrument.slope[None, :])
    fisher = p @ (instrument.slope[None, :] ** 2 * probability * (1 - probability))
    return max(candidates, key=lambda m: (fisher[m] / costs[m], -m))


def probe(
    instrument: Instrument, truth: np.ndarray, costs: np.ndarray, policy: str, budgets: tuple[int, ...], seed: int
) -> list[dict]:
    """Replay a single trajectory; unavailable outcomes cost a probe but add no label."""
    if not budgets or min(budgets) < 1 or max(budgets) > len(truth):
        raise ValueError("Probe budget exceeds panel")
    rng = np.random.default_rng(seed)
    observed = np.full(len(truth), np.nan)
    used: set[int] = set()
    p = posterior(instrument, observed)
    rows = []
    for step in range(1, max(budgets) + 1):
        model = select_probe(instrument, p, used, policy, costs, rng)
        used.add(model)
        observed[model] = truth[model]
        p = posterior(instrument, observed)
        if step not in budgets:
            continue
        b, low, high = posterior_summary(p)
        probability = np.clip(predictions(instrument, p), 1e-12, 1 - 1e-12)
        withheld = np.isfinite(truth)
        withheld[list(used)] = False
        y, q = truth[withheld], probability[withheld]
        rows.append(
            {
                "budget": step,
                "difficulty": b,
                "difficulty_low90": low,
                "difficulty_high90": high,
                "observed_probes": int(np.isfinite(observed).sum()),
                "missing_probes": int(np.isnan(observed[list(used)]).sum()),
                "raw_failure_fraction": float((1 + np.nansum(1 - observed)) / (2 + np.isfinite(observed).sum())),
                "band": int(probability[5] < 0.2) - int(probability[5] > 0.8) if len(truth) > 5 else None,
                "prospective_cost": float(costs[list(used)].sum()),
                "withheld_n": int(withheld.sum()),
                "brier_sum": float(np.square(y - q).sum()),
                "logloss_sum": float(-(y * np.log(q) + (1 - y) * np.log1p(-q)).sum()),
                "used": sorted(used),
            }
        )
    return rows


def grouped_split(groups: np.ndarray, seed: int, fraction: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole source identities, including every duplicated bootstrap copy."""
    unique = np.unique(groups)
    if len(unique) < 3 or not 0 < fraction < 0.5:
        raise ValueError("Insufficient source groups or invalid hold-out fraction")
    # Hash ordering is stable under deletion, unlike a permutation over indices.
    ordered = sorted(unique, key=lambda g: hashlib.sha256(f"{seed}:{int(g)}".encode()).digest())
    held: set[int] = set()
    target = max(1, round(len(groups) * fraction))
    for g in ordered[:-1]:
        held.add(int(g))
        if np.isin(groups, list(held)).sum() >= target:
            break
    test = np.flatnonzero(np.isin(groups, list(held)))
    train = np.flatnonzero(~np.isin(groups, list(held)))
    if len(test) < 2 or len(train) < 2:
        raise ValueError("Split too small for rank comparison")
    return train, test


def source_bootstrap(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample source pages with replacement, preserving whole within-page clusters."""
    unique = np.unique(groups)
    return np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(unique, len(unique), replace=True)])


def resamples(
    groups: np.ndarray, kind: Literal["repeated", "bootstrap", "jackknife"], count: int, seed: int
) -> list[np.ndarray]:
    if count < 1:
        raise ValueError("Positive resample count required")
    if kind == "repeated":
        return [np.arange(len(groups)) for _ in range(count)]
    if kind == "bootstrap":
        rng = np.random.default_rng(seed)
        return [source_bootstrap(groups, rng) for _ in range(count)]
    if kind == "jackknife":
        return [np.flatnonzero(groups != g) for g in np.unique(groups)]
    raise ValueError("Unknown resampling scheme")


def rank_metrics(reference: np.ndarray, estimate: np.ndarray) -> dict:
    """Report tie-aware correlations and inversions without assigning ties an order."""
    nonconstant = len(reference) >= 3 and np.ptp(reference) > 0 and np.ptp(estimate) > 0
    i, j = np.triu_indices(len(reference), 1)
    true, pred = np.sign(reference[i] - reference[j]), np.sign(estimate[i] - estimate[j])
    comparable = true != 0
    return {
        "spearman": float(spearmanr(reference, estimate).statistic) if nonconstant else None,
        "kendall_tau_b": float(kendalltau(reference, estimate).statistic) if nonconstant else None,
        "comparable_pairs": int(comparable.sum()),
        "inversions": int(((true * pred < 0) & comparable).sum()),
        "predicted_ties_on_comparable": int(((pred == 0) & comparable).sum()),
    }


def load_export(root: Path, include_format_zeros: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ordinal-only exports; missing/unattempted cells remain NaN, never zeros."""
    with (root / "items.csv").open() as f:
        items = list(csv.DictReader(f))
    if [int(r["item"]) for r in items] != list(range(len(items))):
        raise ValueError("Invalid anonymous cohort ordering")
    with (root / "responses.csv").open() as f:
        rows = list(csv.DictReader(f))
    models = sorted({int(r["model"]) for r in rows})
    if models != list(range(16)):
        raise ValueError("Reference collection does not yet contain all 16 respondents")
    y = np.full((len(items), 16), np.nan)
    costs = np.full_like(y, np.nan)
    seen = set()
    for row in rows:
        i, m = int(row["item"]), int(row["model"])
        if not 0 <= i < len(items) or (i, m) in seen or row["status"] not in STATUS:
            raise ValueError("Invalid or duplicate response row")
        seen.add((i, m))
        if row["status"] == "graded":
            if row["score"] not in ("0", "1"):
                raise ValueError("Graded response lacks binary key-agreement score")
            y[i, m] = int(row["score"])
        elif row["score"] != "":
            raise ValueError("Missing/format outcomes must not carry invented scores")
        elif include_format_zeros and row["status"] == "format_failure":
            y[i, m] = 0
        if row["cost_usd"] != "":
            cost = float(row["cost_usd"])
            if not np.isfinite(cost) or cost < 0:
                raise ValueError("Invalid recorded cost")
            costs[i, m] = cost
    return y, np.array([int(r["source_group"]) for r in items]), costs


def evaluate(
    y: np.ndarray,
    groups: np.ndarray,
    costs: np.ndarray,
    count: int,
    seed: int,
    scheme: str,
    budgets: tuple[int, ...] = (2, 4, 8, 16),
) -> tuple[list[dict], list[dict]]:
    """Refit each calibration bank; evaluation-only references never enter probing."""
    metrics, instrument_rows = [], []
    full_references = {kind: fit(y, kind).difficulty for kind in KINDS}
    for rep, sample in enumerate(resamples(groups, scheme, count, seed)):
        sample_y, sample_groups = y[sample], groups[sample]
        split_seed = seed if scheme == "jackknife" else seed + rep
        train, test = grouped_split(sample_groups, split_seed)
        if set(sample_groups[train]) & set(sample_groups[test]):
            raise AssertionError("Source leakage")
        # Only the 90% calibration bank determines respondent cost estimates.
        sampled_costs = costs[sample][train]
        if any(not np.isfinite(sampled_costs[:, m]).any() for m in range(y.shape[1])):
            raise ValueError("A respondent has no calibration cost evidence")
        prospective_costs = np.array([max(float(np.nanmean(sampled_costs[:, m])), 1e-9) for m in range(y.shape[1])])
        for kind in KINDS:
            instrument = fit(sample_y[train], kind)
            for m, (theta, a) in enumerate(zip(instrument.theta, instrument.slope, strict=True)):
                instrument_rows.append(
                    {
                        "scheme": scheme,
                        "replicate": rep,
                        "fit": kind,
                        "model": m,
                        "theta": float(theta),
                        "slope": float(a),
                        "iterations": instrument.iterations,
                    }
                )
            reference_p = [posterior(instrument, sample_y[t]) for t in test]
            reference = np.array([posterior_summary(p)[0] for p in reference_p])
            available_reference = np.isfinite(sample_y[test]).any(axis=1)
            complete_reference = np.isfinite(sample_y[test]).all(axis=1)
            reference_bands = (
                [
                    int(predictions(instrument, p)[5] < 0.2) - int(predictions(instrument, p)[5] > 0.8)
                    for p in reference_p
                ]
                if y.shape[1] > 5
                else None
            )
            for policy in POLICIES:
                results = [
                    probe(
                        instrument,
                        sample_y[t],
                        prospective_costs,
                        policy,
                        budgets,
                        seed + rep * 100003 + int(sample[t]),
                    )
                    for t in test
                ]
                for k in budgets:
                    rows = [next(r for r in item if r["budget"] == k) for item in results]
                    estimate = np.array([r["difficulty"] for r in rows])
                    withheld = sum(r["withheld_n"] for r in rows)
                    rank = rank_metrics(reference[available_reference], estimate[available_reference])
                    oracle_rank = rank_metrics(
                        full_references[kind][sample[test]][available_reference], estimate[available_reference]
                    )
                    common_1pl = rank_metrics(
                        full_references["1pl"][sample[test]][available_reference], estimate[available_reference]
                    )
                    common_2pl = rank_metrics(
                        full_references["model_2pl"][sample[test]][available_reference], estimate[available_reference]
                    )
                    complete_rank = rank_metrics(
                        full_references["model_2pl"][sample[test]][complete_reference], estimate[complete_reference]
                    )
                    raw_rank = rank_metrics(
                        reference[available_reference],
                        np.array([r["raw_failure_fraction"] for r in rows])[available_reference],
                    )
                    actual_costs = np.concatenate(
                        [costs[sample[t], r["used"]] for t, r in zip(test, rows, strict=True)]
                    )
                    metrics.append(
                        {
                            "scheme": scheme,
                            "replicate": rep,
                            "fit": kind,
                            "policy": policy,
                            "budget": k,
                            "train_items": len(train),
                            "test_items": len(test),
                            "available_reference_items": int(available_reference.sum()),
                            "complete_reference_items": int(complete_reference.sum()),
                            "train_sources": len(set(sample_groups[train])),
                            "test_sources": len(set(sample_groups[test])),
                            **rank,
                            "full_bank_reference_spearman": oracle_rank["spearman"],
                            "common_full_1pl_spearman": common_1pl["spearman"],
                            "common_full_model2pl_spearman": common_2pl["spearman"],
                            "common_full_model2pl_complete_spearman": complete_rank["spearman"],
                            "common_full_model2pl_complete_tau_b": complete_rank["kendall_tau_b"],
                            "raw_fraction_spearman_same_probes": raw_rank["spearman"],
                            "student_band_agreement": float(
                                np.mean(
                                    np.array([r["band"] == b for r, b in zip(rows, reference_bands, strict=True)])[
                                        available_reference
                                    ]
                                )
                            )
                            if reference_bands is not None and available_reference.any()
                            else None,
                            "withheld_n": withheld,
                            "withheld_brier": sum(r["brier_sum"] for r in rows) / withheld if withheld else None,
                            "withheld_logloss": sum(r["logloss_sum"] for r in rows) / withheld if withheld else None,
                            "mean_interval_width90": float(
                                np.mean([r["difficulty_high90"] - r["difficulty_low90"] for r in rows])
                            ),
                            "mean_observed_probes": float(np.mean([r["observed_probes"] for r in rows])),
                            "prospective_cost_usd": sum(r["prospective_cost"] for r in rows),
                            "recorded_probe_cost_usd": float(actual_costs.sum())
                            if np.isfinite(actual_costs).all()
                            else None,
                            "probe_cost_missing_n": int(np.isnan(actual_costs).sum()),
                        }
                    )
    return metrics, instrument_rows


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scheme", choices=["repeated", "bootstrap", "jackknife"], default="repeated")
    parser.add_argument("--replicates", type=int, default=30)
    parser.add_argument("--seed", type=int, default=383)
    parser.add_argument("--include-format-zeros", action="store_true")
    args = parser.parse_args()
    y, groups, costs = load_export(args.responses, args.include_format_zeros)
    rows, instruments = evaluate(y, groups, costs, args.replicates, args.seed, args.scheme)
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "metrics.csv", rows)
    save_csv(args.output / "instruments.csv", instruments)
    summary = {
        "items": len(y),
        "models": y.shape[1],
        "observed_outcomes": int(np.isfinite(y).sum()),
        "complete_panel_items": int(np.isfinite(y).all(axis=1).sum()),
        "unobserved_items": int((~np.isfinite(y).any(axis=1)).sum()),
        "all_observed_success_items": int(
            ((np.nansum(y, axis=1) == np.isfinite(y).sum(axis=1)) & np.isfinite(y).any(axis=1)).sum()
        ),
        "all_observed_failure_items": int(((np.nansum(y, axis=1) == 0) & np.isfinite(y).any(axis=1)).sum()),
        "respondents": [
            {"model": m, "observed": int(np.isfinite(y[:, m]).sum()), "key_agree": int(np.nansum(y[:, m]))}
            for m in range(y.shape[1])
        ],
        "source_groups": len(set(groups)),
        "scheme": args.scheme,
        "seed": args.seed,
        "include_format_zeros": args.include_format_zeros,
        "rows": len(rows),
        "inference": "Gaussian-regularized MAP; conditional item grid posterior",
        "caveats": [
            "key agreement, not validated biology correctness",
            "reference/probe response overlap",
            "resampling does not measure fresh-response randomness",
            "bootstrap varies both sampled source bank and held-out split",
            "jackknife rows are deletion sensitivity, not a calibrated jackknife confidence interval",
            "all fitted respondent uncertainty is conditional except where varied by source resampling",
            "cost-aware selection sees calibration costs only; metrics use expected, not actual test cost",
        ],
    }
    (args.output / "summary.json").write_bytes(canonical(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
