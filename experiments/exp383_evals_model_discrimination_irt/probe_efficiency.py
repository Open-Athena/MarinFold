"""Offline minimal-probe experiment with explicit error/uncertainty targets.

Real-data full-panel posteriors are noisy, shared-response references, NOT truth.
Known-latent simulations separately assess interval coverage and stopping error.
Anchor uncertainty uses a local Laplace marginal mixture (or an explicitly
selected plug-in/source-bootstrap sensitivity), not a joint MCMC posterior.
No provider APIs or private prompts are used by this experiment.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, log_expit, logsumexp
from scipy.stats import spearmanr

from analyze import GRID, KINDS, Instrument, fit, grouped_split, load_export, posterior, source_bootstrap
from parameter_uncertainty import laplace_anchors
from prepare import canonical, sha

DESIGN_GRID = GRID[::4]
POLICIES = ("random", "fixed_information", "adaptive_rank", "adaptive_rank_per_dollar")
PRIORS = ("diffuse", "bank_matched")
TOLERANCES = {"rank": 0.10, "q": 0.05}
CONFIDENCE = 0.90


@dataclass(frozen=True)
class Design:
    """Only calibration-bank information is available to a probe selector."""

    grid: np.ndarray
    log_success: np.ndarray
    log_failure: np.ndarray
    probability: np.ndarray
    prior: np.ndarray
    targets: dict[str, np.ndarray]
    orders: dict[str, np.ndarray]
    bank_density: np.ndarray
    fixed_order: tuple[int, ...]
    costs: np.ndarray
    availability: np.ndarray


def bank_posteriors(instruments: list[Instrument], y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Smooth population distribution using training-item posteriors, not MAP spread."""
    return np.array([np.mean([posterior(instrument, row, grid) for row in y], axis=0) for instrument in instruments])


def greedy_fixed_order(information: np.ndarray, weights: np.ndarray, availability: np.ndarray) -> tuple[int, ...]:
    """Train-only greedy D-optimal coverage; not a claim of globally optimal subsets."""
    precision = np.full(information.shape[:-1], 1 / 2.5**2)
    order: list[int] = []
    for _ in range(information.shape[-1]):
        candidates = [m for m in range(information.shape[-1]) if m not in order]
        best = max(
            candidates,
            key=lambda m: (float(np.sum(weights * np.log1p(information[..., m] * availability[m] / precision))), -m),
        )
        precision = precision + information[..., best] * availability[best]
        order.append(best)
    return tuple(order)


def make_design(
    instruments: list[Instrument], y_train: np.ndarray, costs: np.ndarray, prior: str, grid: np.ndarray = DESIGN_GRID
) -> Design:
    """Freeze a posterior/panel design using only a calibration partition."""
    if prior not in PRIORS or not instruments:
        raise ValueError("Invalid design prior or empty instrument ensemble")
    m = len(instruments[0].theta)
    if costs.shape != (m,) or not np.isfinite(costs).all() or (costs <= 0).any():
        raise ValueError("Invalid prospective costs")
    theta = np.array([i.theta for i in instruments])
    a = np.array([i.slope for i in instruments])
    z = (theta[:, None, :] - grid[None, :, None]) * a[:, None, :]
    p = expit(z)
    bank = bank_posteriors(instruments, y_train, grid)
    population = bank.mean(axis=0)
    rank = np.cumsum(population) - population / 2
    if prior == "diffuse":
        density = np.exp(-0.5 * (grid / 2.5) ** 2)
        density /= density.sum()
        joint = np.broadcast_to(density, bank.shape).copy() / len(instruments)
    else:
        joint = bank / len(instruments)
    targets = {
        "b": np.broadcast_to(grid[None, :], bank.shape).copy(),
        "rank": np.broadcast_to(rank[None, :], bank.shape).copy(),
        "q": p.mean(axis=-1),
    }
    availability = np.isfinite(y_train).mean(axis=0)
    information = a[:, None, :] ** 2 * p * (1 - p)
    order = greedy_fixed_order(information, bank / len(instruments), availability)
    return Design(
        grid,
        log_expit(z),
        log_expit(-z),
        p,
        joint,
        targets,
        {k: np.argsort(v.ravel(), kind="stable") for k, v in targets.items()},
        bank,
        order,
        costs.copy(),
        availability,
    )


def normalized(log_weights: np.ndarray) -> np.ndarray:
    return np.exp(log_weights - logsumexp(log_weights))


def conditioned(design: Design, labels: np.ndarray) -> np.ndarray:
    """Condition on observed outcomes only; missing labels are not failures."""
    logp = np.log(design.prior)
    for m in np.flatnonzero(np.isfinite(labels)):
        if labels[m] not in (0, 1):
            raise ValueError("Expected binary or missing response")
        logp = logp + (design.log_success[..., m] if labels[m] == 1 else design.log_failure[..., m])
    return normalized(logp)


def target_summary(design: Design, weights: np.ndarray, target: str) -> dict:
    """Return conservative discrete central intervals and posterior tolerance mass."""
    values = design.targets[target].ravel()
    w = weights.ravel()
    mean = float(w @ values)
    order = design.orders[target]
    cdf = np.cumsum(w[order])
    low = float(values[order[min(np.searchsorted(cdf, 0.05), len(order) - 1)]])
    high = float(values[order[min(np.searchsorted(cdf, 0.95), len(order) - 1)]])
    var = max(0.0, float(w @ np.square(values - mean)))
    tolerance = TOLERANCES.get(target)
    mass = float(w[np.abs(values - mean) <= tolerance].sum()) if tolerance is not None else None
    return {"mean": mean, "low90": low, "high90": high, "variance": var, "width90": high - low, "tolerance_mass": mass}


def choose(design: Design, weights: np.ndarray, used: set[int], policy: str, rng: np.random.Generator) -> int:
    """No held-out truth vector, full-panel reference or test cost enters selection."""
    candidates = [m for m in range(len(design.costs)) if m not in used]
    if not candidates:
        raise ValueError("No model left to probe")
    if policy == "random":
        return int(rng.choice(candidates))
    if policy == "fixed_information":
        return next(m for m in design.fixed_order if m not in used)
    if policy not in ("adaptive_rank", "adaptive_rank_per_dollar"):
        raise ValueError("Unknown selection policy")
    w = weights.ravel()
    p = design.probability.reshape(-1, len(design.costs))
    t = design.targets["rank"].ravel()
    mean_t = float(w @ t)
    mean_p = w @ p
    covariance = (w * (t - mean_t)) @ p
    # Law of total variance for a binary response: this is the exact expected
    # reduction of rank variance in the discrete model, not a Fisher proxy.
    gain = covariance**2 / np.maximum(mean_p * (1 - mean_p), 1e-15)
    gain = gain * design.availability
    if policy == "adaptive_rank_per_dollar":
        gain = gain / design.costs
    return max(candidates, key=lambda m: (gain[m], -m))


def trajectory(design: Design, outcomes: np.ndarray, policy: str, seed: int) -> list[dict]:
    """Replay every budget including zero, without ever querying a model twice."""
    if outcomes.shape != design.costs.shape:
        raise ValueError("Outcome panel shape mismatch")
    logp = np.log(design.prior)
    used: set[int] = set()
    rows = []
    rng = np.random.default_rng(seed)
    for k in range(len(outcomes) + 1):
        w = normalized(logp)
        summaries = {t: target_summary(design, w, t) for t in design.targets}
        q = np.clip(w.ravel() @ design.probability.reshape(-1, len(outcomes)), 1e-12, 1 - 1e-12)
        withheld = np.isfinite(outcomes)
        if used:
            withheld[list(used)] = False
        yy, pp = outcomes[withheld], q[withheld]
        rows.append(
            {
                "k": k,
                "summaries": summaries,
                "weights": w,
                "used": tuple(sorted(used)),
                "observed": int(np.isfinite(outcomes[list(used)]).sum()) if used else 0,
                "cost": float(design.costs[list(used)].sum()) if used else 0.0,
                "withheld_n": int(withheld.sum()),
                "brier_sum": float(np.square(yy - pp).sum()),
                "logloss_sum": float(-(yy * np.log(pp) + (1 - yy) * np.log1p(-pp)).sum()),
            }
        )
        if k == len(outcomes):
            break
        m = choose(design, w, used, policy, rng)
        used.add(m)
        if np.isfinite(outcomes[m]):
            if outcomes[m] not in (0, 1):
                raise ValueError("Invalid response label")
            logp = logp + (design.log_success[..., m] if outcomes[m] == 1 else design.log_failure[..., m])
    return rows


def stopping(rows: list[dict], target: str) -> dict:
    """Stop using the sparse posterior alone, not observed estimation error."""
    eligible = [r for r in rows if r["summaries"][target]["tolerance_mass"] >= CONFIDENCE]
    selected = eligible[0] if eligible else rows[-1]
    return {"k": selected["k"], "reached": bool(eligible), "row": selected}


def wilson(successes: int, n: int) -> tuple[float | None, float | None]:
    """Return a Monte Carlo binomial interval, not a real-bank latent-coverage CI."""
    if n == 0:
        return None, None
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return float(center - radius), float(center + radius)


def metrics(
    trace: list[list[dict]], design: Design, references: list[np.ndarray], truth: list[dict] | None
) -> list[dict]:
    """Summarize real-reference discrepancies OR genuine known-latent simulation error."""
    output = []
    for k in range(len(design.costs) + 1):
        rows = [t[k] for t in trace]
        result = {
            "k": k,
            "items": len(rows),
            "mean_cost": float(np.mean([r["cost"] for r in rows])),
            "mean_observed": float(np.mean([r["observed"] for r in rows])),
        }
        n = sum(r["withheld_n"] for r in rows)
        result.update(
            withheld_n=n,
            withheld_brier=sum(r["brier_sum"] for r in rows) / n if n else None,
            withheld_logloss=sum(r["logloss_sum"] for r in rows) / n if n else None,
        )
        for target in ("b", "rank", "q"):
            estimates = np.array([r["summaries"][target]["mean"] for r in rows])
            reference = np.array([target_summary(design, w, target)["mean"] for w in references])
            result[target + "_reference_mae"] = float(np.mean(np.abs(estimates - reference)))
            if target in TOLERANCES:
                tolerance_mass = [r["summaries"][target]["tolerance_mass"] for r in rows]
                result[target + "_confidence_fraction"] = float(np.mean(np.array(tolerance_mass) >= CONFIDENCE))
                result[target + "_mean_tolerance_mass"] = float(np.mean(tolerance_mass))
            result[target + "_mean_width90"] = float(np.mean([r["summaries"][target]["width90"] for r in rows]))
            mass = []
            for r, ref in zip(rows, references, strict=True):
                s = r["summaries"][target]
                mask = (design.targets[target] >= s["low90"]) & (design.targets[target] <= s["high90"])
                mass.append(float(ref[mask].sum()))
            result[target + "_full_reference_mass_in_interval"] = float(np.mean(mass))
            if truth is not None:
                actual = np.array([t[target] for t in truth])
                errors = estimates - actual
                covered = [
                    r["summaries"][target]["low90"] <= v <= r["summaries"][target]["high90"]
                    for r, v in zip(rows, actual, strict=True)
                ]
                result[target + "_true_mae"] = float(np.mean(np.abs(errors)))
                if target in TOLERANCES:
                    result[target + "_true_tolerance_hit_rate"] = float(np.mean(np.abs(errors) <= TOLERANCES[target]))
                result[target + "_true_rmse"] = float(np.sqrt(np.mean(errors**2)))
                result[target + "_coverage90"] = float(np.mean(covered))
                lo, hi = wilson(sum(covered), len(covered))
                result[target + "_coverage_mc_low"] = lo
                result[target + "_coverage_mc_high"] = hi
        ref = np.array([target_summary(design, w, "rank")["mean"] for w in references])
        est = np.array([r["summaries"]["rank"]["mean"] for r in rows])
        result["reference_rank_spearman"] = (
            float(spearmanr(ref, est).statistic) if len(rows) >= 3 and np.ptp(ref) > 0 and np.ptp(est) > 0 else None
        )
        output.append(result)
    return output


def stop_summary(
    trace: list[list[dict]], design: Design, references: list[np.ndarray], truth: list[dict] | None
) -> list[dict]:
    output = []
    for target, epsilon in TOLERANCES.items():
        selections = [stopping(rows, target) for rows in trace]
        attained = [s for s in selections if s["reached"]]
        result = {
            "target": target,
            "epsilon": epsilon,
            "confidence": CONFIDENCE,
            "items": len(selections),
            "attainment_fraction": len(attained) / len(selections),
            "mean_k_including_censored": float(np.mean([s["k"] for s in selections])),
            "attained_mean_k": float(np.mean([s["k"] for s in attained])) if attained else None,
            "attained_p90_k": float(np.quantile([s["k"] for s in attained], 0.9)) if attained else None,
        }
        errors = []
        mass = []
        for s, w in zip(selections, references, strict=True):
            if not s["reached"]:
                continue
            estimate = s["row"]["summaries"][target]["mean"]
            ref = target_summary(design, w, target)["mean"]
            errors.append(abs(estimate - ref))
            mass.append(float(w[np.abs(design.targets[target] - estimate) <= epsilon].sum()))
        result["attained_mean_reference_error"] = float(np.mean(errors)) if errors else None
        result["attained_mean_reference_tolerance_mass"] = float(np.mean(mass)) if mass else None
        if truth is not None:
            hit = [
                abs(s["row"]["summaries"][target]["mean"] - t[target]) <= epsilon
                for s, t in zip(selections, truth, strict=True)
                if s["reached"]
            ]
            result["attained_true_tolerance_hit_rate"] = float(np.mean(hit)) if hit else None
            low, high = wilson(sum(hit), len(hit))
            result["attained_hit_mc_low"] = low
            result["attained_hit_mc_high"] = high
        output.append(result)
    return output


def simulate(design: Design, n: int, population: str, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Draw known anchor/grid truth; spanning cases deliberately stress prior shift."""
    rng = np.random.default_rng(seed)
    e = rng.integers(len(design.bank_density), size=n)
    g = []
    for ee in e:
        if population == "matched_prior":
            density = design.prior[ee] / design.prior[ee].sum()
            g.append(int(rng.choice(len(design.grid), p=density)))
        elif population == "bank_population":
            g.append(int(rng.choice(len(design.grid), p=design.bank_density[ee])))
        elif population == "ability_spanning":
            # q in [.1,.9] spans the informative region of this instrument. The
            # inference prior is NOT changed to reveal this generating regime.
            mask = (design.targets["q"][ee] >= 0.1) & (design.targets["q"][ee] <= 0.9)
            candidates = np.flatnonzero(mask)
            if not len(candidates):
                raise ValueError("No ability-spanning grid points")
            g.append(int(rng.choice(candidates)))
        else:
            raise ValueError("Unknown simulation population")
    probability = design.probability[e, np.array(g)]
    y = rng.binomial(1, probability).astype(float)
    truth = [{t: float(values[ee, gg]) for t, values in design.targets.items()} for ee, gg in zip(e, g, strict=True)]
    return y, truth


def ensemble(
    y: np.ndarray, groups: np.ndarray, kind: str, draws: int, seed: int, method: str = "laplace"
) -> list[Instrument]:
    """Approximate calibration uncertainty only; do not touch held-out responses."""
    if draws < 1:
        raise ValueError("Positive anchor draw count required")
    if method == "laplace":
        return laplace_anchors(y, kind, draws, seed)
    if method == "plugin":
        return [fit(y, kind)]
    if method != "source_bootstrap":
        raise ValueError("Unknown anchor uncertainty method")
    result = [fit(y, kind)]
    rng = np.random.default_rng(seed)
    for _ in range(draws - 1):
        result.append(fit(y[source_bootstrap(groups, rng)], kind))
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def full_fit_exports(y: np.ndarray, output: Path) -> None:
    """Expose prior whole-bank fits as evaluation/reference artifacts, never selectors."""
    models = []
    items = []
    for kind in KINDS:
        instrument = fit(y, kind)
        for m, (theta, a) in enumerate(zip(instrument.theta, instrument.slope, strict=True)):
            models.append(
                {
                    "fit": kind,
                    "model": m,
                    "theta": float(theta),
                    "slope": float(a),
                    "observed": int(np.isfinite(y[:, m]).sum()),
                }
            )
        for i, row in enumerate(y):
            p = posterior(instrument, row)
            cdf = np.cumsum(p)
            items.append(
                {
                    "fit": kind,
                    "item": i,
                    "map_joint_fit_b": float(instrument.difficulty[i]),
                    "conditional_mean_b": float(p @ GRID),
                    "conditional_low90_b": float(GRID[min(np.searchsorted(cdf, 0.05), len(GRID) - 1)]),
                    "conditional_high90_b": float(GRID[min(np.searchsorted(cdf, 0.95), len(GRID) - 1)]),
                    "observed": int(np.isfinite(row).sum()),
                }
            )
    write_csv(output / "full_fit_models.csv", models)
    write_csv(output / "full_fit_items.csv", items)


def run(
    y: np.ndarray,
    groups: np.ndarray,
    costs: np.ndarray,
    splits: int,
    draws: int,
    simulations: int,
    seed: int,
    uncertainty: str = "laplace",
) -> tuple[list[dict], list[dict], list[dict]]:
    all_metrics = []
    stops = []
    panels = []
    for rep in range(splits):
        train, test = grouped_split(groups, seed + rep)
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Source leakage")
        model_costs = np.array([max(float(np.nanmean(costs[train, m])), 1e-9) for m in range(y.shape[1])])
        for kind in KINDS:
            anchors = ensemble(y[train], groups[train], kind, draws, seed + rep, uncertainty)
            # Both priors share the same instruments and training-only rank map.
            for prior in PRIORS:
                design = make_design(anchors, y[train], model_costs, prior)
                for position, m in enumerate(design.fixed_order):
                    panels.append(
                        {
                            "replicate": rep,
                            "fit": kind,
                            "prior": prior,
                            "position": position + 1,
                            "model": m,
                            "prospective_cost": float(model_costs[m]),
                            "calibration_availability": float(design.availability[m]),
                        }
                    )
                reference = [conditioned(design, row) for row in y[test]]
                for policy in POLICIES:
                    trace = [
                        trajectory(design, row, policy, seed + rep * 100003 + int(i))
                        for i, row in zip(test, y[test], strict=True)
                    ]
                    tags = {
                        "phase": "real_reference",
                        "replicate": rep,
                        "fit": kind,
                        "prior": prior,
                        "policy": policy,
                        "population": "observed_bank",
                    }
                    all_metrics.extend({**tags, **r} for r in metrics(trace, design, reference, None))
                    stops.extend({**tags, **r} for r in stop_summary(trace, design, reference, None))
                if rep != 0 or simulations == 0:
                    continue
                for population in ("matched_prior", "bank_population", "ability_spanning"):
                    yy, truth = simulate(design, simulations, population, seed + 500001)
                    ref = [conditioned(design, row) for row in yy]
                    for policy in POLICIES:
                        trace = [trajectory(design, row, policy, seed + 700001 + i) for i, row in enumerate(yy)]
                        tags = {
                            "phase": "known_truth_simulation",
                            "replicate": 0,
                            "fit": kind,
                            "prior": prior,
                            "policy": policy,
                            "population": population,
                        }
                        all_metrics.extend({**tags, **r} for r in metrics(trace, design, ref, truth))
                        stops.extend({**tags, **r} for r in stop_summary(trace, design, ref, truth))
    return all_metrics, stops, panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--anchor-draws", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=38301)
    parser.add_argument("--uncertainty", choices=("plugin", "laplace", "source_bootstrap"), default="laplace")
    args = parser.parse_args()
    if args.splits < 1 or args.simulations < 0:
        raise ValueError("Invalid experiment size")
    y, groups, costs = load_export(args.responses, False)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "analysis": "initial_minimal_probe_v1",
        "already_seen_bank": True,
        "new_paid_calls": 0,
        "source_response_sha256": sha((args.responses / "responses.csv").read_bytes()),
        "source_item_sha256": sha((args.responses / "items.csv").read_bytes()),
        "code_sha256": sha(Path(__file__).read_bytes()),
        "seed": args.seed,
        "splits": args.splits,
        "anchor_draws": args.anchor_draws,
        "simulated_items_per_population": args.simulations,
        "policies": POLICIES,
        "priors": PRIORS,
        "target_tolerances": TOLERANCES,
        "posterior_confidence": CONFIDENCE,
        "grid_points": len(DESIGN_GRID),
        "anchor_uncertainty": args.uncertainty,
        "uncertainty_warning": "local Gaussian or bootstrap approximation, not MCMC",
        "real_error": "discrepancy/containment against full-panel posterior, not latent truth coverage",
        "simulation_coverage": "known-truth conditional on the stated instrument mixture/generating population",
        "minimum": "smallest tested budget / first posterior-confidence stopping time, not globally optimal subset proof",
        "cost": "direct selected-response costs; infrastructure retries/unknown charges remain separately audited",
    }
    (args.output / "protocol.json").write_bytes(canonical(protocol))
    full_fit_exports(y, args.output)
    curves, stops, panels = run(
        y, groups, costs, args.splits, args.anchor_draws, args.simulations, args.seed, args.uncertainty
    )
    write_csv(args.output / "error_curves.csv", curves)
    write_csv(args.output / "stopping.csv", stops)
    write_csv(args.output / "fixed_panels.csv", panels)
    summary = {
        "curve_rows": len(curves),
        "stopping_rows": len(stops),
        "new_paid_calls": 0,
        "warning": "Ceiling-limited/posthoc parsed bank; no real latent-truth coverage claim",
    }
    (args.output / "summary.json").write_bytes(canonical(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
