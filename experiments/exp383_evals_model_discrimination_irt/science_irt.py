"""Offline, explicitly observed-panel IRT sensitivity for the new science items.

Primary validation leaves out each whole source group once. Selectors see only
calibration responses, including availability; all missing attempts consume a
query without inventing a label. Equal-query policies do not pretend unknown
API charges are known dollars. Common unprobed masks pair 1PL/model-2PL prediction
scores. Full-bank item ranks are optimistic evaluation references, never truth
or selector inputs. No provider, sandbox or private-question dependencies.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import helmert
from scipy.stats import norm

from analyze import GRID, KINDS, fit, posterior, rank_metrics, source_bootstrap
from parameter_uncertainty import hessian, laplace_anchors, parameter_vector
from prepare import canonical, sha
from probe_efficiency import (
    CONFIDENCE,
    TOLERANCES,
    conditioned,
    make_design,
    stopping,
    target_summary,
    trajectory,
    write_csv,
)

POLICIES = ("random", "fixed_information", "adaptive_rank")
PRIORS = ("diffuse", "bank_matched")


def load_science(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Retain binary native grades only; explicitly return unavailable respondents."""
    with (root / "items.csv").open() as f:
        items = list(csv.DictReader(f))
    with (root / "responses.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["item"]) for r in items] != list(range(len(items))):
        raise ValueError("Invalid item ordinals")
    y = np.full((len(items), 16), np.nan)
    seen = set()
    for r in rows:
        i, m = int(r["item"]), int(r["model"])
        if (i, m) in seen or not 0 <= i < len(items) or not 0 <= m < 16:
            raise ValueError("Invalid/duplicate cell")
        seen.add((i, m))
        if r["status"] == "graded":
            if r["score"] not in ("0", "1"):
                raise ValueError("Missing binary native grade")
            y[i, m] = int(r["score"])
        elif r["score"] != "":
            raise ValueError("Unscored outcome carries a fabricated score")
    if len(seen) != y.size:
        raise ValueError("Expected all logical cell dispositions")
    counts = np.isfinite(y).sum(0)
    active = np.flatnonzero(counts > 0)
    roster = [
        {"model": m, "included": bool(counts[m]), "graded": int(counts[m]), "full_passes": int(np.nansum(y[:, m]))}
        for m in range(16)
    ]
    return y[:, active], np.array([int(r["source_group"]) for r in items]), active, roster


def source_folds(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Test every item once, preserving all within-source dependencies."""
    return [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in np.unique(groups)]


def common_scores(
    labels: np.ndarray, left: np.ndarray, right: np.ndarray, baseline: np.ndarray, used_left: tuple, used_right: tuple
) -> dict:
    """Compare predictions on EXACTLY the same never-probed, observed outcomes."""
    valid = np.isfinite(labels)
    valid[list(set(used_left) | set(used_right))] = False
    yy = labels[valid]
    result = {"n": int(valid.sum())}
    for name, q in [("1pl", left), ("model_2pl", right), ("respondent_mean", baseline)]:
        pp = np.clip(q[valid], 1e-12, 1 - 1e-12)
        result[name + "_brier_sum"] = float(np.square(yy - pp).sum())
        result[name + "_logloss_sum"] = float(-(yy * np.log(pp) + (1 - yy) * np.log1p(-pp)).sum())
    return result


def full_tables(y: np.ndarray, active: np.ndarray, output: Path) -> dict:
    """Export MAP parameters and joint local-Laplace marginal intervals, not MCMC."""
    models = []
    items = []
    points = {}
    for kind in KINDS:
        point = fit(y, kind)
        points[kind] = point
        n, m = y.shape
        c = helmert(m, full=False).T
        cov = np.linalg.inv(hessian(parameter_vector(point, kind), y, kind))
        t_sd = np.sqrt(np.diag(c @ cov[: m - 1, : m - 1] @ c.T))
        z = norm.ppf(0.95)
        eta_sd = np.sqrt(np.diag(c @ cov[m - 1 + n :, m - 1 + n :] @ c.T)) if kind == "model_2pl" else np.zeros(m)
        for j, m0 in enumerate(active):
            models.append(
                {
                    "fit": kind,
                    "model": int(m0),
                    "observed": int(np.isfinite(y[:, j]).sum()),
                    "theta": float(point.theta[j]),
                    "theta_low90_laplace": float(point.theta[j] - z * t_sd[j]),
                    "theta_high90_laplace": float(point.theta[j] + z * t_sd[j]),
                    "slope": float(point.slope[j]),
                    "slope_low90_laplace": float(point.slope[j] * np.exp(-z * eta_sd[j])),
                    "slope_high90_laplace": float(point.slope[j] * np.exp(z * eta_sd[j])),
                    "iterations": point.iterations,
                }
            )
        for i, row in enumerate(y):
            p = posterior(point, row)
            cdf = np.cumsum(p)
            sd = np.sqrt(cov[m - 1 + i, m - 1 + i])
            items.append(
                {
                    "fit": kind,
                    "item": i,
                    "observed": int(np.isfinite(row).sum()),
                    "full_passes": int(np.nansum(row)),
                    "map_b": float(point.difficulty[i]),
                    "joint_low90_laplace": float(point.difficulty[i] - z * sd),
                    "joint_high90_laplace": float(point.difficulty[i] + z * sd),
                    "conditional_mean_b": float(p @ GRID),
                    "conditional_low90_b": float(np.interp(0.05, cdf, GRID)),
                    "conditional_high90_b": float(np.interp(0.95, cdf, GRID)),
                }
            )
    write_csv(output / "full_fit_models.csv", models)
    write_csv(output / "full_fit_items.csv", items)
    return points


def sparse_replay(
    y: np.ndarray, groups: np.ndarray, active: np.ndarray, points: dict, draws: int, seed: int
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Cross-fit probes, credible stopping and paired unprobed prediction errors."""
    curves = []
    stops = []
    panels = []
    fold_params = []
    for fold, (train, test) in enumerate(source_folds(groups)):
        if np.any(np.isfinite(y[train]).sum(0) == 0):
            raise ValueError("A respondent has no calibration data in this fold")
        baseline = (1 + np.nansum(y[train], axis=0)) / (2 + np.isfinite(y[train]).sum(0))
        for uncertainty, n_draws in [("plugin", 1), ("laplace", draws)]:
            anchors = {kind: laplace_anchors(y[train], kind, n_draws, seed + fold) for kind in KINDS}
            if uncertainty == "plugin":
                for kind in KINDS:
                    for j, m in enumerate(active):
                        fold_params.append(
                            {
                                "fold": fold,
                                "held_source": int(groups[test[0]]),
                                "fit": kind,
                                "model": int(m),
                                "theta": float(anchors[kind][0].theta[j]),
                                "slope": float(anchors[kind][0].slope[j]),
                                "train_items": len(train),
                                "test_items": len(test),
                            }
                        )
            for prior in PRIORS:
                designs = {kind: make_design(anchors[kind], y[train], np.ones(len(active)), prior) for kind in KINDS}
                for kind, d in designs.items():
                    for position, j in enumerate(d.fixed_order):
                        panels.append(
                            {
                                "fold": fold,
                                "uncertainty": uncertainty,
                                "prior": prior,
                                "fit": kind,
                                "position": position + 1,
                                "model": int(active[j]),
                                "calibration_availability": float(d.availability[j]),
                            }
                        )
                for i in test:
                    for policy in POLICIES:
                        traces = {kind: trajectory(d, y[i], policy, seed + int(i)) for kind, d in designs.items()}
                        for kind, trace in traces.items():
                            d = designs[kind]
                            ref = conditioned(d, y[i])
                            ref_s = {t: target_summary(d, ref, t) for t in ("b", "rank", "q")}
                            for target in TOLERANCES:
                                stop = stopping(trace, target)
                                r = stop["row"]
                                s = r["summaries"][target]
                                stops.append(
                                    {
                                        "item": int(i),
                                        "source_group": int(groups[i]),
                                        "fold": fold,
                                        "fit": kind,
                                        "uncertainty": uncertainty,
                                        "prior": prior,
                                        "policy": policy,
                                        "target": target,
                                        "reached": stop["reached"],
                                        "k": stop["k"],
                                        "observed": r["observed"],
                                        "reference_error": abs(s["mean"] - ref_s[target]["mean"]),
                                        "posterior_tolerance_mass": s["tolerance_mass"],
                                    }
                                )
                        for k in range(len(active) + 1):
                            a, b = (traces[kind][k] for kind in KINDS)
                            pp = {
                                kind: r["weights"].ravel() @ designs[kind].probability.reshape(-1, len(active))
                                for kind, r in zip(KINDS, (a, b), strict=True)
                            }
                            paired = common_scores(y[i], pp["1pl"], pp["model_2pl"], baseline, a["used"], b["used"])
                            for kind, r in zip(KINDS, (a, b), strict=True):
                                d = designs[kind]
                                ref = conditioned(d, y[i])
                                row = {
                                    "item": int(i),
                                    "source_group": int(groups[i]),
                                    "fold": fold,
                                    "fit": kind,
                                    "uncertainty": uncertainty,
                                    "prior": prior,
                                    "policy": policy,
                                    "k": k,
                                    "observed": r["observed"],
                                    "withheld_n": r["withheld_n"],
                                    "brier_sum": r["brier_sum"],
                                    "logloss_sum": r["logloss_sum"],
                                    "used_models": ",".join(str(int(active[j])) for j in r["used"]),
                                    "common_full_1pl_b": float(points["1pl"].difficulty[i]),
                                    "common_full_model2pl_b": float(points["model_2pl"].difficulty[i]),
                                    "paired_n": paired["n"],
                                    "paired_brier_sum": paired[kind + "_brier_sum"],
                                    "paired_logloss_sum": paired[kind + "_logloss_sum"],
                                    "paired_baseline_brier_sum": paired["respondent_mean_brier_sum"],
                                    "paired_baseline_logloss_sum": paired["respondent_mean_logloss_sum"],
                                }
                                for target in ("b", "rank", "q"):
                                    s = r["summaries"][target]
                                    reference = target_summary(d, ref, target)
                                    row.update(
                                        {
                                            target + "_mean": s["mean"],
                                            target + "_width90": s["width90"],
                                            target + "_reference_error": abs(s["mean"] - reference["mean"]),
                                        }
                                    )
                                    if target in TOLERANCES:
                                        row[target + "_confidence"] = s["tolerance_mass"] >= CONFIDENCE
                                curves.append(row)
        print(
            json.dumps({"fold": fold, "train_items": len(train), "test_items": len(test), "status": "done"}), flush=True
        )
    return curves, stops, panels, fold_params


def aggregate(curves: list[dict], stops: list[dict]) -> tuple[list[dict], list[dict]]:
    output = []
    stop_rows = []
    for uncertainty in ("plugin", "laplace"):
        for prior in PRIORS:
            for policy in POLICIES:
                for kind in KINDS:
                    subset = [
                        r
                        for r in curves
                        if (r["uncertainty"], r["prior"], r["policy"], r["fit"]) == (uncertainty, prior, policy, kind)
                    ]
                    for k in sorted({r["k"] for r in subset}):
                        rs = [r for r in subset if r["k"] == k]
                        n = sum(r["withheld_n"] for r in rs)
                        pn = sum(r["paired_n"] for r in rs)
                        row = {
                            "fit": kind,
                            "uncertainty": uncertainty,
                            "prior": prior,
                            "policy": policy,
                            "k": k,
                            "items": len(rs),
                            "withheld_n": n,
                            "paired_withheld_n": pn,
                            "withheld_brier": sum(r["brier_sum"] for r in rs) / n if n else None,
                            "withheld_logloss": sum(r["logloss_sum"] for r in rs) / n if n else None,
                            "paired_brier": sum(r["paired_brier_sum"] for r in rs) / pn if pn else None,
                            "paired_logloss": sum(r["paired_logloss_sum"] for r in rs) / pn if pn else None,
                            "paired_baseline_brier": sum(r["paired_baseline_brier_sum"] for r in rs) / pn
                            if pn
                            else None,
                            "mean_observed": float(np.mean([r["observed"] for r in rs])),
                        }
                        for target in ("b", "rank", "q"):
                            row[target + "_reference_mae"] = float(
                                np.mean([r[target + "_reference_error"] for r in rs])
                            )
                            row[target + "_mean_width90"] = float(np.mean([r[target + "_width90"] for r in rs]))
                            if target in TOLERANCES:
                                row[target + "_confidence_fraction"] = float(
                                    np.mean([r[target + "_confidence"] for r in rs])
                                )
                        for ref in ("1pl", "model2pl"):
                            row["common_full_" + ref + "_spearman"] = rank_metrics(
                                np.array([r["common_full_" + ref + "_b"] for r in rs]),
                                np.array([r["b_mean"] for r in rs]),
                            )["spearman"]
                        output.append(row)
                    for target in TOLERANCES:
                        ss = [
                            r
                            for r in stops
                            if (r["uncertainty"], r["prior"], r["policy"], r["fit"], r["target"])
                            == (uncertainty, prior, policy, kind, target)
                        ]
                        attained = [r for r in ss if r["reached"]]
                        stop_rows.append(
                            {
                                "fit": kind,
                                "uncertainty": uncertainty,
                                "prior": prior,
                                "policy": policy,
                                "target": target,
                                "items": len(ss),
                                "attained": len(attained),
                                "attainment_fraction": len(attained) / len(ss),
                                "mean_k_including_censored": float(np.mean([r["k"] for r in ss])),
                                "attained_mean_k": float(np.mean([r["k"] for r in attained])) if attained else None,
                            }
                        )
    return output, stop_rows


def bootstrap_sensitivity(y: np.ndarray, groups: np.ndarray, active: np.ndarray, count: int, seed: int) -> list[dict]:
    """Source-resampled full-bank anchor sensitivity; not latent-truth coverage."""
    rows = []
    rng = np.random.default_rng(seed)
    for rep in range(count):
        sample = source_bootstrap(groups, rng)
        absent = active[np.isfinite(y[sample]).sum(0) == 0]
        if len(absent):
            rows.append(
                {"replicate": rep, "status": "unobserved_respondent", "unobserved_models": ",".join(map(str, absent))}
            )
            continue
        for kind in KINDS:
            instrument = fit(y[sample], kind)
            for j, m in enumerate(active):
                rows.append(
                    {
                        "replicate": rep,
                        "status": "fit",
                        "fit": kind,
                        "model": int(m),
                        "theta": float(instrument.theta[j]),
                        "slope": float(instrument.slope[j]),
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anchor-draws", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=38302)
    args = parser.parse_args()
    if args.anchor_draws < 2 or args.bootstrap < 0:
        raise ValueError("Need >=2 Laplace draws and nonnegative bootstrap count")
    y, g, active, roster = load_science(args.source)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "analysis": "science_observed14_irt_v1",
        "new_paid_calls": 0,
        "primary_full16_available": False,
        "models_included": active.tolist(),
        "models_unobserved": [r["model"] for r in roster if not r["included"]],
        "items": len(y),
        "observations": int(np.isfinite(y).sum()),
        "source_groups": len(np.unique(g)),
        "split": "exhaustive leave-one-source-group-out; 22-29 calibration items, 2-9 held out",
        "seed": args.seed,
        "anchor_draws": args.anchor_draws,
        "bootstrap": args.bootstrap,
        "policies": POLICIES,
        "priors": PRIORS,
        "source_hashes": {name: sha((args.source / name).read_bytes()) for name in ("responses.csv", "items.csv")},
        "code_hashes": {
            name: sha(Path(__file__).with_name(name).read_bytes())
            for name in ("science_irt.py", "analyze.py", "probe_efficiency.py", "parameter_uncertainty.py")
        },
        "confidence": CONFIDENCE,
        "tolerances": TOLERANCES,
        "cost": "Query attempts only, including unavailable results. Unknown API fees not imputed; no dollar claim.",
        "inference": "Identified Gaussian MAP; SD theta2/item2.5/logslope0.35. Plugin/local-Laplace marginal anchor mixture, not MCMC.",
        "interpretation": "Exploratory observed14 sensitivity. Nonignorable operational/interface missingness, all-zero respondents and seven source groups. Full-bank/shared-response ranks are optimistic references, not ground truth; no biological validation or calibrated real coverage claim.",
    }
    (args.output / "protocol.json").write_bytes(canonical(protocol))
    write_csv(args.output / "roster.csv", roster)
    points = full_tables(y, active, args.output)
    curves, stops, panels, fold_params = sparse_replay(y, g, active, points, args.anchor_draws, args.seed)
    metrics, stopping_rows = aggregate(curves, stops)
    for name, rows in [
        ("item_curves", curves),
        ("item_stopping", stops),
        ("fixed_panels", panels),
        ("fold_parameters", fold_params),
        ("metrics", metrics),
        ("stopping", stopping_rows),
    ]:
        write_csv(args.output / (name + ".csv"), rows)
    bootstrap = bootstrap_sensitivity(y, g, active, args.bootstrap, args.seed)
    if bootstrap:
        write_csv(args.output / "source_bootstrap.csv", bootstrap)
    (args.output / "summary.json").write_bytes(
        canonical(
            {
                **protocol,
                "bootstrap_unfittable_replicates": sum(r["status"] != "fit" for r in bootstrap),
                "full_bank_rank_agreement": rank_metrics(points["1pl"].difficulty, points["model_2pl"].difficulty),
                "curve_rows": len(curves),
                "status": "complete",
            }
        )
    )


if __name__ == "__main__":
    main()
