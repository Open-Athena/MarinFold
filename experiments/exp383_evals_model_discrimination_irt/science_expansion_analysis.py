"""Implement the frozen prospective few-respondent test on the100 new sources.

Selectors receive masked candidate labels only. Independently reserved reference
labels enter scoring AFTER each trajectory, never training or probe choice. No
new inference or private question data; full131 refits are separate diagnostics.
"""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from analyze import KINDS, Instrument
from prepare import canonical, sha
from probe_efficiency import Design, choose, conditioned, greedy_fixed_order, make_design, target_summary, write_csv
from science_irt import full_tables

BUDGETS = (0, 1, 2, 4, 8)
POLICIES = ("random", "fixed_information", "adaptive_rank")


def candidate_design(instruments: list[Instrument], calibration: np.ndarray, prior: str, allowed: set[int]) -> Design:
    """Train fixed orders on eligible candidates, never assuming reference queries."""
    d = make_design(instruments, calibration, np.ones(calibration.shape[1]), prior)
    availability = d.availability.copy()
    availability[list(set(range(calibration.shape[1])) - allowed)] = 0
    slopes = np.array([i.slope for i in instruments])
    information = slopes[:, None, :] ** 2 * d.probability * (1 - d.probability)
    order = greedy_fixed_order(information, d.bank_density / len(instruments), availability)
    return replace(d, fixed_order=order)


def replay_candidates(design: Design, candidates: np.ndarray, allowed: set[int], policy: str, seed: int) -> list[dict]:
    """Build sparse estimates without access to any reference/audit outcomes."""
    if any(np.isfinite(candidates[j]) for j in range(len(candidates)) if j not in allowed):
        raise ValueError("Reference outcomes must be masked BEFORE selection")
    rng = np.random.default_rng(seed)
    used = set(range(len(candidates))) - allowed
    attempted = []
    observed = np.full_like(candidates, np.nan)
    rows = []
    for k in range(max(BUDGETS) + 1):
        w = conditioned(design, observed)
        if k in BUDGETS:
            summaries = {t: target_summary(design, w, t) for t in ("b", "rank", "q")}
            rows.append(
                {
                    "k": k,
                    "predictions": w.ravel() @ design.probability.reshape(-1, len(candidates)),
                    "used": tuple(attempted),
                    "observed_probes": int(np.isfinite(observed).sum()),
                    "summaries": summaries,
                }
            )
        if k == max(BUDGETS):
            break
        m = choose(design, w, used, policy, rng)
        used.add(m)
        attempted.append(m)
        observed[m] = candidates[m]
    return rows


def reserved_score(labels: np.ndarray, probabilities: np.ndarray, indices: list[int]) -> dict:
    """Score fixed independent labels; missing reference outcomes are not zero."""
    valid = [j for j in indices if np.isfinite(labels[j])]
    yy = labels[valid]
    pp = np.clip(probabilities[valid], 1e-12, 1 - 1e-12)
    return {
        "n": len(valid),
        "brier_sum": float(np.square(yy - pp).sum()),
        "logloss_sum": float(-(yy * np.log(pp) + (1 - yy) * np.log1p(-pp)).sum()),
    }


def load_public(root: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Require a completed allocation, excluding planned omissions from completion."""
    p = json.loads((root / "protocol.json").read_bytes())
    s = json.loads((root / "summary.json").read_bytes())
    if s["unattempted_allocated"] or s["status_counts"].get("episode_incomplete", 0):
        raise ValueError("Incomplete allocation: no complete prospective validation claim")
    rows = list(csv.DictReader((root / "responses.csv").open()))
    y = np.full((100, 16), np.nan)
    groups = np.full(100, -1)
    seen = set()
    for r in rows:
        i, m = int(r["item"]), int(r["model"])
        if not 0 <= i < 100 or not 0 <= m < 16 or (i, m) in seen:
            raise ValueError("Invalid/duplicate public cell")
        seen.add((i, m))
        groups[i] = int(r["source_group"])
        if r["status"] == "graded":
            if r["score"] not in ("0", "1"):
                raise ValueError("Binary native grade required")
            y[i, m] = int(r["score"])
        elif r["score"] != "":
            raise ValueError("Unscored cell has a fabricated label")
    if len(seen) != 1600 or len(np.unique(groups)) != 100:
        raise ValueError("Source-record/cell contract changed")
    return y, groups, p


def refit_secondary(calibration: np.ndarray, new: np.ndarray, active: np.ndarray, output: Path) -> None:
    """Whole-bank descriptive fits never supply primary held-out selectors."""
    combined = np.concatenate([calibration, new[:, active]], axis=0)
    observed = np.isfinite(combined).any(axis=1)
    indices = np.flatnonzero(observed)
    full_tables(combined[observed], active, output)
    with (output / "full_fit_items.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["item"] = int(indices[int(r["item"])])
        r["estimate_status"] = "fit_with_observations"
    for i in np.flatnonzero(~observed):
        for kind in KINDS:
            r = {k: None for k in rows[0]}
            r.update(fit=kind, item=int(i), observed=0, estimate_status="unobserved_item_no_estimate")
            rows.append(r)
    write_csv(output / "full_fit_items.csv", rows)
    (output / "secondary_fit_coverage.json").write_bytes(
        canonical(
            {
                "items_total": len(combined),
                "items_with_observations": int(observed.sum()),
                "unobserved_global_item_ordinals": np.flatnonzero(~observed).tolist(),
                "no_prior_only_difficulty_estimates_for_unobserved_items": True,
            }
        )
    )


def run(root: Path, output: Path) -> None:
    """Replay0/1/2/4/8 episodes and score disjoint references with fixed anchors."""
    y, groups, protocol = load_public(root)
    plan = json.loads((root / "analysis_plan.json").read_bytes())
    raw = (root / "calibration_anchors.json").read_bytes()
    if sha(raw) != plan["anchor_sha256"] or sha(canonical(protocol)) != plan["source_protocol_sha256"]:
        raise ValueError("Prospective freeze mismatch")
    anchor = json.loads(raw)
    active = np.array(anchor["model_ordinals"])
    local = {int(m): j for j, m in enumerate(active)}
    candidate_indices = {local[m] for m in plan["candidate_probe_models"]}
    references = [local[m] for m in plan["reserved_primary_reference_models"]]
    audit = [local[12]]
    calibration = np.array(anchor["calibration_binary"], dtype=float)
    new = y[:, active]
    if anchor["new_expansion_labels_seen"] != 0:
        raise ValueError("Anchors must precede expansion labels")
    output.mkdir(parents=True, exist_ok=False)
    financial = defaultdict(lambda: {"physical_intents": 0, "known_cost": 0.0, "unknown_charge_requests": 0})
    for r in csv.DictReader((root / "physical_timings.csv").open()):
        if r["attempt_kind"] != "task_episode":
            continue
        entry = financial[(int(r["item"]), int(r["model"]))]
        entry["physical_intents"] += 1
        if r["cost_usd"] == "":
            entry["unknown_charge_requests"] += 1
        else:
            entry["known_cost"] += float(r["cost_usd"])
    curves = []
    for kind in KINDS:
        a = anchor["anchors"][kind]
        point = Instrument(
            np.array(a["theta_map"]), np.array(a["slope_map"]), np.array(a["calibration_item_map_b"]), 0.0, 0
        )
        draws = [Instrument(np.array(d["theta"]), np.array(d["slope"]), point.difficulty, 0.0, 0) for d in a["draws"]]
        baseline = (1 + np.nansum(calibration, axis=0)) / (2 + np.isfinite(calibration).sum(0))
        for uncertainty, instruments in [("plugin", [point]), ("laplace", draws)]:
            for prior in ("diffuse", "bank_matched"):
                design = candidate_design(instruments, calibration, prior, candidate_indices)
                for i in range(100):
                    candidates = np.full(len(active), np.nan)
                    indices = sorted(candidate_indices)
                    candidates[indices] = new[i, indices]
                    ref_labels = np.full(len(active), np.nan)
                    ref_labels[references] = new[i, references]
                    reference = conditioned(design, ref_labels)
                    ref_s = target_summary(design, reference, "rank")
                    for policy in POLICIES:
                        trace = replay_candidates(design, candidates, candidate_indices, policy, 3830320 + i)
                        for row in trace:
                            score = reserved_score(new[i], row["predictions"], references)
                            base = reserved_score(new[i], baseline, references)
                            audit_score = reserved_score(new[i], row["predictions"], audit)
                            selected = [int(active[j]) for j in row["used"]]
                            price = [financial[(i, m)] for m in selected]
                            r = {
                                "item": i,
                                "source_group": int(groups[i]),
                                "fit": kind,
                                "uncertainty": uncertainty,
                                "prior": prior,
                                "policy": policy,
                                "k": row["k"],
                                "used_models": ",".join(map(str, selected)),
                                "observed_probes": row["observed_probes"],
                                "reference_n": score["n"],
                                "reference_brier_sum": score["brier_sum"],
                                "reference_logloss_sum": score["logloss_sum"],
                                "simple_baseline_brier_sum": base["brier_sum"],
                                "simple_baseline_logloss_sum": base["logloss_sum"],
                                "audit_n": audit_score["n"],
                                "audit_brier_sum": audit_score["brier_sum"],
                                "audit_logloss_sum": audit_score["logloss_sum"],
                                "selected_physical_intents": sum(p["physical_intents"] for p in price),
                                "selected_known_cost_usd": sum(p["known_cost"] for p in price),
                                "selected_unknown_charge_requests": sum(p["unknown_charge_requests"] for p in price),
                                "reference_only_rank_mean": ref_s["mean"] if score["n"] else None,
                                "reference_only_rank_width90": ref_s["width90"] if score["n"] else None,
                            }
                            for target in ("b", "rank", "q"):
                                r[target + "_mean"] = row["summaries"][target]["mean"]
                                r[target + "_width90"] = row["summaries"][target]["width90"]
                            r["reference_only_rank_error"] = abs(r["rank_mean"] - ref_s["mean"]) if score["n"] else None
                            r["tercile_agreement"] = (
                                int(min(2, int(r["rank_mean"] * 3)) == min(2, int(ref_s["mean"] * 3)))
                                if score["n"]
                                else None
                            )
                            curves.append(r)
    write_csv(output / "item_curves.csv", curves)
    metrics = []
    for kind in KINDS:
        for uncertainty in ("plugin", "laplace"):
            for prior in ("diffuse", "bank_matched"):
                for policy in POLICIES:
                    rs = [
                        r
                        for r in curves
                        if (r["fit"], r["uncertainty"], r["prior"], r["policy"]) == (kind, uncertainty, prior, policy)
                    ]
                    zero = {r["item"]: r for r in rs if r["k"] == 0}
                    for k in BUDGETS:
                        chosen = [r for r in rs if r["k"] == k]
                        n = sum(r["reference_n"] for r in chosen)
                        an = sum(r["audit_n"] for r in chosen)
                        errors = [
                            r["reference_only_rank_error"] for r in chosen if r["reference_only_rank_error"] is not None
                        ]
                        metrics.append(
                            {
                                "fit": kind,
                                "uncertainty": uncertainty,
                                "prior": prior,
                                "policy": policy,
                                "k": k,
                                "items": 100,
                                "reference_n": n,
                                "reference_brier": sum(r["reference_brier_sum"] for r in chosen) / n if n else None,
                                "reference_logloss": sum(r["reference_logloss_sum"] for r in chosen) / n if n else None,
                                "zero_query_brier": sum(zero[r["item"]]["reference_brier_sum"] for r in chosen) / n
                                if n
                                else None,
                                "simple_baseline_brier": sum(r["simple_baseline_brier_sum"] for r in chosen) / n
                                if n
                                else None,
                                "audit_n": an,
                                "audit_brier": sum(r["audit_brier_sum"] for r in chosen) / an if an else None,
                                "median_reference_only_rank_error": float(np.median(errors)) if errors else None,
                                "p80_reference_only_rank_error": float(np.quantile(errors, 0.8)) if errors else None,
                                "reference_only_mean_width90": float(
                                    np.mean([r["reference_only_rank_width90"] for r in chosen if r["reference_n"]])
                                )
                                if errors
                                else None,
                                "reference_only_tercile_agreement": float(
                                    np.mean([r["tercile_agreement"] for r in chosen if r["reference_n"]])
                                )
                                if errors
                                else None,
                                "mean_observed_probes": float(np.mean([r["observed_probes"] for r in chosen])),
                                "mean_selected_physical_intents": float(
                                    np.mean([r["selected_physical_intents"] for r in chosen])
                                ),
                                "selected_unknown_charge_requests": sum(
                                    r["selected_unknown_charge_requests"] for r in chosen
                                ),
                            }
                        )
    write_csv(output / "metrics.csv", metrics)
    intervals = []
    rng = np.random.default_rng(3830321)
    # Fixed-reference labels make paired budget improvements comparable, unlike
    # removing newly-probed labels from the evaluation denominator at each k.
    for kind in KINDS:
        rs = [
            r
            for r in curves
            if (r["fit"], r["uncertainty"], r["prior"], r["policy"])
            == (kind, "laplace", "bank_matched", "adaptive_rank")
        ]
        zero = {r["item"]: r for r in rs if r["k"] == 0}
        for k in (1, 2, 4, 8):
            chosen = sorted([r for r in rs if r["k"] == k], key=lambda r: r["item"])
            ns = np.array([r["reference_n"] for r in chosen])
            delta = np.array([r["reference_brier_sum"] - zero[r["item"]]["reference_brier_sum"] for r in chosen])
            boot = []
            for _ in range(2000):
                idx = rng.integers(0, 100, 100)
                n = ns[idx].sum()
                if n:
                    boot.append(float(delta[idx].sum() / n))
            intervals.append(
                {
                    "fit": kind,
                    "k": k,
                    "delta_brier_vs_zero": float(delta.sum() / ns.sum()) if ns.sum() else None,
                    "record_resample_low025": float(np.quantile(boot, 0.025)) if boot else None,
                    "record_resample_high975": float(np.quantile(boot, 0.975)) if boot else None,
                    "replicates": len(boot),
                    "interpretation": "Source-record paired resampling; study-level independence not certified, not latent truth coverage.",
                }
            )
    write_csv(output / "paired_intervals.csv", intervals)
    refit_secondary(calibration, y, active, output)
    (output / "summary.json").write_bytes(
        canonical(
            {
                "new_paid_calls": 0,
                "items": 100,
                "source_record_groups": len(np.unique(groups)),
                "observed_reference_grades": int(np.isfinite(new[:, references]).sum()),
                "selector_reference_access": False,
                "frozen_anchor_sha256": sha(raw),
                "code_sha256": sha(Path(__file__).read_bytes()),
                "full131_fits": "Secondary descriptive only; never selector inputs",
                "reference_only_rank": "Not latent truth; independent noisy reference posterior.",
            }
        )
    )
    print("Completed prospective100-source analysis; reserved responses never entered probe selection.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.results, a.output)


if __name__ == "__main__":
    main()
