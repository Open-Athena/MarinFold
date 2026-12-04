"""Freeze original31 calibration anchors and independent-reference analysis plan.

No expansion labels, provider calls, or private task text are read. This makes
new-source validation genuinely prospective rather than tuning a selector on the
new response matrix. Query budgets mean respondent episodes, not single HTTP turns.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze import KINDS, fit
from parameter_uncertainty import laplace_anchors
from prepare import canonical, sha, write_once
from science_irt import load_science


def freeze(root: Path, calibration: Path) -> None:
    """Freeze correlated anchor draws, allocation and objectives before paid intake."""
    protocol = json.loads((root / "protocol.json").read_bytes())
    if any((root / "episode_intents").glob("*.json")):
        raise ValueError("Freeze before any new episode intent")
    y, groups, active, _ = load_science(calibration)
    if y.shape != (31, 14) or np.isfinite(y).sum() != 291:
        raise ValueError("Expected unchanged original31 calibration bank")
    anchors = {}
    for kind in KINDS:
        point = fit(y, kind)
        draws = laplace_anchors(y, kind, 64, 3830320)
        anchors[kind] = {
            "theta_map": point.theta.tolist(),
            "slope_map": point.slope.tolist(),
            "calibration_item_map_b": point.difficulty.tolist(),
            "draws": [{"theta": d.theta.tolist(), "slope": d.slope.tolist()} for d in draws],
        }
    document = {
        "calibration_items": 31,
        "model_ordinals": active.tolist(),
        "observations": 291,
        "source_groups": len(np.unique(groups)),
        "calibration_binary": [[None if np.isnan(x) else float(x) for x in row] for row in y],
        "draws": 64,
        "seed": 3830320,
        "approximation": "Full-Hessian local Laplace marginal respondent mixture; not MCMC or true-rank coverage.",
        "anchors": anchors,
        "training_only": True,
        "new_expansion_labels_seen": 0,
    }
    write_once(root / "calibration_anchors.json", canonical(document))
    plan = {
        "analysis": "prospective_expansion100_few_respondent_episodes_v1",
        "source_protocol_sha256": sha(canonical(protocol)),
        "anchor_sha256": sha(canonical(document)),
        "calibration_hashes": {n: sha((calibration / n).read_bytes()) for n in ("responses.csv", "items.csv")},
        "code_hashes": {
            n: sha(Path(__file__).with_name(n).read_bytes())
            for n in (
                "science_expansion_anchor.py",
                "analyze.py",
                "parameter_uncertainty.py",
                "probe_efficiency.py",
                "science_irt.py",
            )
        },
        "training": "Original31 only; no new source labels used to learn priors/rank maps/respondent parameters/selectors in the primary prospective validation.",
        "unavailable_models_excluded_explicitly": [2, 5],
        "same_included14_target_panel": active.tolist(),
        "candidate_probe_models": protocol["primary_probe_candidates"],
        "reserved_primary_reference_models": protocol["reference_models_never_probed_primary"],
        "reserved_secondary_audit_model": 12,
        "audit_items": protocol["audit_items"],
        "primary_budgets": [0, 1, 2, 4],
        "secondary_budget": 8,
        "policies": ["random", "fixed_information", "adaptive_rank"],
        "priors": ["diffuse", "bank_matched"],
        "primary_policy": "adaptive_rank",
        "primary_prior": "bank_matched",
        "budget_definition": "Respondent episode attempts, including missing/unusable results. Each episode may contain multiple paid HTTP/tool turns; report physical request/token/cost counts separately.",
        "selectors": "Candidate labels ONLY; reference and audit labels must be masked before selection and never choose allocation, panel, stopping or hyperparameters.",
        "primary_metrics": "Reserved-reference Brier/logloss, paired per item with zero-query calibrated predictions on EXACTLY the same observed reference labels at all budgets and fits.",
        "secondary_metrics": "Median/p80 percentile error and easy/mid/hard tercile agreement against disjoint reference-only posterior, exposing reference uncertainty; NOT latent truth. Shared full-response fitted ranks optimistic diagnostic only.",
        "uncertainty": "Resample source-record groups, paired across fits/budgets. Record-level independence is not certified study-family independence. Prior/rank-map learning uncertainty not fully integrated.",
        "decision": "Quantify practical usefulness at1/2/4 episodes versus zero-query/simple baselines; do not require the previous strict90% +/-10percentile confidence criterion or assume2PL superiority.",
        "missingness": "No zero imputation, repair, missing-cell refill or dropped respondents. Intended omissions, service/tool/format/budget/truncation failures remain distinct.",
        "pooling": "Any full131-item refit is explicitly SECONDARY descriptive calibration, never the primary new100 held-out validation instrument.",
        "new_paid_calls_at_freeze": 0,
        "selection_uses_new_evaluation_outcomes": False,
    }
    write_once(root / "analysis_plan.json", canonical(plan))
    print("Original31 anchors and prospective independent-reference plan frozen; no paid calls.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    a = p.parse_args()
    freeze(a.root, a.calibration)


if __name__ == "__main__":
    main()
