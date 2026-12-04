"""Independently check saved ESM-C predictions and checkpoint selection."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Enumerate and sort pairs independently of the prediction/plotting code."""
    records = json.loads((ROOT / "scratch/inputs/eval.json").read_text())
    reported = pd.read_csv(ROOT / "data/esmc_figure3_per_protein.csv").set_index("stem")
    hashes = json.loads((ROOT / "data/esmc_prediction_hashes.json").read_text())
    for row in records:
        stem = row["stem"]
        path = ROOT / "scratch/esmc_predictions" / f"{stem}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[stem]
        with np.load(path) as saved:
            scores = saved["confind"]
        assert scores.shape == (len(row["sequence"]), len(row["sequence"]))
        assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
        np.testing.assert_allclose(scores, scores.T, atol=1e-6, rtol=0)
        positions = sorted(map(int, row["mapping"]))
        pairs = [(i, j) for index, i in enumerate(positions) for j in positions[index + 1:] if j - i >= 6]
        selected = sorted(pairs, key=lambda pair: -float(scores[pair]))[:len(row["sequence"]) // 2]
        truth = {(int(i), int(j)) for i, j, degree in row["truth"] if degree > 0.001 and j - i >= 6}
        assert sum(pair in truth for pair in selected) == reported.loc[stem, "n_correct"]
        assert len(pairs) == reported.loc[stem, "n_candidate"]
    curve = pd.read_csv(ROOT / "data/esmc_training_curve.csv")
    result = json.loads((ROOT / "data/esmc_training_result.json").read_text())
    assert int(curve.loc[curve.validation_bce.idxmin(), "step"]) == result["best_step"]
    report = {
        "proteins_checked": len(records), "independent_python_ranking_exact": True,
        "all_prediction_hashes_match": True, "all_scores_finite_symmetric_and_probabilities": True,
        "minimum_validation_bce_selects_recorded_step": True, "best_step": result["best_step"],
        "foldbench_used_for_selection": False,
    }
    (ROOT / "data/esmc_prediction_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
