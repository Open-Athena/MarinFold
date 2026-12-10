import pytest

from report import METRICS, summaries


def test_paired_summary_uses_matching_replicates_and_excludes_undefined() -> None:
    rows = []
    for replicate in range(3):
        for fit, offset in (("1pl", 0.0), ("model_2pl", 0.2)):
            row = {"scheme": "bootstrap", "replicate": str(replicate), "fit": fit, "policy": "random", "budget": "4"}
            row.update({metric: str(0.1 * replicate + offset) for metric in METRICS})
            row["withheld_brier"] = "" if replicate == 2 else str(0.1 + offset)
            rows.append(row)
    summaries_out, paired = summaries(rows)
    delta = next(r for r in paired if r["metric"] == "common_full_model2pl_spearman")
    assert delta["n_defined"] == 3 and delta["mean"] == pytest.approx(0.2)
    assert delta["replicate_p025"] == pytest.approx(0.2)
    brier = next(r for r in paired if r["metric"] == "withheld_brier")
    assert brier["n_defined"] == 2
    assert len(summaries_out) == 2 * len(METRICS)
