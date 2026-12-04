"""Add the frozen ESM-C ConFind head to the exact archived Figure 3 comparison."""

from pathlib import Path

import numpy as np
import pandas as pd

from analyze import subsets
from analyze_contacts import bootstrap, plot

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def main() -> None:
    """Validate cohort completeness, compute paired intervals, and render the new arm."""
    old = pd.read_csv(DATA / "figure3_per_protein.csv", float_precision="round_trip")
    new = pd.read_csv(DATA / "esmc_figure3_per_protein.csv", float_precision="round_trip")
    targets = pd.read_csv(DATA / "targets.csv")
    if len(new) != 305 or set(new.stem) != set(targets.stem) or set(new.method) != {"esmc_confind"}:
        raise ValueError("Incomplete ESM-C evaluation")
    if not (new.n_top == new.L // 2).all():
        raise ValueError("Incorrect ESM-C prediction budget")
    frame = pd.concat([old, new[["stem", "method", "value"]]], ignore_index=True)
    cohorts = subsets(targets)
    published = pd.read_csv(DATA / "figure3_baseline_summary.csv", float_precision="round_trip")
    for tier, group in published.groupby("tier"):
        if tier != "All depths":
            cohorts[f"Neff:{tier}"] = set(group.iloc[0].stems.split("|"))
    rows, deltas = [], []
    for cohort, stems in cohorts.items():
        part = frame[frame.stem.isin(stems)]
        for method, group in part.groupby("method"):
            if set(group.stem) != stems or group.stem.duplicated().any():
                raise ValueError(f"Incomplete paired cohort {cohort}/{method}")
            mean, low, high = bootstrap(group.sort_values("stem").value.to_numpy())
            rows.append({"cohort": cohort, "method": method, "n": len(stems),
                         "mean": mean, "ci_low": low, "ci_high": high})
        wide = part.pivot(index="stem", columns="method", values="value").sort_index()
        for reference in ("esm2_confind", "esm2_released", "marinfold", "knn"):
            mean, low, high = bootstrap((wide.esmc_confind - wide[reference]).to_numpy())
            deltas.append({"cohort": cohort, "arm": "esmc_confind", "reference": reference,
                           "n": len(stems), "delta": mean, "ci_low": low, "ci_high": high})
    summary = pd.DataFrame(rows)
    for row in published.itertuples():
        cohort = "all" if row.tier == "All depths" else f"Neff:{row.tier}"
        got = summary[(summary.cohort == cohort) & (summary.method == row.method)].iloc[0]
        np.testing.assert_allclose(got[["mean", "ci_low", "ci_high"]].astype(float),
                                   [row.mean, row.ci_low, row.ci_high], atol=1e-12, rtol=0)
    summary.to_csv(DATA / "esmc_figure3_summary.csv", index=False)
    pd.DataFrame(deltas).to_csv(DATA / "esmc_figure3_paired_deltas.csv", index=False)
    plot(summary, "all", "figure3_esmc_native_confind_heads", native_head_only=True)
    plot(summary, "Neff<10", "figure3_esmc_native_confind_heads_low_neff", native_head_only=True)
    print(summary.query("cohort == 'all'").sort_values("mean", ascending=False).to_string(index=False))
    print(pd.DataFrame(deltas).query("cohort == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
