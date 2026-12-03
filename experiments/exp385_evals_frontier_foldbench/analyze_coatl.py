"""Join Coatl to the frozen contact and structure comparisons without new API calls."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import LABELS, bootstrap, canonical_metrics
from analyze_variants import MF, cb_truth
from build_summary import save_plot_with_meta
from protocol import ROOT, SOURCE, read_json, write_json

NAMES = {**LABELS, "GPT-6.2 Astra Cβ8 prompt": "GPT-6.2 Astra", "Claude Fable 5.2 Cβ8 prompt": "Claude Fable 5.2",
         MF: "MarinFold exp277", "MarinFold+Helico confidence sweep": "MarinFold+Helico confidence sweep"}
COLORS = {"Coatl-1": "#52894c", "GPT-6.2 Astra": "#1674a8", "Claude Fable 5.2": "#d08024",
          "MarinFold exp277": "#8064a2", "MarinFold+Helico top-L": "#ad8ac7",
          "MarinFold+Helico confidence sweep": "#8064a2"}


def contact_rows() -> pd.DataFrame:
    """Rank Coatl pairs by reconstructed CB distance on unchanged observed-atom truth."""
    cm = canonical_metrics()
    protocol = read_json(ROOT / "data/coatl_protocol.json")
    targets = {t["stem"]: t for t in read_json(ROOT / "data/targets.json")}
    native = {r["stem"]: r for r in map(json.loads, (SOURCE / "gt_universe_scored.jsonl").read_text().splitlines())}
    rows = []
    for stem in protocol["target_stems"]:
        directory = ROOT / "artifacts/coatl" / stem / "Recension--Coatl-1"
        if not (directory / "result.json").exists():
            continue
        t, result = targets[stem], read_json(directory / "result.json")
        if result["status"] == "infrastructure_error":
            raise ValueError(f"Unresolved infrastructure error: {stem}")
        with np.load(ROOT / f"artifacts/references/geometry/{stem}_geometry.npz") as reference:
            truth, resolved = cb_truth(reference["cb"])
        score = np.zeros((t["L"], t["L"]))
        if result["status"] == "valid":
            with np.load(directory / "coordinates.npz") as prediction:
                cb = prediction["cb"]
            score = 1 / (1 + np.linalg.norm(cb[:, None] - cb[None, :], axis=-1))
        rec = native[stem]
        if rec["L"] != t["L"]:
            raise ValueError("Native truth indexing differs")
        common = {"stem": stem, "eval_set": t["eval_set"], "L": t["L"],
                  "cohort": "pilot" if stem in protocol["pilot_stems"] else "round2"}
        for definition, ground_truth, observed in (("cb8", truth, resolved),
                ("native", cm.true_matrix(rec["L"], rec["contacts"]), np.asarray(rec["resolved"]))):
            pi, pj, sep = cm.resolved_pairs(observed)
            for metric in cm.metric_rows(score, ground_truth, pi, pj, sep, t["L"], with_precision=True):
                if result["status"] != "valid":
                    metric["precision"] = float("nan") if metric["cut"] == "AUC" else 0.0
                rows.append({**common, "model": "Coatl-1", "status": result["status"],
                             "truth": definition, "arm": "native_structure", **metric})
            # CB8 baseline rows already exist in the frozen frontier tables.
            # Add the same frozen score matrix on native truth for all 55 targets.
            if definition == "native":
                with np.load(ROOT / f"artifacts/references/geometry/foldbench_monomer__{stem}.npz") as saved:
                    mf_score = saved["score"].astype(np.float64)
                for metric in cm.metric_rows(mf_score, ground_truth, pi, pj, sep, t["L"], with_precision=True):
                    rows.append({**common, "model": MF, "status": "frozen_baseline", "truth": definition,
                                 "arm": "frozen_exp277", **metric})
    own = pd.DataFrame(rows)
    matched = []
    for stage, cohort in (("cb8", "pilot"), ("cb8_round2", "round2")):
        baseline = pd.read_csv(ROOT / f"data/{stage}_per_protein.csv")
        baseline = baseline[(baseline.truth == "cb8") & baseline.stem.isin(set(own.stem))
                            & ((baseline.model == MF) | baseline.model.str.endswith(" Cβ8 prompt"))].copy()
        baseline["cohort"] = cohort
        matched.append(baseline)
    return pd.concat([own, *matched], ignore_index=True)


def summarize(table: pd.DataFrame, metric: str, groups: list[str]) -> pd.DataFrame:
    """Bootstrap protein means, retaining exact target counts and invalid-output zeros."""
    rows = []
    for keys, group in table.groupby(groups):
        mean, low, high = bootstrap(group[metric].to_numpy())
        rows.append({**dict(zip(groups, keys, strict=True)), "value": mean, "ci_low": low, "ci_high": high,
                     "n": int(group[metric].notna().sum())})
    return pd.DataFrame(rows)


def length_band(length: int) -> str:
    """Describe input lengths, including the author's distinct 50–100-residue range."""
    if length < 50:
        return "below_50"
    if length <= 100:
        return "50_to_100"
    if length <= 200:
        return "101_to_200"
    return "above_200"


def paired_deltas(table: pd.DataFrame, metric: str, groups: list[str]) -> pd.DataFrame:
    """Compare Coatl with each baseline on paired proteins, without cherry-picking targets."""
    rows = []
    for keys, group in table.groupby(groups):
        pivot = group.pivot(index="stem", columns="model", values=metric)
        for other in pivot.columns:
            if other == "Coatl-1":
                continue
            pair = pivot[["Coatl-1", other]].dropna()
            mean, low, high = bootstrap((pair["Coatl-1"] - pair[other]).to_numpy())
            rows.append({**dict(zip(groups, keys, strict=True)), "model": "Coatl-1", "reference": other,
                         "delta": mean, "ci_low": low, "ci_high": high, "n": len(pair)})
    return pd.DataFrame(rows)


def comparison_plot(summary: pd.DataFrame, title: str, name: str, caption: str) -> None:
    """Show pilot and expansion separately, with natural/design strata side by side."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    order = list(COLORS)
    for row, cohort in enumerate(("pilot", "round2")):
        for col, subset in enumerate(("eval-val", "eval-denovo")):
            part = summary[(summary.cohort == cohort) & (summary.eval_set == subset)].copy()
            part["order"] = part.model.map(lambda x: order.index(NAMES.get(x, x)))
            part = part.sort_values("order")
            axis = axes[row, col]
            for i, r in enumerate(part.itertuples()):
                label = NAMES.get(r.model, r.model)
                axis.errorbar(r.value, i, xerr=[[max(0, r.value-r.ci_low)], [max(0, r.ci_high-r.value)]],
                              fmt="o", color=COLORS[label], capsize=3)
                axis.annotate(f"{r.value:.3f}", (r.value, i), xytext=(0, 9), textcoords="offset points",
                              ha="center", fontsize=8)
            axis.set_yticks(range(len(part)), [NAMES.get(m, m) for m in part.model], fontsize=9)
            axis.invert_yaxis()
            axis.set_xlim(0, 1.03)
            axis.set_ylim(len(part)-.5, -.7)
            count = int(part.n.iloc[0]) if len(part) else 0
            axis.set_title(f"{'Original pilot' if cohort == 'pilot' else 'Disjoint expansion'} · "
                           f"{'Natural' if subset == 'eval-val' else 'Designs'} (n={count})")
            axis.grid(axis="x", alpha=.25)
    fig.suptitle(title + "\nProtein means with 95% bootstrap intervals", fontsize=14)
    save_plot_with_meta(fig, ROOT / f"plots/{name}.png", caption=caption)
    plt.close(fig)


def main() -> None:
    """Write all paired observations, summaries, deltas and comparison figures."""
    contacts = contact_rows()
    contacts.to_csv(ROOT / "data/coatl_contact_per_protein.csv", index=False)
    bounded = contacts[contacts.cut != "AUC"]
    groups = ["cohort", "eval_set", "truth", "model", "range", "cut"]
    headline = summarize(bounded, "precision", groups)
    headline.to_csv(ROOT / "data/coatl_contact_headline.csv", index=False)
    by_length = bounded.copy()
    by_length["length_band"] = by_length.L.map(length_band)
    summarize(by_length, "precision", ["cohort", "eval_set", "truth", "model", "length_band", "range", "cut"]).to_csv(
        ROOT / "data/coatl_contact_by_length.csv", index=False)
    unsupported = set(read_json(ROOT / "data/coatl_protocol_amendment.json")["targets"])
    summarize(bounded[~bounded.stem.isin(unsupported)], "precision", groups).to_csv(
        ROOT / "data/coatl_contact_supported_inputs.csv", index=False)
    paired_deltas(bounded, "precision", ["cohort", "eval_set", "truth", "range", "cut"]).to_csv(
        ROOT / "data/coatl_contact_paired_deltas.csv", index=False)
    comparison_plot(headline[(headline.truth == "cb8") & (headline["range"] == "all") & (headline.cut == "L")],
                    "Cβ8 precision at L: Coatl-1 added to the frozen comparison", "coatl_contacts",
                    "Coatl ranks predicted pseudo-CB distances from its generated backbone; other models retain their original contact rankings. "
                    "Truth is actual observed CB (glycine CA) within 8 Å, separation ≥6, with identical candidate pairs. No all-atom or calibration equivalence is claimed.")
    for definition, label in (("cb8", "Cβ8"), ("native", "Native packing")):
        comparison_plot(headline[(headline.truth == definition) & (headline["range"] == "all")
                                 & (headline.cut == "L/2") & headline.model.isin(["Coatl-1", MF])],
                        f"{label} precision at L/2: native Coatl output versus MarinFold",
                        f"coatl_top_contacts_{definition}",
                        "Coatl ranks shortest pseudo-CB distances from its native structure output. MarinFold retains its frozen exp277 contact scores. "
                        "Same proteins and resolved candidate pairs, separation ≥6, invalid outputs zero. This arm does not require Coatl to emit contact JSON; "
                        "distance ranking is evaluated on the named truth definition without native side-chain packing reconstruction.")
    path = ROOT / "data/coatl_structure_per_protein.csv"
    if path.exists():
        structure = pd.read_csv(path)
        previous = pd.read_csv(ROOT / "data/structure_per_protein.csv")
        previous = previous[previous.model.isin(LABELS) & previous.stem.isin(set(structure.stem))].copy()
        previous["cohort"] = "pilot"
        structure = pd.concat([structure, previous], ignore_index=True)
        structure.to_csv(ROOT / "data/coatl_structure_comparison.csv", index=False)
        summary, deltas = [], []
        for metric in ("tm_score", "gdt_ts", "ca_lddt", "ca_rmsd_angstrom"):
            table = summarize(structure, metric, ["cohort", "eval_set", "model"])
            table["metric"] = metric
            summary.append(table)
            delta = paired_deltas(structure, metric, ["cohort", "eval_set"])
            delta["metric"] = metric
            deltas.append(delta)
        summary = pd.concat(summary)
        summary.to_csv(ROOT / "data/coatl_structure_headline.csv", index=False)
        summarize(structure[~structure.stem.isin(unsupported)], "tm_score", ["cohort", "eval_set", "model"]).to_csv(
            ROOT / "data/coatl_structure_supported_inputs.csv", index=False)
        structure["length_band"] = structure.L.map(length_band)
        summarize(structure, "tm_score", ["cohort", "eval_set", "model", "length_band"]).to_csv(
            ROOT / "data/coatl_structure_by_length.csv", index=False)
        pd.concat(deltas).to_csv(ROOT / "data/coatl_structure_paired_deltas.csv", index=False)
        comparison_plot(summary[summary.metric == "tm_score"], "Structure TM-score on the same FoldBench proteins",
                        "coatl_structures", "Coatl native torsion predictions reconstructed with fixed bond lengths; GPT/Claude Cartesian traces; frozen MarinFold+Helico. "
                        "Exact exp311 scorer and reference parser; TM-align normalized to reference length. Full sequence versus parsed reference-chain input caveat applies. "
                        "No GPT/Claude 3D predictions were run on the expansion.")
    write_json(ROOT / "data/coatl_contact_scoring_provenance.json", {
        "metric_source_sha256": hashlib.sha256(Path(canonical_metrics().__file__).read_bytes()).hexdigest(),
        "n_completed": contacts.stem.nunique(), "coatl_revision": read_json(ROOT / "data/coatl_protocol.json")["revision"],
        "ranking": "1/(1+predicted pseudo-CB distance), glycine CA",
        "truth": "Separate unchanged CB8 and canonical native packing truth; separation >=6",
        "coatl_prediction_cb": "ProteinMPNN backbone expression; predicted chi angles not used; no actual-CB prediction claim",
        "coatl_decoder_sha256": hashlib.sha256((ROOT / "coatl_geometry.py").read_bytes()).hexdigest(),
    })
    print(headline[(headline["range"] == "all") & headline.cut.isin(["L/2", "L", "R"])].to_string(index=False))


if __name__ == "__main__":
    main()
