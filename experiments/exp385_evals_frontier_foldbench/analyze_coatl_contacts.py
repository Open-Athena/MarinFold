"""Score directly generated Coatl contacts against matched MarinFold score matrices."""

import hashlib
import inspect
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import bootstrap, canonical_metrics, rank_matrix
from analyze_variants import cb_truth
from build_summary import save_plot_with_meta
from coatl_contacts import extract_final_pairs
from protocol import ROOT, SOURCE, read_json, write_json


def main() -> None:
    """Preserve canonical metrics and explicitly expose empty-slot tie credit at L/2."""
    protocol = read_json(ROOT / "data/coatl_direct_protocol.json")
    sensitivity = read_json(ROOT / "data/coatl_permissive_extraction_protocol.json")
    if hashlib.sha256(inspect.getsource(extract_final_pairs).encode()).hexdigest() != sensitivity["extractor_sha256"]:
        raise ValueError("Permissive extraction differs from its recorded analysis protocol")
    targets = {t["stem"]: t for t in read_json(ROOT / "data/targets.json")}
    native = {r["stem"]: r for r in map(json.loads, (SOURCE / "gt_universe_scored.jsonl").read_text().splitlines())}
    cm = canonical_metrics()
    rows, coverage, statuses = [], [], []
    for stem, definition in protocol["job_order"]:
        path = ROOT / f"artifacts/coatl_direct_{definition}" / stem / "Recension--Coatl-1"
        if not (path / "result.json").exists():
            continue
        result, t = read_json(path / "result.json"), targets[stem]
        if result["status"] == "infrastructure_error":
            raise ValueError(f"Unresolved infrastructure error: {stem}/{definition}")
        common = {"stem": stem, "eval_set": t["eval_set"], "L": t["L"], "definition": definition,
                  "cohort": "pilot" if stem in protocol["pilot_stems"] else "round2"}
        valid = result["status"] == "valid"
        pairs = read_json(path / "prediction.json")["pairs_zero_based"] if valid else []
        messages = read_json(path / "messages.json")
        final = "".join(m["content"] for m in messages if m.get("channel") == "final" and not m.get("recipient"))
        permissive_pairs, n_pair_mentions = extract_final_pairs(final, t["L"])
        statuses.append({**common, **result})
        if definition == "cb8":
            with np.load(ROOT / f"artifacts/references/geometry/{stem}_geometry.npz") as geometry:
                truth, resolved = cb_truth(geometry["cb"])
        else:
            rec = native[stem]
            if rec["L"] != t["L"]:
                raise ValueError("Native truth indexing differs")
            truth, resolved = cm.true_matrix(rec["L"], rec["contacts"]), np.asarray(rec["resolved"])
        pi, pj, sep = cm.resolved_pairs(resolved)
        with np.load(ROOT / f"artifacts/references/geometry/foldbench_monomer__{stem}.npz") as scores:
            mf_score = scores["score"].astype(np.float64)
        for label, status, score in (("Coatl-1 direct contacts", result["status"], rank_matrix(t["L"], pairs)),
                                     ("MarinFold exp277", "frozen_baseline", mf_score)):
            for metric in cm.metric_rows(score, truth, pi, pj, sep, t["L"], with_precision=True):
                if not valid and label.startswith("Coatl"):
                    metric["precision"] = float("nan") if metric["cut"] == "AUC" else 0.0
                rows.append({**common, "model": label, "status": status, **metric})
        resolved_set = set(resolved.tolist())
        returned = [(i, j) for i, j in pairs if i in resolved_set and j in resolved_set]
        denominator = min(t["L"]//2, int((sep >= 6).sum()))
        correct = sum(bool(truth[i, j]) for i, j in returned)
        permissive_returned = [(i, j) for i, j in permissive_pairs if i in resolved_set and j in resolved_set]
        permissive_correct = sum(bool(truth[i, j]) for i, j in permissive_returned)
        coverage.append({**common, "requested": t["L"]//2, "valid_pairs": len(pairs),
                         "resolved_pairs_returned": len(returned), "correct_returned": correct,
                         "no_fill_precision_at_half_l": correct/denominator if denominator else float("nan"),
                         "resolved_slot_coverage": len(returned)/denominator if denominator else float("nan"),
                         "permissive_pair_mentions": n_pair_mentions, "permissive_valid_pairs": len(permissive_pairs),
                         "permissive_resolved_pairs": len(permissive_returned), "permissive_correct_pairs": permissive_correct,
                         "permissive_precision_at_half_l": permissive_correct/denominator if denominator else float("nan"),
                         "status": result["status"]})
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("No completed direct-contact predictions")
    table.to_csv(ROOT / "data/coatl_direct_per_protein.csv", index=False)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(ROOT / "data/coatl_direct_pair_coverage.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "audit"} for r in statuses]).to_csv(
        ROOT / "data/coatl_direct_status.csv", index=False)
    primary = table[(table["range"] == "all") & (table.cut == "L/2")].copy()
    no_fill = coverage.rename(columns={"no_fill_precision_at_half_l": "precision"}).copy()
    no_fill["model"] = "Coatl-1 direct contacts (empty slots zero)"
    permissive = coverage.rename(columns={"permissive_precision_at_half_l": "precision"}).copy()
    permissive["model"] = "Coatl-1 permissive extraction (empty slots zero)"
    primary = pd.concat([primary, no_fill, permissive], ignore_index=True)
    summary, deltas = [], []
    for keys, group in primary.groupby(["cohort", "eval_set", "definition", "model"]):
        mean, low, high = bootstrap(group.precision.to_numpy())
        summary.append({**dict(zip(["cohort", "eval_set", "definition", "model"], keys, strict=True)),
                        "precision": mean, "ci_low": low, "ci_high": high, "n": len(group)})
    for keys, group in primary.groupby(["cohort", "eval_set", "definition"]):
        pivot = group.pivot(index="stem", columns="model", values="precision")
        for label in ("Coatl-1 direct contacts", "Coatl-1 direct contacts (empty slots zero)",
                      "Coatl-1 permissive extraction (empty slots zero)"):
            pair = pivot[[label, "MarinFold exp277"]].dropna()
            mean, low, high = bootstrap((pair[label]-pair["MarinFold exp277"]).to_numpy())
            deltas.append({**dict(zip(["cohort", "eval_set", "definition"], keys, strict=True)),
                           "model": label, "reference": "MarinFold exp277", "delta": mean,
                           "ci_low": low, "ci_high": high, "n": len(pair)})
    summary = pd.DataFrame(summary)
    summary.to_csv(ROOT / "data/coatl_direct_headline.csv", index=False)
    pd.DataFrame(deltas).to_csv(ROOT / "data/coatl_direct_paired_deltas.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    labels = [("Coatl-1 direct contacts", "Coatl (canonical)", "#52894c"),
              ("Coatl-1 direct contacts (empty slots zero)", "Coatl (empty slots zero)", "#9ab489"),
              ("Coatl-1 permissive extraction (empty slots zero)", "Coatl (permissive, empty slots zero)", "#d0b86b"),
              ("MarinFold exp277", "MarinFold exp277", "#8064a2")]
    for row, cohort in enumerate(("pilot", "round2")):
        for col, subset in enumerate(("eval-val", "eval-denovo")):
            ax = axes[row, col]
            part = summary[(summary.cohort == cohort) & (summary.eval_set == subset)]
            for mi, (label, legend, color) in enumerate(labels):
                entries = part[part.model == label].set_index("definition")
                if not {"cb8", "native"} <= set(entries.index):
                    continue
                entries = entries.loc[["cb8", "native"]]
                values = entries.precision.to_numpy()
                bars = ax.bar(np.arange(2)+(mi-1.5)*.19, values, width=.18, label=legend, color=color,
                              yerr=[np.maximum(0, values-entries.ci_low), np.maximum(0, entries.ci_high-values)], capsize=3)
                ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
            ax.set_xticks([0, 1], ["Cβ8 truth", "Native packing truth"])
            ax.set_ylim(0, 1)
            ax.set_ylabel("Precision at L/2")
            counts = part.groupby("definition").n.first().to_dict()
            count_label = ", ".join(f"{d} n={counts.get(d, 0)}" for d in ("cb8", "native"))
            ax.set_title(f"{'Pilot' if cohort == 'pilot' else 'Expansion'} · "
                         f"{'Natural' if subset == 'eval-val' else 'Designs'} ({count_label})")
            ax.grid(axis="y", alpha=.2)
    handles, legends = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legends, loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("Auxiliary contact-list prompting: Coatl-1 versus MarinFold\nOne top-L/2 list per contact definition; no coordinates supplied", fontsize=14)
    save_plot_with_meta(fig, ROOT / "plots/coatl_direct_contacts.png",
                        caption="Separate prompts for CB8 and native packing contacts, same frozen cohorts and resolved candidate pairs. "
                        "Canonical precision uses the existing stable zero-score tie break; the extra Coatl series gives no credit for unfilled or unresolved slots. "
                        "The post-hoc permissive series extracts complete integer pairs from final text even when JSON is malformed or truncated, with missing slots zero. "
                        "MarinFold uses its original frozen exp277 scores, not a new CB-trained model. Failures count as zero; 95% protein bootstrap intervals. "
                        "This transfers the frontier contact-list prompt and is separate from Coatl's native folding interface; no prompt/budget optimization is claimed.")
    plt.close(fig)
    write_json(ROOT / "data/coatl_direct_scoring_provenance.json", {
        "n_completed_requests": len(statuses), "native_universe": str(SOURCE.relative_to(ROOT.parents[1]) / "gt_universe_scored.jsonl"),
        "primary_cut": "L/2", "primary_range": "all (>=6)", "coordinates_used_for_coatl_predictions": False,
        "empty_slot_audit": "Canonical tie-based precision and returned-only precision with empty slots zero both reported",
        "permissive_extraction_protocol": sensitivity,
    })
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
