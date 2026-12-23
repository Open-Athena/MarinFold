"""Compare original, deletion-only and globally filtered/refilled validation KNN."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from core import identity, matrix, rank, truth_pairs
from prepare import digest

HERE = Path(__file__).resolve().parent


def jsonl(path: Path, key: str) -> dict:
    """Read a frozen record collection and require unique identifiers."""
    records = [json.loads(line) for line in path.read_text().splitlines()]
    result = {r[key]:r for r in records}
    assert len(result) == len(records)
    return result


def bootstrap(values: np.ndarray, seed: int = 20261207) -> tuple[float, float]:
    """Bootstrap proteins, preserving paired comparisons and no-hit proteins."""
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(5000, len(values)))].mean(axis=1)
    return tuple(np.quantile(means, [.025, .975]).tolist())


def main() -> None:
    """Score the fixed 95-protein validation subset with unchanged definitions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="full-a01")
    args = parser.parse_args()
    cache, inputs = HERE / "scratch" / args.run, HERE / "scratch/inputs"
    output = HERE / "data" / args.run
    output.mkdir(parents=True, exist_ok=True)
    run = json.loads((cache / "run.json").read_text())
    assert not run["smoke"] and run["corpus_documents"] == 232090905
    assert run["refinements"][-1]["violations"] == 0 and run["exhaustive_selected_check"]
    assert run["prefilter_max_candidates"] < run["prefilter_limit"]
    cohort = pd.read_csv(inputs / "cohort.csv").set_index("stem")
    assert len(cohort) == 95 and set(cohort.eval_set) == {"eval-val"}
    original = pd.read_csv(inputs / "original_neighbors.csv")
    refill = pd.read_csv(cache / "neighbors.csv")
    assert set(refill["query"]) <= set(cohort.index)
    assert not refill.duplicated(["query", "target"]).any()
    excluded = set((cache / "excluded_targets.txt").read_text().splitlines())
    assert not set(refill.target) & excluded
    docs = jsonl(inputs / "original_documents.jsonl", "target")
    new_docs = jsonl(cache / "documents.jsonl", "target")
    for key in set(docs) & set(new_docs):
        assert docs[key] == new_docs[key]
    docs.update(new_docs)
    truths = {mode:jsonl(inputs / f"{mode}_truth.jsonl", "stem") for mode in ["native", "full"]}
    expected = pd.read_csv(inputs / "original_scores.csv")
    rows, counts, timings, neighbors = [], [], [], []
    final_iteration = run["refinements"][-1]["iteration"]
    shared_search = sum(r["seconds"] for r in run["commands"] if r["name"] == f"refill-search-{final_iteration}")
    all_search = sum(r["seconds"] for r in run["commands"] if r["name"].startswith("refill-search-"))
    shared_setup = run["total_seconds"] - all_search
    for stem, protein in cohort.iterrows():
        old = original[original["query"].eq(stem)].sort_values("rank").to_dict("records")
        new = refill[refill["query"].eq(stem)].sort_values("rank").to_dict("records")
        variants = {
            "original": old,
            "query_deletion_only": [h for h in old if not identity(h)["exact_rule"]],
            "global_deletion_only": [h for h in old if h["target"] not in excluded],
            "global_refilled": new,
            "refilled_without_fragments": [h for h in new if identity(h)["broad"]],
        }
        for name, hits in variants.items():
            before = time.perf_counter()
            assert len(hits) <= 10
            assert all(h["qseq"] == protein.sequence for h in hits)
            score, vote_counts = matrix(hits, docs, int(protein.L))
            inference = time.perf_counter() - before
            arm_counts = {arm:sum(docs[h["target"]]["arm"] == arm for h in hits)
                          for arm in ["native-afdb", "native-esm", "mpnn-afdb", "mpnn-esm"]}
            counts.append(dict(stem=stem, variant=name, neighbors=len(hits),
                               unique_parents=len({(docs[h["target"]]["arm"].split("-")[-1], docs[h["target"]]["entry_id"]) for h in hits}),
                               high_identity_fragments=sum(identity(h)["high_identity"] and not identity(h)["broad"] for h in hits),
                               **arm_counts))
            for mode, truth_by_stem in truths.items():
                truth = truth_by_stem[stem]
                assert truth["L"] == protein.L
                true = truth_pairs(truth)
                for separation in [6, 24]:
                    pairs = rank(score, truth, separation)
                    for divisor in [1, 2, 5]:
                        budget = int(protein.L) // divisor
                        selected = pairs[:budget]
                        correct = len(set(selected) & true)
                        value = correct / budget
                        if name == "original" and separation == 6:
                            prior = expected[expected["query"].eq(stem) & expected.truth.eq(mode) & expected.divisor.eq(divisor)].value.item()
                            assert abs(value - prior) < 1e-14, (stem, mode, divisor)
                        rows.append(dict(stem=stem, eval_set="eval-val", variant=name, truth=mode, separation=separation,
                                         divisor=divisor, L=protein.L, n_top=budget, correct=correct, value=value,
                                         voted_pairs=sum(vote_counts[i, j] > 0 for i, j in selected)))
            if name == "global_refilled":
                matrices = cache / "scores"
                matrices.mkdir(exist_ok=True)
                np.savez_compressed(matrices / f"{stem}.npz", score=score, count=vote_counts)
            timings.append(dict(stem=stem, n_residues=protein.L, n_pairs=int(protein.L)//2, mode=name,
                elapsed_seconds=inference + (shared_search / 95 if name == "global_refilled" else 0),
                model_load_seconds=shared_setup / 95 if name == "global_refilled" else 0,
                total_seconds=time.perf_counter()-before + (run["total_seconds"]/95 if name == "global_refilled" else 0),
                model_nickname="Sequence KNN exact-identity refill", runner_tag="iris+local" if name == "global_refilled" else "local-cache-ablation",
                gpu_name="CPU", gpu_total_memory_gb=0, gpu_compute_capability="", hostname=platform.node(),
                platform=platform.platform(), torch_version="not used", timestamp_utc=datetime.now(timezone.utc).isoformat(),
                voting_seconds=inference, search_seconds_shared_batch=shared_search if name == "global_refilled" else 0,
                search_hostname=run["hostname"], batch_inputs=95,
                timing_scope="Amortized batch search and setup plus individual voting; archived variants reuse retrieval"))
        for hit in new:
            stats = identity(hit)
            assert not stats["exact_rule"], (stem, hit["target"])
            neighbors.append(dict(stem=stem, target=hit["target"], rank=hit["rank"], arm=docs[hit["target"]]["arm"],
                                  parent_entry=docs[hit["target"]]["entry_id"], bits=hit["bits"], evalue=hit["evalue"], **stats))
    frame, count_frame = pd.DataFrame(rows), pd.DataFrame(counts)
    frame.to_csv(output / "per_protein.csv", index=False)
    count_frame.to_csv(output / "neighbor_counts.csv", index=False)
    pd.DataFrame(timings).to_csv(output / "timings.csv", index=False)
    pd.DataFrame(neighbors).to_csv(output / "neighbor_audit.csv", index=False)
    summaries, comparisons = [], []
    for (mode, separation, divisor), group in frame.groupby(["truth", "separation", "divisor"]):
        pivot = group.pivot(index="stem", columns="variant", values="value")
        assert len(pivot) == 95 and not pivot.isna().any().any()
        for variant in pivot.columns:
            values = pivot[variant].to_numpy()
            low, high = bootstrap(values)
            c = count_frame[count_frame.variant.eq(variant)]
            summaries.append(dict(truth=mode, separation=separation, divisor=divisor, variant=variant, n=95,
                                  mean=values.mean(), ci_low=low, ci_high=high, mean_neighbors=c.neighbors.mean(),
                                  no_hits=int(c.neighbors.eq(0).sum()), full_ten=int(c.neighbors.eq(10).sum())))
        for reference in ["original", "query_deletion_only", "global_deletion_only"]:
            differences = (pivot.global_refilled - pivot[reference]).to_numpy()
            low, high = bootstrap(differences)
            comparisons.append(dict(truth=mode, separation=separation, divisor=divisor, comparison="global_refilled minus " + reference,
                                    n=95, mean_delta=differences.mean(), ci_low=low, ci_high=high))
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_deltas.csv", index=False)
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    provenance = dict(validation_proteins=95, scored_test_proteins=0, archived_scores_reproduced=570,
        global_filter="Counted matches/alignment columns >=0.30; either ungapped sequence span/length >=0.50",
        corpus_documents=run["corpus_documents"], original_reference_queries=run["reference_sequences"],
        global_prefilter_is_heuristic=True, selected_neighbors_exhaustively_checked=True,
        input_sha256={name:digest(cache / name) for name in ["run.json", "neighbors.csv", "documents.jsonl", "excluded_targets.txt"]},
        output_sha256={p.name:digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "validation.json"})
    (output / "validation.json").write_text(json.dumps(provenance, indent=2) + "\n")
    summary = pd.DataFrame(summaries)
    print(summary[summary.truth.eq("native") & summary.separation.eq(6) & summary.divisor.eq(2)].to_string(index=False))
    print(pd.DataFrame(comparisons).query('truth == "native" and separation == 6 and divisor == 2').to_string(index=False))


if __name__ == "__main__":
    main()
