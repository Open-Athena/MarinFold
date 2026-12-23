"""Freeze protection references and validation-only inputs from the prior run."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    """Hash a file without loading large artifacts into memory."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            result.update(block)
    return result.hexdigest()


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Read wrapped FASTA, preserving the full header as provenance."""
    records = []
    header, sequence = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(sequence)))
            header, sequence = line[1:], []
        elif line.strip():
            sequence.append(line.strip())
    if header is not None:
        records.append((header, "".join(sequence)))
    return records


def main() -> None:
    """Assemble a small immutable payload without reading new test scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    repo = HERE.parents[1]
    inputs = HERE / "scratch/inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    references = {
        "legacy225": repo / "experiments/exp225_data_decontaminate_training_corpora/data/reference/eval_queries.fasta",
        "foldbench225": repo / "experiments/exp225_data_decontaminate_training_corpora/data/reference/foldbench_all_queries.fasta",
        "queries325": args.prior / "data/full_corpus_knn/queries.fasta",
    }
    by_sequence, sources = {}, []
    for source, path in references.items():
        for header, sequence in read_fasta(path):
            key = by_sequence.setdefault(sequence, f"ref{len(by_sequence):05d}")
            sources.append(dict(reference=key, source=source, header=header, length=len(sequence),
                                sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest()))
    (inputs / "protected.fasta").write_text("".join(f">{key}\n{sequence}\n" for sequence, key in by_sequence.items()))
    with (data / "protection_sources.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sources[0]))
        writer.writeheader()
        writer.writerows(sources)
    with (args.prior / "data/marinfold_knn_full/cohort.csv").open() as stream:
        cohort = [row for row in csv.DictReader(stream) if row["eval_set"] == "eval-val"]
    assert len(cohort) == 95
    stems = {r["stem"] for r in cohort}
    with (data / "cohort.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cohort[0]))
        writer.writeheader()
        writer.writerows(cohort)
    (inputs / "cohort.csv").write_bytes((data / "cohort.csv").read_bytes())
    (inputs / "queries.fasta").write_text("".join(f'>{r["stem"]}\n{r["sequence"]}\n' for r in cohort))
    for mode in ["native", "full"]:
        records = [json.loads(line) for line in (args.prior / f"scratch/marinfold_knn_full/{mode}_truth.jsonl").read_text().splitlines()]
        records = [r for r in records if r["stem"] in stems]
        assert len(records) == 95
        (inputs / f"{mode}_truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with (args.prior / "scratch/full_corpus_knn/neighbors.csv").open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        neighbors = [r for r in reader if r["query"] in stems and r["mode"] == "noself"]
    with (inputs / "original_neighbors.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(neighbors)
    wanted = {r["target"] for r in neighbors}
    documents = [json.loads(line) for line in (args.prior / "scratch/full_corpus_knn/documents.jsonl").read_text().splitlines()]
    documents = [r for r in documents if r["target"] in wanted]
    assert len(documents) == len(wanted)
    (inputs / "original_documents.jsonl").write_text("".join(json.dumps(r) + "\n" for r in documents))
    for name in ["corpus_manifest.json", "timings.json"]:
        (inputs / ("original_" + name)).write_bytes((args.prior / "scratch/full_corpus_knn" / name).read_bytes())
    with (args.prior / "data/full_corpus_knn/per_protein.csv").open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        scores = [r for r in reader if r["query"] in stems and r["mode"] == "noself" and r["cohort"] == "foldbench305"]
    with (inputs / "original_scores.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(scores)
    provenance = dict(protected_unique_sequences=len(by_sequence), protected_source_records=len(sources),
                      scored_proteins=95, scored_split="eval-val", prior_root=str(args.prior),
                      references={key:dict(path=str(path), sha256=digest(path)) for key, path in references.items()},
                      files={p.name:dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(inputs.iterdir())})
    (data / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with tarfile.open(HERE / "scratch/inputs.tar.gz", "w:gz") as archive:
        for path in sorted(inputs.iterdir()):
            archive.add(path, arcname=path.name)
    print(json.dumps(dict(protected=provenance["protected_unique_sequences"], validation=95,
                          payload_bytes=(HERE / "scratch/inputs.tar.gz").stat().st_size,
                          payload_sha256=digest(HERE / "scratch/inputs.tar.gz")), indent=2))


if __name__ == "__main__":
    main()
