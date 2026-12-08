"""Boundary, global-exclusion and archived-score checks for this experiment."""

import csv
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from core import identity, matrix, numeric, rank, truth_pairs
from worker import retained_keys


def hit(q: str, t: str, qlen: int, tlen: int) -> dict:
    return dict(qaln=q, taln=t, alnlen=len(q), qlen=qlen, tlen=tlen,
                qstart=1, qend=len(q.replace("-", "")), tstart=1, tend=len(t.replace("-", "")))


def test_thresholds_use_counted_columns_and_either_span() -> None:
    # Exactly 30% identity and 50% target coverage must be excluded even if
    # the exported rounded identity is wrong and query coverage is only 10%.
    row = hit("ACDEFGHIKL", "ACDYYYYYYY", 100, 20) | {"fident": .299}
    assert identity(row)["exact_rule"]
    assert not identity(row | {"tlen": 21})["exact_rule"]
    assert not identity(row | {"taln": "ACYYYYYYYY"})["exact_rule"]
    gapped = hit("ACD--FGHIK", "ACDYYFGHIY", 20, 20)
    result = identity(gapped)
    assert result["matches"] == 7 and result["exact_identity"] == .7
    assert result["exact_qcov"] == .4 and result["exact_tcov"] == .5


def test_global_document_exclusion_is_shared_across_queries(tmp_path: Path) -> None:
    database = tmp_path / "trainDB"
    database.with_suffix(".lookup").write_text("0\tnative-afdb|00000|0\t0\n1\tmpnn-afdb|00000|0\t0\n2\tnative-esm|00000|0\t0\n")
    keys = tmp_path / "keep"
    report = retained_keys(database, {"mpnn-afdb|00000|0"}, keys)
    assert keys.read_text() == "0\n2\n"
    assert report["removed"] == {"mpnn-afdb": 1}


def test_archived_validation_scores_are_reproduced() -> None:
    inputs = Path(__file__).parent / "scratch/inputs"
    if not inputs.exists():
        pytest.skip("Run prepare.py or unpack the published input bundle")
    documents = {r["target"]:r for r in map(json.loads, (inputs / "original_documents.jsonl").read_text().splitlines())}
    with (inputs / "original_neighbors.csv").open() as stream:
        rows = [numeric(r) for r in csv.DictReader(stream)]
    with (inputs / "original_scores.csv").open() as stream:
        expected = {(r["query"], r["truth"], int(r["divisor"])):float(r["value"]) for r in csv.DictReader(stream)}
    values = []
    for mode in ["native", "full"]:
        for truth in map(json.loads, (inputs / f"{mode}_truth.jsonl").read_text().splitlines()):
            stem = truth["stem"]
            score, _ = matrix([r for r in rows if r["query"] == stem], documents, truth["L"])
            pairs, true = rank(score, truth, 6), truth_pairs(truth)
            for divisor in [1, 2, 5]:
                n = truth["L"] // divisor
                value = len(set(pairs[:n]) & true) / n
                assert value == pytest.approx(expected[(stem, mode, divisor)], abs=1e-14)
                if mode == "native" and divisor == 2:
                    values.append(value)
    archived_mean = np.mean([value for (stem, mode, divisor), value in expected.items() if mode == "native" and divisor == 2])
    assert np.mean(values) == pytest.approx(archived_mean, abs=1e-14)


def test_mmseqs_soft_subset_and_exhaustive_mode(tmp_path: Path) -> None:
    binary = Path.home() / ".cache/marinfold/mmseqs/mmseqs/bin/mmseqs"
    if not binary.exists():
        pytest.skip("Pinned MMseqs binary unavailable")
    seq = "ACDEFGHIKLMNPQRSTVWY" * 4
    (tmp_path / "train.fasta").write_text(f">native-afdb|00000|0\n{seq}\n>native-esm|00000|0\n{seq[:-1]}A\n")
    (tmp_path / "ref.fasta").write_text(f">ref0\n{seq}\n")
    commands = [
        ["createdb", "train.fasta", "trainDB"], ["createdb", "ref.fasta", "refDB"],
        ["createsubdb", "keep", "trainDB", "filteredDB", "--subdb-mode", "1"],
        ["search", "refDB", "filteredDB", "hitsDB", "tmp", "--exhaustive-search", "1", "-a", "1", "--alignment-mode", "3", "--threads", "1"],
        ["result2stats", "refDB", "filteredDB", "hitsDB", "counts.tsv", "--stat", "linecount", "--tsv", "1", "--threads", "1"],
        ["convertalis", "refDB", "filteredDB", "hitsDB", "hits.tsv", "--format-output", "query,target,qaln,taln"],
    ]
    (tmp_path / "keep").write_text("1\n")
    for command in commands:
        subprocess.run([str(binary), *command], cwd=tmp_path, check=True, capture_output=True)
    assert "native-esm|00000|0" in (tmp_path / "hits.tsv").read_text()
    assert "native-afdb|00000|0" not in (tmp_path / "hits.tsv").read_text()
    assert int((tmp_path / "counts.tsv").read_text().strip().split("\t")[-1]) == 1
