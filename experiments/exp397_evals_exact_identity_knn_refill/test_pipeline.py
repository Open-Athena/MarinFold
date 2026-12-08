"""Run the actual worker locally on archived documents with synthetic packaging.

This fixture tests cache validation, MMseqs filtering, database subsetting,
refill, exhaustive checking and contact decoding together. Its tiny corpus is
only an infrastructure check and must not be reported as the scientific result.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core import FIELDS, identity
from worker import AA, execute


def test_worker_end_to_end(tmp_path: Path) -> None:
    inputs = Path(__file__).parent / "scratch/inputs"
    binary = Path.home() / ".cache/marinfold/mmseqs/mmseqs/bin/mmseqs"
    if not inputs.exists() or not binary.exists():
        pytest.skip("Needs the published input bundle and pinned MMseqs binary")
    archived = [json.loads(line) for line in (inputs / "original_documents.jsonl").read_text().splitlines()]
    by_arm = {arm:[r for r in archived if r["arm"] == arm][:40] for arm in sorted({r["arm"] for r in archived})}
    refs = tmp_path / "inputs"
    refs.mkdir()
    (refs / "protected.fasta").write_bytes((inputs / "protected.fasta").read_bytes())
    (refs / "queries.fasta").write_bytes((inputs / "queries.fasta").read_bytes())
    residue_names = {letter: name for name, letter in AA.items()}
    records, originals = [], {}
    for arm, documents in by_arm.items():
        rows, sequences = [], []
        for index, doc in enumerate(documents):
            sequence = doc["sequence"]
            text = " ".join(f"<p{i}> <{residue_names[aa]}>" for i, aa in enumerate(sequence))
            text += " <begin_statements> " + " ".join(f"<contact> <p{i}> <p{j}>" for i, j in doc["contacts"])
            rows.append(dict(entry_id=doc["entry_id"], document=text, seq_len=len(sequence), n_term_index=0,
                             contacts_emitted=len(doc["contacts"]), split="train"))
            key = f"{arm}|00000|{index}"
            originals[key] = doc
            sequences.append(f">{key}\n{sequence}\n")
        source = tmp_path / (arm + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows), source, row_group_size=8)
        fasta = tmp_path / (arm + ".fasta")
        fasta.write_text("".join(sequences))
        record = dict(arm=arm, shard=0, uri=str(source), cache_uri=str(fasta.with_suffix("")),
                      documents=len(documents), residues=sum(len(r["sequence"]) for r in documents),
                      source_fingerprint=dict(size=source.stat().st_size, ETag=None), fasta_bytes=fasta.stat().st_size)
        fasta.with_suffix(".json").write_text(json.dumps(record))
        records.append(record)
    args = argparse.Namespace(work=tmp_path / "work", inputs=refs, mmseqs=binary, output=str(tmp_path / "outputs"),
                              threads=2, workers=2, memory="4G", max_seqs=1000000, smoke=True)
    (tmp_path / "outputs").mkdir()
    execute(args, records)
    run = json.loads((tmp_path / "outputs/run.json").read_text())
    assert run["corpus_documents"] == sum(len(rows) for rows in by_arm.values())
    assert run["final_excluded"] > 0 and run["refinements"][-1]["violations"] == 0
    neighbors = pd.read_csv(tmp_path / "outputs/neighbors.csv")
    assert len(neighbors) > 0
    iteration = run["refinements"][-1]["iteration"]
    candidates = pd.read_csv(tmp_path / "work" / f"refill-{iteration}.tsv", sep="\t", names=FIELDS)
    candidates = candidates[candidates.qseq != candidates.tseq]
    expected_counts = candidates.groupby("query").size().clip(upper=10)
    pd.testing.assert_series_equal(neighbors.groupby("query").size(), expected_counts)
    assert run["refinements"][-1]["all_pair_alignments"] == neighbors.target.nunique() * run["reference_sequences"]
    assert all(not identity(row)["exact_rule"] for row in neighbors.to_dict("records"))
    for doc in map(json.loads, (tmp_path / "outputs/documents.jsonl").read_text().splitlines()):
        prior = originals[doc["target"]]
        assert doc["sequence"] == prior["sequence"] and doc["contacts"] == prior["contacts"]
