"""Screen actual retained sequences globally, then search the surviving corpus.

The expensive FASTA cache and training shards remain in their CoreWeave region.
The global MMseqs prefilter is heuristic; its per-reference candidate counts are
reported explicitly. Every selected replacement also receives an exhaustive
all-reference check. Any discovered violation expands the global exclusion list
before another refill. No source training files are modified.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

import fsspec
import pandas as pd
import pyarrow.parquet as pq

from core import FIELDS, SCREEN_FIELDS, identity, numeric
from prepare import read_fasta

EXPECTED = {"native-afdb": 3963003, "native-esm": 65553178, "mpnn-afdb": 31702680, "mpnn-esm": 130872044}
AA = dict(zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL UNK".split(), "ARNDCQEGHILKMFPSTWYVX", strict=True))
RESIDUE = re.compile(r"<p(\d+)>\s+<([A-Z]{3})>")
CONTACT = re.compile(r"<contact>\s+<p(\d+)>\s+<p(\d+)>")


def filesystem(uri: str) -> tuple:
    """Use Iris-injected storage credentials and virtual-hosted S3 addressing."""
    return fsspec.core.url_to_fs(uri, config_kwargs={"s3": {"addressing_style": "virtual"}})


def put(path: Path, output: str) -> None:
    """Upload one completed artifact to the same-region result prefix."""
    fs, target = filesystem(output.rstrip("/") + "/" + path.name)
    fs.put_file(str(path), target)


def write_json(path: Path, value: dict) -> None:
    """Atomically save progress and final manifests."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def fetch_cache(job: tuple[dict, Path]) -> dict:
    """Verify cache metadata against the pinned source before reusing a shard."""
    row, directory = job
    before = time.perf_counter()
    fs, base = filesystem(row["cache_uri"])
    with fs.open(base + ".json", "rt") as stream:
        cached = json.load(stream)
    assert cached["source_fingerprint"] == row["source_fingerprint"]
    assert cached["documents"] == row["documents"] and cached["residues"] == row["residues"]
    source_fs, source = filesystem(row["uri"])
    info = source_fs.info(source)
    assert {key: info.get(key) for key in ["size", "ETag"]} == row["source_fingerprint"]
    path = directory / f'{row["arm"]}-{row["shard"]:05d}.fasta'
    fs.get_file(base + ".fasta", str(path))
    assert path.stat().st_size == row["fasta_bytes"] == cached["fasta_bytes"]
    return dict(arm=row["arm"], shard=row["shard"], path=str(path), bytes=path.stat().st_size,
                documents=row["documents"], seconds=time.perf_counter() - before,
                cache_etag=fs.info(base + ".fasta").get("ETag"))


def selected_documents(job: tuple[dict, set[int]]) -> list[dict]:
    """Read source row groups containing selected documents and decode contacts."""
    shard, wanted = job
    fs, source = filesystem(shard["uri"])
    output = []
    with fs.open(source, "rb", block_size=8 * 1024**2) as stream:
        parquet = pq.ParquetFile(stream)
        offset = 0
        for group in range(parquet.num_row_groups):
            count = parquet.metadata.row_group(group).num_rows
            selected = sorted(index for index in wanted if offset <= index < offset + count)
            if selected:
                columns = ["entry_id", "document", "seq_len", "n_term_index", "contacts_emitted", "split"]
                table = parquet.read_row_group(group, columns=columns)
                for index in selected:
                    row = table.slice(index - offset, 1).to_pylist()[0]
                    assert row["split"] == "train"
                    sequence = [None] * row["seq_len"]
                    for position, residue in RESIDUE.findall(row["document"].split("<begin_statements>", 1)[0]):
                        i = (int(position) - row["n_term_index"]) % 2000
                        assert i < len(sequence) and sequence[i] is None
                        sequence[i] = AA[residue]
                    assert all(letter is not None for letter in sequence)
                    pairs = {tuple(sorted(((int(a) - row["n_term_index"]) % 2000,
                                           (int(b) - row["n_term_index"]) % 2000)))
                             for a, b in CONTACT.findall(row["document"])}
                    assert len(pairs) == row["contacts_emitted"]
                    assert all(0 <= i < j < len(sequence) for i, j in pairs)
                    output.append(dict(target=f'{shard["arm"]}|{shard["shard"]:05d}|{index}',
                                       entry_id=row["entry_id"], arm=shard["arm"], uri=shard["uri"], row=index,
                                       sequence="".join(sequence), contacts=sorted(pairs),
                                       document_sha256=hashlib.sha256(row["document"].encode()).hexdigest()))
            offset += count
    assert len(output) == len(wanted)
    return output


class Runner:
    """Own command timing and progress without altering imported libraries."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.started = time.perf_counter()
        self.commands = []
        self.metadata = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), hostname=platform.node(),
                             platform=platform.platform(), gpu_name="CPU", gpu_total_memory_gb=0,
                             gpu_compute_capability="", torch_version="not used", runner_tag="iris",
                             mmseqs_version=subprocess.check_output([str(args.mmseqs), "version"], text=True).strip())

    def progress(self, stage: str) -> None:
        path = self.args.work / "progress.json"
        write_json(path, dict(stage=stage, elapsed_seconds=time.perf_counter() - self.started,
                              commands=self.commands, **self.metadata))
        put(path, self.args.output)
        print(stage, flush=True)

    def run(self, name: str, command: list[str]) -> None:
        self.progress("starting " + name)
        before = time.perf_counter()
        log = self.args.work / (name + ".log")
        with log.open("w") as stream:
            result = subprocess.run([str(self.args.mmseqs), *map(str, command)], stdout=stream, stderr=subprocess.STDOUT)
        put(log, self.args.output)
        result.check_returncode()
        self.commands.append(dict(name=name, command=list(map(str, command)), seconds=time.perf_counter() - before))
        self.progress("completed " + name)


def screen_matches(path: Path, reverse: bool = False) -> tuple[set[str], list[dict]]:
    """Reduce alignments using counted identity and exact spans, never fident."""
    excluded, evidence = set(), []
    with path.open() as stream:
        for raw in csv.DictReader(stream, delimiter="\t", fieldnames=SCREEN_FIELDS):
            row = numeric(raw)
            stats = identity(row)
            if not stats["exact_rule"]:
                continue
            target = row["query"] if reverse else row["target"]
            excluded.add(target)
            evidence.append({k: v for k, v in (row | stats | dict(excluded_target=target,
                reference=row["target"] if reverse else row["query"], direction="reverse" if reverse else "forward")).items()
                if k not in ["qaln", "taln"]})
    return excluded, evidence


def retained_keys(database: Path, excluded: set[str], destination: Path) -> dict:
    """Build a global subset using stable document IDs, regardless of query."""
    retained, removed = Counter(), Counter()
    with database.with_suffix(".lookup").open() as stream, destination.open("w") as output:
        for line in stream:
            key, target, _ = line.rstrip().split("\t")
            arm = target.split("|", 1)[0]
            if target in excluded:
                removed[arm] += 1
            else:
                retained[arm] += 1
                output.write(key + "\n")
    assert sum(removed.values()) == len(excluded)
    return dict(retained=dict(retained), removed=dict(removed))


def check_selected(runner: Runner, sequences: dict[str, str], ref: Path, iteration: int) -> tuple[set[str], list[dict], int]:
    """Align every selected sequence to every reference, with no prefilter."""
    args = runner.args
    check = args.work / f"check-{iteration}.tsv"
    if not sequences:
        check.write_text("")
        put(check, args.output)
        return set(), [], 0
    selected_fasta = args.work / f"selected-{iteration}.fasta"
    selected_fasta.write_text("".join(f">{target}\n{seq}\n" for target, seq in sequences.items()))
    selected_db = args.work / f"selected{iteration}DB"
    check_db = args.work / f"check{iteration}DB"
    references = len(read_fasta(args.inputs / "protected.fasta"))
    runner.run(f"selected-db-{iteration}", ["createdb", selected_fasta, selected_db])
    # MMseqs's similarly named --exhaustive-search is a profile-search workflow
    # that still prefilters. Mode 2 is the all-pairs sequence alignment path.
    runner.run(f"exhaustive-check-{iteration}", ["search", selected_db, ref, check_db, args.work / f"checktmp{iteration}",
        "--prefilter-mode", "2", "--max-seqs", references, "-e", "1000", "--min-seq-id", "0.299",
        "-a", "1", "--alignment-mode", "3", "--seq-id-mode", "0", "--threads", args.threads])
    log = (args.work / f"exhaustive-check-{iteration}.log").read_text()
    calculated = sum(map(int, re.findall(r"(\d+) alignments calculated", log)))
    assert calculated == len(sequences) * references, (calculated, len(sequences), references)
    runner.run(f"check-export-{iteration}", ["convertalis", selected_db, ref, check_db, check,
        "--format-output", ",".join(SCREEN_FIELDS), "--threads", args.threads])
    violations, evidence = screen_matches(check, reverse=True)
    put(check, args.output)
    return violations, evidence, calculated


def execute(args: argparse.Namespace, records: list[dict]) -> None:
    """Execute the pipeline against validated shards, also usable by a fixture."""
    args.work.mkdir(parents=True, exist_ok=True)
    runner = Runner(args)
    fasta = args.work / "fasta"
    fasta.mkdir(exist_ok=True)
    runner.progress("fetching same-region sequence cache")
    fetched = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(fetch_cache, [(record, fasta) for record in records]):
            fetched.append(row)
            if len(fetched) % 500 == 0:
                runner.progress(f"cached {len(fetched)}/{len(records)} shards")
    pd.DataFrame(fetched).to_csv(args.work / "cache_inventory.csv", index=False)
    put(args.work / "cache_inventory.csv", args.output)
    train = args.work / "trainDB"
    runner.run("create-training", ["createdb", *[r["path"] for r in fetched], str(train)])
    runner.run("create-reference", ["createdb", str(args.inputs / "protected.fasta"), str(args.work / "refDB")])
    runner.run("create-query", ["createdb", str(args.inputs / "queries.fasta"), str(args.work / "queryDB")])
    ref, pre, screen = [args.work / name for name in ["refDB", "screenPrefDB", "screenDB"]]
    runner.run("global-prefilter", ["prefilter", ref, train, pre, "-s", "7.5", "--max-seqs", args.max_seqs,
                                    "--threads", args.threads, "--split-memory-limit", args.memory])
    counts = args.work / "prefilter_counts.tsv"
    runner.run("prefilter-counts", ["result2stats", ref, train, pre, counts, "--stat", "linecount", "--tsv", "1", "--threads", args.threads])
    count_rows = pd.read_csv(counts, sep="\t", header=None)
    assert len(count_rows) == len(read_fasta(args.inputs / "protected.fasta"))
    maximum = int(count_rows.iloc[:, -1].max())
    assert maximum < args.max_seqs, f"Global prefilter hit the candidate limit: {maximum}; rerun with a higher cap"
    put(counts, args.output)
    runner.run("global-align", ["align", ref, train, pre, screen, "-e", "1000", "--min-seq-id", "0.299",
                               "-a", "1", "--alignment-mode", "3", "--seq-id-mode", "0", "--threads", args.threads])
    global_hits = args.work / "global_hits.tsv"
    runner.run("global-export", ["convertalis", ref, train, screen, global_hits,
                                "--format-output", ",".join(SCREEN_FIELDS), "--threads", args.threads])
    excluded, evidence = screen_matches(global_hits)
    pd.DataFrame(evidence).to_parquet(args.work / "global_exclusion_evidence.parquet", index=False)
    put(args.work / "global_exclusion_evidence.parquet", args.output)
    with global_hits.open("rb") as source, gzip.open(args.work / "global_hits.tsv.gz", "wb", compresslevel=1) as dest:
        shutil.copyfileobj(source, dest)
    put(args.work / "global_hits.tsv.gz", args.output)
    initially_excluded = len(excluded)
    refinements = []
    for iteration in range(6):
        runner.progress(f"building filtered database, iteration {iteration}; excluding {len(excluded):,} documents")
        keys = args.work / f"retained-{iteration}.keys"
        inventory = retained_keys(train, excluded, keys)
        assert sum(inventory["retained"].values()) + sum(inventory["removed"].values()) == sum(r["documents"] for r in records)
        filtered = args.work / f"filtered{iteration}DB"
        runner.run(f"subset-{iteration}", ["createsubdb", keys, train, filtered, "--subdb-mode", "1"])
        hits = args.work / f"refill-{iteration}.tsv"
        result = args.work / f"refill{iteration}DB"
        runner.run(f"refill-search-{iteration}", ["search", args.work / "queryDB", filtered, result, args.work / f"tmp{iteration}",
            "-s", "7.5", "--max-seqs", "300", "-e", "10", "-a", "1", "--alignment-mode", "3",
            "--seq-id-mode", "0", "--threads", args.threads, "--split-memory-limit", args.memory])
        runner.run(f"refill-export-{iteration}", ["convertalis", args.work / "queryDB", filtered, result, hits,
            "--format-output", ",".join(FIELDS), "--threads", args.threads])
        all_hits = pd.read_csv(hits, sep="\t", names=FIELDS)
        assert not all_hits.duplicated(["query", "target"]).any()
        assert not set(all_hits.target) & excluded
        all_hits = all_hits[all_hits.qseq != all_hits.tseq]
        selected = all_hits.sort_values(["query", "bits", "target"], ascending=[True, False, True], kind="stable").groupby("query", sort=False).head(10).copy()
        selected["rank"] = selected.groupby("query").cumcount() + 1
        selected.to_csv(args.work / f"neighbors-{iteration}.csv", index=False)
        sequences = dict(zip(selected.target, selected.tseq, strict=True))
        violations, extra_evidence, calculated = check_selected(runner, sequences, ref, iteration)
        # Composition correction can make opposite search orientations choose
        # different local alignments. Enforce the rule on retrieval alignments
        # too, in addition to the exhaustive training-to-reference comparison.
        for row in selected.to_dict("records"):
            stats = identity(row)
            if stats["exact_rule"]:
                violations.add(row["target"])
                extra_evidence.append({k:v for k,v in (row | stats | dict(excluded_target=row["target"],
                    reference=row["query"], direction="retrieval")).items() if k not in ["qaln", "taln", "qseq", "tseq"]})
        refinements.append(dict(iteration=iteration, selected=len(selected), unique_selected=len(sequences),
                                violations=len(violations), all_pair_alignments=calculated))
        if not violations:
            break
        assert not violations & excluded
        excluded.update(violations)
        pd.DataFrame(extra_evidence).to_csv(args.work / f"additional_exclusions-{iteration}.csv", index=False)
        put(args.work / f"additional_exclusions-{iteration}.csv", args.output)
    else:
        raise RuntimeError("Selected neighbors still violate the rule after six refill passes")
    selected.to_csv(args.work / "neighbors.csv", index=False)
    (args.work / "excluded_targets.txt").write_text("".join(target + "\n" for target in sorted(excluded)))
    wanted = {}
    for target in selected.target.unique():
        arm, shard, row = target.split("|")
        wanted.setdefault((arm, int(shard)), set()).add(int(row))
    lookup = {(r["arm"], r["shard"]): r for r in records}
    runner.progress("recovering actual training contacts for replacement neighbors")
    with ThreadPoolExecutor(max_workers=min(args.workers, 8)) as pool, (args.work / "documents.jsonl").open("w") as stream:
        recovered = 0
        for documents in pool.map(selected_documents, [(lookup[key], rows) for key, rows in wanted.items()]):
            for doc in documents:
                assert set(selected.loc[selected.target == doc["target"], "tseq"]) == {doc["sequence"]}
                stream.write(json.dumps(doc) + "\n")
                recovered += 1
    assert recovered == selected.target.nunique()
    write_json(args.work / "run.json", dict(smoke=args.smoke, corpus_documents=sum(r["documents"] for r in records),
        reference_sequences=len(read_fasta(args.inputs / "protected.fasta")), validation_queries=len(read_fasta(args.inputs / "queries.fasta")),
        prefilter_max_candidates=maximum, prefilter_limit=args.max_seqs, initially_excluded=initially_excluded,
        final_excluded=len(excluded), inventory=inventory, refinements=refinements,
        heuristic_global_search=True, exhaustive_selected_check=True, commands=runner.commands,
        total_seconds=time.perf_counter() - runner.started, **runner.metadata))
    for name in ["neighbors.csv", "documents.jsonl", "excluded_targets.txt", "run.json"]:
        put(args.work / name, args.output)
    runner.progress("DONE")


def main() -> None:
    """Validate production inputs and run the global-filter/refill experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--mmseqs", type=Path, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--memory", default="80G")
    parser.add_argument("--max-seqs", type=int, default=1000000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.inputs / "original_corpus_manifest.json").read_text())
    records = manifest["shards"]
    assert {arm: sum(r["documents"] for r in records if r["arm"] == arm) for arm in EXPECTED} == EXPECTED
    if args.smoke:
        records = [next(row for row in records if row["arm"] == arm) for arm in EXPECTED]
    execute(args, records)


if __name__ == "__main__":
    main()
