"""Freeze Figure 5 inputs and an independent PDB contact-head training set."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import pandas as pd
import pyarrow.parquet as pq
from pyconfind import analyze

ROOT = Path(__file__).resolve().parent
AA = dict(zip(
    ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"],
    "ARNDCQEGHILKMFPSTWYV",
))
AA.update({"HSD": "H", "HSE": "H", "HSC": "H", "HSP": "H", "HIP": "H",
           "MSE": "M", "CSO": "C", "SEC": "C", "SEP": "S", "TPO": "T", "PTR": "Y"})


def digest(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compatible(a: str, b: str) -> bool:
    """Compare sequence strings with modified residues represented by X."""
    return len(a) == len(b) and all(x == y or "X" in (x, y) for x, y in zip(a, b))


def greedy_map(mine: str, expected: str) -> list[int] | None:
    """Map a subsequence with exact amino acids or X wildcards."""
    mapped, pos = [], 0
    for aa in expected:
        while pos < len(mine) and not compatible(mine[pos], aa):
            pos += 1
        if pos == len(mine):
            return None
        mapped.append(pos)
        pos += 1
    return mapped


def residue_map(mine: str, prompt: str, resolved: list[int]) -> dict[int, int]:
    """Reproduce exp14's bidirectionally verified prompt-to-Helico map."""
    if compatible(mine, prompt):
        return {i: i for i in resolved}
    expected = "".join(prompt[i] for i in resolved)
    if compatible(mine, expected):
        return dict(zip(resolved, range(len(resolved))))
    forward = greedy_map(mine, expected)
    reverse = greedy_map(mine[::-1], expected[::-1])
    if forward is None or reverse is None or forward != [len(mine) - 1 - i for i in reverse[::-1]]:
        raise ValueError("Ambiguous sequence mapping")
    return dict(zip(resolved, forward))


def label_structure(row: dict) -> dict:
    """Recompute strict native-amino-acid ConFind labels on an isolated chain."""
    structure = gemmi.read_structure(row["source_path"])
    if len(structure) > 1:
        del structure[1:]
    structure.setup_entities()
    structure.remove_alternative_conformations()
    structure.remove_hydrogens()
    structure.remove_ligands_and_waters()
    for name in [chain.name for chain in structure[0]]:
        if name != row["chain"]:
            structure[0].remove_chain(name)
    structure.setup_entities()
    result = analyze(structure, native_only=True, contact_distance=3.0,
                     dcut=25.0, clash_distance=2.0, assembly=None)
    sequence = "".join(AA.get(p.position.resname, "X") for p in result.positions)
    if sequence != row["sequence"]:
        raise ValueError(f"{row['stem']}: recomputed sequence differs from curated document")
    pairs = [[int(c.pos_i), int(c.pos_j), float(c.degree)] for c in result.report.contacts
             if c.degree > 0.001 and c.pos_j - c.pos_i >= 6]
    if not pairs:
        raise ValueError(f"{row['stem']}: no positive contacts")
    output = ROOT / "scratch/train_structures" / f"{row['stem']}.cif"
    output.parent.mkdir(parents=True, exist_ok=True)
    structure.make_mmcif_document().write_file(str(output))
    return {**row, "contacts": pairs, "structure_sha256": digest(output)}


def prepare_eval(source: Path, blog_data: Path) -> None:
    """Copy immutable inputs, with the full ESM sequence and Helico residue map."""
    destination = ROOT / "scratch/inputs"
    (destination / "gt").mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(source / "data/oracle_l2_targets.csv")
    cohort = json.loads((blog_data / "cohort-305.json").read_text())
    assert len(targets) == 305 and set(targets.stem) == set(cohort["stems"])
    assert not targets.designed.any() and not targets.stem.duplicated().any()
    upstream = source / "scratch/contacts/inputs"
    sequences = pd.read_parquet(upstream / "eval_targets_foldbench_monomers.parquet").set_index("stem")
    truth = {r["stem"]: r for r in map(json.loads, (upstream / "gt_universe_scored.jsonl").read_text().splitlines())}
    old_mapping = json.loads((source / "scratch/helico/folding/token_map.json").read_text())
    pins, records = {}, []
    for row in targets.sort_values("stem").to_dict("records"):
        stem = row["stem"]
        sequence = sequences.loc[stem, "input_seq"]
        assert len(sequence) == row["L_exp245"]
        mapping = residue_map(row["input_seq"], sequence, truth[stem]["resolved"])
        if stem in old_mapping:
            assert all(old_mapping[stem][str(i)] == j for i, j in mapping.items())
        src = source / "scratch/helico/marinfold_l2/gt" / f"{stem}.cif.gz"
        shutil.copyfile(src, destination / "gt" / src.name)
        pins[stem] = digest(src)
        records.append({**row, "sequence": sequence, "mapping": mapping, "truth": truth[stem]["contacts"]})
    (destination / "eval.json").write_text(json.dumps(records) + "\n")
    targets.to_csv(ROOT / "data/targets.csv", index=False)
    (ROOT / "data/figure5_baseline_summary.csv").write_text((blog_data / "neff_summary.csv").read_text())
    figure = pd.read_csv(source / "data/figure_rows.csv")
    figure[(figure.figure == "05_folding") & figure.stem.isin(cohort["stems"])].to_csv(
        ROOT / "data/figure5_baseline_per_protein.csv", index=False)
    (ROOT / "data/input_provenance.json").write_text(json.dumps({
        "cohort": cohort, "source": str(source), "gt_sha256": pins,
        "sources_sha256": {str(p): digest(p) for p in [
            source / "data/oracle_l2_targets.csv", upstream / "gt_universe_scored.jsonl",
            upstream / "eval_targets_foldbench_monomers.parquet", blog_data / "neff_summary.csv",
            source / "data/figure_rows.csv"]},
    }, indent=2) + "\n")
    sequences[["input_seq"]].to_csv(ROOT / "scratch/all_foldbench_sequences.csv")
    print("Frozen all 305 Figure 5 proteins and original full input sequences", flush=True)


def prepare_train(corpus: Path, mmseqs: str) -> None:
    """Select 256 training and 64 validation proteins without FoldBench homologs."""
    destination = ROOT / "scratch/inputs"
    columns = ["entry_id", "document", "seq_len", "pdb_id", "chain_ids", "cluster_ids",
               "release_date", "resolution", "method", "n_term_index"]
    data = pd.concat([pq.read_table(p, columns=columns).to_pandas()
                      for p in sorted((corpus / "docs/deduped_monomers").glob("*.parquet"))])
    data = data[(data.seq_len >= 80) & (data.seq_len <= 512) & (data.resolution <= 3.0)
                & (data.method == "X-RAY DIFFRACTION")].copy()
    data["selection_hash"] = data.entry_id.map(lambda x: hashlib.sha256(("387:" + x).encode()).hexdigest())
    data = data.sort_values("selection_hash")
    benchmark = pd.read_csv(ROOT / "scratch/all_foldbench_sequences.csv")
    pdb_ids = set(benchmark.stem.str[:4].str.lower())
    excluded_clusters = set()
    for idx, line in enumerate((corpus / "metadata/clusters-by-entity-40.txt").read_text().splitlines()):
        if any(member[:4].lower() in pdb_ids for member in line.split()):
            excluded_clusters.add(idx)
    metadata = pq.read_table(corpus / "metadata/entries.parquet", columns=["pdb_id", "path"]).to_pandas().set_index("pdb_id")
    candidates, seen_clusters = [], set()
    for row in data.to_dict("records"):
        cluster = int(row["cluster_ids"][0])
        if cluster in excluded_clusters or cluster in seen_clusters or row["pdb_id"] in pdb_ids:
            continue
        seen_clusters.add(cluster)
        residues = re.findall(r"<p(\d+)> <([A-Z]{3})>", row["document"].split("<end_sequence>")[0])
        lookup = {(int(i) - row["n_term_index"]) % 2000: AA.get(aa, "X") for i, aa in residues}
        if set(lookup) != set(range(row["seq_len"])):
            raise ValueError(f"Cannot reconstruct {row['entry_id']}")
        sequence = "".join(lookup[i] for i in range(row["seq_len"]))
        if "X" in sequence:
            continue
        candidates.append({"stem": row["entry_id"], "sequence": sequence, "cluster_id": cluster,
            "chain": row["chain_ids"][0], "source_path": metadata.loc[row["pdb_id"], "path"],
            "release_date": row["release_date"], "resolution": row["resolution"], "selection_hash": row["selection_hash"]})
        if len(candidates) == 640:
            break
    search = ROOT / "scratch/decontamination"
    search.mkdir(parents=True, exist_ok=True)
    for filename, rows, key in [("candidates.fasta", candidates, "sequence"),
                               ("foldbench.fasta", benchmark.to_dict("records"), "input_seq")]:
        (search / filename).write_text("".join(f">{r['stem']}\n{r[key]}\n" for r in rows))
    command = [mmseqs, "easy-search", str(search / "candidates.fasta"), str(search / "foldbench.fasta"),
        str(search / "hits.tsv"), str(search / "tmp"), "--min-seq-id", "0.3", "-c", "0.8",
        "--cov-mode", "0", "-s", "7.5", "-e", "1000", "--max-seqs", "1000", "--threads", "8",
        "--format-output", "query,target,fident,qcov,tcov,evalue", "-v", "1"]
    subprocess.run(command, check=True)
    hits = (search / "hits.tsv").read_text().splitlines()
    excluded = {line.split("\t")[0] for line in hits}
    kept = [r for r in candidates if r["stem"] not in excluded][:320]
    assert len(kept) == 320
    for index, row in enumerate(kept):
        row["split"] = "validation" if index % 5 == 0 else "train"
    print(f"Screened {len(candidates)} candidates: {len(excluded)} MMseqs homologs excluded; computing 320 native ConFind maps", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        labelled = list(pool.map(label_structure, kept))
    (destination / "train.json").write_text(json.dumps(labelled) + "\n")
    pd.DataFrame([{k: v for k, v in r.items() if k != "contacts"} for r in labelled]).to_csv(ROOT / "data/training_manifest.csv", index=False)
    (ROOT / "data/training_protocol.json").write_text(json.dumps({
        "n_train": 256, "n_validation": 64, "source": "exp222 curated PDB deduped monomers",
        "max_release_date": "2021-09-30", "length_range": [80,512], "max_resolution": 3,
        "excluded_foldbench_entries": len(pdb_ids), "excluded_40pct_clusters": len(excluded_clusters),
        "mmseqs_excluded_candidates": sorted(excluded), "mmseqs_command": command,
        "mmseqs_version": subprocess.check_output([mmseqs, "version"], text=True).strip(),
        "contact_definition": "pyconfind 0.6.0 native_only=True, degree strictly >0.001, sequence separation >=6",
        "native_only_semantics": "Rotamer ensembles of the native amino-acid identity; not only the observed sidechain conformation",
        "features": "Frozen ESM2-650M; all 660 symmetrized, APC-corrected attention heads",
        "pair_sampling": "4096 uniform eligible pairs per protein, seed387; no class balancing",
        "head_training": "Standardize using train features; linear logistic head; AdamW lr0.01 weight_decay0.01; 2000 steps batch8192; select lowest independent validation BCE every100 steps",
        "head_seed": 387, "foldbench_used_for_selection": False,
    }, indent=2) + "\n")
    shutil.copyfile(search / "hits.tsv", ROOT / "data/decontamination_hits.tsv")
    print("Prepared 256 training + 64 independent validation proteins", flush=True)


def main() -> None:
    """Prepare benchmark and training artifacts before any model evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--blog-data", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("/data/exp222_pdb_curation"))
    parser.add_argument("--mmseqs", default=str(Path.home() / ".cache/marinfold/mmseqs/mmseqs/bin/mmseqs"))
    args = parser.parse_args()
    (ROOT / "data").mkdir(exist_ok=True)
    prepare_eval(args.source, args.blog_data)
    prepare_train(args.corpus, args.mmseqs)


if __name__ == "__main__":
    main()
