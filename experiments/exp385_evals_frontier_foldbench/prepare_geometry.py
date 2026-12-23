"""Prepare pinned geometric truth and MarinFold scores for the eight pilot proteins."""

import argparse
import gzip
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from huggingface_hub import HfFileSystem

from protocol import REPO, ROOT, read_json, write_json

PREFIX = "buckets/open-athena/MarinFold/data/exp311-helico-exp277-contact-count-sweep/inputs"
DEST = ROOT / "artifacts/references/geometry"


def geometric_truth(path: Path, sequence: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract observed CA and native CB atoms in verified full-sequence label indices.

    Match entity sequence exactly before using label_seq_id; never infer numbering
    from atom order or author residue IDs. Prefer highest-occupancy alternate atoms,
    with file order as the deterministic tie break. Missing CBs remain missing;
    only glycine substitutes CA. No virtual side chains are reconstructed.
    """
    with gzip.open(path, "rt") as stream:
        data = MMCIF2Dict(stream)
    sequences = [s.replace("\n", "").replace(" ", "") for s in data["_entity_poly.pdbx_seq_one_letter_code_can"]]
    entity_ids = data["_entity_poly.entity_id"]
    entities = [entity for entity, seq in zip(entity_ids, sequences, strict=True) if seq == sequence]
    if len(entities) != 1:
        raise ValueError(f"{path.name}: no unique exact full entity sequence match")
    atom_entities = data["_atom_site.label_entity_id"]
    chains = {chain for chain, entity in zip(data["_atom_site.label_asym_id"], atom_entities, strict=True)
              if entity == entities[0]}
    if len(chains) != 1:
        raise ValueError(f"{path.name}: ambiguous polymer chain {chains}")
    atoms = {}
    fields = ["label_entity_id", "label_seq_id", "label_atom_id", "pdbx_PDB_model_num",
              "occupancy", "Cartn_x", "Cartn_y", "Cartn_z", "label_comp_id"]
    rows = zip(*(data[f"_atom_site.{f}"] for f in fields), strict=True)
    for entity, pos, atom, model, occupancy, x, y, z, comp in rows:
        if entity != entities[0] or model != "1" or pos in {".", "?"} or atom not in {"CA", "CB"}:
            continue
        i = int(pos) - 1
        if not 0 <= i < len(sequence):
            raise ValueError(f"{path.name}: label_seq_id outside verified sequence")
        if (sequence[i] == "G") != (comp == "GLY"):
            raise ValueError(f"{path.name}: glycine identity mismatch at {i + 1}")
        occ = float(occupancy)
        if occ <= 0:
            continue
        key = (i, atom)
        if key not in atoms or occ > atoms[key][0]:
            atoms[key] = (occ, [float(x), float(y), float(z)])
    ca, cb = np.full((len(sequence), 3), np.nan), np.full((len(sequence), 3), np.nan)
    for i, aa in enumerate(sequence):
        if (i, "CA") in atoms:
            ca[i] = atoms[i, "CA"][1]
        atom = "CA" if aa == "G" else "CB"
        if (i, atom) in atoms:
            cb[i] = atoms[i, atom][1]
    return ca, cb


def main() -> None:
    """Fetch permitted targets only, checking exp311's published SHA-256 pins."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["cb8", "cb8_round2"], default="cb8")
    args = parser.parse_args()
    protocol = read_json(ROOT / f"data/{args.stage}_protocol.json")
    targets = [t for t in read_json(ROOT / "data/targets.json") if t["stem"] in protocol["target_stems"]]
    suffix = "" if args.stage == "cb8" else "_cb8_round2"
    upstream = REPO / "experiments/exp311_evals_helico_exp277_contact_count_sweep/data"
    manifest = read_json(upstream / "input_manifest.json")
    fs = HfFileSystem(token=False)
    DEST.mkdir(parents=True, exist_ok=True)
    jobs = [(f"gt/{t['stem']}.cif.gz", DEST / f"{t['stem']}.cif.gz") for t in targets]
    jobs += [(f"scores/foldbench_monomer__{t['stem']}.npz", DEST / f"foldbench_monomer__{t['stem']}.npz")
             for t in targets]

    def fetch(job: tuple[str, Path]) -> dict:
        relative, dest = job
        if not dest.exists():
            dest.write_bytes(fs.read_bytes(f"{PREFIX}/{relative}"))
        checksum = hashlib.sha256(dest.read_bytes()).hexdigest()
        if checksum != manifest["files_sha256"][dest.name]:
            raise ValueError(f"Reference checksum mismatch: {dest.name}")
        return {"file": str(dest.relative_to(ROOT)), "uri": f"hf://{PREFIX}/{relative}", "sha256": checksum}

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(fetch, jobs))
    coverage = []
    for target in targets:
        stem = target["stem"]
        ca, cb = geometric_truth(DEST / f"{stem}.cif.gz", target["input_seq"])
        np.savez_compressed(DEST / f"{stem}_geometry.npz", ca=ca, cb=cb)
        coverage.append({"stem": stem, "L": target["L"], "n_ca": int(np.isfinite(ca).all(axis=1).sum()),
                         "n_cb_or_gly_ca": int(np.isfinite(cb).all(axis=1).sum()), "eval_set": target["eval_set"]})
    pd.DataFrame(coverage).to_csv(ROOT / f"data/geometry_coverage{suffix}.csv", index=False)
    write_json(ROOT / f"data/geometry_manifest{suffix}.json", {"files": files, "coverage": coverage,
               "input_manifest_sha256": hashlib.sha256((upstream / "input_manifest.json").read_bytes()).hexdigest(),
               "definition": "CB distance <=8 A; CA for glycine; only observed atoms; separation >=6",
               "mapping": "exact entity sequence match followed by label_seq_id - 1", "held_out_scored": 0})
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__ == "__main__":
    main()
