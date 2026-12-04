"""Recompute native ConFind labels and audit mmCIF sequence mapping and Cβ targets."""

import argparse
import difflib
import gzip
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from pyconfind import analyze

from prepare import AA

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / "scratch/audit"


def archived_alignment(observed: str, reference: str) -> list[int | None]:
    """Reproduce the archived difflib mapping for a direct label comparison."""
    mapping = [None] * len(observed)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=observed, b=reference, autojunk=False).get_opcodes():
        if tag in ("equal", "replace"):
            for offset in range(min(i2 - i1, j2 - j1)):
                mapping[i1 + offset] = j1 + offset
    return mapping


def idealized_cb(n: np.ndarray, ca: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Use the exact backbone-extension geometry in ESM's official notebook."""
    # Equivalent to extend(C, N, CA, 1.522, 1.927, -2.143).
    bc = n - ca
    bc /= np.linalg.norm(bc, axis=-1, keepdims=True)
    normal = np.cross(n - c, bc)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return ca + 1.522 * (np.cos(1.927) * bc + np.sin(1.927) * np.cos(-2.143) * np.cross(normal, bc)
                         - np.sin(1.927) * np.sin(-2.143) * normal)


def true_pairs(contacts: list, mapping: list) -> set[tuple[int, int]]:
    """Threshold native rotamer contact degrees in a specified sequence mapping."""
    pairs = set()
    for i, j, degree in contacts:
        a, b = mapping[i], mapping[j]
        if a is not None and b is not None and degree > 0.001 and abs(a - b) >= 6:
            pairs.add(tuple(sorted((a, b))))
    return pairs


def audit_one(record: dict) -> tuple[dict, list, dict]:
    """Independently label the deposited chain and compare its sequence indices."""
    started = time.monotonic()
    stem, sequence = record["stem"], record["sequence"]
    path = AUDIT / "source_gt" / f"{stem}.cif.gz"
    structure = gemmi.read_structure(str(path))
    structure.setup_entities()
    while len(structure) > 1:
        del structure[1]
    candidates = {c.name: len(c.get_polymer()) for c in structure[0] if len(c.get_polymer())}
    chosen_chain = record["gt_chain"] if record["gt_chain"] in candidates else max(candidates, key=candidates.get)
    for name in [c.name for c in structure[0]]:
        if name != chosen_chain:
            structure[0].remove_chain(name)
    structure.remove_ligands_and_waters()
    result = analyze(structure, native_only=True, contact_distance=3.0, dcut=25.0,
                     clash_distance=2.0, assembly=None)
    residues = {(chain.name, r.seqid.num, r.seqid.icode.strip()): r for chain in structure[0] for r in chain}
    positions = [p.position for p in result.positions]
    observed = "".join(AA.get(p.resname, "X") for p in positions)
    old = archived_alignment(observed, sequence)
    if sorted(i for i in old if i is not None) != sorted(map(int, record["mapping"])):
        raise ValueError(f"{stem}: cannot reproduce the archived resolved-position universe")
    length = len(sequence)
    new, differences = [], []
    xyz = {name: np.full((length, 3), np.nan) for name in ("N", "CA", "C", "CB")}
    for k, p in enumerate(positions):
        residue = residues[p.chain, p.resnum, p.icode]
        if residue.label_seq is None:
            raise ValueError(f"{stem}: no authoritative label_seq for {p}")
        index = residue.label_seq - 1
        if not 0 <= index < length or AA.get(p.resname, "X") != sequence[index]:
            raise ValueError(f"{stem}: label_seq sequence mismatch at {index}, {p.resname}")
        new.append(index)
        if old[k] != index:
            differences.append({"stem": stem, "resolved_index": k, "author_number": p.resnum,
                                "insertion_code": p.icode, "resname": p.resname,
                                "archived_index": old[k], "label_seq_index": index})
        # pyconfind's position parser chooses blank/A altlocs. Mirror that atom
        # selection for distance geometry, but get sequence indices from mmCIF.
        for atom in residue:
            if atom.altloc in ("\x00", "A") and atom.name in xyz:
                xyz[atom.name][index] = (atom.pos.x, atom.pos.y, atom.pos.z)
        if p.resname == "GLY":
            xyz["CB"][index] = xyz["CA"][index]
    if len(new) != len(set(new)):
        raise ValueError(f"{stem}: duplicate deposited sequence index")
    contacts = [[int(c.pos_i), int(c.pos_j), float(c.degree)] for c in result.report.contacts]
    remapped_old = true_pairs(contacts, old)
    archived = {(int(i), int(j)) for i, j, d in record["truth"] if d > 0.001 and j - i >= 6}
    corrected = true_pairs(contacts, new)
    cb = idealized_cb(xyz["N"], xyz["CA"], xyz["C"])
    output = AUDIT / "ground_truth" / f"{stem}.npz"
    np.savez_compressed(output, idealized_cb=cb, observed_cb=xyz["CB"], resolved=np.asarray(new),
                        confind=np.asarray(sorted(corrected), dtype=np.int32).reshape(-1, 2))
    row = {"stem": stem, "chain": chosen_chain, "length": length, "resolved_positions": len(positions),
           "mapping_differences": len(differences), "recomputed_label_disagreements": len(remapped_old ^ archived),
           "mapping_label_disagreements": len(corrected ^ remapped_old),
           "missing_backbone_positions": int(np.isnan(cb[new]).any(axis=1).sum()),
           "missing_observed_cb_positions": int(np.isnan(xyz["CB"][new]).any(axis=1).sum()),
           "structure_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
           "elapsed_seconds": time.monotonic() - started}
    raw = {"stem": stem, "observed_sequence": observed, "archived_mapping": old,
           "label_seq_mapping": new, "contacts": contacts}
    return row, differences, raw


def main() -> None:
    """Recompute every benchmark ground-truth contact map without model inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cif-cache", type=Path, default=Path("/data/exp245/cif"))
    args = parser.parse_args()
    (AUDIT / "ground_truth").mkdir(exist_ok=True)
    records = json.loads((ROOT / "scratch/inputs/eval.json").read_text())
    # Use the original contact-evaluation CIFs. Helico's copies have been
    # cleaned (e.g. alternative conformers), which changes two native maps.
    (AUDIT / "source_gt").mkdir(exist_ok=True)
    for record in records:
        path = AUDIT / "source_gt" / f"{record['stem']}.cif.gz"
        if not path.exists():
            source = args.cif_cache / f"{record['stem'][:4]}-assembly1.cif"
            path.write_bytes(gzip.compress(source.read_bytes(), mtime=0))
    rows, differences = [], []
    with (AUDIT / "recomputed_native_contacts.jsonl").open("w") as out, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (row, diff, raw) in enumerate(pool.map(audit_one, records)):
            rows.append(row)
            differences.extend(diff)
            out.write(json.dumps(raw) + "\n")
            if (index + 1) % 25 == 0:
                print(f"Recomputed deposited ground truth: {index + 1}/{len(records)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "data/audit_ground_truth.csv", index=False)
    pd.DataFrame(differences).to_csv(ROOT / "data/audit_residue_mapping.csv", index=False)
    print(frame.select_dtypes("number").sum().to_string(), flush=True)


if __name__ == "__main__":
    main()
