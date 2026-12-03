"""Score direct Cα traces using the pinned Helico benchmark implementation.

Run with ``uv run --project /path/to/helico --no-sync python score_structure.py``
using Helico revision b10385d736673c81b10e70d1099962af6f2573c0 (exp311's scorer).
Only scorer/reference access happens here; no information is returned to a model.
"""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import tmtools
from helico import bench

from protocol import MODEL_SPECS, REPO, ROOT, read_json, write_json

HELICO_SHA = "b10385d736673c81b10e70d1099962af6f2573c0"
BASELINE_DIR = REPO / "experiments/exp311_evals_helico_exp277_contact_count_sweep/data"
AA3 = dict(zip("ACDEFGHIKLMNPQRSTVWY", ["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR"], strict=True))


class NonproteinReferenceAtoms(ValueError):
    """The frozen baseline includes nonprotein atoms in its CA-only metrics."""


def geometry_audit(coords: np.ndarray) -> dict:
    """Report geometry flaws without altering or rejecting an otherwise complete trace."""
    adjacent = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    i, j = np.triu_indices(len(coords), k=2)
    distances = np.linalg.norm(coords[i] - coords[j], axis=1)
    return {"adjacent_ca_mean_angstrom": float(adjacent.mean()),
            "adjacent_ca_outside_3_4_to_4_2": int(((adjacent < 3.4) | (adjacent > 4.2)).sum()),
            "nonadjacent_ca_under_2_5": int((distances < 2.5).sum())}


def write_ca_pdb(path: Path, sequence: str, coords: np.ndarray) -> None:
    """Export unchanged numeric predictions as a Cα-only PDB for inspection."""
    lines = []
    for i, (aa, xyz) in enumerate(zip(sequence, coords, strict=True), 1):
        x, y, z = xyz
        lines.append(f"ATOM  {i:5d}  CA  {AA3.get(aa, 'UNK'):3s} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  ")
    path.write_text("\n".join([*lines, "TER", "END", ""]))


def trace_metrics(coords: np.ndarray, reference: np.ndarray) -> dict:
    """Score a fixed-index coordinate prefix, retaining the full reference denominator."""
    full = np.full_like(reference, np.nan, dtype=np.float32)
    full[:len(coords)] = coords
    mask = np.isfinite(reference).all(axis=1)
    covered = mask & np.isfinite(full).all(axis=1)
    gt, pred, gt_common = reference[mask], full[covered], reference[covered]
    coverage = len(pred) / len(gt)
    tm_score = (float(tmtools.tm_align(pred.astype(np.float64), gt.astype(np.float64),
                                      "A" * len(pred), "A" * len(gt)).tm_norm_chain2)
                if len(pred) >= 3 else 0.0)
    # Helico's legacy RMSD averages over xyz components. Convert by sqrt(3)
    # to conventional per-atom RMSD, identically for the saved baseline.
    return {"gdt_ts": bench.compute_gdt_ts(pred, gt_common) * coverage,
            "tm_score": tm_score, "ca_lddt": bench.compute_lddt(full[mask], gt),
            "ca_rmsd_angstrom": (bench.compute_rmsd(pred, gt) * np.sqrt(3) if coverage == 1 else float("nan")),
            "n_predicted_reference_ca": len(pred), "reference_ca_coverage": coverage}


def reference_ca(target: dict, baseline_samples: pd.DataFrame, ccd: dict) -> np.ndarray:
    """Recover the exact frozen Helico reference atom mapping for one full sequence."""
    stem, length = target["stem"], target["L"]
    # Use the exact exp311 parser for structural scoring. Unlike the CB8
    # observed-atom mask it retains zero-occupancy coordinates and alt A;
    # silently changing that policy would make the saved baseline incomparable.
    reference_path = ROOT / f"artifacts/references/geometry/{stem}.cif.gz"
    structure = bench.parse_mmcif(reference_path, max_resolution=float("inf"))
    if structure is None:
        raise ValueError(f"{stem}: could not parse structural reference")
    proteins = [c for c in structure.chains if c.entity_type == "polymer" and c.polymer_type.startswith("polypeptide")]
    if len(proteins) != 1:
        raise ValueError(f"{stem}: ambiguous Helico reference chain")
    chain = proteins[0]
    # Helico's legacy CA selector uses atom names across all included chains.
    # Fail rather than compare a protein-only trace to any accidental ligand CA.
    included = {c["id"] for c in bench.structure_to_chains(structure)}
    if any(a.name in {"CA", "C3'"} for c in structure.chains if c.chain_id in included and c is not chain
           for r in c.residues for a in r.atoms):
        raise NonproteinReferenceAtoms(f"{stem}: baseline CA selector includes nonprotein atoms")
    ca = np.full((length, 3), np.nan, dtype=np.float32)
    tokenized = bench.tokenize_sequences(bench.structure_to_chains(structure), ccd)
    dummy = np.zeros((sum(len(token.atom_names) for token in tokenized.tokens), 3), dtype=np.float32)
    matched = bench.match_atoms(tokenized, dummy, structure)
    expected_atom_counts = set(baseline_samples.loc[baseline_samples.stem == stem, "n_matched_atoms"])
    if expected_atom_counts != {len(matched.gt_coords)}:
        raise ValueError(f"{stem}: token-level atom coverage differs from exp311: {len(matched.gt_coords)}, {expected_atom_counts}")
    zero_occupancy = [r.seq_id - 1 for r in chain.residues for a in r.atoms if a.name == "CA" and a.occupancy <= 0]
    for atom, chain_id, pos, coord in zip(matched.atom_names, matched.chain_ids, matched.res_seq_ids, matched.gt_coords, strict=True):
        if atom != "CA":
            continue
        if chain_id != chain.chain_id:
            raise ValueError(f"{stem}: nonprotein atom in CA selector")
        i = chain.residues[pos].seq_id - 1
        if not 0 <= i < length:
            raise ValueError(f"{stem}: structural reference outside verified sequence")
        ca[i] = coord
    mask = np.isfinite(ca).all(axis=1)
    gt = ca[mask].astype(np.float32)
    baseline_lengths = set(baseline_samples.loc[baseline_samples.stem == stem, "n_residues"])
    if baseline_lengths != {len(chain.residues)}:
        raise ValueError(f"{stem}: parsed residue count differs from Helico reference: {baseline_lengths}")
    write_json(ROOT / f"artifacts/references/geometry/{stem}_helico_ca_mapping.json", {
        "positions_zero_based": np.flatnonzero(mask).tolist(),
        "zero_occupancy_positions_zero_based": zero_occupancy,
        "ca_coordinates": gt.tolist(),
        "verified_matched_atom_count": len(matched.gt_coords),
    })
    return ca


def main() -> None:
    """Score paired served targets and add matched deployable Helico reference policies."""
    source = Path(bench.__file__).resolve()
    checkout = source.parents[2]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if revision != HELICO_SHA or subprocess.check_output(["git", "diff", "HEAD", "--", str(source)], cwd=checkout):
        raise ValueError("Helico metric source differs from exp311's pinned revision")
    selection = pd.read_csv(BASELINE_DIR / "per_target_selection.csv")
    baseline_samples = pd.read_csv(BASELINE_DIR / "per_sample_metrics.csv")
    ccd = bench.parse_ccd()
    rows = []
    for target in read_json(ROOT / "data/targets.json"):
        if target["stage"] != "pilot":
            continue
        stem, length = target["stem"], target["L"]
        dirs = {m: ROOT / "artifacts/structure" / stem / m.replace("/", "--") for m in MODEL_SPECS}
        if not all((d / "result.json").exists() for d in dirs.values()):
            continue
        results = {m: read_json(d / "result.json") for m, d in dirs.items()}
        if not all(r["status"] in {"valid", "invalid_output"} and r.get("error") != "in_band_api_error" for r in results.values()):
            continue
        ca = reference_ca(target, baseline_samples, ccd)
        gt = ca[np.isfinite(ca).all(axis=1)]
        for model, result in results.items():
            common = {"stem": stem, "model": model, "eval_set": target["eval_set"], "L": length,
                      "n_scored_ca": len(gt), "status": result["status"]}
            if result["status"] != "valid":
                rows.append({**common, "gdt_ts": 0.0, "tm_score": 0.0, "ca_lddt": 0.0,
                             "ca_rmsd_angstrom": float("nan")})
                continue
            coords = np.asarray(read_json(dirs[model] / "prediction.json")["ca_coordinates"], dtype=np.float32)
            write_ca_pdb(dirs[model] / "prediction_ca.pdb", target["input_seq"][:len(coords)], coords)
            rows.append({**common, **trace_metrics(coords, ca), **geometry_audit(coords)})
        for policy, label in (("top_l_confidence", "MarinFold+Helico top-L"),
                              ("confidence_top", "MarinFold+Helico confidence sweep")):
            part = selection[selection.stem == stem].set_index("metric")
            rows.append({"stem": stem, "model": label, "eval_set": target["eval_set"], "L": length,
                         "n_scored_ca": len(gt), "status": "frozen_baseline",
                         "gdt_ts": part.loc["gdt_ts", policy], "tm_score": part.loc["tm_score", policy],
                         "ca_rmsd_angstrom": part.loc["rmsd", policy] * np.sqrt(3)})
    pd.DataFrame(rows).to_csv(ROOT / "data/structure_per_protein.csv", index=False)
    write_json(ROOT / "data/structure_scoring_provenance.json", {
        "helico_sha": revision, "metric_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "baseline_sha256": hashlib.sha256((BASELINE_DIR / "per_target_selection.csv").read_bytes()).hexdigest(),
        "gdt_ts": "exp311: single global Kabsch fit, fractions below 1/2/4/8 A; not iterative maximum-subset GDT",
        "tm_score": "exp311: tmtools structural alignment, normalized to resolved reference length",
        "rmsd": "exp311 coordinate-component RMSD multiplied by sqrt(3) to conventional CA RMSD",
        "ca_lddt": "CA-only diagnostic; not compared to exp311's all-atom lDDT",
        "reference_atoms": "exact Helico parser: first model, alt A, including zero-occupancy coordinates",
        "failure_policy": "invalid outputs zero bounded accuracy; prefix traces keep fixed indices, missing reference residues contribute zero GDT/lDDT and TM normalizes to full reference; no coordinate repair",
        "n_paired_targets": len(rows) // 4,
    })
    print(pd.DataFrame(rows).groupby(["eval_set", "model"])[["gdt_ts", "tm_score"]].mean().to_string())


if __name__ == "__main__":
    main()
