"""Reference-angle round-trip diagnostic on the two fully resolved pilot backbones.

This is a scorer-only diagnostic, not a prediction or a representation upper bound.
No reference-derived angles are supplied to Coatl. Run in the Helico environment.
"""

import numpy as np
import pandas as pd
from Bio.PDB.vectors import Vector, calc_angle, calc_dihedral
from helico import bench

from coatl_geometry import CHI_COUNTS, decode_structure
from protocol import ROOT, read_json
from score_structure import trace_metrics


def measured_angle(*points: np.ndarray) -> float:
    """Measure the specified angle or signed dihedral in degrees."""
    fn = calc_angle if len(points) == 3 else calc_dihedral
    return float(np.rad2deg(fn(*(Vector(p) for p in points))))


def main() -> None:
    """Distinguish fixed-bond and angular-quantization effects from prediction errors."""
    targets = {t["stem"]: t for t in read_json(ROOT / "data/targets.json")}
    rows = []
    for stem in ("7t9r_A", "7znz_A"):
        target = targets[stem]
        structure = bench.parse_mmcif(ROOT / f"artifacts/references/geometry/{stem}.cif.gz", max_resolution=float("inf"))
        chain = next(c for c in structure.chains if c.entity_type == "polymer" and c.polymer_type.startswith("polypeptide"))
        backbone = np.full((target["L"], 3, 3), np.nan)
        for residue in chain.residues:
            for atom in residue.atoms:
                if atom.name in {"N", "CA", "C"}:
                    backbone[residue.seq_id-1, ["N", "CA", "C"].index(atom.name)] = atom.coords
        if not np.isfinite(backbone).all():
            raise ValueError(f"Diagnostic target does not have a complete backbone: {stem}")
        n, ca, c = backbone.transpose(1, 0, 2)
        angles = np.full((target["L"], 6), np.nan)
        for i in range(target["L"]):
            angles[i, 4] = measured_angle(n[i], ca[i], c[i])
            if i:
                angles[i, 0] = measured_angle(c[i-1], n[i], ca[i], c[i])
                angles[i, 3] = measured_angle(c[i-1], n[i], ca[i])
            if i+1 < target["L"]:
                angles[i, 1] = measured_angle(n[i], ca[i], c[i], n[i+1])
                angles[i, 2] = measured_angle(ca[i], c[i], n[i+1], ca[i+1])
                angles[i, 5] = measured_angle(ca[i], c[i], n[i+1])
        for mode, values in (("reference_angles_unrounded", angles),
                             ("reference_angles_10_degree_bins", np.rint(angles/10)*10)):
            lines = [",".join([aa, *("-" if np.isnan(v) else str(float(v)) for v in row),
                               *("0" for _ in range(CHI_COUNTS[aa]))])
                     for aa, row in zip(target["input_seq"], values, strict=True)]
            decoded = decode_structure("\n".join(lines), target["input_seq"])
            rows.append({"stem": stem, "L": target["L"], "mode": mode, **trace_metrics(decoded["ca"], ca)})
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "data/coatl_reference_roundtrip.csv", index=False)
    print(table[["stem", "L", "mode", "tm_score", "gdt_ts", "ca_rmsd_angstrom"]].to_string(index=False))


if __name__ == "__main__":
    main()
