"""Score Coatl through the exact exp311/exp385 reference mapping and metrics.

Run in the pinned Helico environment, as for score_structure.py.
"""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from helico import bench

from protocol import ROOT, read_json, write_json
from score_structure import (
    BASELINE_DIR,
    HELICO_SHA,
    NonproteinReferenceAtoms,
    geometry_audit,
    reference_ca,
    trace_metrics,
    write_ca_pdb,
)


def main() -> None:
    """Score completed structures and join pre-existing deployable Helico policies."""
    source = Path(bench.__file__).resolve()
    checkout = source.parents[2]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if revision != HELICO_SHA or subprocess.check_output(["git", "diff", "HEAD", "--", str(source)], cwd=checkout):
        raise ValueError("Helico scorer differs from the pinned baseline")
    protocol = read_json(ROOT / "data/coatl_protocol.json")
    targets = {t["stem"]: t for t in read_json(ROOT / "data/targets.json")}
    samples = pd.read_csv(BASELINE_DIR / "per_sample_metrics.csv")
    selections = pd.read_csv(BASELINE_DIR / "per_target_selection.csv")
    ccd = bench.parse_ccd()
    rows, excluded = [], []
    for stem in protocol["target_stems"]:
        directory = ROOT / "artifacts/coatl" / stem / "Recension--Coatl-1"
        t = targets[stem]
        # Audit the full reference cohort independently of prediction availability
        # or accuracy. Exclude incompatible atoms for every compared model.
        try:
            ca = reference_ca(t, samples, ccd)
        except NonproteinReferenceAtoms as exc:
            excluded.append({"stem": stem, "eval_set": t["eval_set"], "reason": str(exc)})
            continue
        if not (directory / "result.json").exists():
            continue
        result = read_json(directory / "result.json")
        if result["status"] == "infrastructure_error":
            raise ValueError(f"Unresolved infrastructure error: {stem}")
        common = {"stem": stem, "eval_set": t["eval_set"], "L": t["L"],
                  "cohort": "pilot" if stem in protocol["pilot_stems"] else "round2",
                  "n_scored_ca": int(np.isfinite(ca).all(axis=1).sum())}
        metrics = {"tm_score": 0.0, "gdt_ts": 0.0, "ca_lddt": 0.0, "ca_rmsd_angstrom": float("nan")}
        if result["status"] == "valid":
            with np.load(directory / "coordinates.npz") as artifact:
                coords = artifact["ca"].astype(np.float32)
            if coords.shape != (t["L"], 3):
                raise ValueError(f"Coordinate shape differs: {stem}")
            metrics = {**trace_metrics(coords, ca), **geometry_audit(coords)}
            write_ca_pdb(directory / "prediction_ca.pdb", t["input_seq"], coords)
        rows.append({**common, "model": "Coatl-1", "status": result["status"], **metrics})
        selected = selections[selections.stem == stem].set_index("metric")
        for policy, label in (("top_l_confidence", "MarinFold+Helico top-L"),
                              ("confidence_top", "MarinFold+Helico confidence sweep")):
            rows.append({**common, "model": label, "status": "frozen_baseline",
                         "tm_score": selected.loc["tm_score", policy], "gdt_ts": selected.loc["gdt_ts", policy],
                         "ca_rmsd_angstrom": selected.loc["rmsd", policy] * np.sqrt(3)})
    pd.DataFrame(rows).to_csv(ROOT / "data/coatl_structure_per_protein.csv", index=False)
    pd.DataFrame(excluded, columns=["stem", "eval_set", "reason"]).to_csv(
        ROOT / "data/coatl_structure_reference_exclusions.csv", index=False)
    write_json(ROOT / "data/coatl_structure_scoring_provenance.json", {
        "helico_sha": revision, "metric_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "coatl_revision": protocol["revision"], "n_completed": len(rows) // 3,
        "reference_incompatible_exclusions": excluded,
        "coatl_protocol_sha256": hashlib.sha256((ROOT / "data/coatl_protocol.json").read_bytes()).hexdigest(),
        "input_note": "Coatl receives full published sequences; frozen Helico uses parsed reference-chain residues",
        "metrics": read_json(ROOT / "data/structure_scoring_provenance.json"),
    })
    print(pd.DataFrame(rows).groupby(["cohort", "eval_set", "model"])[["tm_score", "gdt_ts"]].mean().to_string())


if __name__ == "__main__":
    main()
