"""Show every original pilot Coatl trace over its experimental reference."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from build_summary import save_plot_with_meta
from protocol import ROOT, read_json


def main() -> None:
    """Render all eight structures with a single global Kabsch fit per panel."""
    targets = [t for t in read_json(ROOT / "data/targets.json") if t["stage"] == "pilot"]
    metrics = pd.read_csv(ROOT / "data/coatl_structure_per_protein.csv")
    metrics = metrics[metrics.model == "Coatl-1"].set_index("stem")
    fig = plt.figure(figsize=(16, 8))
    for index, t in enumerate(targets):
        stem = t["stem"]
        mapping = read_json(ROOT / f"artifacts/references/geometry/{stem}_helico_ca_mapping.json")
        positions, reference = np.asarray(mapping["positions_zero_based"]), np.asarray(mapping["ca_coordinates"])
        directory = ROOT / "artifacts/coatl" / stem / "Recension--Coatl-1"
        result = read_json(directory / "result.json")
        axis = fig.add_subplot(2, 4, index+1, projection="3d")
        axis.set_proj_type("ortho")
        gt = np.full((t["L"], 3), np.nan)
        gt[positions] = reference
        axis.plot(*gt.T, color="#92989c", linewidth=1.2)
        points = reference
        if result["status"] == "valid":
            with np.load(directory / "coordinates.npz") as prediction:
                coords = prediction["ca"]
            pred_common = coords[positions]
            rotation = Rotation.align_vectors(reference-reference.mean(axis=0), pred_common-pred_common.mean(axis=0))[0]
            aligned = rotation.apply(coords-pred_common.mean(axis=0)) + reference.mean(axis=0)
            trace = np.full((t["L"], 3), np.nan)
            trace[positions] = aligned[positions]
            axis.plot(*trace.T, color="#52894c", linewidth=1.1)
            points = np.concatenate([reference, aligned[positions]])
        center = points.mean(axis=0)
        radius = max(float(np.abs(points-center).max()), 1)
        axis.set_xlim(center[0]-radius, center[0]+radius)
        axis.set_ylim(center[1]-radius, center[1]+radius)
        axis.set_zlim(center[2]-radius, center[2]+radius)
        axis.set_box_aspect((1, 1, 1))
        axis.set_axis_off()
        row = metrics.loc[stem]
        axis.set_title(f"{stem} · {t['L']} aa\nTM={row.tm_score:.3f}; GDT={row.gdt_ts:.3f}", fontsize=10)
    fig.suptitle("Coatl-1 native structure predictions: all eight pilot targets\nGreen: Coatl; gray: experimental reference; one global Kabsch fit", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .93))
    save_plot_with_meta(fig, ROOT / "plots/coatl_structure_traces.png",
                        caption="Every pilot Coatl prediction, reconstructed from native angles without relaxation or truth-based correction. "
                        "Equal xyz scales per panel; only scored reference positions shown. Display uses Kabsch; TM-align may select a different alignment.")
    plt.close(fig)


if __name__ == "__main__":
    main()
