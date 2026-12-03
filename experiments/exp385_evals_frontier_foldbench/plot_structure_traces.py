"""Show every pilot Cα prediction overlaid on its experimental reference."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation

from build_summary import save_plot_with_meta
from protocol import MODEL_SPECS, ROOT, read_json


def main() -> None:
    """Render all eight targets for both models without selecting favorable examples."""
    targets = [t for t in read_json(ROOT / "data/targets.json") if t["stage"] == "pilot"]
    metrics = pd.read_csv(ROOT / "data/structure_per_protein.csv").set_index(["stem", "model"])
    fig = plt.figure(figsize=(16, 16))
    for ti, target in enumerate(targets):
        stem = target["stem"]
        mapping = read_json(ROOT / f"artifacts/references/geometry/{stem}_helico_ca_mapping.json")
        positions = np.asarray(mapping["positions_zero_based"])
        reference = np.asarray(mapping["ca_coordinates"])
        for mi, model in enumerate(MODEL_SPECS):
            axis = fig.add_subplot(4, 4, 2 * ti + mi + 1, projection="3d")
            axis.set_proj_type("ortho")
            directory = ROOT / "artifacts/structure" / stem / model.replace("/", "--")
            result = read_json(directory / "result.json")
            points = reference
            gt = np.full((target["L"], 3), np.nan)
            gt[positions] = reference
            axis.plot(*gt.T, color="#92989c", linewidth=1.2, alpha=.7)
            if result["status"] == "valid":
                coords = np.asarray(read_json(directory / "prediction.json")["ca_coordinates"])
                keep = positions < len(coords)
                pred_common, ref_common = coords[positions[keep]], reference[keep]
                rotation = Rotation.align_vectors(ref_common - ref_common.mean(axis=0), pred_common - pred_common.mean(axis=0))[0]
                aligned = rotation.apply(coords - pred_common.mean(axis=0)) + ref_common.mean(axis=0)
                trace = np.full((target["L"], 3), np.nan)
                trace[positions[keep]] = aligned[positions[keep]]
                axis.plot(*trace.T, color="#1674a8" if mi == 0 else "#d08024", linewidth=1.1)
                points = np.concatenate([reference, aligned[positions[keep]]])
            center = points.mean(axis=0)
            radius = max(float(np.abs(points - center).max()), 1)
            axis.set_xlim(center[0] - radius, center[0] + radius)
            axis.set_ylim(center[1] - radius, center[1] + radius)
            axis.set_zlim(center[2] - radius, center[2] + radius)
            axis.set_box_aspect((1, 1, 1))
            axis.set_axis_off()
            row = metrics.loc[stem, model]
            name = "GPT" if mi == 0 else "Claude"
            suffix = f"TM={row.tm_score:.3f}; GDT={row.gdt_ts:.3f}" if result["status"] == "valid" else "No prediction: token limit"
            axis.set_title(f"{stem} • {name} • {target['L']} aa\n{suffix}", fontsize=10)
    fig.suptitle("Direct tool-free Cα predictions: every original pilot target\nExperimental reference in gray; one global Kabsch fit; equal x/y/z scales per panel", fontsize=15)
    fig.legend(handles=[Line2D([0], [0], color=c, label=label) for c, label in
                        [("#92989c", "Experimental reference"), ("#1674a8", "GPT-6.2 Astra"), ("#d08024", "Claude Fable 5.2")]],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .03, 1, .95))
    save_plot_with_meta(fig, ROOT / "plots/structure_traces.png",
                        caption="All eight pilot targets and both models, with experimental reference coordinates. No favorable-example selection or geometry repair. Display uses a single Kabsch fit; TM-score can use a different structural alignment. Only scored reference positions are shown; missing positions break the lines.")
    plt.close(fig)


if __name__ == "__main__":
    main()
