# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Write the `<plot>.png.meta.json` sidecar that build_summary.py reads for each plot.

The analysis modules save their figures through `exp375.plots._save` and do not call
`save_plot_with_meta`. This script holds the caption and the generating command of each figure
in one place and writes the sidecars. Run it again after you add or rename a figure. It stops
with an error when a figure has no entry here, or an entry has no figure.

Usage (from the experiment dir): uv run python scripts/write_plot_meta.py
"""
import json
import re
from pathlib import Path

PLOTS = Path(__file__).resolve().parents[1] / "plots"
PER_TEMPERATURE = re.compile(r"T\d+\.\d\d")  # exp375.config.Paths.tag

# analysis folder -> (generating command, arguments)
COMMANDS = {
    "repro375": ("python -m exp375.repro375", ["--split", "pilot30", "--temperatures", "0.7", "1.0", "1.3", "--n", "256"]),
    "calibration_ci": ("python -m exp375.calib_ci", ["--split", "pilot30", "--temperatures", "0.7", "1.0", "1.3", "--n", "256", "--extra", "1.0:512"]),
    "brier_diag": ("python -m exp375.brier_diag", []),
    "mdvar": ("python -m exp375.mdvar", ["--split", "pilot30"]),
    "steps": ("python -m exp375.steps", ["--split", "pilot30"]),
    "stepcalib": ("python -m exp375.stepcalib", ["--split", "pilot30", "--B", "1000"]),
}
CHECKS = {"fp32_vs_bf16": ["fp32"]}  # every other figure in plots/checks comes from `checks samplecount`

TARGET = {"exp": "the experimental structure", "md": "the MD contact frequency"}
WEIGHT = {"pooled": "all pairs pooled", "per_protein": "each protein weighted equally"}


def calibration_captions() -> dict[str, str]:
    out = {}
    for t, target in TARGET.items():
        for w, weight in WEIGHT.items():
            setting = f"against {target}, {weight}. 30 proteins, 256 rollouts"
            out[f"repro375/calibration_{t}_{w}"] = (
                f"Reproduction of the #375 calibration figure at T=0.7, 1 and 1.3 {setting}. 95% protein-bootstrap CI.")
            out[f"calibration_ci/calibration_two_level_{t}_{w}"] = (
                f"Calibration at T=0.7, 1 and 1.3 {setting}. 95% two-level bootstrap CI: proteins, then rollouts.")
            out[f"calibration_ci/ci_sources_{t}_{w}"] = (
                f"Width of the calibration CI by source of noise (proteins only, rollouts only, both) {setting}.")
            out[f"calibration_ci/smooth_isotonic_{t}_{w}"] = (
                f"Supplementary check without bins: isotonic regression of the outcome on the MarinFold frequency {setting}.")
    out["repro375/calibration_md_pooled_nozero"] = out["repro375/calibration_md_pooled"] + " Pairs that no rollout contains are left out."
    return out


CAPTIONS = {
    **calibration_captions(),
    "brier_diag/af2_variants": "Brier score against MD frames for variants of the AlphaFold2 forecaster and for the experimental structure. 25 proteins with an AFDB model.",
    "brier_diag/forest_subset_means": "Mean Brier score against MD frames of MarinFold, the experimental structure and climatology for each named subset of the 30 proteins. 95% protein-bootstrap CI.",
    "brier_diag/scatter_marinfold_vs_exp": "Brier score against MD frames per protein: MarinFold (T=1, 512 rollouts) against the experimental structure.",
    "brier_diag/universe_sensitivity": "Brier scores as the set of scored residue pairs changes: MD-frequency thresholds and other pair universes.",
    "checks/calibration_by_n_exp_pooled": "Calibration at T=1 against the experimental structure for nested subsets of 64 to 1000 rollouts. 10 proteins.",
    "checks/calibration_by_n_md_pooled": "Calibration at T=1 against the MD contact frequency for nested subsets of 64 to 1000 rollouts. 10 proteins.",
    "checks/convergence_metrics": "Brier score and the other headline metrics against the number of rollouts, with protein-bootstrap CIs.",
    "checks/convergence_pair_rmse": "Deviation of the per-pair contact frequency at n rollouts from the frequency at the largest n.",
    "checks/fp32_vs_bf16": "Calibration with float32 weights against bfloat16 weights. 3 proteins, 256 rollouts each, same seeds.",
    "mdvar/f_histograms": "Distribution of the MD contact frequency f over the residue pairs that are in contact in at least one frame.",
    "mdvar/jaccard_heatmaps": "Jaccard overlap between every two MD frames of each protein. 600 frames: 3 replicate runs of 200 frames.",
    "mdvar/lag_and_exp": "Left: mean Jaccard overlap of two MD frames against their time lag within a replicate run, one line per protein. Right: overlap of the experimental contact map with MD frames against the overlap between MD frames.",
    "mdvar/p_vs_f_variable_pairs": "MarinFold rollout frequency p against MD frequency f for the pairs that vary in MD (0.1 <= f < 0.9).",
    "mdvar/rollout_vs_md_jaccard": "One point per protein. Left: Jaccard overlap between rollouts against the overlap between MD frames. Middle: contacts per rollout against contacts per MD frame. Right: rollout overlap against the ATLAS average RMSF.",
    "steps/precision_vs_position": "Precision against the experimental structure, mean MD frequency and rollout frequency of a contact, by the position of the contact in the rollout (tenths). T=1, 256 rollouts for each of 30 proteins.",
    "steps/prefix_jaccard": "Jaccard overlap between the first k contacts of two rollouts of the same protein, against k.",
    "steps/prefix_prediction": "Spearman correlation within a protein between a feature of the first m% of a rollout and the final accuracy of the rollout.",
    "steps/token_curves": "Mean entropy and log-probability of the sampled token against the position in the rollout, by token type.",
    "stepcalib/reliability": "Calibration of one rollout step: the implied probability that the pair written next is a real contact, against the observed fraction. By third of the rollout and for both residue-order factors. 1.25 million written contacts.",
    "stepcalib/reliability_by_prefix_precision": "Calibration of one rollout step, grouped by the share of the earlier contacts in the same rollout that are correct. 95% two-level bootstrap CI.",
}


def write_sidecars() -> int:
    # plots/T<temperature>/ holds the figures of `python -m exp375.analyze`. Git ignores them, and they get no sidecar.
    pngs = {str(p.relative_to(PLOTS).with_suffix("")): p for p in PLOTS.glob("*/*.png")
            if not PER_TEMPERATURE.fullmatch(p.parent.name)}
    missing, stale = sorted(set(pngs) - set(CAPTIONS)), sorted(set(CAPTIONS) - set(pngs))
    if missing or stale:
        raise SystemExit(f"figures with no caption: {missing}; captions with no figure: {stale}")
    for key, png in pngs.items():
        folder, name = key.split("/")
        script, args = COMMANDS.get(folder, ("python -m exp375.checks", CHECKS.get(name, ["samplecount"])))
        meta = {"script": script, "args": args, "caption": CAPTIONS[key]}
        png.with_suffix(".png.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return len(pngs)


if __name__ == "__main__":
    print(f"wrote {write_sidecars()} sidecars under {PLOTS}")
