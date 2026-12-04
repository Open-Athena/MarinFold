"""Summarize paired contact/structure accuracy and render a standalone Figure 5."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_summary import save_plot_with_meta

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LABELS = {
    "af3": "AlphaFold3 + MSA", "af2": "AlphaFold2 + MSA", "boltz2": "Boltz-2 + MSA",
    "protenix_msa": "Protenix v2 + MSA", "esmfold2": "ESMFold2", "esmfold": "ESMFold",
    "marinfold_helico_L2": "MarinFold → Helico", "esm2_released": "ESM-2 released head → Helico",
    "esm2_confind": "ESM-2 ConFind head → Helico", "protenix_ss": "Protenix v2, no MSA",
    "no_contacts": "Helico, no contacts",
}
COLORS = {"esm2_released":"#378b9d", "esm2_confind":"#db7840", "marinfold_helico_L2":"#7a4878"}


def bootstrap(values: np.ndarray) -> tuple[float, float, float]:
    """Return the protein mean and a fixed-seed 10,000-resample 95% interval."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite metric values")
    rng = np.random.default_rng(387)
    draws = values[rng.integers(len(values), size=(10000,len(values)))].mean(axis=1)
    low,high = np.quantile(draws,[.025,.975])
    return float(values.mean()),float(low),float(high)


def confidence_select(samples: pd.DataFrame) -> pd.DataFrame:
    """Choose one sample per protein/arm using confidence, never native accuracy."""
    return samples.sort_values(["stem","arm","ranking_score","sample_idx"],
        ascending=[True,True,False,True]).groupby(["stem","arm"],sort=False).head(1)


def subsets(targets: pd.DataFrame) -> dict[str, set[str]]:
    """Reuse frozen natural, eval-set, viral, and Neff<10 cohort definitions."""
    summary = pd.read_csv(DATA / "figure5_baseline_summary.csv")
    low = summary[(summary.figure=="05_folding_neff") & (summary.method=="marinfold_helico_L2") & (summary.tier=="<10")]
    assert len(low)==1
    low_stems = set(low.iloc[0].stems.split("|"))
    assert len(low_stems)==14
    result = {"all":set(targets.stem), "Neff<10":low_stems}
    for name in ("eval-val","eval-test"):
        result[name] = set(targets.loc[targets.eval_set==name,"stem"])
    result["viral"] = set(targets.loc[targets.is_viral==1,"stem"])
    result["nonviral"] = set(targets.loc[targets.is_viral==0,"stem"])
    result["raw_MSA<10"] = set(targets.loc[targets.msa_depth<10,"stem"])
    return result


def summarize(frame: pd.DataFrame, cohorts: dict[str,set[str]]) -> pd.DataFrame:
    """Aggregate per-protein metrics without letting sample counts affect weights."""
    rows = []
    for cohort,stems in cohorts.items():
        for (method,metric),group in frame[frame.stem.isin(stems)].groupby(["method","metric"]):
            if set(group.stem)!=stems or group.stem.duplicated().any():
                raise ValueError(f"Incomplete paired cohort: {cohort}/{method}/{metric}")
            mean,low,high = bootstrap(group.sort_values("stem").value.to_numpy())
            rows.append({"cohort": cohort, "method": method, "metric": metric, "n": len(group), "mean": mean, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def paired_deltas(frame: pd.DataFrame, cohorts: dict[str,set[str]]) -> pd.DataFrame:
    """Bootstrap differences within proteins, preserving model pairing."""
    rows=[]
    for cohort,stems in cohorts.items():
        for metric,group in frame[frame.stem.isin(stems)].groupby("metric"):
            wide=group.pivot(index="stem", columns="method",values="value").sort_index()
            for arm,reference in [("esm2_confind","esm2_released"),
                                  ("esm2_released","marinfold_helico_L2"),
                                  ("esm2_confind","marinfold_helico_L2"),
                                  ("esm2_released","no_contacts"), ("esm2_confind","no_contacts")]:
                if arm not in wide or reference not in wide:
                    continue
                mean,low,high=bootstrap((wide[arm]-wide[reference]).to_numpy())
                rows.append({"cohort": cohort,"metric": metric,"arm": arm,"reference": reference,"n": len(wide),"delta": mean,"ci_low": low,"ci_high": high})
    return pd.DataFrame(rows)


def plot_comparison(summary: pd.DataFrame, cohort: str, filename: str) -> None:
    """Add two new ESM rows to the nine methods in the original Figure 5."""
    rows=summary[(summary.cohort==cohort)&(summary.metric=="gdt_ts")&summary.method.isin(LABELS)].copy()
    rows=rows.sort_values("mean",ascending=True).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(10,7.2),layout="constrained")
    fig.patch.set_facecolor("#faf8f5")
    ax.set_facecolor("#faf8f5")
    for index,row in enumerate(rows.itertuples()):
        color=COLORS.get(row.method,"#777573")
        ax.errorbar(row.mean,index,xerr=[[row.mean-row.ci_low],[row.ci_high-row.mean]],fmt="o",color=color,
                    capsize=3,markersize=8 if row.method in COLORS else 6,elinewidth=2)
        ax.text(.99,index,f"{row.mean:.3f}",ha="right",va="center",fontsize=11,color=color)
    ax.set_yticks(range(len(rows)),[LABELS[m] for m in rows.method],fontsize=11)
    ax.set_xlim(0,1)
    ax.set_xlabel("GDT-TS  (higher is better)",fontsize=12)
    ax.grid(axis="x",alpha=.18)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    n=int(rows.n.iloc[0])
    title="305 natural FoldBench monomers" if cohort=="all" else f"Low-depth natural monomers: Neff <10 (n={n})"
    ax.set_title(f"{title}\nESM contact heads with the same Helico reconstruction",loc="left",fontsize=15,pad=18)
    fig.supxlabel("Contact-conditioned arms: exactly floor(L/2) contacts · 95% protein-bootstrap intervals",fontsize=9)
    for extension in ("png","pdf","svg"):
        path = save_plot_with_meta(fig,ROOT/"plots"/f"{filename}.{extension}",dpi=200,
            caption=f"{title}. New ESM arms use Figure 5's Helico checkpoint, six recycles, seed42, and confidence selection among three samples; all other methods reuse archived predictions.")
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def main() -> None:
    """Validate completeness before computing any final benchmark summary."""
    targets=pd.read_csv(DATA/"targets.csv")
    cohorts=subsets(targets)
    samples=pd.read_csv(DATA/"helico_samples.csv")
    expected={(s,a,k) for s in targets.stem for a in ("esm2_released","esm2_confind") for k in range(3)}
    actual=set(samples[["stem","arm","sample_idx"]].itertuples(index=False,name=None))
    if actual!=expected or len(samples)!=1830:
        raise ValueError("Expected exactly 1830 unique structures")
    metrics=[m for m in ("gdt_ts","lddt","tm_score","rmsd") if m in samples]
    if not np.isfinite(samples[[*metrics,"ranking_score"]].to_numpy()).all():
        raise ValueError("Nonfinite structure scores")
    requested=targets.set_index("stem").L_exp245//2
    if not np.array_equal(samples.n_contacts.to_numpy(),samples.stem.map(requested).to_numpy()):
        raise ValueError("Incorrect L/2 contact budget")
    selected=confidence_select(samples)
    selected.to_csv(DATA/"helico_selected.csv",index=False)
    new=selected.melt(id_vars=["stem","arm"],value_vars=metrics,var_name="metric",value_name="value").rename(columns={"arm":"method"})
    baseline=pd.read_csv(DATA/"figure5_baseline_per_protein.csv")
    baseline=baseline[baseline.method.isin(LABELS)][["stem","method","metric","value"]]
    contacts=pd.read_csv(DATA/"contact_precision.csv").rename(columns={"arm":"method","precision":"value"})
    contacts["metric"]="precision_at_L2"
    frame=pd.concat([baseline,new,contacts[["stem","method","metric","value"]]],ignore_index=True)
    frame.to_csv(DATA/"per_protein.csv",index=False)
    summary=summarize(frame,cohorts)
    summary.to_csv(DATA/"summary.csv",index=False)
    paired_deltas(frame,cohorts).to_csv(DATA/"paired_deltas.csv",index=False)
    # Verify all nine Figure 5 means directly from their original per-protein rows.
    source=pd.read_csv(DATA/"figure5_baseline_summary.csv")
    source=source[(source.figure=="05_folding_neff")&(source.tier=="All depths")&source.method.isin(LABELS)]
    got=summary[(summary.cohort=="all")&(summary.metric=="gdt_ts")].set_index("method")
    for row in source.itertuples():
        if abs(row.mean-got.loc[row.method,"mean"])>1e-10:
            raise ValueError(f"Figure 5 baseline changed: {row.method}")
    plot_comparison(summary,"all","figure5_esm_contact_heads")
    plot_comparison(summary,"Neff<10","figure5_esm_low_neff")
    timing=pd.concat([pd.read_csv(DATA/"contact_timings.csv"),pd.read_csv(DATA/"helico_timings.csv")],ignore_index=True)
    timing.to_csv(DATA/"timings.csv",index=False)
    (DATA/"analysis_protocol.json").write_text(json.dumps({"n_targets": 305,"n_structures": 1830,
        "selection": "Highest Helico ranking_score; tie break by sample index",
        "intervals": "10000 paired protein bootstrap draws, seed387","cohort_sizes": {k:len(v) for k,v in cohorts.items()},
        "strict_confind_threshold": 0.001,"head_selected_on": "64 independent PDB proteins; no FoldBench selection"},indent=2)+"\n")
    print(summary[(summary.cohort=="all")&summary.method.isin(["esm2_released","esm2_confind","marinfold_helico_L2"])].to_string(index=False))


if __name__ == "__main__":
    main()
