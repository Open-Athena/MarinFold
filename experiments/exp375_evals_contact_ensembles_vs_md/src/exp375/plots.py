# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Figures (matplotlib, PNG + PDF). Plain styling; all quantities come from the summary tables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"all": "#1f4e79", "familiar": "#c0602a", "unfamiliar": "#4a8a4a"}


def _save(fig, outdir, stem):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{stem}.png", dpi=150, bbox_inches="tight")
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def reliability(bins, outdir, stem="A_reliability", aggregation="per_protein", spec="fixed10"):
    """bins: calibration_bins table. Points = (mean p, observed freq) with protein-bootstrap CIs
    (vertical bars); the p=0 bin is drawn as a hollow square. Lower panel: pair counts per bin (log)."""
    d = bins[(bins.aggregation == aggregation) & (bins.spec == spec)]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.2, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], color="0.4", lw=1, ls="--", label="perfect calibration")
    for g, dg in d.groupby("subgroup"):
        dg = dg[dg.n > 0].sort_values("bin")
        c = COL.get(g, None)
        ax.errorbar(dg.mean_p, dg.obs_freq, yerr=[np.clip(dg.obs_freq - dg.obs_lo, 0, None),
                    np.clip(dg.obs_hi - dg.obs_freq, 0, None)], fmt="-o", ms=4, lw=1, capsize=2, color=c, label=g)
        z = dg[dg.bin == 0] if spec == "fixed10" else dg.iloc[0:0]
        ax.plot(z.mean_p, z.obs_freq, "s", mfc="white", ms=7, color=c)
        raw = dg.n_raw if "n_raw" in dg else dg.n
        ng = max(len(set(d.subgroup)), 1); k = sorted(set(d.subgroup)).index(g)
        wd = 0.035 if spec == "fixed10" else 0.8 / max(dg.bin.max(), 1)
        off = wd * (k - (ng - 1) / 2) if spec == "fixed10" else 0
        ax2.bar((dg.lo + dg.hi) / 2 + off,
                raw, width=wd, color=c)
    ax.set_ylabel("observed contact frequency"); ax.set_ylim(-0.02, 1.02); ax.set_xlim(-0.02, 1.02)
    ax.set_title(f"Reliability ({aggregation.replace('_', '-')} weighting, {spec} bins)\n"
                 "hollow square = bin p=0; bars = 95% protein-bootstrap CI", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.set_yscale("log"); ax2.set_ylabel("pairs per bin")
    ax2.set_xlabel("sampled frequency p (bin mean)")
    _save(fig, outdir, stem)


def sharpness(sh, outdir, stem="B_prediction_distribution", scheme="pooled"):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(sh)); w = 0.4
    ax.bar(x - w / 2, sh[f"frac_{scheme}_y0"], w, label="reference non-contact (y=0)", color="#7a8aa0")
    ax.bar(x + w / 2, sh[f"frac_{scheme}_y1"], w, label="reference contact (y=1)", color="#c0602a")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(sh.bin, rotation=90, fontsize=7)
    ax.set_ylabel("fraction of pairs within class"); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Sampled-frequency distribution by reference label ({scheme.replace('_', '-')})", fontsize=9)
    _save(fig, outdir, stem)


def brier_bars(head, outdir, stem="C_brier_bss"):
    """head: headline table with columns aggregation, subgroup, metric, estimate, lo, hi."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, metric, title in ((axes[0], "brier", "Brier score (lower better)"), (axes[1], "bss", "Brier skill score vs per-protein climatology")):
        d = head[(head.metric == metric) & (head.subgroup == "all")]
        labs = list(d.aggregation)
        e = d.estimate.to_numpy()
        ax.bar(range(len(d)), e, yerr=[e - d.lo.to_numpy(), d.hi.to_numpy() - e], capsize=4, color="#1f4e79")
        if metric == "brier":
            cl = head[(head.metric == "brier_clim_protein") & (head.subgroup == "all")].set_index("aggregation").estimate
            ax.scatter(range(len(d)), [cl[a] for a in labs], marker="_", s=900, color="k", label="per-protein climatology")
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(d))); ax.set_xticklabels(labs); ax.set_title(title, fontsize=9)
    fig.suptitle("95% protein-bootstrap CIs", fontsize=9)
    _save(fig, outdir, stem)


def convergence(conv, outdir, stem="D_convergence"):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    d = conv[conv.scheme == "per_protein"].sort_values("n")
    ax = axes[0]; ax.plot(d.n, d.mean_rmse_vs_max, "o-", label="mean RMSE"); ax.plot(d.n, d.max_abs_vs_max, "s--", label="max |dev|")
    ax.set_title("p_ij deviation vs max-N", fontsize=9); ax.legend(frameon=False, fontsize=8)
    ax = axes[1]; ax.plot(d.n, d.brier, "o-", label="plug-in"); ax.plot(d.n, d.brier_unbiased, "s-", label="bias-corrected")
    ax.fill_between(d.n, d.brier_lo, d.brier_hi, alpha=0.2); ax.set_title("Brier (per-protein mean)", fontsize=9); ax.legend(frameon=False, fontsize=8)
    ax = axes[2]; ax.plot(d.n, d.bss, "o-"); ax.plot(d.n, d.bss_unbiased, "s-"); ax.fill_between(d.n, d.bss_lo, d.bss_hi, alpha=0.2); ax.set_title("BSS", fontsize=9)
    ax = axes[3]; ax.plot(d.n, d.rel_fixed10, "o-", label="REL"); ax.plot(d.n, d.res_fixed10, "s-", label="RES"); ax.set_title("REL / RES (fixed10)", fontsize=9); ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.set_xscale("log", base=2); a.set_xlabel("samples n per protein")
    _save(fig, outdir, stem)
