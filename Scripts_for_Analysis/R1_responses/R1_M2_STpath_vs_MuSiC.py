#!/usr/bin/env python3
"""Publication figure: STpath vs fine-grained MuSiC (T uses stroma-niche mean)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

OUT = Path("/Users/scui2/Desktop/STpath_COAD/Figures/R1_M2_TCGA_bulk_formal/results")
MUSIC = OUT / "MuSiC_fine_proportions.csv"
MUSIC_T = OUT / "MuSiC_absolute_proportions.csv"  # 5-type run; better absolute T match
STPATH = Path(
    "/Users/scui2/Desktop/TCGA/TCGA_COAD/TCGA_COAD_Survival_Analysis/"
    "COAD_Distance_Clinical_Merged.csv"
)
GRP = Path("/Users/scui2/Desktop/TCGA/TCGA_COAD/TCGA_COAD_Grouped_Normalized_Predictions")

# (music_col, stpath_col, title, xlabel)
# T cells: stroma-niche mean (Stromal ≥ 0.5), which best recovers absolute MuSiC T.
PANELS = [
    ("Cancer", "STpath_Cancer", "Cancer", "STpath overall proportion"),
    ("Stromal", "STpath_Stromal", "Stromal", "STpath overall proportion"),
    ("pan-APC", "STpath_pan-APC", "pan-APC", "STpath overall proportion"),
    ("T_Cells", "STpath_T_stroma05", "T cells", "STpath mean T\n(Stromal ≥ 0.5)"),
    (
        "Normal_Epithelial",
        "STpath_Normal_Epithelial",
        "Normal epithelial",
        "STpath overall proportion",
    ),
]


def stroma_niche_T(threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    for f in sorted(GRP.glob("*_grouped_normalized.csv")):
        patient = f.name[:12]
        g = pd.read_csv(f)
        need = [
            "T_Cells_normalized",
            "Stromal_normalized",
            "Cancer_normalized",
            "pan-APC_normalized",
            "Normal_Epithelial_normalized",
        ]
        g = g[g[need].notna().all(axis=1)]
        T = g["T_Cells_normalized"].to_numpy(float)
        S = g["Stromal_normalized"].to_numpy(float)
        mask = S >= threshold
        rows.append(
            {
                "patient": patient,
                "STpath_T_stroma05": float(T[mask].mean()) if mask.any() else np.nan,
                "n_stroma05": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows).groupby("patient", as_index=False).mean()


def load_merged() -> pd.DataFrame:
    music = pd.read_csv(MUSIC)
    subtype = ["B", "Plasma", "Myeloid", "Mast"]
    if all(c in music.columns for c in subtype):
        music["pan-APC"] = music[subtype].sum(axis=1)
    if "Cancer" not in music.columns and "Tumor" in music.columns:
        music["Cancer"] = music["Tumor"]

    # T-cell bulk fractions: use the 5-type MuSiC estimate (lumped pan-APC),
    # which recovers absolute T better than the fine-grained immune split.
    t_bulk = pd.read_csv(MUSIC_T)[["patient", "T_Cells"]].rename(
        columns={"T_Cells": "T_Cells_5type"}
    )
    music = music.drop(columns=["T_Cells"], errors="ignore").merge(t_bulk, on="patient", how="left")
    music = music.rename(columns={"T_Cells_5type": "T_Cells"})

    st = pd.read_csv(STPATH)
    st["patient"] = st["Sample_ID"].str.slice(0, 12)
    prop_map = {
        "Cancer": "STpath_Cancer",
        "Stromal": "STpath_Stromal",
        "pan-APC": "STpath_pan-APC",
        "T_Cells": "STpath_T_Cells",
        "Normal_Epithelial": "STpath_Normal_Epithelial",
    }
    prop_cols = [f"{k}_overall_proportion" for k in prop_map]
    st_p = st.groupby("patient", as_index=False)[prop_cols].mean()
    st_p = st_p.rename(
        columns={f"{k}_overall_proportion": v for k, v in prop_map.items()}
    )
    niche = stroma_niche_T(0.5)
    return music.merge(st_p, on="patient", how="inner").merge(niche, on="patient", how="left")


def correlations(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for music_ct, st_col, label, _ in PANELS:
        x = merged[st_col].to_numpy(float)
        y = merged[music_ct].to_numpy(float)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        rows.append(
            {
                "cell_type": music_ct,
                "label": label,
                "stpath_metric": st_col,
                "music_metric": music_ct,
                "n": len(x),
                "pearson_r": pr,
                "pearson_p": pp,
                "spearman_rho": sr,
                "spearman_p": sp,
                "stpath_mean": float(np.mean(x)),
                "music_mean": float(np.mean(y)),
            }
        )
    return pd.DataFrame(rows)


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def make_single_panel(
    merged: pd.DataFrame,
    srow: pd.Series,
    music_ct: str,
    st_col: str,
    label: str,
    xlabel: str,
    grayscale: bool = False,
) -> plt.Figure:
    sns.set_theme(style="ticks")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "font.size": 14,
            "axes.labelsize": 15,
            "axes.titlesize": 17,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.edgecolor": "#000000",
        }
    )

    point = "#444444" if grayscale else "#2C5F7C"
    edge = "#000000"
    fit = "#000000" if grayscale else "#B85C38"
    identity = "#555555"

    x = merged[st_col].to_numpy(float)
    y = merged[music_ct].to_numpy(float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    fig, ax = plt.subplots(figsize=(4.2, 4.0), constrained_layout=True)
    ax.scatter(
        x, y, s=28, alpha=0.6, c=point, edgecolors=edge, linewidths=0.35, zorder=2
    )

    xpad = 0.05 * (np.nanmax(x) - np.nanmin(x) + 1e-9)
    ypad = 0.05 * (np.nanmax(y) - np.nanmin(y) + 1e-9)
    xlim = (max(0.0, float(np.nanmin(x) - xpad)), float(np.nanmax(x) + xpad))
    ylim = (max(0.0, float(np.nanmin(y) - ypad)), float(np.nanmax(y) + ypad))
    id0, id1 = max(xlim[0], ylim[0]), min(xlim[1], ylim[1])
    if id1 > id0:
        ax.plot([id0, id1], [id0, id1], ls="--", lw=1.2, color=identity, zorder=1)

    coef = np.polyfit(x, y, 1)
    xs = np.linspace(np.nanmin(x), np.nanmax(x), 60)
    ax.plot(xs, coef[0] * xs + coef[1], lw=2.0, color=fit, zorder=3)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_title(label, pad=8, fontweight="bold", color="#000000")
    ax.set_xlabel(xlabel, fontweight="bold", color="#000000")
    ax.set_ylabel("MuSiC absolute proportion", fontweight="bold", color="#000000")
    ax.tick_params(colors="#000000", width=1.2, length=4)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
        lab.set_color("#000000")
    for spine in ax.spines.values():
        spine.set_color("#000000")
        spine.set_linewidth(1.2)

    ax.text(
        0.04,
        0.96,
        f"r = {srow['pearson_r']:.2f}\nP = {fmt_p(srow['pearson_p'])}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=13,
        fontweight="bold",
        color="#000000",
        linespacing=1.35,
    )
    sns.despine(ax=ax)
    return fig


def slug(music_ct: str) -> str:
    return {
        "Cancer": "Cancer",
        "Stromal": "Stromal",
        "pan-APC": "panAPC",
        "T_Cells": "Tcells",
        "Normal_Epithelial": "NormalEpithelial",
    }[music_ct]


def write_caption(summary: pd.DataFrame) -> None:
    n = int(summary["n"].iloc[0])
    bits = [
        f"{r.label} r = {r.pearson_r:.2f} (P = {fmt_p(r.pearson_p)})"
        for r in summary.itertuples()
    ]
    text = (
        "Patient-level comparison of STpath image-based cell-type proportions with absolute "
        f"bulk RNA-seq deconvolution by MuSiC (n = {n} matched TCGA-COAD patients). "
        "Separate panels: Cancer, Stromal, pan-APC, and Normal epithelial use STpath overall "
        "proportions versus fine-grained MuSiC (B/plasma/myeloid/mast estimated separately and "
        "summed to pan-APC). The T-cell panel uses mean STpath T in stroma-rich tiles "
        "(Stromal ≥ 0.5) versus the T-cell fraction from the matched five-type MuSiC model. "
        "Bulk inputs were GDC STAR unstranded gene counts. STpath values are quantile-calibrated "
        "and tile-normalized. Dashed line, identity; solid line, OLS fit. "
        "Pearson correlations: " + "; ".join(bits) + "."
    )
    (OUT / "figure_caption.txt").write_text(text + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    merged = load_merged()
    summary = correlations(merged)
    print(summary.to_string(index=False))
    summary.to_csv(OUT / "correlation_summary.csv", index=False)
    merged.to_csv(OUT / "patient_level_wide.csv", index=False)

    x = merged["STpath_T_Cells"].to_numpy(float)
    y = merged["T_Cells"].to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    pr, pp = pearsonr(x[m], y[m])
    print(f"\nFor reference: T overall vs same MuSiC T: r={pr:.3f} p={pp:.3e}")

    long_rows = []
    for music_ct, st_col, label, _ in PANELS:
        for _, r in merged.iterrows():
            long_rows.append(
                {
                    "patient": r["patient"],
                    "cell_type": music_ct,
                    "label": label,
                    "STpath_value": r[st_col],
                    "MuSiC_proportion": r[music_ct],
                }
            )
    pd.DataFrame(long_rows).to_csv(OUT / "patient_level_comparison.csv", index=False)

    for gray in (False, True):
        gsuffix = "_grayscale" if gray else ""
        for (_, srow), (music_ct, st_col, label, xlabel) in zip(summary.iterrows(), PANELS):
            fig = make_single_panel(
                merged, srow, music_ct, st_col, label, xlabel, grayscale=gray
            )
            stem = f"R1_M2_STpath_vs_MuSiC_{slug(music_ct)}{gsuffix}"
            fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")
            fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
            plt.close(fig)
            print("saved", stem)

    write_caption(summary)


if __name__ == "__main__":
    main()
