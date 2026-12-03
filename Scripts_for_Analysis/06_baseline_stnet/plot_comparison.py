#!/usr/bin/env python3
"""Rebuild Fig 4C boxplot including DeepPT-Style and ST-Net — with/without legend + legend-only."""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = Path("/Users/scui2/ST/Colorectal_Cancer_HE_patches")
GEP = BASE / "Gene_Expression_Prediction"
OUT_DIR = Path("/Users/scui2/Desktop/STpath_COAD/Figures/baseline_stnet/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = Path("/Users/scui2/Desktop/STpath_COAD/Figures/baseline_stnet")
COMP_DIR = Path("/Users/scui2/Desktop/STpath_submission_figures") / "Fig4C_components"
COMP_DIR.mkdir(parents=True, exist_ok=True)

model_files = {
    "ResNet50": GEP / "180genes_ResNet50_regular_correlations.csv",
    "DeepPT-Style": GEP / "180genes_DeepPT_regular_correlations.csv",
    "ST-Net-Style": GEP / "180genes_STNet_regular_correlations.csv",
    "CONCH": GEP / "180genes_CONCH_regular_correlations.csv",
    "Prov-GigaPath": GEP / "180genes_ProvGigPath_regular_correlations.csv",
    "UNI2-h": GEP / "180genes_UNI2h_regular_correlations.csv",
    "Virchow": GEP / "180genes_Virchow_regular_correlations.csv",
    "Virchow2": GEP / "180genes_regular_correlations.csv",
}

color_palette = {
    "ResNet50": "#FEF0DE",
    "DeepPT-Style": "#A6CEE3",
    "ST-Net-Style": "#7FC97F",
    "CONCH": "#C43E96",
    "Prov-GigaPath": "#DEDBEE",
    "UNI2-h": "#06948E",
    "Virchow": "#F3CDCC",
    "Virchow2": "#F0CF7F",
}

cell_type_order = [
    "Tumor Markers",
    "Stromal Markers",
    "Normal Epithelial Markers",
    "T Markers",
    "pan-APC Markers",
    "Highly Variable Genes",
]
model_order = [
    "ResNet50",
    "DeepPT-Style",
    "ST-Net-Style",
    "CONCH",
    "Prov-GigaPath",
    "UNI2-h",
    "Virchow",
    "Virchow2",
]


def gene_group(i: int) -> str:
    if i < 30:
        return "Tumor Markers"
    if i < 60:
        return "Normal Epithelial Markers"
    if i < 90:
        return "T Markers"
    if i < 120:
        return "pan-APC Markers"
    if i < 150:
        return "Stromal Markers"
    return "Highly Variable Genes"


rows = []
for model_name, path in model_files.items():
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, index_col=0)
    genes = df.columns.tolist()[:180]
    if model_name == "Virchow2":
        correlations = df.iloc[:, :180].median(axis=0)
    else:
        correlations = df.iloc[0, :180]
    for i, gene in enumerate(genes):
        rows.append(
            {
                "Model": model_name,
                "Cell_Type": gene_group(i),
                "Gene": gene,
                "Regular_Correlation": float(correlations[gene]),
            }
        )

boxplot_df = pd.DataFrame(rows)
boxplot_df.to_csv(OUT_DIR / "fig4c_boxplot_data_with_STNet.csv", index=False)


def legend_handles():
    return [
        mpatches.Patch(
            facecolor=color_palette[m],
            edgecolor="black",
            linewidth=1.5,
            label=m,
        )
        for m in model_order
    ]


def make_plot(with_legend: bool) -> None:
    plt.figure(figsize=(22, 8))
    sns.boxplot(
        data=boxplot_df,
        x="Cell_Type",
        y="Regular_Correlation",
        hue="Model",
        order=cell_type_order,
        hue_order=model_order,
        palette=color_palette,
        showfliers=False,
        linewidth=3,
        legend=False,
    )
    sns.stripplot(
        data=boxplot_df,
        x="Cell_Type",
        y="Regular_Correlation",
        hue="Model",
        order=cell_type_order,
        hue_order=model_order,
        palette=color_palette,
        size=4.5,
        alpha=0.7,
        dodge=True,
        jitter=0.25,
        edgecolor="black",
        linewidth=0.4,
        legend=False,
    )

    plt.xlabel("")
    plt.ylabel("Pearson Correlation", fontsize=24, fontweight="bold")
    plt.title("Gene Expression Prediction Comparison", fontsize=26, fontweight="bold")
    plt.tick_params(axis="x", rotation=15, labelsize=18, width=2, length=6)
    plt.tick_params(axis="y", labelsize=18, width=2, length=6)
    for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
        label.set_fontweight("bold")
    x_labels = [
        "HVGs" if label.get_text() == "Highly Variable Genes" else label.get_text()
        for label in plt.gca().get_xticklabels()
    ]
    plt.gca().set_xticklabels(x_labels)
    for spine in plt.gca().spines.values():
        spine.set_linewidth(3)
        spine.set_edgecolor("black")
    plt.grid(True, alpha=0.3, linewidth=1)

    if with_legend:
        leg = plt.legend(
            handles=legend_handles(),
            title="",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            fontsize=15,
            frameon=True,
            fancybox=False,
            edgecolor="black",
            framealpha=1.0,
            borderpad=0.6,
            handlelength=1.4,
            handleheight=1.0,
            labelspacing=0.45,
        )
        for text in leg.get_texts():
            text.set_fontweight("bold")
        plt.tight_layout(rect=[0, 0, 0.84, 1])
    else:
        plt.tight_layout()

    suffix = "_with_legend" if with_legend else "_no_legend"
    out_name = f"Fig4C_8Models_with_STNet{suffix}.png"
    paths = [OUT_DIR / out_name, FIG_DIR / out_name, COMP_DIR / out_name]
    for p in paths:
        plt.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved {p}")
    plt.close()


def save_legend_only() -> None:
    fig = plt.figure(figsize=(3.2, 4.2))
    leg = fig.legend(
        handles=legend_handles(),
        loc="center",
        fontsize=14,
        frameon=True,
        fancybox=False,
        edgecolor="black",
        framealpha=1.0,
        borderpad=0.6,
        handlelength=1.4,
        handleheight=1.0,
        labelspacing=0.45,
    )
    for text in leg.get_texts():
        text.set_fontweight("bold")
    for p in [
        OUT_DIR / "Fig4C_legend_only_with_STNet.png",
        FIG_DIR / "Fig4C_legend_only_with_STNet.png",
        COMP_DIR / "Fig4C_legend_only.png",
    ]:
        fig.savefig(p, dpi=600, bbox_inches="tight", facecolor="white")
        print(f"Saved {p}")
    plt.close(fig)


make_plot(with_legend=False)
make_plot(with_legend=True)
save_legend_only()

summary = (
    boxplot_df.groupby(["Model", "Cell_Type"])["Regular_Correlation"]
    .agg(["mean", "std", "median", "count"])
    .round(3)
)
summary.to_csv(OUT_DIR / "fig4c_summary_by_model_celltype.csv")
overall = (
    boxplot_df.groupby("Model")["Regular_Correlation"]
    .agg(["mean", "median"])
    .reindex(model_order)
    .round(4)
)
overall.to_csv(OUT_DIR / "fig4c_overall_by_model.csv")
print(overall)
