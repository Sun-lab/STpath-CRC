"""ML model comparison (XGBoost / RF / Lasso / MLP) for all five colorectal cell types (Figure 3).

1. Reuses the original hyperparameters to run LOIO comparisons for the three
   cell types omitted from the original MLP/Lasso/Random Forest benchmark.
2. Recreates the Figure 3B performance component for all five cell types.
3. Recreates the Figure 3C foundation-model contribution components for all
   five cell types using the existing XGBoost LOIO results.

Training data and model outputs remain outside the Git repository under
``~/ST/Colorectal_Cancer_HE_patches``. Publication-ready figure components
are written to ``Figures/ml_model_comparison_components`` in this repository.
"""

from __future__ import annotations

import argparse
import importlib.util
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_SCRIPT = (
    REPO_ROOT
    / "Workflow"
    / "StepC_Feature_Extraction_and_Train_Models"
    / "COAD_Other_ML_Models_Prediction.py"
)
DATA_ROOT = Path.home() / "ST" / "Colorectal_Cancer_HE_patches"
FEATURES_DIR = DATA_ROOT / "Training_features"
MODEL_COMPARISON_DIR = DATA_ROOT / "model_comparison"
XGBOOST_DIR = DATA_ROOT / "xgboost_prediction"
OUTPUT_DIR = REPO_ROOT / "Figures" / "ml_model_comparison_components"

CELL_TYPES = [
    "Cancer Cells",
    "Stromal Cells",
    "Normal Epithelial Cells",
    "T Cells",
    "Other Immune Cells",
]
MISSING_CELL_TYPES = [
    "Normal Epithelial Cells",
    "T Cells",
    "Other Immune Cells",
]
DISPLAY_NAMES = {
    "Cancer Cells": "Tumor",
    "Stromal Cells": "Stromal",
    "Normal Epithelial Cells": "Normal epithelial",
    "T Cells": "T",
    "Other Immune Cells": "pan-APC",
}
ML_MODELS = ["MLP", "Lasso", "RandomForest", "XGBoost"]
# Colors match the published Figure 3B component (tab:purple/orange/green/blue).
ML_COLORS = {
    "MLP": "#9467bd",
    "Lasso": "#ff7f0e",
    "RandomForest": "#2ca02c",
    "XGBoost": "#1f77b4",
}
FOUNDATION_MODELS = ["Conch", "Prov-GigaPath", "UNI2-h", "Virchow", "Virchow2"]
FOUNDATION_DIMS = {
    "Conch": 154,
    "Prov-GigaPath": 461,
    "UNI2-h": 461,
    "Virchow": 768,
    "Virchow2": 768,
}


def load_training_module():
    spec = importlib.util.spec_from_file_location("coad_other_ml", WORKFLOW_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {WORKFLOW_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_missing(model: str, cell_type: str, force: bool = False) -> None:
    """Run one original LOIO benchmark using the saved tuned parameters."""
    model_dir = MODEL_COMPARISON_DIR / model
    output_dir = model_dir / f"{cell_type}_Virchow2_individual_level"
    metrics_file = output_dir / "individual_metrics_individual_level.csv"
    if metrics_file.exists() and not force:
        print(f"SKIP existing result: {metrics_file}", flush=True)
        return

    params_file = model_dir / "best_params.pkl"
    with params_file.open("rb") as handle:
        params = pickle.load(handle)

    module = load_training_module()
    print(
        f"RUN model={model!r}, cell_type={cell_type!r}, params={params}",
        flush=True,
    )
    if model == "Lasso":
        module.train_lasso_individual_level(
            str(FEATURES_DIR), cell_type, "Virchow2", str(output_dir), params
        )
    elif model == "MLP":
        module.train_mlp_individual_level(
            str(FEATURES_DIR), cell_type, "Virchow2", str(output_dir), params
        )
    elif model == "RandomForest":
        module.train_rf_individual_level(
            str(FEATURES_DIR), cell_type, "Virchow2", str(output_dir), params
        )
    else:
        raise ValueError(f"Unsupported training model: {model}")


def load_performance_data() -> pd.DataFrame:
    records: list[dict] = []
    for cell_type in CELL_TYPES:
        for model in ML_MODELS:
            if model == "XGBoost":
                path = (
                    XGBOOST_DIR
                    / f"{cell_type}_Virchow2_individual_level_ratio100"
                    / "individual_metrics_individual_level.csv"
                )
            else:
                path = (
                    MODEL_COMPARISON_DIR
                    / model
                    / f"{cell_type}_Virchow2_individual_level"
                    / "individual_metrics_individual_level.csv"
                )
            if not path.exists():
                raise FileNotFoundError(f"Missing benchmark result: {path}")
            frame = pd.read_csv(path)
            frame["ct_range"] = (
                frame["Max_celltype_proportion"] - frame["Min_celltype_proportion"]
            )
            frame = frame[
                (frame["n_test_samples"] >= 200) & (frame["ct_range"] > 0.3)
            ].copy()
            frame["cell_type"] = cell_type
            frame["ml_model"] = model
            records.extend(frame.to_dict("records"))
    return pd.DataFrame(records)


def _style_performance_axes(ax, frame, metric: str, ylabel: str) -> None:
    """Apply the original Figure 3B boxplot styling from Figure3_UMAP_Contri_RegressOut.py."""
    sns.boxplot(
        data=frame,
        x="cell_type",
        y=metric,
        hue="ml_model",
        order=CELL_TYPES,
        hue_order=ML_MODELS,
        palette=ML_COLORS,
        ax=ax,
        showfliers=False,
        linewidth=3,
        legend=False,
    )
    sns.stripplot(
        data=frame,
        x="cell_type",
        y=metric,
        hue="ml_model",
        order=CELL_TYPES,
        hue_order=ML_MODELS,
        palette=ML_COLORS,
        ax=ax,
        size=6,
        alpha=0.7,
        dodge=True,
        jitter=0.3,
        edgecolor="black",
        linewidth=0.5,
        legend=False,
    )
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=22, fontweight="bold")
    ax.tick_params(
        axis="x",
        rotation=0,
        labelsize=16,
        labelcolor="black",
        width=2,
        length=6,
        colors="black",
    )
    ax.tick_params(
        axis="y",
        labelsize=20,
        labelcolor="black",
        width=2,
        length=6,
        colors="black",
    )
    ax.set_xticks(range(len(CELL_TYPES)))
    ax.set_xticklabels(
        [DISPLAY_NAMES[ct] for ct in CELL_TYPES],
        fontweight="bold",
        fontsize=16,
    )
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")
    # Original 3B used [0, 1]; extend slightly for rare cell types with negative r.
    if metric == "Pearson":
        ax.set_ylim(-0.5, 1.0)
    else:
        ax.set_ylim(0, max(1.0, float(frame[metric].max()) * 1.05))
    ax.grid(True, alpha=0.7, linestyle="--", linewidth=2, axis="y")
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_linewidth(5)
        ax.spines[spine].set_color("black")


def plot_performance() -> None:
    """Recreate Figure 3B left for all five cell types in the original style.

    Saves two versions per metric: no legend (for assembly) and legend outside.
    """
    frame = load_performance_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_DIR / "Figure3B_all_cell_types_plot_data.csv", index=False)

    plt.style.use("default")
    for metric, ylabel in [
        ("Pearson", "Pearson Correlation"),
        ("MAE", "Mean Absolute Error (MAE)"),
    ]:
        for with_legend in (False, True):
            fig, ax = plt.subplots(1, 1, figsize=(14, 8))
            _style_performance_axes(ax, frame, metric, ylabel)
            if with_legend:
                handles = [
                    plt.Rectangle(
                        (0, 0),
                        1,
                        1,
                        facecolor=ML_COLORS[m],
                        edgecolor="black",
                        linewidth=1.5,
                    )
                    for m in ML_MODELS
                ]
                legend = ax.legend(
                    handles,
                    ML_MODELS,
                    loc="center left",
                    bbox_to_anchor=(1.02, 0.5),
                    fontsize=16,
                    frameon=True,
                    edgecolor="black",
                )
                for text in legend.get_texts():
                    text.set_fontweight("bold")
            fig.tight_layout()
            suffix = "with_legend" if with_legend else "no_legend"
            stem = OUTPUT_DIR / f"Figure3B_all_cell_types_{metric}_{suffix}"
            fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
            fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"Saved: {stem.with_suffix('.png')}", flush=True)


def contribution_table() -> pd.DataFrame:
    """Calculate original and per-feature-normalized contribution percentages."""
    rows: list[dict] = []
    boundaries: list[tuple[str, int, int]] = []
    start = 0
    for model in ["UNI2-h", "Virchow", "Virchow2", "Prov-GigaPath", "Conch"]:
        end = start + FOUNDATION_DIMS[model]
        boundaries.append((model, start, end))
        start = end

    for cell_type in CELL_TYPES:
        path = (
            XGBOOST_DIR
            / f"{cell_type}_Combined_individual_level_ratio100"
            / "xgboost_results_individual_level.pt"
        )
        result = torch.load(path, map_location="cpu", weights_only=False)
        fold_frames = [
            pd.DataFrame.from_dict(values, orient="index", columns=[f"fold_{i}"])
            for i, values in enumerate(result["feature_importances"])
        ]
        importance = pd.concat(fold_frames, axis=1).fillna(0).mean(axis=1)
        by_model = {model: 0.0 for model in FOUNDATION_MODELS}
        for feature, value in importance.items():
            index = int(str(feature).removeprefix("f"))
            for model, low, high in boundaries:
                if low <= index < high:
                    by_model[model] += float(value)
                    break

        total = sum(by_model.values())
        normalized_raw = {
            model: by_model[model] / FOUNDATION_DIMS[model]
            for model in FOUNDATION_MODELS
        }
        normalized_total = sum(normalized_raw.values())
        for model in FOUNDATION_MODELS:
            rows.append(
                {
                    "cell_type": cell_type,
                    "display_cell_type": DISPLAY_NAMES[cell_type],
                    "foundation_model": model,
                    "original_contribution": 100 * by_model[model] / total,
                    "normalized_contribution": (
                        100 * normalized_raw[model] / normalized_total
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_contributions() -> None:
    """Recreate Figure 3C for all five cell types in the original bar pattern."""
    frame = contribution_table()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT_DIR / "Figure3C_all_cell_types_plot_data.csv", index=False)

    fig, axes = plt.subplots(1, 5, figsize=(18.4, 3.5), sharex=False, sharey=True)
    for ax, cell_type in zip(axes, CELL_TYPES):
        subset = (
            frame[frame["cell_type"] == cell_type]
            .set_index("foundation_model")
            .reindex(FOUNDATION_MODELS)
        )
        y = np.arange(len(FOUNDATION_MODELS))
        height = 0.34
        original = subset["original_contribution"].to_numpy()
        normalized = subset["normalized_contribution"].to_numpy()
        ax.barh(
            y - height / 2,
            original,
            height=height,
            color="#1f77b4",
            edgecolor="black",
            linewidth=0.8,
            label="Original Contribution",
        )
        ax.barh(
            y + height / 2,
            normalized,
            height=height,
            color="#ff7f0e",
            hatch="///",
            edgecolor="black",
            linewidth=0.8,
            label="Normalized Contribution",
        )
        for yi, value in enumerate(original):
            ax.text(value + 0.5, yi - height / 2, f"{value:.1f}%", va="center", fontsize=6.5)
        for yi, value in enumerate(normalized):
            ax.text(value + 0.5, yi + height / 2, f"{value:.1f}%", va="center", fontsize=6.5)
        ax.set_title(DISPLAY_NAMES[cell_type], fontsize=9, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(FOUNDATION_MODELS, fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlim(0, max(original.max(), normalized.max()) * 1.25)
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.35)
        ax.invert_yaxis()
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(1)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.05),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    stem = OUTPUT_DIR / "Figure3C_all_cell_types_contributions"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action", choices=["train", "plot", "plot-contributions"], required=True
    )
    parser.add_argument(
        "--model", choices=["Lasso", "MLP", "RandomForest"], default=None
    )
    parser.add_argument("--cell-type", choices=CELL_TYPES, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action == "train":
        if args.model is None or args.cell_type is None:
            raise SystemExit("--action train requires --model and --cell-type")
        train_missing(args.model, args.cell_type, force=args.force)
    elif args.action == "plot":
        plot_performance()
        plot_contributions()
    else:
        plot_contributions()


if __name__ == "__main__":
    main()
