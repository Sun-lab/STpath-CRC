#!/usr/bin/env python3
"""
Quantify cohort mixing in Figure 3A with integration LISI (iLISI).

The analysis mirrors Figure 3A:
  * cancer-cell training tiles
  * six image encoders
  * all embedding features versus the top 10 XGBoost features
  * UMAP(n_neighbors=15, min_dist=0.1, random_state=42)

To prevent the largest cohort or patients with many tiles from dominating,
the evaluation set contains the same number of patients per cohort and the
same number of tiles per patient. Uncertainty is estimated by a paired,
cohort-stratified patient-block bootstrap.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import umap
from matplotlib.lines import Line2D
from sklearn.neighbors import NearestNeighbors


PROJECT_ROOT = Path("/Users/scui2/Desktop/STpath_COAD")
DATA_ROOT = Path("/Users/scui2/ST/Colorectal_Cancer_HE_patches")
FEATURE_DIR = DATA_ROOT / "Training_features"
XGBOOST_DIR = DATA_ROOT / "xgboost_prediction"
OUTPUT_DIR = PROJECT_ROOT / "Figures" / "R1_M5_LISI"

CELL_TYPE = "Cancer Cells"
COHORT_ORDER = ["Fred Hutch", "HEST-1K", "HTAN"]
MODEL_CONFIG = {
    "ResNet50": {"feature_name": "ResNet50", "result_name": "Resnet50"},
    "Conch": {"feature_name": "Conch", "result_name": "Conch"},
    "Prov-GigaPath": {
        "feature_name": "ProvGigapath",
        "result_name": "ProvGigapath",
    },
    "UNI2-h": {"feature_name": "UNI2h", "result_name": "UNI2h"},
    "Virchow": {"feature_name": "Virchow", "result_name": "Virchow"},
    "Virchow2": {"feature_name": "Virchow2", "result_name": "Virchow2"},
}

N_PATIENTS_PER_COHORT = 6
N_TILES_PER_PATIENT = 90
SAMPLING_SEED = 42
UMAP_SEED = 42
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
LISI_PERPLEXITY = 30
LISI_NEIGHBORS = 90
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260917

ALL_COLOR = "#0072B2"
TOP10_COLOR = "#D55E00"
COHORT_MARKERS = {"Fred Hutch": "o", "HEST-1K": "s", "HTAN": "^"}


def cohort_from_sample_id(sample_id: str) -> str:
    """Map the known sample naming conventions to the three Figure 3 cohorts."""
    sample_id = str(sample_id)
    if sample_id.startswith(("SH-", "SU-")):
        return "HTAN"
    if sample_id.startswith(("TENX", "ZEN")):
        return "HEST-1K"
    return "Fred Hutch"


def load_feature_data(feature_name: str) -> dict:
    path = (
        FEATURE_DIR
        / f"{CELL_TYPE}_training_precomputed_features_{feature_name}.pt"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    return torch.load(path, weights_only=False, map_location="cpu")


def validate_inputs() -> tuple[dict, pd.DataFrame]:
    """Check that all model files share the same observations and labels."""
    reference = None
    reference_data = None
    profile_rows = []

    for display_name, config in MODEL_CONFIG.items():
        data = load_feature_data(config["feature_name"])
        embeddings = np.asarray(data["embeddings"])
        sample_ids = np.asarray(data["sample_ids"], dtype=str)
        patient_ids = np.asarray(data["individual_ids"], dtype=str)
        proportions = np.asarray(data["celltype_proportions"], dtype=float)

        signature = (sample_ids.tolist(), patient_ids.tolist())
        if reference is None:
            reference = signature
            reference_data = data
        elif signature != reference:
            raise ValueError(
                f"Observation order differs for {display_name}; "
                "the same sampling indices cannot be reused."
            )

        profile_rows.append(
            {
                "model": display_name,
                "n_tiles": embeddings.shape[0],
                "n_features": embeddings.shape[1],
                "n_samples": np.unique(sample_ids).size,
                "n_patients": np.unique(patient_ids).size,
                "minimum_proportion": float(np.nanmin(proportions)),
                "maximum_proportion": float(np.nanmax(proportions)),
            }
        )

    assert reference_data is not None
    return reference_data, pd.DataFrame(profile_rows)


def build_balanced_manifest(reference_data: dict) -> pd.DataFrame:
    """Select equal patients per cohort and equal tiles per patient."""
    sample_ids = np.asarray(reference_data["sample_ids"], dtype=str)
    patient_ids = np.asarray(reference_data["individual_ids"], dtype=str)
    proportions = np.asarray(
        reference_data["celltype_proportions"], dtype=float
    )
    cohorts = np.asarray(
        [cohort_from_sample_id(value) for value in sample_ids], dtype=str
    )

    patient_cohorts: dict[str, str] = {}
    for patient, cohort in zip(patient_ids, cohorts):
        previous = patient_cohorts.setdefault(patient, cohort)
        if previous != cohort:
            raise ValueError(f"Patient {patient} occurs in multiple cohorts.")

    rng = np.random.default_rng(SAMPLING_SEED)
    selected_patients: dict[str, np.ndarray] = {}
    for cohort in COHORT_ORDER:
        available = np.asarray(
            sorted(
                patient
                for patient, patient_cohort in patient_cohorts.items()
                if patient_cohort == cohort
            )
        )
        if available.size < N_PATIENTS_PER_COHORT:
            raise ValueError(
                f"{cohort} has only {available.size} patients; "
                f"{N_PATIENTS_PER_COHORT} requested."
            )
        selected_patients[cohort] = np.sort(
            rng.choice(
                available,
                size=N_PATIENTS_PER_COHORT,
                replace=False,
            )
        )

    rows = []
    for cohort in COHORT_ORDER:
        for patient in selected_patients[cohort]:
            candidate_indices = np.flatnonzero(patient_ids == patient)
            if candidate_indices.size < N_TILES_PER_PATIENT:
                raise ValueError(
                    f"{patient} has {candidate_indices.size} tiles; "
                    f"{N_TILES_PER_PATIENT} requested."
                )
            chosen = np.sort(
                rng.choice(
                    candidate_indices,
                    size=N_TILES_PER_PATIENT,
                    replace=False,
                )
            )
            for original_index in chosen:
                rows.append(
                    {
                        "balanced_index": len(rows),
                        "original_index": int(original_index),
                        "cohort": cohort,
                        "patient_id": patient,
                        "sample_id": sample_ids[original_index],
                        "celltype_proportion": float(
                            proportions[original_index]
                        ),
                    }
                )

    manifest = pd.DataFrame(rows)
    expected = (
        len(COHORT_ORDER)
        * N_PATIENTS_PER_COHORT
        * N_TILES_PER_PATIENT
    )
    if manifest.shape[0] != expected:
        raise AssertionError(
            f"Balanced manifest has {manifest.shape[0]} rows, expected {expected}."
        )
    return manifest


def top10_feature_indices(result_name: str) -> tuple[list[int], pd.DataFrame]:
    """Average feature importance across LOIO folds and return the top 10."""
    result_path = (
        XGBOOST_DIR
        / f"{CELL_TYPE}_{result_name}_individual_level_ratio100"
        / "xgboost_results_individual_level.pt"
    )
    if not result_path.exists():
        raise FileNotFoundError(result_path)

    results = torch.load(result_path, weights_only=False, map_location="cpu")
    fold_importances = results["feature_importances"]
    all_features = sorted(
        {
            feature
            for fold_importance in fold_importances
            for feature in fold_importance
        },
        key=lambda feature: int(feature[1:]),
    )
    importance_rows = []
    for feature in all_features:
        values = [
            float(fold_importance.get(feature, 0.0))
            for fold_importance in fold_importances
        ]
        importance_rows.append(
            {
                "feature": feature,
                "feature_index": int(feature[1:]),
                "mean_importance": float(np.mean(values)),
                "importance_sd_across_folds": float(
                    np.std(values, ddof=1)
                ),
                "n_folds": len(values),
            }
        )

    table = (
        pd.DataFrame(importance_rows)
        .sort_values(
            ["mean_importance", "feature_index"],
            ascending=[False, True],
        )
        .reset_index(drop=True)
    )
    table["rank"] = np.arange(1, table.shape[0] + 1)
    indices = table.loc[:9, "feature_index"].astype(int).tolist()
    if len(indices) != 10:
        raise ValueError(f"Only {len(indices)} features found in {result_path}.")
    return indices, table


def umap_coordinates(features: np.ndarray) -> np.ndarray:
    """Apply the UMAP settings used in Figure 3A."""
    reducer = umap.UMAP(
        random_state=UMAP_SEED,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
    )
    return np.asarray(reducer.fit_transform(features), dtype=float)


def _probabilities_at_perplexity(
    squared_distances: np.ndarray,
    perplexity: float,
    tolerance: float = 1e-5,
    max_iterations: int = 64,
) -> np.ndarray:
    """Compute adaptive Gaussian neighbor weights at fixed perplexity."""
    target_entropy = math.log(perplexity)
    beta = 1.0
    beta_min = -np.inf
    beta_max = np.inf

    for _ in range(max_iterations):
        unnormalized = np.exp(
            -squared_distances * beta
            - np.max(-squared_distances * beta)
        )
        total = float(unnormalized.sum())
        if not np.isfinite(total) or total <= 0:
            probabilities = np.full(
                squared_distances.shape,
                1.0 / squared_distances.size,
            )
        else:
            probabilities = unnormalized / total

        positive = probabilities > 0
        entropy = -float(
            np.sum(
                probabilities[positive]
                * np.log(probabilities[positive])
            )
        )
        difference = entropy - target_entropy
        if abs(difference) < tolerance:
            break

        if difference > 0:
            beta_min = beta
            beta = (
                beta * 2.0
                if not np.isfinite(beta_max)
                else (beta + beta_max) / 2.0
            )
        else:
            beta_max = beta
            beta = (
                beta / 2.0
                if not np.isfinite(beta_min)
                else (beta + beta_min) / 2.0
            )

    return probabilities


def compute_lisi(
    coordinates: np.ndarray,
    labels: np.ndarray,
    perplexity: float = LISI_PERPLEXITY,
    n_neighbors: int = LISI_NEIGHBORS,
) -> np.ndarray:
    """Calculate per-observation inverse Simpson diversity of cohort labels."""
    n_observations = coordinates.shape[0]
    if n_neighbors < int(3 * perplexity):
        raise ValueError("Use at least three candidate neighbors per perplexity.")
    if n_neighbors >= n_observations:
        raise ValueError("Number of LISI neighbors must be below sample size.")

    neighbor_model = NearestNeighbors(
        n_neighbors=n_neighbors + 1,
        metric="euclidean",
    )
    neighbor_model.fit(coordinates)
    distances, indices = neighbor_model.kneighbors(coordinates)
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    categories, encoded_labels = np.unique(labels, return_inverse=True)
    neighbor_labels = encoded_labels[indices]
    lisi = np.empty(n_observations, dtype=float)

    for observation in range(n_observations):
        weights = _probabilities_at_perplexity(
            np.square(distances[observation]),
            perplexity=perplexity,
        )
        local_proportions = np.bincount(
            neighbor_labels[observation],
            weights=weights,
            minlength=categories.size,
        )
        lisi[observation] = 1.0 / np.sum(np.square(local_proportions))

    return lisi


def analyze_models(
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate UMAPs and calculate tile-level iLISI for all models."""
    selected_indices = manifest["original_index"].to_numpy(dtype=int)
    cohort_labels = manifest["cohort"].to_numpy(dtype=str)
    lisi_tables = []
    coordinate_tables = []
    importance_tables = []

    for model, config in MODEL_CONFIG.items():
        print(f"Analyzing {model}...")
        data = load_feature_data(config["feature_name"])
        embeddings = np.asarray(data["embeddings"])[selected_indices]
        top10_indices, importance = top10_feature_indices(
            config["result_name"]
        )
        if max(top10_indices) >= embeddings.shape[1]:
            raise IndexError(f"Top-10 index is out of range for {model}.")

        importance = importance.copy()
        importance.insert(0, "model", model)
        importance_tables.append(importance)

        for representation, feature_matrix in (
            ("All features", embeddings),
            ("Top-10 features", embeddings[:, top10_indices]),
        ):
            print(f"  {representation}: UMAP and iLISI")
            coordinates = umap_coordinates(feature_matrix)
            lisi_values = compute_lisi(coordinates, cohort_labels)

            coordinates_table = manifest[
                [
                    "balanced_index",
                    "original_index",
                    "cohort",
                    "patient_id",
                    "sample_id",
                    "celltype_proportion",
                ]
            ].copy()
            coordinates_table.insert(0, "representation", representation)
            coordinates_table.insert(0, "model", model)
            coordinates_table["UMAP1"] = coordinates[:, 0]
            coordinates_table["UMAP2"] = coordinates[:, 1]
            coordinate_tables.append(coordinates_table)

            lisi_table = coordinates_table[
                [
                    "model",
                    "representation",
                    "balanced_index",
                    "original_index",
                    "cohort",
                    "patient_id",
                    "sample_id",
                ]
            ].copy()
            lisi_table["iLISI"] = lisi_values
            lisi_tables.append(lisi_table)

    return (
        pd.concat(lisi_tables, ignore_index=True),
        pd.concat(coordinate_tables, ignore_index=True),
        pd.concat(importance_tables, ignore_index=True),
    )


def patient_level_summary(tile_lisi: pd.DataFrame) -> pd.DataFrame:
    """Collapse correlated tile-level values to one median per patient."""
    patient_lisi = (
        tile_lisi.groupby(
            ["model", "representation", "cohort", "patient_id"],
            observed=True,
            as_index=False,
        )["iLISI"]
        .agg(["median", "mean", "std", "count"])
        .reset_index()
        .rename(
            columns={
                "median": "patient_median_iLISI",
                "mean": "patient_mean_iLISI",
                "std": "patient_sd_iLISI",
                "count": "n_tiles",
            }
        )
    )
    return patient_lisi


def stratified_patient_bootstrap(
    patient_lisi: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired patient-block bootstrap within each cohort."""
    wide = patient_lisi.pivot(
        index=["model", "cohort", "patient_id"],
        columns="representation",
        values="patient_median_iLISI",
    ).reset_index()
    required = {"All features", "Top-10 features"}
    if not required.issubset(wide.columns):
        raise ValueError("Patient-level table is missing a representation.")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    replicate_rows = []
    summary_rows = []

    for model in MODEL_CONFIG:
        model_table = wide.loc[wide["model"] == model].copy()
        cohort_arrays = {}
        for cohort in COHORT_ORDER:
            cohort_table = model_table.loc[
                model_table["cohort"] == cohort
            ]
            if cohort_table.shape[0] != N_PATIENTS_PER_COHORT:
                raise ValueError(
                    f"{model}, {cohort}: expected "
                    f"{N_PATIENTS_PER_COHORT} patient summaries, found "
                    f"{cohort_table.shape[0]}."
                )
            cohort_arrays[cohort] = cohort_table[
                ["All features", "Top-10 features"]
            ].to_numpy(dtype=float)

        bootstrap_all = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
        bootstrap_top10 = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
        for replicate in range(BOOTSTRAP_REPLICATES):
            cohort_statistics = []
            for cohort in COHORT_ORDER:
                values = cohort_arrays[cohort]
                selected = rng.integers(
                    0,
                    values.shape[0],
                    size=values.shape[0],
                )
                cohort_statistics.append(values[selected].mean(axis=0))
            overall = np.asarray(cohort_statistics).mean(axis=0)
            bootstrap_all[replicate] = overall[0]
            bootstrap_top10[replicate] = overall[1]

        bootstrap_delta = bootstrap_top10 - bootstrap_all
        point_all = np.mean(
            [
                cohort_arrays[cohort][:, 0].mean()
                for cohort in COHORT_ORDER
            ]
        )
        point_top10 = np.mean(
            [
                cohort_arrays[cohort][:, 1].mean()
                for cohort in COHORT_ORDER
            ]
        )

        for replicate, (all_value, top10_value, delta_value) in enumerate(
            zip(bootstrap_all, bootstrap_top10, bootstrap_delta),
            start=1,
        ):
            replicate_rows.append(
                {
                    "model": model,
                    "bootstrap_replicate": replicate,
                    "all_features": all_value,
                    "top10_features": top10_value,
                    "delta_top10_minus_all": delta_value,
                }
            )

        for representation, point, bootstrap_values in (
            ("All features", point_all, bootstrap_all),
            ("Top-10 features", point_top10, bootstrap_top10),
            ("Top-10 minus all", point_top10 - point_all, bootstrap_delta),
        ):
            lower, upper = np.quantile(
                bootstrap_values,
                [0.025, 0.975],
            )
            summary_rows.append(
                {
                    "model": model,
                    "representation": representation,
                    "estimate": point,
                    "ci_lower_95": lower,
                    "ci_upper_95": upper,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "n_patients": (
                        len(COHORT_ORDER) * N_PATIENTS_PER_COHORT
                    ),
                    "n_tiles_per_patient": N_TILES_PER_PATIENT,
                    "ci_excludes_zero": (
                        bool(lower > 0 or upper < 0)
                        if representation == "Top-10 minus all"
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(replicate_rows)


def _apply_bold_black_style(ax: plt.Axes) -> None:
    """Force all axis text to bold black."""
    ax.title.set_fontweight("bold")
    ax.title.set_color("black")
    ax.xaxis.label.set_fontweight("bold")
    ax.xaxis.label.set_color("black")
    ax.yaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_color("black")
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
        label.set_color("black")
    sns.despine(ax=ax)


def create_mixing_figure(
    patient_lisi: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    grayscale: bool = False,
) -> plt.Figure:
    """Create the cohort-mixing paired-point figure."""
    sns.set_theme(style="ticks")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    models = list(MODEL_CONFIG)
    x_positions = np.arange(len(models), dtype=float)
    offsets = {"All features": -0.16, "Top-10 features": 0.16}
    colors = (
        {"All features": "#252525", "Top-10 features": "#BDBDBD"}
        if grayscale
        else {"All features": ALL_COLOR, "Top-10 features": TOP10_COLOR}
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.28)

    rng = np.random.default_rng(100)
    for model_index, model in enumerate(models):
        model_patient = patient_lisi.loc[patient_lisi["model"] == model]
        wide = model_patient.pivot(
            index=["cohort", "patient_id"],
            columns="representation",
            values="patient_median_iLISI",
        ).reset_index()

        for _, row in wide.iterrows():
            jitter = rng.normal(0, 0.018)
            ax.plot(
                [
                    model_index + offsets["All features"] + jitter,
                    model_index + offsets["Top-10 features"] + jitter,
                ],
                [row["All features"], row["Top-10 features"]],
                color="#B8B8B8",
                linewidth=0.55,
                alpha=0.6,
                zorder=1,
            )
            for representation in ("All features", "Top-10 features"):
                ax.scatter(
                    model_index + offsets[representation] + jitter,
                    row[representation],
                    s=18,
                    marker=COHORT_MARKERS[row["cohort"]],
                    facecolor=colors[representation],
                    edgecolor="white",
                    linewidth=0.4,
                    alpha=0.75,
                    zorder=2,
                )

        for representation in ("All features", "Top-10 features"):
            summary_row = bootstrap_summary.loc[
                (bootstrap_summary["model"] == model)
                & (bootstrap_summary["representation"] == representation)
            ].iloc[0]
            estimate = float(summary_row["estimate"])
            lower = float(summary_row["ci_lower_95"])
            upper = float(summary_row["ci_upper_95"])
            ax.errorbar(
                model_index + offsets[representation],
                estimate,
                yerr=np.asarray([[estimate - lower], [upper - estimate]]),
                fmt="D",
                markersize=5.2,
                markerfacecolor=colors[representation],
                markeredgecolor="black",
                markeredgewidth=0.7,
                ecolor="black",
                elinewidth=1.2,
                capsize=2.6,
                capthick=1.2,
                zorder=4,
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.set_ylabel("Patient-level median iLISI")
    ax.set_ylim(0.9, 3.05)
    ax.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8)
    ax.set_title(
        "Cohort mixing before and after supervised feature selection",
        loc="left",
        pad=10,
    )

    representation_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            label=representation,
            markerfacecolor=color,
            markeredgecolor="black",
            markersize=7,
        )
        for representation, color in colors.items()
    ]
    cohort_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="none",
            label=cohort,
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=7,
        )
        for cohort, marker in COHORT_MARKERS.items()
    ]
    estimate_handle = Line2D(
        [0],
        [0],
        marker="D",
        linestyle="none",
        label="Cohort-balanced mean (95% CI)",
        markerfacecolor="white",
        markeredgecolor="black",
        markersize=6.5,
    )
    legend = fig.legend(
        handles=representation_handles + cohort_handles + [estimate_handle],
        loc="lower center",
        bbox_to_anchor=(0.54, 0.01),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
        text.set_color("black")

    _apply_bold_black_style(ax)
    return fig


def create_forest_figure(
    bootstrap_summary: pd.DataFrame,
    grayscale: bool = False,
) -> plt.Figure:
    """Create the paired ΔiLISI forest plot."""
    sns.set_theme(style="ticks")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    models = list(MODEL_CONFIG)
    delta_summary = bootstrap_summary.loc[
        bootstrap_summary["representation"] == "Top-10 minus all"
    ].set_index("model")
    marker_color = "#737373" if grayscale else TOP10_COLOR

    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    fig.subplots_adjust(left=0.28, right=0.96, top=0.88, bottom=0.16)

    for model_index, model in enumerate(models):
        row = delta_summary.loc[model]
        estimate = float(row["estimate"])
        lower = float(row["ci_lower_95"])
        upper = float(row["ci_upper_95"])
        ax.errorbar(
            estimate,
            model_index,
            xerr=np.asarray([[estimate - lower], [upper - estimate]]),
            fmt="o",
            markersize=7.0,
            markerfacecolor=marker_color,
            markeredgecolor="black",
            markeredgewidth=0.8,
            ecolor="black",
            elinewidth=1.4,
            capsize=3.0,
            capthick=1.4,
            zorder=3,
        )

    ax.axvline(0, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlabel("ΔiLISI (Top-10 features − All features)")
    ax.set_title("Paired change", loc="left", pad=10)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.8)
    _apply_bold_black_style(ax)
    return fig


def create_figures(
    patient_lisi: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    grayscale: bool = False,
) -> tuple[plt.Figure, plt.Figure]:
    """Create the two separate Major 5 figures."""
    return (
        create_mixing_figure(patient_lisi, bootstrap_summary, grayscale),
        create_forest_figure(bootstrap_summary, grayscale),
    )


def _save_figure(figure: plt.Figure, basename: str, dpi: int = 600) -> None:
    figure.savefig(
        OUTPUT_DIR / f"{basename}.png",
        dpi=dpi,
        facecolor="white",
    )
    figure.savefig(
        OUTPUT_DIR / f"{basename}.pdf",
        facecolor="white",
    )
    plt.close(figure)


def save_outputs(
    input_profile: pd.DataFrame,
    manifest: pd.DataFrame,
    tile_lisi: pd.DataFrame,
    coordinates: pd.DataFrame,
    feature_importance: pd.DataFrame,
    patient_lisi: pd.DataFrame,
    bootstrap_summary: pd.DataFrame,
    bootstrap_replicates: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    input_profile.to_csv(OUTPUT_DIR / "input_profile.csv", index=False)
    manifest.to_csv(
        OUTPUT_DIR / "balanced_sampling_manifest.csv",
        index=False,
    )
    tile_lisi.to_csv(OUTPUT_DIR / "tile_level_iLISI.csv", index=False)
    coordinates.to_csv(OUTPUT_DIR / "umap_coordinates.csv", index=False)
    feature_importance.to_csv(
        OUTPUT_DIR / "xgboost_feature_importance.csv",
        index=False,
    )
    patient_lisi.to_csv(
        OUTPUT_DIR / "patient_level_iLISI.csv",
        index=False,
    )
    bootstrap_summary.to_csv(
        OUTPUT_DIR / "bootstrap_summary.csv",
        index=False,
    )
    bootstrap_replicates.to_csv(
        OUTPUT_DIR / "bootstrap_replicates.csv.gz",
        index=False,
        compression="gzip",
    )

    configuration = {
        "cell_type": CELL_TYPE,
        "cohort_order": COHORT_ORDER,
        "models": list(MODEL_CONFIG),
        "patients_per_cohort": N_PATIENTS_PER_COHORT,
        "tiles_per_patient": N_TILES_PER_PATIENT,
        "total_patients": len(COHORT_ORDER) * N_PATIENTS_PER_COHORT,
        "total_tiles": manifest.shape[0],
        "sampling_seed": SAMPLING_SEED,
        "umap": {
            "random_state": UMAP_SEED,
            "n_neighbors": UMAP_N_NEIGHBORS,
            "min_dist": UMAP_MIN_DIST,
            "metric": "euclidean",
        },
        "lisi": {
            "label": "cohort",
            "perplexity": LISI_PERPLEXITY,
            "candidate_neighbors": LISI_NEIGHBORS,
            "distance": "squared Euclidean distance in UMAP space",
        },
        "bootstrap": {
            "unit": "patient",
            "stratification": "cohort",
            "paired_representations": True,
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "confidence_interval": "percentile 95%",
        },
    }
    with open(
        OUTPUT_DIR / "analysis_configuration.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(configuration, handle, indent=2)

    mixing_fig, forest_fig = create_figures(patient_lisi, bootstrap_summary)
    _save_figure(mixing_fig, "R1_M5_iLISI_cohort_mixing")
    _save_figure(forest_fig, "R1_M5_iLISI_forest")

    mixing_gray, forest_gray = create_figures(
        patient_lisi,
        bootstrap_summary,
        grayscale=True,
    )
    _save_figure(mixing_gray, "R1_M5_iLISI_cohort_mixing_grayscale", dpi=300)
    _save_figure(forest_gray, "R1_M5_iLISI_forest_grayscale", dpi=300)

    caption = (
        "Quantitative assessment of cohort-associated structure in Figure 3A. "
        "For each encoder, iLISI was calculated in the UMAP space generated "
        "from either all embedding features or the 10 features with the "
        "highest mean XGBoost importance across leave-one-individual-out "
        "folds. The balanced evaluation set included six patients from each "
        "of three cohorts and 90 randomly sampled tiles per patient "
        f"(n = {manifest.shape[0]} tiles from 18 patients). "
        "The cohort-mixing plot shows patient-level median iLISI values with "
        "matched patients connected; diamonds and error bars show "
        "cohort-balanced means and paired, cohort-stratified patient-block "
        f"bootstrap 95% confidence intervals ({BOOTSTRAP_REPLICATES:,} "
        "replicates). The forest plot shows the paired change in iLISI after "
        "feature selection. Higher iLISI indicates greater local mixing of "
        "Fred Hutch, HEST-1K, and HTAN tiles. Feature selection reduced "
        "rather than completely removed cohort-associated structure."
    )
    (OUTPUT_DIR / "figure_caption.txt").write_text(
        caption + "\n",
        encoding="utf-8",
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reference_data, input_profile = validate_inputs()
    manifest = build_balanced_manifest(reference_data)
    print("\nBalanced sampling summary:")
    print(
        manifest.groupby("cohort", observed=True)
        .agg(
            patients=("patient_id", "nunique"),
            tiles=("original_index", "size"),
        )
        .reindex(COHORT_ORDER)
    )

    tile_lisi, coordinates, feature_importance = analyze_models(manifest)
    patient_lisi = patient_level_summary(tile_lisi)
    bootstrap_summary, bootstrap_replicates = (
        stratified_patient_bootstrap(patient_lisi)
    )

    save_outputs(
        input_profile,
        manifest,
        tile_lisi,
        coordinates,
        feature_importance,
        patient_lisi,
        bootstrap_summary,
        bootstrap_replicates,
    )
    print("\nBootstrap summary:")
    print(
        bootstrap_summary[
            [
                "model",
                "representation",
                "estimate",
                "ci_lower_95",
                "ci_upper_95",
            ]
        ].to_string(index=False)
    )
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
