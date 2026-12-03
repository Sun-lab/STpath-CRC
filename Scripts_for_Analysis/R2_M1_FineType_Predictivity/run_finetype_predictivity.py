#!/usr/bin/env python3
"""
Fine cell-type predictivity vs CARD prevalence / Moran's I
==========================================================

Science Advances R2 (Major Comment 1). Answers when fine immune subtypes
remain predictable from H&E, relative to the aggregated pan-APC target.

Pipeline steps (--step):
  props      Build fine-type proportion CSVs from CARD (for types with train: true)
  features   Build per-model .pt training files from parent embeddings
  train      Combined LOIO XGBoost for fine types with train: true
  plots      Prevalence + two-stage Moran's I + scatter / boxplot panels
  all        props -> features -> train -> plots

Spatial metrics match the Supplementary Text (CRC / BC shared definition):

  Prevalence_i = mean_s CARD proportion over all HQ spots of individual i.

  Moran's I (two-stage):
    Stage 1 — within each slide, place all retained spots (all regions of that
              slide) on the shared Visium array grid; compute global Moran's I
              with binary queen contiguity (8-neighbor; w_ss = 0). Require
              n_slide >= min_spots and nonzero variance.
    Stage 2 — individual-level I = spot-count–weighted mean of slide-level I
              across slides with a defined I.

Usage
-----
  python run_finetype_predictivity.py --config config.yaml --step plots
  python run_finetype_predictivity.py --config config.yaml --step all

Breast-cancer coauthors: start from config_bc.example.yaml. Keep the Moran
definition above identical across cancers; only remapping paths / CARD column
names / metrics CSVs should differ.
"""

from __future__ import annotations

import argparse
import gc
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# Optional heavy deps are imported lazily inside train / plot steps so that
# --step plots can run on a lighter environment when metrics CSVs already exist.


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = Path(cfg["paths"]["base"]).expanduser()

    def _p(key: str, default: Path) -> Path:
        v = cfg["paths"].get(key)
        return Path(v).expanduser() if v else default

    cfg["_resolved"] = {
        "base": base,
        "prop_dir": _p("prop_dir", base / "Training_celltype_proportion"),
        "feat_dir": _p("feat_dir", base / "Training_features"),
        "xgb_dir": _p("xgb_dir", base / "xgboost_prediction"),
    }
    xgb = cfg["_resolved"]["xgb_dir"]
    cfg["_resolved"]["out_dir"] = _p("out_dir", xgb / "R2_M1_FineType_Predictivity")
    cfg["_resolved"]["important_xlsx"] = _p(
        "important_features_xlsx", xgb / "Important_Features_COAD.xlsx"
    )
    cfg["card_dirs"] = {k: Path(v).expanduser() for k, v in cfg["card_dirs"].items()}
    return cfg


def _all_targets(cfg: dict) -> dict[str, dict]:
    """Map short key (pan-APC, B, ...) -> metadata used for metrics/plots."""
    parent = cfg["parent_cell_type"]
    out = {
        parent["key"]: {
            "label": parent["label"],
            "card_cols": list(parent["card_cols"]),
            "color": parent["color"],
            "prop_basename": parent["prop_basename"],
            "prop_column": parent["prop_column"],
            "metrics_csv": parent.get("metrics_csv"),
            "train": False,
            "is_parent": True,
        }
    }
    for short, meta in cfg["fine_types"].items():
        out[short] = {
            "label": meta["label"],
            "card_cols": list(meta["card_cols"]),
            "color": meta["color"],
            "prop_basename": meta["key"],
            "prop_column": meta["prop_column"],
            "metrics_csv": meta.get("metrics_csv"),
            "train": bool(meta.get("train", False)),
            "is_parent": False,
            "key": meta["key"],
        }
    return out


def _default_metrics_path(cfg: dict, short: str, meta: dict) -> Path:
    xgb = cfg["_resolved"]["xgb_dir"]
    if meta.get("metrics_csv"):
        return Path(meta["metrics_csv"]).expanduser()
    if meta.get("is_parent"):
        return (
            xgb
            / "Other Immune Cells_Combined_individual_level_ratio100"
            / "individual_metrics_individual_level.csv"
        )
    return xgb / f"{meta['key']}_Combined_individual_level" / "individual_metrics.csv"


# ---------------------------------------------------------------------------
# Visium positions
# ---------------------------------------------------------------------------

def _normalize_positions_df(df: pd.DataFrame) -> pd.DataFrame | None:
    cols = [
        "barcode", "in_tissue", "array_row", "array_col",
        "pxl_row_in_fullres", "pxl_col_in_fullres",
    ]
    if "barcode" not in df.columns:
        if df.shape[1] < 4:
            return None
        df = df.copy()
        df.columns = cols[: df.shape[1]]
        if str(df.iloc[0]["barcode"]).lower() == "barcode":
            df = df.iloc[1:].reset_index(drop=True)
    df = df.copy()
    df["barcode"] = df["barcode"].astype(str).str.replace(".", "-", regex=False)
    df["array_row"] = pd.to_numeric(df["array_row"], errors="coerce")
    df["array_col"] = pd.to_numeric(df["array_col"], errors="coerce")
    df = df.dropna(subset=["array_row", "array_col"])
    return df


def _slide_id(sample_id: str, cohort: str, cfg: dict) -> str:
    """Map sample / region id -> slide id (shared array coordinate system)."""
    pos_cfg = cfg["positions"].get(cohort, {})
    kind = pos_cfg.get("kind", "")
    if kind == "tissue_positions_csv_dir" and pos_cfg.get("slide_regex"):
        m = re.match(pos_cfg["slide_regex"], sample_id)
        if m:
            return m.group(1)
    if "_region" in sample_id:
        return sample_id.split("_region")[0]
    return sample_id


def load_positions(sample_id: str, cohort: str, cfg: dict) -> pd.DataFrame | None:
    pos_cfg = cfg["positions"][cohort]
    kind = pos_cfg["kind"]
    slide = _slide_id(sample_id, cohort, cfg)

    if kind == "tissue_positions_csv_dir":
        fp = Path(pos_cfg["dir"]).expanduser() / f"{slide}_tissue_positions.csv"
        if not fp.exists():
            return None
        df = pd.read_csv(fp)
        if "barcode" not in df.columns:
            df = pd.read_csv(fp, header=None)
        return _normalize_positions_df(df)

    if kind == "spaceranger_spatial":
        spatial = Path(pos_cfg["dir"]).expanduser() / slide / "spatial"
        for name in ("tissue_positions.csv", "tissue_positions_list.csv"):
            fp = spatial / name
            if not fp.exists():
                continue
            df = pd.read_csv(fp)
            if "barcode" not in df.columns:
                df = pd.read_csv(fp, header=None)
            out = _normalize_positions_df(df)
            if out is not None:
                return out
        return None

    if kind == "h5ad":
        sid = sample_id.split("_")[0] if "_region" in sample_id else sample_id
        h5 = Path(pos_cfg["dir"]).expanduser() / f"{sid}.h5ad"
        if not h5.exists():
            return None
        try:
            import anndata as ad

            adata = ad.read_h5ad(h5, backed="r")
            barcodes = adata.obs_names.astype(str).str.replace(".", "-", regex=False).tolist()
            if "array_row" in adata.obs.columns and "array_col" in adata.obs.columns:
                df = pd.DataFrame({
                    "barcode": barcodes,
                    "array_row": adata.obs["array_row"].values,
                    "array_col": adata.obs["array_col"].values,
                })
                adata.file.close()
                return df
            if "spatial" in adata.obsm:
                xy = np.asarray(adata.obsm["spatial"])
                df = pd.DataFrame({
                    "barcode": barcodes,
                    "array_row": pd.Series(xy[:, 1]).rank(method="dense").astype(int),
                    "array_col": pd.Series(xy[:, 0]).rank(method="dense").astype(int),
                })
                adata.file.close()
                return df
            adata.file.close()
        except Exception as exc:  # noqa: BLE001
            print(f"  h5ad position load failed ({sid}): {exc}")
        return None

    raise ValueError(f"Unknown positions.kind={kind!r} for cohort {cohort}")


# ---------------------------------------------------------------------------
# Moran's I (SI two-stage)
# ---------------------------------------------------------------------------

def morans_i_queen(values: np.ndarray, rows: np.ndarray, cols: np.ndarray,
                   min_spots: int = 10) -> float:
    """Global Moran's I with binary queen contiguity on an integer array grid."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < min_spots:
        return np.nan
    xbar = values.mean()
    den = np.sum((values - xbar) ** 2)
    if den <= 0:
        return np.nan

    pos = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
    neigh = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    num = 0.0
    W = 0.0
    for (r, c), i in pos.items():
        xi = values[i] - xbar
        for dr, dc in neigh:
            j = pos.get((r + dr, c + dc))
            if j is None:
                continue
            num += xi * (values[j] - xbar)
            W += 1.0
    if W == 0:
        return np.nan
    return float((n / W) * (num / den))


def two_stage_morans_i(
    spot_df: pd.DataFrame,
    value_col: str,
    slide_col: str = "slide_id",
    row_col: str = "array_row",
    col_col: str = "array_col",
    min_spots: int = 10,
) -> tuple[float, int, int]:
    """
    Spot-count–weighted mean of per-slide Moran's I.

    Returns (I_individual, n_spots_used, n_slides_used).
    Spots from different regions of the same slide share one array grid.
    """
    slide_I = []
    slide_n = []
    for _, g in spot_df.groupby(slide_col):
        g = g.dropna(subset=[value_col, row_col, col_col])
        if len(g) < min_spots:
            continue
        mi = morans_i_queen(
            g[value_col].to_numpy(),
            g[row_col].to_numpy(),
            g[col_col].to_numpy(),
            min_spots=min_spots,
        )
        if np.isnan(mi):
            continue
        slide_I.append(mi)
        slide_n.append(len(g))
    if not slide_n:
        return np.nan, 0, 0
    n = np.asarray(slide_n, dtype=float)
    I = np.asarray(slide_I, dtype=float)
    return float(np.sum(n * I) / np.sum(n)), int(n.sum()), int(len(slide_n))


# ---------------------------------------------------------------------------
# 1. Build fine-type proportion CSVs
# ---------------------------------------------------------------------------

def _load_card_lookup(cohort: str, cfg: dict) -> dict[str, pd.DataFrame]:
    d = cfg["card_dirs"][cohort]
    out = {}
    for fp in sorted(d.glob("*_celltype_proportion_modified.csv")):
        name = fp.name.replace("_celltype_proportion_modified.csv", "")
        df = pd.read_csv(fp, index_col=0)
        df = df.copy()
        df.index = [str(i).replace(".", "-") for i in df.index]
        out[name] = df
    return out


def _tile_barcode_region(tile_id: str) -> tuple[str, str]:
    barcode = tile_id.split("_")[0]
    region = tile_id[len(barcode) + 1 :]
    return barcode, region


def build_subtype_proportion_csvs(cfg: dict) -> None:
    prop_dir = cfg["_resolved"]["prop_dir"]
    prop_dir.mkdir(parents=True, exist_ok=True)
    parent = cfg["parent_cell_type"]
    train_types = {
        short: meta
        for short, meta in cfg["fine_types"].items()
        if meta.get("train", False)
    }
    if not train_types:
        print("No fine_types with train: true — skipping props.")
        return

    for cohort in cfg["cohorts"]:
        parent_path = prop_dir / f"{parent['prop_basename']}_celltype_proportion_{cohort}.csv"
        parent_df = pd.read_csv(parent_path)
        tile_col = parent_df.columns[0]
        card_map = _load_card_lookup(cohort, cfg)
        print(f"[{cohort}] tiles={len(parent_df)} CARD regions={len(card_map)}")

        # Collect CARD values for every train type in one pass
        values: dict[str, list[float]] = {s: [] for s in train_types}
        n_miss = 0
        for tid in parent_df[tile_col].astype(str):
            barcode, region = _tile_barcode_region(tid)
            cdf = card_map.get(region)
            if cdf is None or barcode not in cdf.index:
                n_miss += 1
                for s in train_types:
                    values[s].append(np.nan)
                continue
            for short, meta in train_types.items():
                cols = meta["card_cols"]
                values[short].append(float(cdf.loc[barcode, cols].sum()))
        print(f"  missing CARD matches: {n_miss}")

        oi_cols = [c for c in parent_df.columns if c == parent["prop_column"] or "Other Immune" in c]
        if len(oi_cols) != 1:
            raise RuntimeError(f"Cannot locate parent proportion column in {parent_path}")
        oi = oi_cols[0]

        for short, meta in train_types.items():
            out = parent_df.copy()
            out[oi] = values[short]
            out = out.rename(columns={oi: meta["prop_column"]})
            out = out.dropna(subset=[meta["prop_column"]])
            out_path = prop_dir / f"{meta['key']}_celltype_proportion_{cohort}.csv"
            out.to_csv(out_path, index=False)
            print(
                f"  wrote {out_path.name} n={len(out)} "
                f"mean={out[meta['prop_column']].mean():.4f}"
            )


# ---------------------------------------------------------------------------
# 2. Feature .pt files from parent embeddings
# ---------------------------------------------------------------------------

def build_subtype_feature_pts(cfg: dict) -> None:
    import torch

    prop_dir = cfg["_resolved"]["prop_dir"]
    feat_dir = cfg["_resolved"]["feat_dir"]
    parent = cfg["parent_cell_type"]
    train_types = {
        short: meta
        for short, meta in cfg["fine_types"].items()
        if meta.get("train", False)
    }
    if not train_types:
        print("No fine_types with train: true — skipping features.")
        return

    lookups: dict[str, dict[str, float]] = {s: {} for s in train_types}
    for short, meta in train_types.items():
        for cohort in cfg["cohorts"]:
            fp = prop_dir / f"{meta['key']}_celltype_proportion_{cohort}.csv"
            df = pd.read_csv(fp)
            tid_col = df.columns[0]
            for _, row in df.iterrows():
                lookups[short][str(row[tid_col])] = float(row[meta["prop_column"]])
        print(f"{meta['key']} lookup size: {len(lookups[short])}")

    for model_name in cfg["foundation_models"]:
        src = feat_dir / f"{parent['prop_basename']}_training_precomputed_features_{model_name}.pt"
        print(f"\nLoading {src.name}...")
        data = torch.load(src, weights_only=False, map_location="cpu")
        tile_ids = [str(t) for t in data["tile_ids"]]

        for short, meta in train_types.items():
            props, keep = [], []
            for i, tid in enumerate(tile_ids):
                if tid in lookups[short]:
                    props.append(lookups[short][tid])
                    keep.append(i)
            keep = np.array(keep, dtype=int)
            new = {
                "embeddings": data["embeddings"][keep],
                "celltype_proportions": torch.tensor(props, dtype=torch.float32),
                "tile_ids": [tile_ids[i] for i in keep],
                "sample_ids": [data["sample_ids"][i] for i in keep],
                "individual_ids": [data["individual_ids"][i] for i in keep],
            }
            out = feat_dir / f"{meta['key']}_training_precomputed_features_{model_name}.pt"
            torch.save(new, out)
            print(f"  {meta['key']}/{model_name}: n={len(keep)} mean={np.mean(props):.4f}")


# ---------------------------------------------------------------------------
# 3. Combined LOIO
# ---------------------------------------------------------------------------

def load_important_features(cfg: dict) -> dict[str, list[int]]:
    xlsx = cfg["_resolved"]["important_xlsx"]
    sheet = cfg["paths"].get("important_sheet", "pan-APC Cells")
    df = pd.read_excel(xlsx, sheet_name=sheet)
    important = {}
    for model in cfg["foundation_models"]:
        col = f"{model}_Features"
        feats = df[col].dropna().tolist()
        important[model] = [int(str(f).replace("f", "")) for f in feats]
        print(f"  {sheet} / {model}: {len(important[model])} features")
    return important


def train_combined_loio(cfg: dict, cell_type_key: str, num_boost_round: int | None = None) -> pd.DataFrame:
    import torch
    import xgboost as xgb
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    feat_dir = cfg["_resolved"]["feat_dir"]
    xgb_dir = cfg["_resolved"]["xgb_dir"]
    seed = int(cfg["xgboost"].get("seed", 42))
    num_boost_round = int(num_boost_round or cfg["xgboost"].get("num_boost_round", 800))
    params = dict(cfg["xgboost"]["params"])
    params["seed"] = seed

    np.random.seed(seed)
    torch.manual_seed(seed)
    output_dir = xgb_dir / f"{cell_type_key}_Combined_individual_level"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)

    print(f"\n=== Combined LOIO: {cell_type_key} ===", flush=True)
    important = load_important_features(cfg)

    feats = []
    meta = None
    for model in cfg["foundation_models"]:
        fp = feat_dir / f"{cell_type_key}_training_precomputed_features_{model}.pt"
        d = torch.load(fp, weights_only=False, map_location="cpu")
        if meta is None:
            meta = {
                "labels": d["celltype_proportions"].numpy().astype(np.float32),
                "tile_ids": list(d["tile_ids"]),
                "individual_ids": list(d["individual_ids"]),
                "sample_ids": list(d["sample_ids"]),
            }
        emb = d["embeddings"][:, important[model]].numpy().astype(np.float32, copy=False)
        feats.append(emb)
        del d
        gc.collect()
        print(f"  loaded {model}: {emb.shape}", flush=True)

    features = np.concatenate(feats, axis=1)
    del feats
    gc.collect()
    labels = meta["labels"]
    tile_ids = meta["tile_ids"]
    individual_ids = meta["individual_ids"]
    sample_ids = meta["sample_ids"]
    ind_arr = np.array(individual_ids)
    unique_individuals = sorted(set(individual_ids))
    print(
        f"Dataset: {len(unique_individuals)} individuals, {len(tile_ids)} tiles, "
        f"{features.shape[1]} features ({features.nbytes/1e9:.2f} GB)",
        flush=True,
    )

    all_predictions = np.zeros(len(labels), dtype=np.float64)
    fold_metrics = []
    for ind_idx, ind in enumerate(unique_individuals):
        print(f"\n[{cell_type_key}] LOIO {ind} ({ind_idx+1}/{len(unique_individuals)})", flush=True)
        train_mask = ind_arr != ind
        test_mask = ind_arr == ind
        dtrain = xgb.DMatrix(features[train_mask], label=labels[train_mask])
        model = xgb.train(
            params, dtrain, num_boost_round=num_boost_round,
            evals=[(dtrain, "train")], verbose_eval=200,
        )
        model.save_model(str(model_dir / f"model_leave_{ind}_out.model"))
        y_test = labels[test_mask]
        pred = model.predict(xgb.DMatrix(features[test_mask]))
        all_predictions[test_mask] = pred
        del dtrain, model
        gc.collect()

        pe = pearsonr(y_test, pred)[0]
        sp = spearmanr(y_test, pred).correlation
        fold_metrics.append({
            "Fold": ind,
            "Test_Element": ind,
            "Individual": ind,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "Spearman": sp,
            "Pearson": pe,
            "n_test_samples": int(test_mask.sum()),
            "Min_celltype_proportion": round(float(np.min(y_test)), 3),
            "Max_celltype_proportion": round(float(np.max(y_test)), 3),
        })
        pd.DataFrame(fold_metrics).to_csv(output_dir / "individual_metrics.csv", index=False)
        print(f"  Pearson={pe:.4f} Spearman={sp:.4f} n={int(test_mask.sum())}", flush=True)

    fold_df = pd.DataFrame(fold_metrics)
    fold_df.to_csv(output_dir / "individual_metrics.csv", index=False)
    pd.DataFrame({
        "tile_id": tile_ids,
        "sample_id": sample_ids,
        "individual_id": individual_ids,
        "deconvoluted_proportion": labels,
        "predicted_proportion": all_predictions,
    }).to_csv(output_dir / "tile_predictions.csv", index=False)

    torch.save(
        {
            "predictions": all_predictions,
            "labels": labels,
            "tile_ids": tile_ids,
            "individual_ids": individual_ids,
            "sample_ids": sample_ids,
            "individual_metrics": fold_metrics,
            "cell_type": cell_type_key,
            "timestamp": datetime.now().isoformat(),
        },
        output_dir / "results.pt",
    )
    print(
        f"Mean Pearson: {fold_df['Pearson'].mean():.4f} +/- {fold_df['Pearson'].std():.4f}",
        flush=True,
    )
    return fold_df


# ---------------------------------------------------------------------------
# 4. Prevalence + Moran's I
# ---------------------------------------------------------------------------

def _individual_map_from_features(cfg: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Align tile -> individual / sample IDs to the LOIO feature convention."""
    import torch

    feat_dir = cfg["_resolved"]["feat_dir"]
    # Prefer a fine type that was trained; else parent features
    candidates = []
    for meta in cfg["fine_types"].values():
        candidates.append(feat_dir / f"{meta['key']}_training_precomputed_features_UNI2h.pt")
    parent = cfg["parent_cell_type"]["prop_basename"]
    candidates.append(feat_dir / f"{parent}_training_precomputed_features_UNI2h.pt")

    fp = next((p for p in candidates if p.exists()), None)
    if fp is None:
        raise FileNotFoundError("No UNI2h feature .pt found to map tile -> individual IDs")
    data = torch.load(fp, weights_only=False, map_location="cpu")
    tile_to_ind = {str(t): str(i) for t, i in zip(data["tile_ids"], data["individual_ids"])}
    tile_to_sample = {str(t): str(s) for t, s in zip(data["tile_ids"], data["sample_ids"])}
    return tile_to_ind, tile_to_sample


def collect_tile_level_card_props(cfg: dict) -> pd.DataFrame:
    """One row per HQ training tile with parent + fine-type CARD proportions."""
    prop_dir = cfg["_resolved"]["prop_dir"]
    targets = _all_targets(cfg)
    tile_to_ind, tile_to_sample = _individual_map_from_features(cfg)

    rows = []
    for cohort in cfg["cohorts"]:
        frames = {}
        for short, meta in targets.items():
            fp = prop_dir / f"{meta['prop_basename']}_celltype_proportion_{cohort}.csv"
            if not fp.exists():
                raise FileNotFoundError(
                    f"Missing {fp}. Run --step props for train:true types, "
                    f"or ensure proportion CSVs exist for {short}."
                )
            df = pd.read_csv(fp)
            tid = df.columns[0]
            frames[short] = df.set_index(tid)[meta["prop_column"]]

        common = None
        for s in frames:
            common = frames[s].index if common is None else common.intersection(frames[s].index)

        for t in common:
            t = str(t)
            if t not in tile_to_ind:
                continue
            barcode, _ = _tile_barcode_region(t)
            sample_id = tile_to_sample[t]
            rec = {
                "tile_id": t,
                "barcode": barcode,
                "sample_id": sample_id,
                "slide_id": _slide_id(sample_id, cohort, cfg),
                "individual_id": tile_to_ind[t],
                "cohort": cohort,
            }
            for short in targets:
                rec[short] = float(frames[short].loc[t])
            rows.append(rec)

    df = pd.DataFrame(rows)
    print(
        f"Tile-level CARD props: {len(df)} tiles, "
        f"{df['individual_id'].nunique()} individuals, "
        f"{df['slide_id'].nunique()} slides"
    )
    return df


def compute_patient_metrics(tile_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Prevalence (mean) + two-stage Moran's I per individual × cell type."""
    targets = list(cfg["cell_type_order"])
    min_spots = int(cfg.get("moran", {}).get("min_spots", 10))
    records = []

    for ind, g in tile_df.groupby("individual_id"):
        # Attach array coordinates once per individual
        pos_cache: dict[str, pd.DataFrame | None] = {}
        rows_idx, arr_r, arr_c = [], [], []
        g = g.reset_index(drop=True)
        for i, row in g.iterrows():
            cache_key = f"{row['cohort']}::{row['sample_id']}"
            if cache_key not in pos_cache:
                pos_cache[cache_key] = load_positions(row["sample_id"], row["cohort"], cfg)
            pos = pos_cache[cache_key]
            if pos is None:
                continue
            bc = row["barcode"]
            hit = pos[pos["barcode"] == bc]
            if hit.empty:
                hit = pos[pos["barcode"] == bc.replace("-", ".")]
            if hit.empty:
                continue
            rows_idx.append(i)
            arr_r.append(float(hit.iloc[0]["array_row"]))
            arr_c.append(float(hit.iloc[0]["array_col"]))

        g_coords = g.loc[rows_idx].copy() if rows_idx else g.iloc[0:0].copy()
        if len(g_coords):
            g_coords["array_row"] = arr_r
            g_coords["array_col"] = arr_c

        for ct in targets:
            prev = float(g[ct].mean())
            if len(g_coords) >= min_spots:
                mi, n_used, n_slides = two_stage_morans_i(
                    g_coords, value_col=ct, min_spots=min_spots
                )
            else:
                mi, n_used, n_slides = np.nan, 0, 0
            records.append({
                "Individual": ind,
                "cell_type": ct,
                "prevalence": prev,
                "morans_I": mi,
                "n_tiles": int(len(g)),
                "n_tiles_with_coords": int(len(g_coords)),
                "n_tiles_in_moran": int(n_used),
                "n_slides_in_moran": int(n_slides),
            })

    out = pd.DataFrame(records)
    print(
        f"Patient metrics: {len(out)} rows; "
        f"Moran non-null={out['morans_I'].notna().sum()}"
    )
    return out


def load_combined_r_table(cfg: dict) -> pd.DataFrame:
    targets = _all_targets(cfg)
    frames = []
    for short, meta in targets.items():
        path = _default_metrics_path(cfg, short, meta)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing Combined LOIO metrics for {short}: {path}\n"
                f"Train with --step train or set metrics_csv in the config."
            )
        df = pd.read_csv(path)
        col = "Individual" if "Individual" in df.columns else "Fold"
        frames.append(pd.DataFrame({
            "Individual": df[col].astype(str),
            "cell_type": short,
            "Pearson": df["Pearson"].astype(float),
            "Spearman": df["Spearman"].astype(float),
            "n_test_samples": df["n_test_samples"],
        }))
        print(f"  loaded metrics {short}: {path}")
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 5. Plots (11 panels: 5 prevalence + 5 Moran + 1 boxplot)
# ---------------------------------------------------------------------------

def make_plots(merged: pd.DataFrame, cfg: dict) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import linregress

    out_dir = cfg["_resolved"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / "patient_level_r_prevalence_moran.csv", index=False)

    order = cfg["cell_type_order"]
    targets = _all_targets(cfg)
    colors = {k: targets[k]["color"] for k in order}
    labels = {k: targets[k]["label"] for k in order}
    ylabel = cfg["plotting"]["ylabel"]
    dpi = int(cfg["plotting"].get("dpi", 300))

    def fmt_p(p: float) -> str:
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"

    def style_axes(ax, title=None):
        if title is not None:
            ax.set_title(title, fontsize=26, fontweight="bold", color="black", pad=12)
        ax.tick_params(axis="both", labelsize=20, labelcolor="black", width=3, length=6)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontweight("bold")
            lab.set_color("black")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(5)
            spine.set_color("black")
        ax.grid(True, alpha=0.7, linestyle="--", linewidth=2)

    def scatter_with_fit(sub, xcol, xlabel, out_stem, color, title):
        sub = sub.dropna(subset=[xcol, "Pearson"]).copy()
        fig, ax = plt.subplots(figsize=(6.8, 6.0))
        ax.scatter(
            sub[xcol], sub["Pearson"], s=90, c=color, alpha=0.9,
            edgecolors="black", linewidths=1.2, zorder=3,
        )
        if len(sub) >= 3:
            slope, intercept, r_val, p_val, _ = linregress(sub[xcol], sub["Pearson"])
            xs = np.linspace(sub[xcol].min(), sub[xcol].max(), 100)
            ax.plot(xs, intercept + slope * xs, color="black", lw=3, ls="--", zorder=2)
            ax.text(
                0.04, 0.96, f"r = {r_val:.3f}\np = {fmt_p(p_val)}",
                transform=ax.transAxes, va="top", ha="left",
                fontsize=22, fontweight="bold", color="black",
                bbox=dict(
                    boxstyle="round,pad=0.35", facecolor="white", alpha=0.92,
                    edgecolor="black", linewidth=2,
                ),
            )
        ax.set_xlabel(xlabel, fontsize=20, fontweight="bold", color="black", labelpad=8)
        ax.set_ylabel(ylabel, fontsize=20, fontweight="bold", color="black", labelpad=8)
        ax.axhline(0, color="0.7", lw=1.5, zorder=1)
        style_axes(ax, title=title)
        fig.tight_layout()
        fig.savefig(out_dir / f"{out_stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
        print("wrote", out_stem)

    for ct in order:
        stem = ct.replace("-", "")
        scatter_with_fit(
            merged[merged["cell_type"] == ct],
            "prevalence",
            cfg["plotting"]["prevalence_xlabel"],
            f"scatter_r_vs_prevalence_{stem}",
            colors[ct],
            labels[ct],
        )
        scatter_with_fit(
            merged[merged["cell_type"] == ct],
            "morans_I",
            cfg["plotting"]["moran_xlabel"],
            f"scatter_r_vs_moranI_{stem}",
            colors[ct],
            labels[ct],
        )

    plot_df = merged.copy()
    plot_df["cell_type_label"] = plot_df["cell_type"].map(labels)
    label_order = [labels[c] for c in order]
    palette = {labels[c]: colors[c] for c in order}

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    sns.boxplot(
        data=plot_df, x="cell_type_label", y="Pearson", hue="cell_type_label",
        order=label_order, hue_order=label_order, palette=palette, ax=ax,
        showfliers=False, linewidth=3, width=0.55, legend=False,
        boxprops=dict(edgecolor="black", linewidth=3),
        whiskerprops=dict(color="black", linewidth=3),
        capprops=dict(color="black", linewidth=3),
        medianprops=dict(color="black", linewidth=3.5),
    )
    sns.stripplot(
        data=plot_df, x="cell_type_label", y="Pearson", order=label_order,
        color="black", size=7, alpha=0.65, jitter=0.18, ax=ax,
        edgecolor="black", linewidth=0.8,
    )
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=20, fontweight="bold", color="black", labelpad=8)
    ax.axhline(0, color="0.7", lw=1.5)
    style_axes(ax, title=None)
    ax.tick_params(axis="x", rotation=20, labelsize=18)
    for lab in ax.get_xticklabels():
        lab.set_fontweight("bold")
        lab.set_color("black")
    ax.set_ylim(min(plot_df["Pearson"].min() - 0.08, -0.15), plot_df["Pearson"].max() + 0.08)
    fig.tight_layout()
    fig.savefig(
        out_dir / "boxplot_combined_pearson_5celltypes.png",
        dpi=dpi, bbox_inches="tight", pad_inches=0.25,
    )
    plt.close(fig)
    print("wrote boxplot_combined_pearson_5celltypes")

    summary = (
        merged.groupby("cell_type", as_index=False)
        .agg(
            mean_r=("Pearson", "mean"),
            mean_prevalence=("prevalence", "mean"),
            mean_moran=("morans_I", "mean"),
            n=("Pearson", "count"),
        )
    )
    summary.to_csv(out_dir / "celltype_mean_summary.csv", index=False)
    print(summary)


def run_metrics_and_plots(cfg: dict) -> None:
    out_dir = cfg["_resolved"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tile_df = collect_tile_level_card_props(cfg)
    tile_df.to_csv(out_dir / "tile_level_card_props.csv", index=False)
    patient_m = compute_patient_metrics(tile_df, cfg)
    patient_m.to_csv(out_dir / "patient_prevalence_moran.csv", index=False)
    r_df = load_combined_r_table(cfg)
    merged = r_df.merge(patient_m, on=["Individual", "cell_type"], how="inner")
    print(f"Merged scatter table: {len(merged)} rows")
    make_plots(merged, cfg)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Fine cell-type predictivity vs CARD prevalence / Moran's I"
    )
    p.add_argument("--config", type=Path, required=True, help="YAML config (see *.example.yaml)")
    p.add_argument(
        "--step",
        choices=["props", "features", "train", "plots", "all"],
        default="all",
    )
    p.add_argument("--rounds", type=int, default=None, help="Override xgboost.num_boost_round")
    args = p.parse_args()

    cfg = load_config(args.config)
    out_dir = cfg["_resolved"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"cancer={cfg.get('cancer')}  out_dir={out_dir}")

    if args.step in ("props", "all"):
        build_subtype_proportion_csvs(cfg)
    if args.step in ("features", "all"):
        build_subtype_feature_pts(cfg)
    if args.step in ("train", "all"):
        for short, meta in cfg["fine_types"].items():
            if not meta.get("train", False):
                continue
            metrics = _default_metrics_path(cfg, short, {**meta, "is_parent": False, "key": meta["key"]})
            if metrics.exists():
                print(f"Skip training {meta['key']}, exists: {metrics}")
            else:
                train_combined_loio(cfg, meta["key"], num_boost_round=args.rounds)
    if args.step in ("plots", "all"):
        run_metrics_and_plots(cfg)


if __name__ == "__main__":
    main()
