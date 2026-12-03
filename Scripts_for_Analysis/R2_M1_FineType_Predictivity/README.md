# R2 Major 1 — Fine cell-type predictivity vs prevalence / Moran’s I

This folder reproduces the Science Advances R2 analysis that asks **when fine immune subtypes remain predictable from H&E**, relative to the aggregated **pan-APC** target.

It is written to be re-run for **colorectal (CRC)** and **breast (BC)** with only a YAML config change. **Keep the Moran definition identical across cancers.**

## What it produces

For each individual × cell type (default: pan-APC, B, Myeloid, Plasma, Mast):

| Quantity | Definition |
|---|---|
| Combined LOIO Pearson *r* | Held-out individual correlation from the Combined (multi-foundation) XGBoost model |
| CARD prevalence | Mean spot-level CARD proportion over HQ training spots of that individual |
| Moran’s *I* | Two-stage spatial autocorrelation of the CARD proportion field (see below) |

Figures (png):

- 5× `scatter_r_vs_prevalence_<celltype>.png` (with OLS fit + *r* / *p*)
- 5× `scatter_r_vs_moranI_<celltype>.png`
- 1× `boxplot_combined_pearson_5celltypes.png`

Tables:

- `patient_level_r_prevalence_moran.csv`
- `patient_prevalence_moran.csv`
- `tile_level_card_props.csv`
- `celltype_mean_summary.csv`

## Moran’s *I* (do not diverge between CRC and BC)

Matches the Supplementary Text:

1. **Weights.** Binary **queen** contiguity on Visium `array_row` / `array_col` (eight neighbors; \(w_{ss}=0\)).
2. **Stage 1 (within slide).** All retained spots from all regions of a slide are placed on that slide’s shared array grid; compute global Moran’s *I*. Require \(n_\ell \ge 10\) and nonzero variance.
3. **Stage 2 (within individual).** Individual-level *I* is the **spot-count–weighted mean** of slide-level *I* values.

Regions on the same slide share one coordinate system; slides are never pooled onto one fake grid.

## Quick start

```bash
# 1. Copy and edit a config
cp config_crc.example.yaml config.yaml   # or config_bc.example.yaml
# fill every /path/to/... entry; set CARD column names for your annotation

# 2a. Metrics CSVs already exist → only prevalence / Moran / plots
python run_finetype_predictivity.py --config config.yaml --step plots

# 2b. Full rebuild (props → features → Combined LOIO for train:true types → plots)
python run_finetype_predictivity.py --config config.yaml --step all
```

### Dependencies

`numpy`, `pandas`, `pyyaml`, `scipy`, `matplotlib`, `seaborn`, and for training: `torch`, `xgboost`, `scikit-learn`, `openpyxl`. HEST-style positions also need `anndata`.

### Breast-cancer coauthor checklist

1. Start from `config_bc.example.yaml`.
2. Remap `fine_types.*.card_cols` / `prop_column` to your breast CARD vocabulary.
3. Point `metrics_csv` to existing Combined LOIO CSVs when available (`train: false`) so you only recompute prevalence / Moran / plots.
4. Confirm Visium `array_row` / `array_col` loaders under `positions:` (spaceranger / CSV dir / h5ad).
5. Run `--step plots` first if LOIO metrics already exist; use `--step all` only when Plasma/Mast (or your new subtypes) still need Combined LOIO.

## Config knobs that matter

- `parent_cell_type` — aggregated immune target (pan-APC) and its Combined metrics path.
- `fine_types` — subtypes; set `train: true` only for types that still need Combined LOIO.
- `positions` — how to load Visium array coordinates per cohort.
- `moran.min_spots` — default 10 (SI).

## Relation to manuscript Figure S1

The 11 panels assembled as **Figure S1** in the R2 revision were generated from this pipeline (CRC Combined LOIO). BC should use the same code path so the prevalence / Moran definitions stay aligned.
