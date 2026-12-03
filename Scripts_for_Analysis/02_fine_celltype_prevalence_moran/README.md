# Fine cell-type predictivity vs CARD prevalence / Moran’s I

When are fine immune subtypes (B, myeloid, plasma, mast) recoverable from H&E, relative to the aggregated **pan-APC** target?

## Outputs

For each individual × cell type:

| Quantity | Definition |
|---|---|
| Combined LOIO Pearson *r* | Held-out individual correlation (Combined multi-foundation XGBoost) |
| CARD prevalence | Mean spot-level CARD proportion over HQ training spots |
| Moran’s *I* | Two-stage spatial autocorrelation of the CARD proportion field |

Figures: 5 prevalence scatters, 5 Moran scatters, 1 Combined Pearson boxplot.  
Tables: `patient_level_r_prevalence_moran.csv` and related summaries.

## Moran’s *I* (keep identical for CRC and BC)

1. Binary **queen** contiguity on Visium `array_row` / `array_col`.
2. **Stage 1:** compute *I* per slide on that slide’s shared array grid (all regions of the slide).
3. **Stage 2:** individual-level *I* = spot-count–weighted mean across slides.

## Run

```bash
cp config_crc.example.yaml config.yaml   # or config_bc.example.yaml
# edit paths / CARD column names

# metrics already exist → prevalence / Moran / plots only
python run_fine_celltype_analysis.py --config config.yaml --step plots

# full rebuild
python run_fine_celltype_analysis.py --config config.yaml --step all
```

### Breast cancer

Start from `config_bc.example.yaml`. Remap `card_cols` / proportion names to your CARD vocabulary; point `metrics_csv` at existing Combined LOIO CSVs when available (`train: false`) so you only recompute prevalence, Moran, and plots.

### Dependencies

`numpy`, `pandas`, `pyyaml`, `scipy`, `matplotlib`, `seaborn`; for training also `torch`, `xgboost`, `scikit-learn`, `openpyxl`. HEST-style positions need `anndata`.
