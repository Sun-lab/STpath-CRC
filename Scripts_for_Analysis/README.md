# Scripts for Analysis

Downstream analyses and figure-generation scripts for STpath-CRC.  
Run these **after** the training workflow in `../Workflow/` (data prep → CARD → features → XGBoost).

Scripts are numbered in **manuscript order**. Each step lists the script(s) and the main / SI panels they support.

---

## Pipeline at a glance

| Step | What it does | Script(s) | Figures |
|---:|---|---|---|
| 1 | scRNA-seq reference, markers, CARD validation context | `01_scRNAseq_reference_analysis.py` | Fig. 2 |
| 2 | Fine subtypes vs pan-APC: LOIO *r*, CARD prevalence, Moran’s *I* | `02_fine_celltype_prevalence_moran/` | Fig. S1 |
| 3 | Foundation-feature UMAP + contribution / complementarity | `03_feature_umap_and_contribution.py` | Fig. 3, S2–S4 |
| 4 | Classical ML vs XGBoost for all five cell types | `04_ml_model_comparison_all_celltypes.py` | Fig. 3B–C |
| 5 | Combined / single-encoder LOIO performance (CRC) | `05_xgboost_loio_comparison_crc.py` | Fig. 4 |
| 6 | ST-Net–style DenseNet + multi-gene baseline | `06_baseline_stnet/` | Fig. 4C |
| 7 | DeepPT baseline | `07_baseline_deeppt/` | Fig. 4C |
| 8 | Gene-expression panels & pan-APC related SI plots | `08_gene_expression_and_panAPC_panels.py` | Fig. S2 |
| 9 | Cohort mixing (iLISI) on embeddings | `09_lisi_batch_effect.py` | Fig. S5 |
| 10 | Within-sample (naive) CV vs LOIO | `10_naive_cv_performance.py` | Fig. S5 |
| 11 | Soft tissue segmentation from predicted proportions | `11_soft_segmentation.py` | Fig. S8 |
| 12 | Prediction consistency / robustness | `12_consistency_analysis.py` | Fig. 5 related |
| 13 | TCGA bulk RNA-seq vs STpath (MuSiC) | `13_tcga_bulk_music_validation.py` | Fig. S9 |
| 14 | TCGA distance-based Cox models | `14_tcga_cox_forest_distances.R` | Fig. 5C |
| 15 | TCGA-COAD WSI spatial summaries | `15_tcga_coad_spatial_analysis.py` | Fig. 5–6 |
| 16 | Breast LOIO comparison (see also STpath-BRCA) | `16_xgboost_loio_comparison_breast.py` | Fig. 6 |
| 17 | Important Combined features (CRC) | `17_important_features_crc.py` | Data S |
| 18 | Important Combined features (breast) | `18_important_features_breast.py` | Data S |

Schematic / workflow panels (Fig. 1, S13–S15) are under `../Figures/` and do not need separate analysis scripts here. Breast-only SI panels (S10, S16–S17) are maintained in the BRCA repository.

---

## Step details

### 1 — scRNA-seq reference (`01_…`)
Process the colorectal scRNA-seq reference, annotate major lineages, and support CARD marker / deconvolution validation for Figure 2.

### 2 — Fine cell-type prevalence & Moran’s *I* (`02_…/`)
YAML-configurable pipeline for CRC and BC:

```bash
cd 02_fine_celltype_prevalence_moran
cp config_crc.example.yaml config.yaml   # or config_bc.example.yaml
python run_fine_celltype_analysis.py --config config.yaml --step plots
```

See `02_fine_celltype_prevalence_moran/README.md` for the two-stage Moran definition and BC checklist.

### 3–5 — Features, classical ML, CRC LOIO (`03_`–`05_`)
UMAP of foundation embeddings (with/without important features), classical ML benchmarks, and main CRC XGBoost LOIO comparison across encoders and the Combined model.

### 6–7 — External-style baselines (`06_`, `07_`)
ST-Net–like DenseNet-121 + multi-output MLP, and DeepPT, trained under the same LOIO splits for fair comparison on gene / cell-type targets.

### 8–11 — SI diagnostics (`08_`–`11_`)
Gene-expression examples, iLISI cohort mixing, naive within-sample CV, and soft segmentation heatmaps.

### 12–15 — Consistency & TCGA (`12_`–`15_`)
Robustness checks, bulk MuSiC concordance, Cox models on directed spatial distances, and TCGA-COAD slide-level analyses.

### 16–18 — Breast transfer & feature tables (`16_`–`18_`)
Breast LOIO summary plots (full BRCA workflow lives in STpath-BRCA) and export of important Combined features.

---

## Directory tree

```
Scripts_for_Analysis/
├── README.md
├── 01_scRNAseq_reference_analysis.py
├── 02_fine_celltype_prevalence_moran/
│   ├── README.md
│   ├── run_fine_celltype_analysis.py
│   ├── config_crc.example.yaml
│   └── config_bc.example.yaml
├── 03_feature_umap_and_contribution.py
├── 04_ml_model_comparison_all_celltypes.py
├── 05_xgboost_loio_comparison_crc.py
├── 06_baseline_stnet/
├── 07_baseline_deeppt/
├── 08_gene_expression_and_panAPC_panels.py
├── 09_lisi_batch_effect.py
├── 10_naive_cv_performance.py
├── 11_soft_segmentation.py
├── 12_consistency_analysis.py
├── 13_tcga_bulk_music_validation.py
├── 14_tcga_cox_forest_distances.R
├── 15_tcga_coad_spatial_analysis.py
├── 16_xgboost_loio_comparison_breast.py
├── 17_important_features_crc.py
└── 18_important_features_breast.py
```

## Prerequisites

1. Finish `../Workflow/` Steps A–C (and D if running TCGA scripts).
2. Point hard-coded data roots inside scripts (or YAML for step 2) to your local paths.
3. Typical Python stack: `torch`, `xgboost`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `scanpy` / `anndata` as needed; R scripts need `survival`, `dplyr`, `ggplot2`.

## Notes

- Training tensors and model checkpoints stay **outside** this repo (large files).
- Step 2 is the recommended entry point for breast-cancer collaborators who only need to reproduce fine-subtype prevalence / Moran analyses with their own CARD labels.
