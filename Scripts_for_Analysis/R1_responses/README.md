# Reviewer-response analysis scripts (CRC)

Scripts added during Science Advances revision rounds. Large intermediate
feature tensors / model checkpoints are **not** stored here — point paths
inside each script (or a local config) to your data root.

| Folder / file | Reviewer topic |
|---|---|
| `R1_M2_STpath_vs_MuSiC.py` | Bulk / deconvolution bridge |
| `R1_m4_complete_figure3_cell_types.py` | Expanded cell-type UMAP / Figure 3 |
| `R1_M5_LISI_Batch_Effect.py` | Batch-effect LISI diagnostics |
| `R1_M6_Figure5C_Cox_Forest.R` | TCGA Cox forest (Figure 5C) |
| `STNet/` | ST-Net–style DenseNet-121 + multi-gene MLP baseline |
| `DeepPT/` | DeepPT comparison plots / LOIO |
| `../R2_M1_FineType_Predictivity/` | Fine-type prevalence + Moran’s I (Major 1, R2) |

For the R2 finer cell-type analysis that breast-cancer coauthors will re-run,
see **`../R2_M1_FineType_Predictivity/README.md`**.
