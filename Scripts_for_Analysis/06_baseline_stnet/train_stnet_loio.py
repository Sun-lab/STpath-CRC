#!/usr/bin/env python3
"""ST-Net-style gene expression prediction on CRC Visium DenseNet-121 features.

ST-Net (He et al., Nat Biomed Eng 2020) uses DenseNet-121 on histology patches
to predict spot-level expression. Official breast-cancer weights are not used
(domain mismatch). We extract ImageNet DenseNet-121 features and train a dense
prediction head under the same simplified LOIO protocol as DeepPT-style / ResNet50
in Fig. 4C (leave out the Virchow2 median-correlation individual per gene).
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, TensorDataset

BASE = Path("/Users/scui2/ST/Colorectal_Cancer_HE_patches")
GEP = BASE / "Gene_Expression_Prediction"
DN_PT = GEP / "combined_features_Predictor_genes_DenseNet121.pt"
VIRCHOW2_CSV = GEP / "180genes_regular_correlations.csv"
OUT_DIR = Path("/Users/scui2/Desktop/STpath_COAD/Figures/baseline_stnet")
RESULTS = OUT_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

N_GENES = 180
EXCLUDED = {"SU-15-27301-B1", "SU-16-02468-B1"}
EPOCHS = 40
BATCH_SIZE = 4096
LR = 1e-3
HIDDEN = 512
SEED = 42
MAX_TILES = 60000


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class STNetHead(nn.Module):
    def __init__(self, input_dim: int = 1024, hidden_dim: int = HIDDEN, n_genes: int = N_GENES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, n_genes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def clr_transform(proportions: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    p = proportions + epsilon
    gm = np.exp(np.mean(np.log(p), axis=1, keepdims=True))
    return np.log(p / gm)


def _ols_resid(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return y - X1 @ beta


def partial_correlation_clr(y_true: np.ndarray, y_pred: np.ndarray, cell_props: np.ndarray) -> float:
    if len(y_true) < 5:
        return 0.0
    clr = clr_transform(cell_props)
    ry = _ols_resid(clr, y_true)
    rp = _ols_resid(clr, y_pred)
    if np.std(ry) < 1e-12 or np.std(rp) < 1e-12:
        return 0.0
    r, _ = pearsonr(ry, rp)
    return float(r) if not np.isnan(r) else 0.0


def subsample_idx(n: int, max_n: int, seed: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


def train_head(X_train: torch.Tensor, Y_train: torch.Tensor, device: torch.device, seed: int) -> STNetHead:
    set_seed(seed)
    idx = subsample_idx(len(X_train), MAX_TILES, seed)
    ds = TensorDataset(X_train[idx], Y_train[idx])
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    model = STNetHead(input_dim=X_train.shape[1], hidden_dim=HIDDEN, n_genes=Y_train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    epoch {epoch+1}/{EPOCHS}  mse={total/max(n,1):.5f}", flush=True)
    return model


def read_gene_matrix_csv(path: Path) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Return (gene_names, {row_id: {gene: value}})."""
    with path.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        genes = header[1:]
        rows: dict[str, dict[str, float]] = {}
        for row in reader:
            rid = row[0]
            vals = {}
            for g, v in zip(genes, row[1:]):
                try:
                    vals[g] = float(v) if v not in ("", "nan", "NaN") else np.nan
                except ValueError:
                    vals[g] = np.nan
            rows[rid] = vals
    return genes, rows


def write_one_row_csv(path: Path, row_name: str, gene_names: list[str], values: dict[str, float]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + gene_names)
        w.writerow([row_name] + [values[g] for g in gene_names])


def median_sample_map(virchow2_csv: Path, gene_names: list[str]) -> dict[str, str]:
    genes, rows = read_gene_matrix_csv(virchow2_csv)
    out = {}
    for gene in gene_names:
        if gene not in genes:
            continue
        pairs = [(rid, vals[gene]) for rid, vals in rows.items() if gene in vals and not np.isnan(vals[gene])]
        if not pairs:
            continue
        vals = np.array([v for _, v in pairs], dtype=float)
        med = float(np.median(vals))
        best = min(pairs, key=lambda kv: abs(kv[1] - med))[0]
        out[gene] = best
    return out


def main() -> None:
    t0 = time.time()
    device = get_device()
    set_seed(SEED)
    print(f"Device: {device}", flush=True)
    if not DN_PT.exists():
        raise FileNotFoundError(f"Missing DenseNet features: {DN_PT}")

    print(f"Loading {DN_PT} ...", flush=True)
    ds = torch.load(DN_PT, weights_only=False, map_location="cpu")
    features = ds["features"].float()
    individual_ids = list(ds["individual_ids"])
    expr = ds["expression_300genes"].float()[:, :N_GENES]
    gene_names = list(ds["expression_300genes_names"][:N_GENES])
    cell_props = ds["cell_proportions"].float()

    valid = [i for i, ind in enumerate(individual_ids) if ind not in EXCLUDED]
    features = features[valid]
    individual_ids = [individual_ids[i] for i in valid]
    expr = expr[valid]
    cell_props = cell_props[valid]
    individual_ids_arr = np.array(individual_ids)

    print(
        f"Tiles: {len(individual_ids)} | Genes: {len(gene_names)} | Feat dim: {features.shape[1]}",
        flush=True,
    )

    med_map = median_sample_map(VIRCHOW2_CSV, gene_names)
    genes_by_target: dict[str, list[str]] = defaultdict(list)
    for gene in gene_names:
        if gene in med_map:
            genes_by_target[med_map[gene]].append(gene)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    regular = {g: np.nan for g in gene_names}
    partial = {g: np.nan for g in gene_names}
    checkpoint_path = RESULTS / "stnet_checkpoint.json"
    if checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())
        regular.update({k: float(v) for k, v in ckpt.get("regular", {}).items()})
        partial.update({k: float(v) for k, v in ckpt.get("partial", {}).items()})
        print(
            f"Resumed checkpoint with {sum(1 for v in regular.values() if not np.isnan(v))} genes done",
            flush=True,
        )

    targets = sorted(genes_by_target.keys())
    for fold_i, target in enumerate(targets, 1):
        genes_here = genes_by_target[target]
        if all(not np.isnan(regular[g]) for g in genes_here):
            print(f"[{fold_i}/{len(targets)}] Skip {target} (done)", flush=True)
            continue

        test_mask = individual_ids_arr == target
        train_mask = ~test_mask
        n_test = int(test_mask.sum())
        n_train = int(train_mask.sum())
        print(
            f"[{fold_i}/{len(targets)}] holdout={target} train={n_train} test={n_test} genes={len(genes_here)}",
            flush=True,
        )
        if n_test < 30 or n_train < 100:
            for g in genes_here:
                regular[g] = 0.0
                partial[g] = 0.0
            continue

        X_train = features[train_mask]
        Y_train = expr[train_mask]
        X_test = features[test_mask]
        Y_test = expr[test_mask]
        props_test = cell_props[test_mask].numpy()

        print("  Training ST-Net head ...", flush=True)
        model = train_head(X_train, Y_train, device, seed=SEED + 1000 + fold_i)
        model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(X_test), BATCH_SIZE):
                xb = X_test[i : i + BATCH_SIZE].to(device)
                preds.append(model(xb).cpu())
            Y_pred = torch.cat(preds, dim=0).numpy()
        Y_true = Y_test.numpy()

        for g in genes_here:
            j = gene_to_idx[g]
            yt = Y_true[:, j]
            yp = Y_pred[:, j]
            if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
                r = 0.0
            else:
                r, _ = pearsonr(yt, yp)
                r = float(r) if not np.isnan(r) else 0.0
            pr = partial_correlation_clr(yt, yp, props_test)
            regular[g] = r
            partial[g] = pr
            print(f"  {g}: r={r:.4f}  partial={pr:.4f}", flush=True)

        checkpoint_path.write_text(json.dumps({"regular": regular, "partial": partial}, indent=2))
        del model, X_train, X_test, Y_train, Y_test
        if device.type == "mps":
            torch.mps.empty_cache()

    for g in gene_names:
        if np.isnan(regular[g]):
            regular[g] = 0.0
            partial[g] = 0.0

    write_one_row_csv(GEP / "180genes_STNet_regular_correlations.csv", "ST-Net", gene_names, regular)
    write_one_row_csv(GEP / "180genes_STNet_partial_correlations_clr.csv", "ST-Net", gene_names, partial)
    write_one_row_csv(RESULTS / "180genes_STNet_regular_correlations.csv", "ST-Net", gene_names, regular)
    write_one_row_csv(RESULTS / "180genes_STNet_partial_correlations_clr.csv", "ST-Net", gene_names, partial)

    # comparisons
    _, rn_rows = read_gene_matrix_csv(GEP / "180genes_ResNet50_regular_correlations.csv")
    _, dp_rows = read_gene_matrix_csv(GEP / "180genes_DeepPT_regular_correlations.csv")
    rn = next(iter(rn_rows.values()))
    dp = next(iter(dp_rows.values()))
    common = [g for g in gene_names if g in rn]
    summary = {
        "n_genes": len(common),
        "STNet_median_r": float(np.median([regular[g] for g in common])),
        "STNet_mean_r": float(np.mean([regular[g] for g in common])),
        "DeepPT_median_r": float(np.median([dp[g] for g in common])),
        "ResNet50_median_r": float(np.median([rn[g] for g in common])),
        "elapsed_min": (time.time() - t0) / 60,
        "device": str(device),
        "epochs": EPOCHS,
        "protocol": "ST-Net-style DenseNet121 features + MLP head; matched simplified LOIO",
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
