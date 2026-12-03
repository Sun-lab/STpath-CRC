#!/usr/bin/env python3
"""
DeepPT-style gene expression prediction on CRC Visium ResNet50 features.

Architecture (Hoang et al., Nature Cancer 2024):
  - Autoencoder: 2048 -> 512 bottleneck -> 2048
  - MLP: 512 -> 512 hidden -> n_genes

Protocol matches ResNet50 simplified CV in COAD_GeneExpression_Prediction.py:
  for each of 180 genes, leave out the Virchow2 median-correlation individual,
  train AE+MLP on remaining individuals, report Pearson r on held-out tiles.

Outputs:
  Gene_Expression_Prediction/180genes_DeepPT_regular_correlations.csv
  Gene_Expression_Prediction/180genes_DeepPT_partial_correlations_clr.csv
  Figures/baseline_deeppt/results/...
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path("/Users/scui2/ST/Colorectal_Cancer_HE_patches/Gene_Expression_Prediction")
OUT_DIR = Path("/Users/scui2/Desktop/STpath_COAD/Figures/baseline_deeppt")
RESULTS = OUT_DIR / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

RESNET_PT = BASE / "combined_features_Predictor_genes_ResNet50.pt"
VIRCHOW2_CSV = BASE / "180genes_regular_correlations.csv"
N_GENES = 180
EXCLUDED = {"SU-15-27301-B1", "SU-16-02468-B1"}

# Training hyperparams (DeepPT-like; tuned for MPS runtime)
AE_EPOCHS = 25
MLP_EPOCHS = 40
BATCH_SIZE = 4096
AE_LR = 1e-3
MLP_LR = 1e-3
LATENT = 512
HIDDEN = 512
SEED = 42
AE_MAX_TILES = 40000  # subsample for AE speed; still >> DeepPT slide counts
MLP_MAX_TILES = 60000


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


class AutoEncoder(nn.Module):
    """DeepPT AE: 2048 -> 512 -> 2048."""

    def __init__(self, input_dim: int = 2048, latent_dim: int = LATENT):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encode(x))


class GeneMLP(nn.Module):
    """DeepPT MLP: 512 -> 512 -> n_genes."""

    def __init__(self, input_dim: int = LATENT, hidden_dim: int = HIDDEN, n_genes: int = N_GENES):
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


def partial_correlation_clr(y_true: np.ndarray, y_pred: np.ndarray, cell_props: np.ndarray) -> float:
    """Partial Pearson r controlling for CLR cell proportions (match STpath script)."""
    from sklearn.linear_model import LinearRegression

    if len(y_true) < 5:
        return 0.0
    clr = clr_transform(cell_props)
    lr_y = LinearRegression().fit(clr, y_true)
    lr_p = LinearRegression().fit(clr, y_pred)
    ry = y_true - lr_y.predict(clr)
    rp = y_pred - lr_p.predict(clr)
    if np.std(ry) < 1e-12 or np.std(rp) < 1e-12:
        return 0.0
    r, _ = pearsonr(ry, rp)
    return float(r) if not np.isnan(r) else 0.0


def subsample_idx(n: int, max_n: int, seed: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n)
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False))


@torch.no_grad()
def encode_all(ae: AutoEncoder, X: torch.Tensor, device: torch.device, batch: int = BATCH_SIZE) -> torch.Tensor:
    ae.eval()
    outs = []
    for i in range(0, len(X), batch):
        xb = X[i : i + batch].to(device)
        outs.append(ae.encode(xb).cpu())
    return torch.cat(outs, dim=0)


def train_ae(X_train: torch.Tensor, device: torch.device, seed: int) -> AutoEncoder:
    set_seed(seed)
    idx = subsample_idx(len(X_train), AE_MAX_TILES, seed)
    X_sub = X_train[idx]
    ds = TensorDataset(X_sub)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    ae = AutoEncoder(input_dim=X_train.shape[1], latent_dim=LATENT).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=AE_LR)
    loss_fn = nn.MSELoss()

    ae.train()
    for epoch in range(AE_EPOCHS):
        total = 0.0
        n = 0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            recon = ae(xb)
            loss = loss_fn(recon, xb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    AE epoch {epoch+1}/{AE_EPOCHS}  mse={total/max(n,1):.5f}")
    return ae


def train_mlp(
    Z_train: torch.Tensor,
    Y_train: torch.Tensor,
    device: torch.device,
    seed: int,
) -> GeneMLP:
    set_seed(seed)
    idx = subsample_idx(len(Z_train), MLP_MAX_TILES, seed)
    Z_sub = Z_train[idx]
    Y_sub = Y_train[idx]
    ds = TensorDataset(Z_sub, Y_sub)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    mlp = GeneMLP(input_dim=Z_train.shape[1], hidden_dim=HIDDEN, n_genes=Y_train.shape[1]).to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=MLP_LR)
    loss_fn = nn.MSELoss()

    mlp.train()
    for epoch in range(MLP_EPOCHS):
        total = 0.0
        n = 0
        for zb, yb in loader:
            zb = zb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = mlp(zb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(zb)
            n += len(zb)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    MLP epoch {epoch+1}/{MLP_EPOCHS}  mse={total/max(n,1):.5f}")
    return mlp


def median_sample_map(virchow2_csv: Path, gene_names: list[str]) -> dict[str, str]:
    v = pd.read_csv(virchow2_csv, index_col=0)
    out = {}
    for gene in gene_names:
        if gene not in v.columns:
            continue
        g = v[gene].dropna()
        if len(g) == 0:
            continue
        med = g.median()
        out[gene] = (g - med).abs().idxmin()
    return out


def main() -> None:
    t0 = time.time()
    device = get_device()
    set_seed(SEED)
    print(f"Device: {device}")
    print(f"Loading {RESNET_PT} ...")

    ds = torch.load(RESNET_PT, weights_only=False, map_location="cpu")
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

    print(f"Tiles: {len(individual_ids)} | Genes: {len(gene_names)} | Feat dim: {features.shape[1]}")
    print(f"Individuals: {len(set(individual_ids))}")

    med_map = median_sample_map(VIRCHOW2_CSV, gene_names)
    print(f"Median-sample map genes: {len(med_map)}")

    # Group genes by held-out individual (matches ResNet50 simplified CV)
    genes_by_target: dict[str, list[str]] = defaultdict(list)
    for gene in gene_names:
        if gene in med_map:
            genes_by_target[med_map[gene]].append(gene)

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    regular = {g: np.nan for g in gene_names}
    partial = {g: np.nan for g in gene_names}

    checkpoint_path = RESULTS / "deeppt_checkpoint.json"
    if checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())
        regular.update(ckpt.get("regular", {}))
        partial.update(ckpt.get("partial", {}))
        print(f"Resumed checkpoint with {sum(1 for v in regular.values() if not np.isnan(v))} genes done")

    targets = sorted(genes_by_target.keys())
    for fold_i, target in enumerate(targets, 1):
        genes_here = genes_by_target[target]
        # Skip if all genes for this target already done
        if all(not np.isnan(regular[g]) for g in genes_here):
            print(f"[{fold_i}/{len(targets)}] Skip {target} (done)")
            continue

        print(f"\n[{fold_i}/{len(targets)}] Hold out {target} | n_genes={len(genes_here)}")
        train_mask = individual_ids_arr != target
        test_mask = individual_ids_arr == target
        n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
        print(f"  train tiles={n_train}  test tiles={n_test}")
        if n_test < 2:
            for g in genes_here:
                regular[g] = 0.0
                partial[g] = 0.0
            continue

        X_train = features[train_mask]
        X_test = features[test_mask]
        Y_train = expr[train_mask]
        Y_test = expr[test_mask]
        props_test = cell_props[test_mask].numpy()

        print("  Training AE ...")
        ae = train_ae(X_train, device, seed=SEED + fold_i)
        print("  Encoding ...")
        Z_train = encode_all(ae, X_train, device)
        Z_test = encode_all(ae, X_test, device)

        print("  Training MLP (all 180 genes, multi-task) ...")
        mlp = train_mlp(Z_train, Y_train, device, seed=SEED + 1000 + fold_i)

        mlp.eval()
        with torch.no_grad():
            # predict in batches
            preds = []
            for i in range(0, len(Z_test), BATCH_SIZE):
                zb = Z_test[i : i + BATCH_SIZE].to(device)
                preds.append(mlp(zb).cpu())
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
            print(f"  {g}: r={r:.4f}  partial={pr:.4f}")

        # checkpoint
        checkpoint_path.write_text(
            json.dumps({"regular": regular, "partial": partial}, indent=2)
        )

        # free memory
        del ae, mlp, X_train, X_test, Y_train, Y_test, Z_train, Z_test
        if device.type == "mps":
            torch.mps.empty_cache()

    # Fill any missing
    for g in gene_names:
        if np.isnan(regular[g]):
            regular[g] = 0.0
            partial[g] = 0.0

    regular_df = pd.DataFrame([[regular[g] for g in gene_names]], columns=gene_names, index=["DeepPT"])
    partial_df = pd.DataFrame([[partial[g] for g in gene_names]], columns=gene_names, index=["DeepPT"])

    out_reg = BASE / "180genes_DeepPT_regular_correlations.csv"
    out_par = BASE / "180genes_DeepPT_partial_correlations_clr.csv"
    regular_df.to_csv(out_reg)
    partial_df.to_csv(out_par)
    regular_df.to_csv(RESULTS / "180genes_DeepPT_regular_correlations.csv")
    partial_df.to_csv(RESULTS / "180genes_DeepPT_partial_correlations_clr.csv")

    # Summary vs ResNet50
    rn = pd.read_csv(BASE / "180genes_ResNet50_regular_correlations.csv", index_col=0).iloc[0, :N_GENES]
    deep = regular_df.iloc[0]
    common = [g for g in gene_names if g in rn.index]
    summary = {
        "n_genes": len(common),
        "DeepPT_median_r": float(np.median([deep[g] for g in common])),
        "DeepPT_mean_r": float(np.mean([deep[g] for g in common])),
        "ResNet50_median_r": float(np.median([rn[g] for g in common])),
        "ResNet50_mean_r": float(np.mean([rn[g] for g in common])),
        "elapsed_min": (time.time() - t0) / 60,
        "device": str(device),
        "ae_epochs": AE_EPOCHS,
        "mlp_epochs": MLP_EPOCHS,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {out_reg}")
    print(f"Saved: {out_par}")


if __name__ == "__main__":
    main()
