#!/usr/bin/env python3
"""Extract ImageNet DenseNet-121 features for CRC Visium tiles (ST-Net backbone).

Caches a .pt aligned to combined_features_Predictor_genes_ResNet50.pt tile order.
Single-process, resumable; avoids DataLoader multiprocessing issues on macOS/MPS.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchvision.models import DenseNet121_Weights, densenet121

BASE = Path("/Users/scui2/ST/Colorectal_Cancer_HE_patches")
REF_PT = BASE / "Gene_Expression_Prediction" / "combined_features_Predictor_genes_ResNet50.pt"
OUT_PT = BASE / "Gene_Expression_Prediction" / "combined_features_Predictor_genes_DenseNet121.pt"
PATCH_ROOTS = [
    BASE,
    Path("/Users/scui2/Desktop/FredHutch_Colorectal/HE_patches"),
]
OUT_DIR = Path("/Users/scui2/Desktop/STpath_COAD/Figures/baseline_stnet/results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
CHECKPOINT_EVERY = 512


def resolve_tile(tile_id: str) -> Path:
    folder = "_".join(tile_id.split("_")[1:])
    for root in PATCH_ROOTS:
        p = root / folder / f"{tile_id}.tif"
        if p.exists():
            return p
    raise FileNotFoundError(tile_id)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    t0 = time.time()
    device = get_device()
    print(f"Device: {device}", flush=True)

    print(f"Loading ref {REF_PT} ...", flush=True)
    ref = torch.load(REF_PT, weights_only=False, map_location="cpu")
    tile_ids = list(ref["tile_ids"])
    n = len(tile_ids)
    print(f"Tiles: {n}", flush=True)

    if OUT_PT.exists():
        cached = torch.load(OUT_PT, weights_only=False, map_location="cpu")
        if list(cached.get("tile_ids", [])) == tile_ids and cached["features"].shape == (n, 1024):
            if not torch.isnan(cached["features"]).any():
                print(f"Cache already complete: {OUT_PT}", flush=True)
                return

    weights = DenseNet121_Weights.IMAGENET1K_V1
    transform = weights.transforms()
    model = densenet121(weights=weights)
    model.classifier = torch.nn.Identity()
    model = model.to(device).eval()
    print("DenseNet121 ready", flush=True)

    feats = torch.full((n, 1024), float("nan"), dtype=torch.float32)
    ckpt_path = OUT_DIR / "densenet_features_partial.pt"
    start = 0
    if ckpt_path.exists():
        partial = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        if list(partial.get("tile_ids", [])) == tile_ids and partial["features"].shape == (n, 1024):
            feats = partial["features"]
            done = (~torch.isnan(feats[:, 0])).nonzero(as_tuple=False).flatten()
            start = int(done.max().item()) + 1 if len(done) else 0
            print(f"Resume from tile index {start}", flush=True)

    batch_imgs = []
    batch_idx = []

    def flush_batch() -> None:
        nonlocal batch_imgs, batch_idx
        if not batch_imgs:
            return
        xb = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            out = model(xb).float().cpu()
        for j, i in enumerate(batch_idx):
            feats[i] = out[j]
        batch_imgs = []
        batch_idx = []
        if device.type == "mps":
            torch.mps.empty_cache()

    for i in range(start, n):
        try:
            path = resolve_tile(tile_ids[i])
            img = Image.open(path).convert("RGB")
            batch_imgs.append(transform(img))
            batch_idx.append(i)
        except Exception as e:
            print(f"ERROR tile {i} {tile_ids[i]}: {e}", flush=True)
            raise

        if len(batch_imgs) >= BATCH_SIZE:
            flush_batch()

        processed = i + 1
        if processed % CHECKPOINT_EVERY == 0 or processed == n:
            flush_batch()
            torch.save({"tile_ids": tile_ids, "features": feats}, ckpt_path)
            elapsed = (time.time() - t0) / 60
            done_now = processed - start
            rate = done_now / max(time.time() - t0, 1)
            eta = (n - processed) / max(rate, 1e-6) / 60
            print(
                f"[{processed}/{n}] elapsed={elapsed:.1f}m eta={eta:.1f}m rate={rate:.1f}/s",
                flush=True,
            )

    flush_batch()
    if torch.isnan(feats).any():
        n_nan = int(torch.isnan(feats[:, 0]).sum())
        raise RuntimeError(f"{n_nan} tiles still NaN")

    out = {
        "tile_ids": tile_ids,
        "individual_ids": list(ref["individual_ids"]),
        "features": feats,
        "expression_300genes": ref["expression_300genes"],
        "expression_300genes_names": list(ref["expression_300genes_names"]),
        "cell_proportions": ref["cell_proportions"],
        "cell_proportion_names": list(ref["cell_proportion_names"]),
        "encoder": "DenseNet121_ImageNet",
        "note": "ST-Net-style backbone features (classifier removed)",
    }
    torch.save(out, OUT_PT)
    print(f"Saved {OUT_PT} shape={tuple(feats.shape)} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
