"""Recompute fold predictions from checkpoint folders, optionally with test-time augmentation.

    python scripts/oof_from_checkpoints.py models/a models/b --out models/tta --hflip
    python scripts/oof.py models/tta
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.data import Photos, cache_path
from src.evaluate import predict
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description="Recompute out-of-fold predictions from saved checkpoints")
    ap.add_argument("folders", nargs="+", type=Path,
                    help="model folders containing four checkpoints and their *_val.csv metadata")
    ap.add_argument("--out", required=True, type=Path, help="directory for combined *_val.csv files")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hflip", action="store_true",
                    help="average predictions for the original and horizontally flipped images")
    ap.add_argument("--size", type=int, default=None,
                    help="letterbox to this size instead of the training image_size (multi-scale TTA)")
    args = ap.parse_args()

    val_files = [sorted(folder.glob("*_val.csv")) for folder in args.folders]
    for folder, files in zip(args.folders, val_files, strict=True):
        if len(files) != 4:
            ap.error(f"{folder} contains {len(files)} *_val.csv files; expected exactly 4")

    args.out.mkdir(parents=True, exist_ok=True)
    for fold, fold_files in enumerate(zip(*val_files, strict=True)):
        reference = pd.read_csv(fold_files[0])
        run_predictions = []
        for folder, val_path in zip(args.folders, fold_files, strict=True):
            metadata = pd.read_csv(val_path)
            for column in ("image_id", "usability", "eval_ok"):
                if not reference[column].equals(metadata[column]):
                    ap.error(f"{val_path} has different {column} values than {fold_files[0]}")

            checkpoint = folder / f"{val_path.name.removesuffix('_val.csv')}.pt"
            model, cfg = load_checkpoint(checkpoint)
            paths = [cache_path(cfg, "train", image_id) for image_id in metadata["image_id"]]
            missing = [path for path in paths if not path.exists()]
            if missing:
                ap.error(f"{len(missing)} cached validation images are missing; run python -m src.prepare")
            loader = DataLoader(
                Photos(paths, size=args.size or cfg["data"]["image_size"],
                       channels=cfg["data"].get("channels", 1),
                       letterbox_size=cfg["data"].get("letterbox_size")),
                batch_size=args.batch_size, num_workers=args.workers,
            )
            run_predictions.append(predict(model, loader, cfg["train"]["amp"], hflip=args.hflip))

        reference["pred"] = np.mean(run_predictions, axis=0)
        out_path = args.out / f"fold{fold}_val.csv"
        reference.to_csv(out_path, index=False)
        print(f"{out_path}: mean of {len(run_predictions)} runs")


if __name__ == "__main__":
    main()
