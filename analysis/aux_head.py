"""Did the auxiliary head learn the font size? Its out-of-fold size predictions, and what they explain.

    python analysis/aux_head.py models/timm_convnext_tiny_in22k_aux_size_w0.1

For every fold checkpoint with an auxiliary size_pt head it predicts the font
size of the held-out photographs (never seen in training), then reports the
correlation and error against the true size, and how the usability residual
depends on the predicted size.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import autocast, device
from src.data import Photos, cache_path
from src.model import load_checkpoint


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    dev = device()
    tr = pd.read_csv("data/raw/train.csv")[["image_id", "size_pt"]]
    rows = []
    for val in sorted(a.folder.glob("*_val.csv")):
        model, cfg = load_checkpoint(val.with_name(val.name.removesuffix("_val.csv") + ".pt"))
        model.to(dev).eval()
        aux = cfg["train"]["aux_targets"]["size_pt"]
        v = pd.read_csv(val).merge(tr, on="image_id")
        dl = DataLoader(Photos([cache_path(cfg, "train", i) for i in v["image_id"]],
                               size=cfg["data"]["image_size"], channels=3), batch_size=4, num_workers=1)
        out = []
        for x, _ in dl:
            with autocast(dev, cfg["train"]["amp"]):
                out.append(model.forward_with_aux(x.to(dev))[1][:, 0].float().cpu())
        v["size_pred"] = torch.cat(out).numpy() * (aux["high"] - aux["low"]) + aux["low"]
        rows.append(v)
    d = pd.concat(rows)
    d = d[d.eval_ok == 1]
    r = np.corrcoef(d.size_pt, d.size_pred)[0, 1]
    mae = np.mean(np.abs(d.size_pt - d.size_pred))
    base = np.mean(np.abs(d.size_pt - d.size_pt.mean()))
    print(f"font size from the image (out-of-fold): r = {r:.3f}, MAE {mae:.2f} pt (predicting the mean: {base:.2f} pt)")
    print(d.groupby("size_pt")["size_pred"].agg(["mean", "std", "size"]).round(2).to_string())
    d.to_csv(Path("analysis") / f"aux_head_{a.folder.name}.csv", index=False)


if __name__ == "__main__":
    main()
