"""How much of the label does a classical blur measure explain, and what does the CNN add?

    python analysis/sharpness_baseline.py

For every training photograph (1024 px cache, grey) it computes the variance of
the Laplacian over the whole page and over its sharpest and blurriest tiles,
fits a small gradient-boosting model on those numbers with the same four
group_strict folds, and compares its out-of-fold RMSE with the CNN ensemble's.
The residuals of both are then broken down by font size: a blur measure
cannot know how large the text is, which is the effect the auxiliary
font-size head (configs/timm_convnext_tiny_in22k_aux_size.yaml) targets.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.config import load_config
from src.data import assign_folds, cache_path, train_table


def features(path: Path, tile: int = 128) -> dict:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    h, w = g.shape
    tiles = [lap[y:y + tile, x:x + tile].var()
             for y in range(0, h - tile + 1, tile) for x in range(0, w - tile + 1, tile)
             if g[y:y + tile, x:x + tile].std() > 10]          # tiles with some content (text)
    tiles = np.log1p(np.array(tiles or [0.0]))
    return {"lap_var": np.log1p(lap.var()), "tile_p10": np.percentile(tiles, 10),
            "tile_p50": np.median(tiles), "tile_p90": np.percentile(tiles, 90),
            "contrast": g.std(), "brightness": g.mean()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/reference.yaml")
    ap.add_argument("--cnn", default="models/convnext_6_8_10_hflip", help="folder of *_val.csv to compare with")
    ap.add_argument("--out", default="analysis/sharpness_baseline.csv")
    a = ap.parse_args()
    cfg = load_config(a.config)
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    feats = pd.DataFrame([features(cache_path(cfg, "train", i)) for i in df["image_id"]])
    df = pd.concat([df, feats], axis=1)
    cols = list(feats.columns)
    print("Spearman correlation with usability:")
    print(df[cols + ["usability"]].corr("spearman")["usability"].drop("usability").round(3).to_string())

    df["gbm"] = np.nan
    for k in sorted(df["fold"].unique()):
        tr, va = df["fold"] != k, df["fold"] == k
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          random_state=0).fit(df.loc[tr, cols], df.loc[tr, "usability"])
        df.loc[va, "gbm"] = np.clip(m.predict(df.loc[va, cols]), 0, 1)
    cnn = pd.concat(pd.read_csv(f) for f in glob.glob(f"{a.cnn}/*_val.csv"))[["image_id", "pred"]]
    df = df.merge(cnn.rename(columns={"pred": "cnn"}), on="image_id")
    ok = df[df["eval_ok"] == 1].copy()
    r = lambda p: float(np.sqrt(np.mean((ok[p] - ok["usability"]) ** 2)))
    print(f"\nOOF RMSE  constant {np.sqrt(np.mean((ok.usability - ok.usability.mean())**2)):.4f}"
          f"  blur features + GBM {r('gbm'):.4f}  CNN {r('cnn'):.4f}")
    print("\nMean residual (prediction - label) by font size:")
    by = ok.assign(gbm_res=ok.gbm - ok.usability, cnn_res=ok.cnn - ok.usability).groupby("size_pt")
    print(by[["gbm_res", "cnn_res"]].mean().round(3).assign(n=by.size()).to_string())
    df.to_csv(a.out, index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
