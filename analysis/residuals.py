"""Where does the model err? Residuals of an ensemble's out-of-fold predictions by font size, family and label.

    python analysis/residuals.py models/convnext_6_8_10_hflip --baseline analysis/sharpness_baseline.csv

Writes analysis/figures/residuals_<name>.png: mean residual (prediction - label)
with a 95% interval per font size, RMSE per family, and predicted against true
usability. With --baseline the blur-feature model of sharpness_baseline.py is
drawn next to the CNN in the font-size panel.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--out", type=Path, default=Path("analysis/figures"))
    a = ap.parse_args()
    tr = pd.read_csv("data/raw/train.csv")[["image_id", "size_pt"]]
    d = pd.concat(pd.read_csv(f) for f in sorted(a.folder.glob("*_val.csv"))).merge(tr, on="image_id")
    d = d[d.eval_ok == 1].assign(res=lambda x: x.pred - x.usability)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    series = [("CNN ensemble", d)]
    if a.baseline:
        b = pd.read_csv(a.baseline)
        b = b[b.eval_ok == 1].assign(res=lambda x: x.gbm - x.usability)
        series.append(("blur features + GBM", b))
    for i, (label, s) in enumerate(series):
        g = s.groupby("size_pt")["res"]
        m, se = g.mean(), g.std() / np.sqrt(g.size())
        ax[0].errorbar(m.index + 0.06 * i, m, yerr=1.96 * se, marker="o", capsize=3, label=label)
    ax[0].axhline(0, color="grey", lw=0.8)
    ax[0].set(xlabel="font size (pt)", ylabel="mean residual (prediction − label)",
              title="Bias by font size: small text over-, large text under-predicted")
    ax[0].legend()

    fam = d.groupby("family").apply(lambda g: np.sqrt((g.res ** 2).mean())).sort_values()
    ax[1].barh(fam.index, fam.values)
    ax[1].set(xlabel="RMSE", title="Error by page family")
    for y, v in enumerate(fam.values):
        ax[1].text(v, y, f" {v:.3f}", va="center")

    ax[2].scatter(d.usability, d.pred, s=6, alpha=0.4)
    ax[2].plot([0, 1], [0, 1], color="grey", lw=0.8)
    ax[2].set(xlabel="true usability", ylabel="predicted", title="Shrinkage towards the mean at the low end")
    fig.tight_layout()
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"residuals_{a.folder.name}.png"
    fig.savefig(out, dpi=90)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
