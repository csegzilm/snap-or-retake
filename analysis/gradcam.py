"""Grad-CAM for the fold checkpoints: where on the page does the model look?

    python analysis/gradcam.py models/timm_convnext_tiny_in22k --n 4

For each fold it takes the model that never saw that fold, and for its
validation photographs picks the n lowest-usability pages that are predicted
well, and the n largest errors. The map is Grad-CAM of the *negative* logit on
the last convolutional stage: it highlights the regions that push the
predicted usability down (blur, glare, cut-off text). One PNG per fold.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import device  # noqa: E402
from src.data import letterbox, cache_path  # noqa: E402
from src.loss import to_prediction  # noqa: E402
from src.model import load_checkpoint  # noqa: E402


def last_stage(model: torch.nn.Module) -> torch.nn.Module:
    b = model.backbone
    if hasattr(b, "stages"):           # timm ConvNeXt
        return b.stages[-1]
    if hasattr(b, "features"):         # torchvision ConvNeXt
        return b.features[-1]
    return b.layer4                    # torchvision ResNet


def gradcam(model, x: torch.Tensor) -> tuple[np.ndarray, float]:
    store = {}
    layer = last_stage(model)
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
    model.zero_grad()
    logit = model(x)
    (-logit.sum()).backward()
    h1.remove(); h2.remove()
    a, g = store["a"][0], store["g"][0]                       # C x H x W
    cam = torch.relu((g.mean((1, 2), keepdim=True) * a).sum(0)).detach().float().cpu().numpy()
    cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]), interpolation=cv2.INTER_CUBIC)
    return cam / (cam.max() + 1e-8), float(to_prediction(logit.detach())[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("analysis/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv("data/raw/train.csv")[["image_id", "size_pt", "font"]]
    dev = device()
    for val in sorted(a.folder.glob("*_val.csv")):
        model, cfg = load_checkpoint(val.with_name(val.name.removesuffix("_val.csv") + ".pt"))
        model.to(dev).eval()
        v = pd.read_csv(val).merge(tr, on="image_id")
        v = v[v.eval_ok == 1].assign(err=lambda d: (d.pred - d.usability).abs())
        good_low = v[v.err < 0.05].nsmallest(a.n, "usability")
        worst = v.nlargest(a.n, "err")
        rows = [("low usability, predicted well", good_low), ("largest errors", worst)]
        fig, axes = plt.subplots(2, a.n, figsize=(4 * a.n, 8.6))
        for r, (title, sel) in enumerate(rows):
            for c, (_, row) in enumerate(sel.iterrows()):
                img = letterbox(cache_path(cfg, "train", row.image_id), cfg["data"]["image_size"],
                                cfg["data"].get("channels", 1))
                x = torch.from_numpy(np.moveaxis(img, -1, 0).copy()).float().div(255)[None].to(dev)
                cam, p = gradcam(model, x)
                ax = axes[r, c]
                ax.imshow(img if img.ndim == 3 else img, cmap=None if img.ndim == 3 else "gray")
                ax.imshow(cam, cmap="jet", alpha=0.4)
                ax.set_title(f"{row.family}, {row.size_pt:g} pt\nlabel {row.usability:.2f}  pred {p:.2f}",
                             fontsize=9)
                ax.axis("off")
            axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90,
                            va="center", ha="right", fontsize=11)
        fig.suptitle(f"Grad-CAM of the negative logit: regions that lower predicted usability "
                     f"({a.folder.name}, {val.name.split('_fold')[1][:1] and 'fold ' + val.name.split('_fold')[1][0]})")
        fig.tight_layout()
        out = a.out / f"gradcam_{a.folder.name}_{val.name.split('_seed')[0].split('_')[-1]}.png"
        fig.savefig(out, dpi=80)
        plt.close(fig)
        print(f"-> {out}")


if __name__ == "__main__":
    main()
