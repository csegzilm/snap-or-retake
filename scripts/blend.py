"""Weighted blends: score out-of-fold folders, or write a blended submission.

    python scripts/blend.py models/a:0.4 models/b:0.6                  # OOF RMSE of the blend
    python scripts/blend.py submissions/a.csv:0.4 submissions/b.csv:0.6 --out submissions/blend.csv

Each argument is a path and a weight, separated by a colon (weight 1 if
omitted); the weights are normalised to sum to one. Folders must each hold the
four fold *_val.csv files of one experiment (scored like scripts/oof.py: pooled,
eval_ok rows only); CSV files must be submissions with the same image_id rows.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse(arg: str) -> tuple[Path, float]:
    path, _, weight = arg.rpartition(":") if ":" in arg else (arg, "", "1")
    return Path(path), float(weight)


def fold_files(folder: Path) -> list[pd.DataFrame]:
    files = sorted(folder.glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: {len(files)} *_val.csv files, expected 4")
    return [pd.read_csv(f).sort_values("image_id").reset_index(drop=True) for f in files]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("parts", nargs="+", help="path:weight")
    ap.add_argument("--out", type=Path, help="blended submission (CSV inputs only)")
    a = ap.parse_args()
    parts = [parse(p) for p in a.parts]
    total = sum(w for _, w in parts)

    if all(p.is_dir() for p, _ in parts):
        folds = [fold_files(p) for p, _ in parts]
        ys, ps = [], []
        for k in range(4):
            ref = folds[0][k]
            for f in folds[1:]:
                if not ref["image_id"].equals(f[k]["image_id"]):
                    raise SystemExit(f"fold {k}: the folders hold different photographs")
            pred = sum(w * f[k]["pred"].to_numpy() for (_, w), f in zip(parts, folds)) / total
            ok = ref["eval_ok"].to_numpy() == 1
            ys.append(ref["usability"].to_numpy()[ok]); ps.append(pred[ok])
            print(f"fold {k}: RMSE {np.sqrt(np.mean((ys[-1] - ps[-1]) ** 2)):.4f} on {ok.sum()}")
        y, p = np.concatenate(ys), np.concatenate(ps)
        print(f"out-of-fold RMSE {np.sqrt(np.mean((y - p) ** 2)):.6f} on {len(y)} photographs")
    elif all(p.suffix == ".csv" for p, _ in parts):
        if a.out is None:
            raise SystemExit("--out is required when blending submissions")
        subs = [pd.read_csv(p) for p, _ in parts]
        for s in subs[1:]:
            if not subs[0]["image_id"].equals(s["image_id"]):
                raise SystemExit("the submissions list different image_id rows")
        out = subs[0][["image_id"]].copy()
        out["usability"] = np.clip(sum(w * s["usability"].to_numpy() for (_, w), s in zip(parts, subs))
                                   / total, 0, 1).round(5)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.out, index=False)
        print(f"{len(out)} rows -> {a.out}")
    else:
        raise SystemExit("give either only fold folders or only submission CSVs")


if __name__ == "__main__":
    main()
