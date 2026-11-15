"""Pool the validation predictions from a four-fold experiment.

    python scripts/oof.py models/reference
    python scripts/oof.py models/image1024 models/wide1024  # mean ensemble

"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description="Calculate pooled out-of-fold RMSE")
    ap.add_argument("folders", nargs="+", type=Path,
                    help="one or more folders containing matching *_val.csv files; predictions are averaged")
    args = ap.parse_args()

    runs = [sorted(folder.glob("*_val.csv")) for folder in args.folders]
    for folder, files in zip(args.folders, runs, strict=True):
        if len(files) != 4:
            ap.error(f"{folder} contains {len(files)} *_val.csv files; expected exactly 4")
    names = [[path.name for path in files] for files in runs]
    if any(run_names != names[0] for run_names in names[1:]):
        ap.error("prediction folders must contain the same four validation filenames")

    pooled = []
    for fold_files in zip(*runs, strict=True):
        frames = [pd.read_csv(path) for path in fold_files]
        for path, df in zip(fold_files, frames, strict=True):
            required = {"usability", "eval_ok", "pred"}
            if len(frames) > 1:
                required.add("image_id")
            missing = required - set(df.columns)
            if missing:
                ap.error(f"{path} is missing required columns: {', '.join(sorted(missing))}")

        reference = frames[0]
        for path, df in zip(fold_files[1:], frames[1:], strict=True):
            if not reference["image_id"].equals(df["image_id"]):
                ap.error(f"{path} does not have the same image_id order as {fold_files[0]}")
            for column in ("eval_ok", "usability"):
                left = pd.to_numeric(reference[column], errors="coerce").to_numpy()
                right = pd.to_numeric(df[column], errors="coerce").to_numpy()
                if not np.array_equal(left, right, equal_nan=True):
                    ap.error(f"{path} has different {column} values than {fold_files[0]}")

        valid = reference.loc[reference["eval_ok"] == 1, ["usability"]].apply(pd.to_numeric, errors="coerce")
        predictions = np.stack([
            pd.to_numeric(df.loc[reference["eval_ok"] == 1, "pred"], errors="coerce").to_numpy()
            for df in frames
        ]).mean(axis=0)
        valid["pred"] = predictions
        if not np.isfinite(valid.to_numpy()).all():
            ap.error(f"{fold_files[0]} has missing or non-finite labels or predictions where eval_ok == 1")
        if valid.empty:
            ap.error(f"{fold_files[0]} has no rows where eval_ok == 1")

        rmse = float(np.sqrt(np.mean((valid["pred"] - valid["usability"]) ** 2)))
        label = fold_files[0].name if len(frames) == 1 else f"{fold_files[0].name} (mean of {len(frames)} runs)"
        print(f"{label}: RMSE {rmse:.4f} on {len(valid)}")
        pooled.append(valid)

    all_valid = pd.concat(pooled, ignore_index=True)
    oof_rmse = float(np.sqrt(np.mean((all_valid["pred"] - all_valid["usability"]) ** 2)))
    print(f"out-of-fold RMSE {oof_rmse:.4f} on {len(all_valid)} photographs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
