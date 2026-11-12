"""Pool the validation predictions from a four-fold experiment.

    python scripts/oof.py models/reference
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description="Calculate pooled out-of-fold RMSE")
    ap.add_argument("folder", type=Path, help="folder containing the four *_val.csv files")
    args = ap.parse_args()

    files = sorted(args.folder.glob("*_val.csv"))
    if len(files) != 4:
        ap.error(f"{args.folder} contains {len(files)} *_val.csv files; expected exactly 4")

    pooled = []
    for path in files:
        df = pd.read_csv(path)
        required = {"usability", "eval_ok", "pred"}
        missing = required - set(df.columns)
        if missing:
            ap.error(f"{path} is missing required columns: {', '.join(sorted(missing))}")

        valid = df.loc[df["eval_ok"] == 1, ["usability", "pred"]].apply(
            pd.to_numeric, errors="coerce"
        )
        if not np.isfinite(valid.to_numpy()).all():
            ap.error(f"{path} has missing or non-finite labels or predictions where eval_ok == 1")
        if valid.empty:
            ap.error(f"{path} has no rows where eval_ok == 1")

        rmse = float(np.sqrt(np.mean((valid["pred"] - valid["usability"]) ** 2)))
        print(f"{path.name}: RMSE {rmse:.4f} on {len(valid)}")
        pooled.append(valid)

    all_valid = pd.concat(pooled, ignore_index=True)
    oof_rmse = float(np.sqrt(np.mean((all_valid["pred"] - all_valid["usability"]) ** 2)))
    print(f"out-of-fold RMSE {oof_rmse:.4f} on {len(all_valid)} photographs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
