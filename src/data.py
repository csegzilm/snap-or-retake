"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.jpg"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def letterbox(path: Path, size: int, channels: int = 1) -> np.ndarray:
    """The photograph as uint8: long side scaled to `size`, centred on mid-grey.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about.
    """
    if channels == 1:
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    elif channels == 3:
        im = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"channels must be 1 or 3, got {channels}")
    h, w = im.shape[:2]
    s = size / max(h, w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    shape = (size, size) if channels == 1 else (size, size, channels)
    out = np.full(shape, GREY, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top:top + h, left:left + w] = im
    return out


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed as float tensors in [0, 1].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    Nothing else: brightness, contrast and blur are what the label measures,
    so changing them would make a training example with the wrong label.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16, channels: int = 1, aux=None, letterbox_size: int | None = None):
        self.paths = list(paths)
        # With letterbox_size > size, the page is letterboxed to letterbox_size and the
        # network sees size x size windows of it: one random window when augmenting
        # (training), otherwise the four corner windows, which overlap and cover the
        # whole page; the prediction is then the mean over those tiles.
        self.letterbox_size = letterbox_size if letterbox_size and letterbox_size > size else None
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.aux = None if aux is None else np.asarray(aux, np.float32)
        self.size, self.augment, self.max_shift, self.channels = size, augment, max_shift, channels

    def __len__(self) -> int:
        return len(self.paths)

    def tiles(self, x: np.ndarray) -> np.ndarray:
        """The four corner windows of a letterboxed page, stacked on a new first axis."""
        far = self.letterbox_size - self.size
        return np.stack([x[y:y + self.size, z:z + self.size] for y in (0, far) for z in (0, far)])

    def __getitem__(self, i: int):
        if self.letterbox_size:
            x = letterbox(self.paths[i], self.letterbox_size, self.channels)
            if not self.augment:
                t = self.tiles(x)
                t = t[:, None] if t.ndim == 3 else np.moveaxis(t, -1, 1)
                t = torch.from_numpy(np.ascontiguousarray(t)).float().div_(255)
                y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
                return t, y
            dy, dx = np.random.randint(0, self.letterbox_size - self.size + 1, size=2)
            x = x[dy:dy + self.size, dx:dx + self.size]
        else:
            x = letterbox(self.paths[i], self.size, self.channels)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            s = self.max_shift
            if s:
                pad_width = ((s, s), (s, s)) + (((0, 0),) if x.ndim == 3 else ())
                pad = np.pad(x, pad_width, constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size, dx:dx + self.size]
        x = np.ascontiguousarray(x)
        if x.ndim == 2:
            x = x[None]
        else:
            x = np.moveaxis(x, -1, 0)
        x = torch.from_numpy(x).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        if self.aux is not None:
            return x, y, torch.from_numpy(self.aux[i])
        return x, y


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
