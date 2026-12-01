"""U-Net veri kümesi (Yusuf Olcay Dirik). data/index.csv + splits/split.csv'den okur.

Görüntü: 3x256x256 float (ImageNet normalize), maske: 1x256x256 float {0,1}.
Görüntüler bellekte önbelleklenir (eğitim kümesi ~0.5 GB) -> Windows'ta num_workers=0 ile de hızlı.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data import read_image, read_mask  # noqa: E402
from common.transforms import get_eval_transforms, get_train_transforms  # noqa: E402
from common.utils import slices_for_split  # noqa: E402


class LGGSliceDataset(Dataset):
    def __init__(self, split: str, transform=None, fraction: float = 1.0, seed: int = 42, cache: bool = True):
        df = slices_for_split(split)
        if fraction < 1.0:
            df = df.sample(frac=fraction, random_state=seed).sort_values(["patient_id", "slice_no"])
            df = df.reset_index(drop=True)
        self.df = df
        self.split = split
        if transform is None:
            transform = get_train_transforms() if split == "train" else get_eval_transforms()
        self.transform = transform
        self.cache = cache
        if cache:
            self.images = [read_image(p) for p in df["image_path"]]
            self.masks = [read_mask(p) for p in df["mask_path"]]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        if self.cache:
            img, m = self.images[i], self.masks[i]
        else:
            r = self.df.iloc[i]
            img, m = read_image(r.image_path), read_mask(r.mask_path)
        out = self.transform(image=img, mask=m)
        x = out["image"].float()
        y = torch.as_tensor(np.asarray(out["mask"]), dtype=torch.float32)
        if y.ndim == 2:
            y = y.unsqueeze(0)
        return x, y, self.df.at[i, "slice_id"]

    @property
    def has_tumor(self) -> np.ndarray:
        return self.df["has_tumor"].to_numpy().astype(bool)
