"""Ortak veri artırma ve normalizasyon (albumentations).

Eğitim: yatay çevirme p=0.5 + döndürme U(-15°, +15°) (her görüntüye, YOLO degrees=15 ile aynı mantık).
Görüntü bilineer, maske en yakın komşu interpolasyonla döndürülür; boşalan kenarlar 0 ile doldurulur.
Normalizasyon: ImageNet ortalama/std (yalnızca U-Net; YOLO kendi içinde /255 yapar).
"""
from __future__ import annotations

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

from common.utils import load_protocol


def _norm():
    n = load_protocol()["normalization"]["unet"]
    return A.Normalize(mean=n["mean"], std=n["std"], max_pixel_value=255.0)


def train_aug() -> A.Compose:
    """Yalnızca geometrik artırma (normalizasyonsuz) — görselleştirme/test için ayrı tutuldu."""
    a = load_protocol()["augmentation"]
    return A.Compose([
        A.HorizontalFlip(p=a["hflip_p"]),
        A.Rotate(limit=a["rotate_deg"], interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=1.0),
    ])


def get_train_transforms() -> A.Compose:
    return A.Compose([train_aug(), _norm(), ToTensorV2()])


def get_eval_transforms() -> A.Compose:
    return A.Compose([_norm(), ToTensorV2()])
