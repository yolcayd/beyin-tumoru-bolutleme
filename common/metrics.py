"""Bölütleme metrikleri — projenin TEK metrik kaynağı.

Tüm fonksiyonlar ikili maskeler alır (bool / {0,1} / {0,255}; >0 pozitif sayılır).

Boş maske kuralları (CLAUDE.md):
- GT ve tahmin ikisi de boşsa Dice = IoU = Precision = Recall = 1.
- GT boş değil, tahmin boş: Dice = IoU = Recall = 0, Precision = 0 (sıfıra bölme; muhafazakâr seçim).
- GT boş, tahmin boş değil: Dice = IoU = Precision = 0, Recall = NaN (tanımsız; ortalamalara katılmaz).
- HD95 yalnızca GT ve tahmin ikisi de boş değilse hesaplanır; aksi halde NaN.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _b(x: np.ndarray) -> np.ndarray:
    return np.asarray(x) > 0


def confusion(gt: np.ndarray, pred: np.ndarray) -> tuple[int, int, int]:
    g, p = _b(gt), _b(pred)
    tp = int(np.logical_and(g, p).sum())
    fp = int(np.logical_and(~g, p).sum())
    fn = int(np.logical_and(g, ~p).sum())
    return tp, fp, fn


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    tp, fp, fn = confusion(gt, pred)
    den = 2 * tp + fp + fn
    return 1.0 if den == 0 else 2.0 * tp / den


def iou(gt: np.ndarray, pred: np.ndarray) -> float:
    tp, fp, fn = confusion(gt, pred)
    den = tp + fp + fn
    return 1.0 if den == 0 else tp / den


def precision(gt: np.ndarray, pred: np.ndarray) -> float:
    tp, fp, fn = confusion(gt, pred)
    if tp + fp == 0:
        return 1.0 if fn == 0 else 0.0
    return tp / (tp + fp)


def recall(gt: np.ndarray, pred: np.ndarray) -> float:
    tp, fp, fn = confusion(gt, pred)
    if tp + fn == 0:
        return 1.0 if fp == 0 else float("nan")
    return tp / (tp + fn)


def _surface(mask: np.ndarray) -> np.ndarray:
    """Maskenin kenar pikselleri (4-komşuluk erozyonu ile; görüntü kenarı dışarısı sayılır)."""
    struct = ndimage.generate_binary_structure(mask.ndim, 1)
    eroded = ndimage.binary_erosion(mask, structure=struct, border_value=0)
    return np.logical_xor(mask, eroded)


def surface_distances(gt: np.ndarray, pred: np.ndarray, spacing=None) -> tuple[np.ndarray, np.ndarray]:
    """(tahmin yüzeyi -> GT yüzeyi, GT yüzeyi -> tahmin yüzeyi) Öklid mesafeleri (piksel)."""
    g, p = _b(gt), _b(pred)
    sg, sp = _surface(g), _surface(p)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    return dt_g[sp], dt_p[sg]


def hd95(gt: np.ndarray, pred: np.ndarray, spacing=None) -> float:
    """%95 Hausdorff mesafesi (piksel). İki maskeden biri boşsa NaN."""
    g, p = _b(gt), _b(pred)
    if not g.any() or not p.any():
        return float("nan")
    d_pg, d_gp = surface_distances(g, p, spacing)
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def all_metrics(gt: np.ndarray, pred: np.ndarray, with_hd95: bool = True) -> dict:
    g, p = _b(gt), _b(pred)
    tp, fp, fn = confusion(g, p)
    out = dict(
        dice=dice(g, p),
        iou=iou(g, p),
        precision=precision(g, p),
        recall=recall(g, p),
        tp=tp,
        fp=fp,
        fn=fn,
        gt_pixels=int(g.sum()),
        pred_pixels=int(p.sum()),
    )
    if with_hd95:
        out["hd95"] = hd95(g, p)
    return out


def dice_batch_torch(probs, targets, threshold: float = 0.5):
    """Eğitim sırasında doğrulama için: (N,1,H,W) olasılık/hedef tensörleri -> kesit başına Dice (N,).

    `dice()` ile aynı tanım (her iki maske boşsa 1)."""
    import torch

    p = (probs > threshold).flatten(1).float()
    t = (targets > 0.5).flatten(1).float()
    tp = (p * t).sum(1)
    den = p.sum(1) + t.sum(1)
    return torch.where(den == 0, torch.ones_like(den), 2 * tp / den.clamp(min=1))
