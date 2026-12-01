"""Ortak figür stili: model başına sabit renk (her figürde aynı), sade eksenler, Türkçe karakterli font.

Renkler kategorik paletten sabit sırayla atanmıştır (renk körlüğü için doğrulandı: komşu çiftlerde
CVD ΔE ≥ 12.6). Üç renk 3:1 kontrastın altında olduğundan figürlerde model adları her zaman doğrudan
etiket veya lejant olarak yazılır (kimlik yalnızca renge bırakılmaz).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

MODEL_COLORS = {
    "yolov8s_seg": "#257de0",   # mavi
    "yolo11s_seg": "#f47230",   # turuncu
    "yolo26s_seg": "#00b894",   # su yeşili
    "unet_effb0": "#6a4ce2",    # mor
    "unet_resnet50": "#ee7fac",  # pembe
}
MODEL_MARKERS = {"yolov8s_seg": "o", "yolo11s_seg": "o", "yolo26s_seg": "o", "unet_effb0": "s", "unet_resnet50": "s"}

SHORT = {
    "yolov8s_seg": "YOLOv8s-seg",
    "yolo11s_seg": "YOLO11s-seg",
    "yolo26s_seg": "YOLO26s-seg",
    "unet_effb0": "U-Net+EffB0",
    "unet_resnet50": "U-Net+R50",
}

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"


def short_name(mid: str) -> str:
    return SHORT.get(mid, mid)


def apply_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
