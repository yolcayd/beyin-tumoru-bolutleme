"""Görselleştirme yardımcıları: görüntü / GT / tahmin kaplaması (GT konturu yeşil, tahmin kırmızı)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GT_COLOR = "lime"
PRED_COLOR = "red"
FLAIR = 1


def overlay(ax, image: np.ndarray, gt: np.ndarray | None = None, pred: np.ndarray | None = None,
            title: str | None = None, channel: int = FLAIR, fill_pred: bool = True, lw: float = 1.0) -> None:
    """Tek eksene FLAIR + GT konturu (yeşil) + tahmin konturu/dolgusu (kırmızı) çizer."""
    base = image[..., channel] if image.ndim == 3 else image
    ax.imshow(base, cmap="gray", interpolation="nearest")
    if pred is not None and np.asarray(pred).any():
        p = np.asarray(pred) > 0
        if fill_pred:
            ax.imshow(np.ma.masked_where(~p, p.astype(float)), cmap=ListedColormap([PRED_COLOR]), alpha=0.35,
                      vmin=0, vmax=1)
        ax.contour(p.astype(float), levels=[0.5], colors=PRED_COLOR, linewidths=lw)
    if gt is not None and np.asarray(gt).any():
        ax.contour((np.asarray(gt) > 0).astype(float), levels=[0.5], colors=GT_COLOR, linewidths=lw)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def show_mask(ax, mask: np.ndarray, title: str | None = None) -> None:
    ax.imshow(np.asarray(mask) > 0, cmap="gray", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def save_overlay_grid(rows: list[dict], columns: list[str], out_path: str | Path, dpi: int = 300,
                      suptitle: str | None = None) -> None:
    """rows: her biri {'image', 'gt', 'preds': {kolon: maske}, 'label'} sözlüğü.
    columns: 'FLAIR', 'GT' ve tahmin kolon adları."""
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2.2 * len(columns), 2.3 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        for j, c in enumerate(columns):
            ax = axes[i, j]
            if c == "FLAIR":
                overlay(ax, r["image"], title=c if i == 0 else None)
            elif c == "GT":
                overlay(ax, r["image"], gt=r["gt"], title=c if i == 0 else None)
            else:
                overlay(ax, r["image"], gt=r["gt"], pred=r["preds"].get(c), title=c if i == 0 else None)
                if "scores" in r and c in r["scores"]:
                    ax.text(3, 250, f"Dice {r['scores'][c]:.2f}", color="yellow", fontsize=7, va="bottom")
            if j == 0 and r.get("label"):
                ax.set_ylabel(r["label"], fontsize=7)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
