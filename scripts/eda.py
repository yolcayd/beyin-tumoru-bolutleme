"""Keşifsel veri analizi -> results/data_summary.csv ve results/figures/eda_*.png (300 dpi, Türkçe)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import read_image, read_mask  # noqa: E402
from common.utils import read_index, read_split  # noqa: E402

FIG = ROOT / "results" / "figures"
SPLIT_TR = {"train": "Eğitim", "val": "Doğrulama", "test": "Test"}
SPLITS = ["train", "val", "test"]


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SPLITS + ["all"]:
        part = df if s == "all" else df[df["split"] == s]
        tum = part[part["has_tumor"] == 1]["tumor_pixels"]
        rows.append(
            dict(
                split=s,
                n_patients=part["patient_id"].nunique(),
                n_slices=len(part),
                n_tumor_slices=int(part["has_tumor"].sum()),
                tumor_slice_ratio=round(part["has_tumor"].mean(), 4),
                tumor_area_mean_px=round(tum.mean(), 1),
                tumor_area_std_px=round(tum.std(), 1),
                tumor_area_median_px=float(tum.median()),
                tumor_area_min_px=int(tum.min()),
                tumor_area_max_px=int(tum.max()),
                tumor_area_mean_pct=round(100 * tum.mean() / (256 * 256), 3),
            )
        )
    return pd.DataFrame(rows)


def fig_examples(df: pd.DataFrame) -> None:
    tum = df[(df["has_tumor"] == 1) & (df["split"] == "train")].sort_values("tumor_pixels")
    picks = [tum.iloc[int(q * (len(tum) - 1))] for q in (0.25, 0.6, 0.95)]
    titles = ["Kontrast öncesi T1", "FLAIR", "Kontrast sonrası T1", "Maske", "FLAIR + maske"]
    fig, axes = plt.subplots(len(picks), 5, figsize=(15, 3.2 * len(picks)))
    for r, row in enumerate(picks):
        img, m = read_image(row["image_path"]), read_mask(row["mask_path"])
        for c in range(3):
            axes[r, c].imshow(img[..., c], cmap="gray")
        axes[r, 3].imshow(m, cmap="gray")
        axes[r, 4].imshow(img[..., 1], cmap="gray")
        ov = np.ma.masked_where(m == 0, m)
        axes[r, 4].imshow(ov, cmap="autumn", alpha=0.45)
        axes[r, 4].contour(m, levels=[0.5], colors="lime", linewidths=0.8)
        axes[r, 0].set_ylabel(f"{row['slice_id']}\n{row['tumor_pixels']} px", fontsize=8)
        for c in range(5):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c])
    fig.suptitle("Örnek kesitler: üç MR kanalı ve tümör maskesi (eğitim kümesi)")
    fig.tight_layout()
    fig.savefig(FIG / "eda_example_slices.png", dpi=300)
    plt.close(fig)


def fig_area_hist(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.logspace(np.log10(max(1, df.loc[df.has_tumor == 1, "tumor_pixels"].min())), np.log10(df.tumor_pixels.max()), 40)
    for s in SPLITS:
        v = df[(df["split"] == s) & (df["has_tumor"] == 1)]["tumor_pixels"]
        ax.hist(v, bins=bins, alpha=0.5, label=f"{SPLIT_TR[s]} (n={len(v)})", density=True)
    ax.set_xscale("log")
    ax.set_xlabel("Tümör alanı (piksel, log ölçek)")
    ax.set_ylabel("Yoğunluk")
    ax.set_title("Tümörlü kesitlerde tümör alanı dağılımı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "eda_tumor_area_hist.png", dpi=300)
    plt.close(fig)


def fig_patient_ratio(sp: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sp = sp.sort_values("tumor_ratio").reset_index(drop=True)
    colors = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}
    ax.bar(range(len(sp)), sp["tumor_ratio"], color=[colors[s] for s in sp["split"]])
    for s in SPLITS:
        ax.bar([], [], color=colors[s], label=f"{SPLIT_TR[s]} ({(sp.split == s).sum()} hasta)")
    ax.set_xlabel("Hasta (tümörlü kesit oranına göre sıralı)")
    ax.set_ylabel("Tümörlü kesit oranı")
    ax.set_title("Hasta başına tümörlü kesit oranı ve küme ataması")
    ax.set_xticks([])
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "eda_patient_tumor_ratio.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    idx, sp = read_index(), read_split()
    df = idx.merge(sp[["patient_id", "split"]], on="patient_id")
    df["image_path"] = df["image_path"].map(lambda p: str(ROOT / p))
    df["mask_path"] = df["mask_path"].map(lambda p: str(ROOT / p))
    s = summary(df)
    s.to_csv(ROOT / "results" / "data_summary.csv", index=False)
    print(s.to_string(index=False))
    fig_examples(df)
    fig_area_hist(df)
    fig_patient_ratio(sp)
    print("Figürler yazıldı:", sorted(p.name for p in FIG.glob("eda_*.png")))


if __name__ == "__main__":
    main()
