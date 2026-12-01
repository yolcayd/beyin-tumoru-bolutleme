"""Veri dizini: data/raw/kaggle_3m -> data/index.csv ve ortak okuma fonksiyonları.

slice_id = görüntü dosya adının uzantısız hali (ör. TCGA_CS_4941_19960909_12). Her yerde bu kullanılır.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.utils import load_protocol  # noqa: E402

SLICE_RE = re.compile(r"^(?P<pid>.+)_(?P<no>\d+)$")


def read_image(path: str | Path) -> np.ndarray:
    """256x256x3 uint8 (kanallar: pre-contrast, FLAIR, post-contrast)."""
    img = tifffile.imread(str(path))
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    return img.astype(np.uint8)


def read_mask(path: str | Path) -> np.ndarray:
    """256x256 ikili maske {0,1} uint8."""
    m = tifffile.imread(str(path))
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 127).astype(np.uint8)


def build_index(raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    rows, problems = [], []
    for pdir in sorted(d for d in raw_dir.iterdir() if d.is_dir()):
        for img_path in sorted(pdir.glob("*.tif")):
            if img_path.stem.endswith("_mask"):
                continue
            slice_id = img_path.stem
            mt = SLICE_RE.match(slice_id)
            if not mt:
                problems.append(f"Ad çözümlenemedi: {img_path.name}")
                continue
            if mt.group("pid") != pdir.name:
                problems.append(f"Klasör/ad uyuşmazlığı: {img_path}")
            mask_path = img_path.with_name(slice_id + "_mask.tif")
            if not mask_path.exists():
                problems.append(f"Maske yok: {img_path.name}")
                continue
            raw_mask = tifffile.imread(str(mask_path))
            img = tifffile.imread(str(img_path))
            if img.shape != (256, 256, 3):
                problems.append(f"Görüntü boyutu {img.shape}: {img_path.name}")
            if raw_mask.shape[:2] != (256, 256):
                problems.append(f"Maske boyutu {raw_mask.shape}: {mask_path.name}")
            uniq = set(np.unique(raw_mask).tolist())
            if not uniq <= {0, 255}:
                problems.append(f"Maske değerleri {sorted(uniq)[:6]}: {mask_path.name}")
            tp = int((raw_mask > 127).sum())
            rows.append(
                dict(
                    slice_id=slice_id,
                    patient_id=pdir.name,
                    slice_no=int(mt.group("no")),
                    image_path=img_path.relative_to(ROOT).as_posix(),
                    mask_path=mask_path.relative_to(ROOT).as_posix(),
                    tumor_pixels=tp,
                    has_tumor=int(tp > 0),
                )
            )
    df = pd.DataFrame(rows).sort_values(["patient_id", "slice_no"]).reset_index(drop=True)
    return df, problems


def main() -> None:
    ap = argparse.ArgumentParser(description="data/index.csv oluşturur ve veriyi doğrular")
    ap.parse_args()
    proto = load_protocol()
    raw_dir = ROOT / proto["data"]["raw_dir"]
    df, problems = build_index(raw_dir)
    out = ROOT / proto["data"]["index_csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    n_pat, n_sl = df["patient_id"].nunique(), len(df)
    print(f"Hasta: {n_pat} (beklenen {proto['data']['expected_patients']})")
    print(f"Kesit: {n_sl} (beklenen {proto['data']['expected_slices']})")
    print(f"Tümörlü kesit: {int(df['has_tumor'].sum())} ({df['has_tumor'].mean():.3f})")
    print(f"slice_id benzersiz: {df['slice_id'].is_unique}")
    if n_pat != proto["data"]["expected_patients"] or n_sl != proto["data"]["expected_slices"]:
        problems.append(f"Sayı sapması: {n_pat} hasta, {n_sl} kesit")
    if problems:
        print(f"SORUNLAR ({len(problems)}):")
        for p in problems[:50]:
            print("  -", p)
    else:
        print("Doğrulama: sorun yok.")
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
