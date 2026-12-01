"""İkili maskeleri YOLO segmentasyon formatına çevirir (Nevin Çavuşoğlu).

Çıktı: data/yolo/images/{train,val,test}/<slice_id>.png ve data/yolo/labels/{...}/<slice_id>.txt
- Görüntü: 256x256, 3 kanal PNG. Kanal sırası dosyada RGB = (pre-contrast, FLAIR, post-contrast);
  ultralytics BGR okuyup RGB'ye çevirdiği için modele U-Net ile aynı kanal sırası gider.
- Etiket: her bağlı bileşenin dış konturu ayrı örnek, sınıf 0 (tumor), normalize poligon.
  Küçük bileşenler atılmaz. 3'ten az noktalı kontur (1-2 piksellik çizgi/nokta bileşenleri) loglanır ve
  piksel kenarlarını çevreleyen dikdörtgen poligonla temsil edilir.
- Tümörsüz kesitlere boş etiket dosyası.
- Doğruluk: poligonlar yeniden rasterize edilip orijinal maskeyle Dice -> results/yolo_label_fidelity.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import read_image, read_mask  # noqa: E402
from common.metrics import dice  # noqa: E402
from common.utils import slices_for_split  # noqa: E402

YOLO_DIR = ROOT / "data" / "yolo"
SPLITS = ("train", "val", "test")
H = W = 256


def mask_to_polygons(mask: np.ndarray, log: list, slice_id: str) -> list[np.ndarray]:
    """Piksel koordinatlarında (x, y) poligon listesi."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in contours:
        pts = c.reshape(-1, 2).astype(np.float64)
        if len(pts) < 3:
            log.append(dict(slice_id=slice_id, n_points=len(pts), area_px=len(pts)))
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        polys.append(pts)
    return polys


def rasterize(polys_norm: list[np.ndarray]) -> np.ndarray:
    """Normalize poligonları 256x256 maskeye geri çizer (doğruluk kontrolü için)."""
    m = np.zeros((H, W), np.uint8)
    for p in polys_norm:
        pts = np.round(p * np.array([W, H])).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m


def write_dataset_yaml() -> Path:
    cfg = {
        "path": YOLO_DIR.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "tumor"},
    }
    out = YOLO_DIR / "lgg_seg.yaml"
    with open(out, "w", encoding="utf-8") as f:
        f.write("# convert_masks_to_yolo.py tarafından üretildi\n")
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-images", action="store_true", help="PNG'ler zaten varsa yeniden yazma")
    args = ap.parse_args()

    fid_rows, small_log = [], []
    for split in SPLITS:
        df = slices_for_split(split)
        img_dir, lbl_dir = YOLO_DIR / "images" / split, YOLO_DIR / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for r in tqdm(df.itertuples(), total=len(df), desc=split):
            img_out = img_dir / f"{r.slice_id}.png"
            if not (args.skip_images and img_out.exists()):
                img = read_image(r.image_path)
                cv2.imwrite(str(img_out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            mask = read_mask(r.mask_path)
            polys = mask_to_polygons(mask, small_log, r.slice_id) if mask.any() else []
            # Piksel merkezleri -> normalize; piksel (i) merkezi i+0.5 değil i olarak alınır ki
            # rasterize ederken aynı piksellere düşsün (cv2.fillPoly tamsayı koordinat kullanır).
            polys_norm = [np.clip(p / np.array([W, H]), 0, 1) for p in polys]
            lines = ["0 " + " ".join(f"{v:.6f}" for v in p.reshape(-1)) for p in polys_norm]
            (lbl_dir / f"{r.slice_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if mask.any():
                rec = rasterize(polys_norm)
                fid_rows.append(dict(split=split, slice_id=r.slice_id, n_instances=len(polys),
                                     gt_pixels=int(mask.sum()), dice=dice(mask, rec)))

    fid = pd.DataFrame(fid_rows)
    summ = fid.groupby("split").agg(n_tumor_slices=("dice", "size"), dice_mean=("dice", "mean"),
                                    dice_min=("dice", "min"), dice_std=("dice", "std"),
                                    instances_mean=("n_instances", "mean")).reindex(list(SPLITS)).reset_index()
    allrow = dict(split="all", n_tumor_slices=len(fid), dice_mean=fid["dice"].mean(), dice_min=fid["dice"].min(),
                  dice_std=fid["dice"].std(), instances_mean=fid["n_instances"].mean())
    summ = pd.concat([summ, pd.DataFrame([allrow])], ignore_index=True)
    (ROOT / "results").mkdir(exist_ok=True)
    summ.to_csv(ROOT / "results" / "yolo_label_fidelity.csv", index=False, float_format="%.4f")
    fid.to_csv(YOLO_DIR / "label_fidelity_per_slice.csv", index=False, float_format="%.4f")
    pd.DataFrame(small_log).to_csv(YOLO_DIR / "small_contours_log.csv", index=False)
    print(summ.to_string(index=False))
    print(f"3'ten az noktalı kontur sayısı: {len(small_log)} (log: data/yolo/small_contours_log.csv)")
    print(f"Veri seti yaml: {write_dataset_yaml()}")


if __name__ == "__main__":
    main()
