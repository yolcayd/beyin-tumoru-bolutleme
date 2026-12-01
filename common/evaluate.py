"""Ortak değerlendirme — modeller arasında TEK değerlendirme kodu.

Girdi : predictions/<name>/<slice_id>.png (0/255), GT: data/index.csv maskeleri, test kümesi: splits/split.csv
Çıktı : <out>/per_slice/<name>.csv, <out>/per_patient/<name>.csv, <out>/metrics_summary.csv (model_id'ye göre
        satır güncellenir). Varsayılan <out> = results/.

Raporlama düzeyleri (CLAUDE.md):
 1. Tümörlü kesitler (ana tablo): GT'de tümör olan test kesitlerinde kesit başına ortalama ± std.
 2. Tüm kesitler: GT ve tahmin boşsa Dice=IoU=1; ayrıca boş kesitlerde yanlış pozitif oranı.
 3. Hasta bazlı 3B Dice: hastanın kesitleri yığılarak.
 HD95 yalnızca GT ve tahmin ikisi de boş değilse; tahmini boş kalan tümörlü kesit sayısı ayrıca raporlanır.

Örnek: python common/evaluate.py --models yolo11s_seg unet_effb0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import metrics as M  # noqa: E402
from common.data import read_mask  # noqa: E402
from common.utils import slices_for_split  # noqa: E402


def read_pred(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != (256, 256):
        raise ValueError(f"Tahmin boyutu {m.shape} != (256,256): {path}")
    return (m > 127).astype(np.uint8)


def evaluate_model(name: str, pred_root: Path, split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = slices_for_split(split)
    pdir = pred_root / name
    missing = [s for s in df["slice_id"] if not (pdir / f"{s}.png").exists()]
    if missing:
        raise FileNotFoundError(f"{name}: {len(missing)} tahmin eksik (ör. {missing[:3]})")

    rows, vols = [], {}
    for r in df.itertuples():
        gt = read_mask(r.mask_path)
        pr = read_pred(pdir / f"{r.slice_id}.png")
        met = M.all_metrics(gt, pr, with_hd95=True)
        rows.append(dict(slice_id=r.slice_id, patient_id=r.patient_id, slice_no=r.slice_no,
                         has_tumor=int(gt.any()), pred_empty=int(not pr.any()), **met))
        vols.setdefault(r.patient_id, ([], []))
        vols[r.patient_id][0].append(gt)
        vols[r.patient_id][1].append(pr)
    ps = pd.DataFrame(rows)

    prow = []
    for pid, (g, p) in vols.items():
        g3, p3 = np.stack(g), np.stack(p)
        tp, fp, fn = M.confusion(g3, p3)
        prow.append(dict(patient_id=pid, n_slices=len(g), n_tumor_slices=int(sum(x.any() for x in g)),
                         gt_voxels=int(g3.sum()), pred_voxels=int(p3.sum()), tp=tp, fp=fp, fn=fn,
                         dice_3d=M.dice(g3, p3), iou_3d=M.iou(g3, p3)))
    pp = pd.DataFrame(prow)

    tum = ps[ps["has_tumor"] == 1]
    emp = ps[ps["has_tumor"] == 0]
    hd = tum["hd95"].dropna()

    def ms(s: pd.Series) -> tuple[float, float]:
        s = s.dropna()
        return float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else 0.0

    summ = dict(model_id=name, split=split, n_slices=len(ps), n_tumor_slices=len(tum), n_empty_slices=len(emp),
                n_patients=len(pp))
    for k in ("dice", "iou", "precision", "recall"):
        summ[f"{k}_mean"], summ[f"{k}_std"] = ms(tum[k])
    summ["hd95_mean"], summ["hd95_std"] = ms(hd)
    summ["hd95_median"] = float(hd.median()) if len(hd) else float("nan")
    summ["n_hd95"] = int(len(hd))
    summ["n_tumor_slices_pred_empty"] = int(tum["pred_empty"].sum())
    summ["dice_all_mean"], summ["dice_all_std"] = ms(ps["dice"])
    summ["iou_all_mean"], summ["iou_all_std"] = ms(ps["iou"])
    summ["empty_slice_fp_rate"] = float((emp["pred_empty"] == 0).mean()) if len(emp) else float("nan")
    summ["n_empty_slices_with_fp"] = int((emp["pred_empty"] == 0).sum())
    summ["patient_dice3d_mean"], summ["patient_dice3d_std"] = ms(pp["dice_3d"])
    summ["patient_dice3d_median"] = float(pp["dice_3d"].median())
    # Tüm test kümesi üzerinde toplanmış (mikro) Dice — ek bilgi
    TP, FP, FN = ps["tp"].sum(), ps["fp"].sum(), ps["fn"].sum()
    summ["dice_global_micro"] = float(2 * TP / (2 * TP + FP + FN)) if (2 * TP + FP + FN) else 1.0
    return ps, pp, summ


def update_summary(summary_csv: Path, new_rows: list[dict]) -> pd.DataFrame:
    new = pd.DataFrame(new_rows)
    if summary_csv.exists():
        old = pd.read_csv(summary_csv)
        old = old[~old["model_id"].isin(new["model_id"])]
        new = pd.concat([old, new], ignore_index=True)
    order = ["yolov8s_seg", "yolo11s_seg", "yolo26s_seg", "unet_effb0", "unet_resnet50"]
    new["_o"] = new["model_id"].map(lambda m: order.index(m) if m in order else 99)
    new = new.sort_values(["_o", "model_id"]).drop(columns="_o").reset_index(drop=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(summary_csv, index=False, float_format="%.5f")
    return new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="predictions/ altındaki klasör adları")
    ap.add_argument("--pred-root", default=str(ROOT / "predictions"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    out = Path(args.out)
    (out / "per_slice").mkdir(parents=True, exist_ok=True)
    (out / "per_patient").mkdir(parents=True, exist_ok=True)

    rows = []
    for name in args.models:
        ps, pp, summ = evaluate_model(name, Path(args.pred_root), args.split)
        ps.to_csv(out / "per_slice" / f"{name}.csv", index=False, float_format="%.5f")
        pp.to_csv(out / "per_patient" / f"{name}.csv", index=False, float_format="%.5f")
        rows.append(summ)
        print(f"[{name}] Dice(tümörlü)={summ['dice_mean']:.4f}±{summ['dice_std']:.4f} "
              f"IoU={summ['iou_mean']:.4f} HD95={summ['hd95_mean']:.2f} "
              f"Dice(tüm)={summ['dice_all_mean']:.4f} 3B Dice={summ['patient_dice3d_mean']:.4f} "
              f"boş-FP oranı={summ['empty_slice_fp_rate']:.3f} boş tahminli tümörlü={summ['n_tumor_slices_pred_empty']}")
    update_summary(out / "metrics_summary.csv", rows)
    print(f"Yazıldı: {out / 'metrics_summary.csv'}")


if __name__ == "__main__":
    main()
