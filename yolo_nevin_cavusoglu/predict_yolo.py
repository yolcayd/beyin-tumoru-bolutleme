"""YOLO-seg test tahmini (Nevin Çavuşoğlu).

best.pt, conf>=0.25, retina_masks=True, tüm örnek maskelerinin birleşimi (OR) -> 256x256 ikili maske.
Tahmin yoksa boş maske. Çıktı: predictions/<pred_name>/<slice_id>.png (0/255).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.data import read_image  # noqa: E402
from common.utils import load_protocol, slices_for_split  # noqa: E402
from common.utils import setup_ultralytics  # noqa: E402

setup_ultralytics()


def result_to_mask(res, h: int = 256, w: int = 256) -> np.ndarray:
    """ultralytics Results -> (h,w) uint8 {0,1}; örnekler OR ile birleştirilir."""
    if res.masks is None or len(res.masks) == 0:
        return np.zeros((h, w), np.uint8)
    m = res.masks.data  # (N,H,W), retina_masks=True ile orijinal çözünürlükte
    m = (m > 0.5).any(dim=0).to("cpu").numpy().astype(np.uint8)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m


def load_model(weights: Path):
    from ultralytics import YOLO

    return YOLO(str(weights))


def predict_kwargs(device: str) -> dict:
    th = load_protocol()["thresholds"]
    # save=False: ultralytics diske hiçbir şey yazmaz; yine de project/name proje içine sabitlenir ki
    # global ayarlardaki runs_dir'e (başka proje) asla düşülmesin.
    return dict(imgsz=256, conf=th["yolo_conf"], retina_masks=th["yolo_retina_masks"], device=device,
                verbose=False, save=False, project=str(ROOT / "runs"), name="predict_unused", exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model kimliği (ör. yolo11s_seg)")
    ap.add_argument("--run-name", default=None, help="runs/ altındaki eğitim klasörü (varsayılan model kimliği)")
    ap.add_argument("--pred-name", default=None, help="predictions/ altındaki klasör (varsayılan run-name)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    run_name = args.run_name or args.model
    pred_name = args.pred_name or run_name

    weights = ROOT / "runs" / run_name / "weights" / "best.pt"
    model = load_model(weights)
    kw = predict_kwargs(args.device)
    out_dir = ROOT / "predictions" / pred_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    df = slices_for_split(args.split)
    n_empty = 0
    for r in tqdm(df.itertuples(), total=len(df), desc=f"predict {pred_name}"):
        img_bgr = cv2.cvtColor(read_image(r.image_path), cv2.COLOR_RGB2BGR)  # ultralytics numpy girdisi BGR
        res = model.predict(img_bgr, **kw)[0]
        m = result_to_mask(res)
        n_empty += int(m.sum() == 0)
        cv2.imwrite(str(out_dir / f"{r.slice_id}.png"), m * 255)
    print(f"{len(df)} tahmin yazıldı -> {out_dir} (boş tahmin: {n_empty})")


if __name__ == "__main__":
    main()
