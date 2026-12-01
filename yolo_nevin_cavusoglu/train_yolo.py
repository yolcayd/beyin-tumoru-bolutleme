"""YOLO-seg eğitimi (Nevin Çavuşoğlu). Ortak protokoldeki artırma ve eğitim parametreleri birebir kullanılır.

Örnek:
  python yolo_nevin_cavusoglu/train_yolo.py --model yolo11s_seg --epochs 50
  python yolo_nevin_cavusoglu/train_yolo.py --model yolo11s_seg --resume
Çıktı: runs/<run_name>/ (weights/best.pt, last.pt, results.csv, train_info.json)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import load_protocol, seed_everything, write_json  # noqa: E402

YOLO_MODELS = ("yolo11s_seg", "yolov8s_seg", "yolo26s_seg")
WEIGHTS_DIR = ROOT / "runs" / "pretrained"


def pretrained_path(model_id: str) -> Path:
    proto = load_protocol()
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return WEIGHTS_DIR / proto["models"][model_id]["weights"]


def load_pretrained(model_id: str):
    """Ön eğitimli COCO ağırlığını runs/pretrained/ altına indirip yükler."""
    from ultralytics import YOLO
    from ultralytics.utils.downloads import attempt_download_asset

    p = pretrained_path(model_id)
    if not p.exists():
        got = Path(attempt_download_asset(p.name))  # çalışma dizinine iner
        if got.exists() and got.resolve() != p.resolve():
            got.replace(p)
    return YOLO(str(p))


def summarize_run(run_dir: Path, t_sec: float | None, args_dict: dict) -> dict:
    import pandas as pd

    info = dict(args_dict)
    rc = run_dir / "results.csv"
    if rc.exists():
        df = pd.read_csv(rc)
        df.columns = [c.strip() for c in df.columns]
        info["epochs_completed"] = int(df["epoch"].max())
        key = "metrics/mAP50-95(M)" if "metrics/mAP50-95(M)" in df.columns else None
        if key:
            # ultralytics fitness: 0.1*mAP50 + 0.9*mAP50-95 (kutu+maske toplamı)
            fit = (0.1 * df.get("metrics/mAP50(B)", 0) + 0.9 * df.get("metrics/mAP50-95(B)", 0)
                   + 0.1 * df.get("metrics/mAP50(M)", 0) + 0.9 * df["metrics/mAP50-95(M)"])
            b = int(fit.idxmax())
            info["best_epoch"] = int(df.loc[b, "epoch"])
            info["best_val_mask_mAP50"] = float(df.loc[b, "metrics/mAP50(M)"])
            info["best_val_mask_mAP50_95"] = float(df.loc[b, "metrics/mAP50-95(M)"])
        info["early_stopped"] = bool(info["epochs_completed"] < args_dict.get("epochs", 0))
    if t_sec is not None:
        prev = 0.0
        old = run_dir / "train_info.json"
        if args_dict.get("resumed") and old.exists():
            import json

            prev = float(json.loads(old.read_text(encoding="utf-8")).get("train_time_sec", 0.0))
        info["train_time_sec"] = round(prev + t_sec, 1)
        if info.get("epochs_completed"):
            info["sec_per_epoch"] = round(info["train_time_sec"] / info["epochs_completed"], 1)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=YOLO_MODELS)
    ap.add_argument("--epochs", type=int, default=None, help="Varsayılan: configs/train_budget.yaml")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-name", default=None, help="runs/ altındaki klasör adı (varsayılan model kimliği)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    proto = load_protocol()
    seed = seed_everything()
    run_name = args.run_name or args.model
    run_dir = ROOT / "runs" / run_name
    ycfg = proto["training"]["yolo"]
    batch = args.batch or ycfg["batch"]
    epochs = args.epochs
    if epochs is None:
        from common.utils import load_yaml

        epochs = int(load_yaml("configs/train_budget.yaml")["epochs"][args.model])

    from ultralytics import YOLO

    t0 = time.time()
    last = run_dir / "weights" / "last.pt"
    resumed = False
    if args.resume and last.exists():
        print(f"[resume] {last}")
        resumed = True
        try:
            YOLO(str(last)).train(resume=True)
        except AssertionError as e:  # ör. "training to N epochs is finished"
            print(f"[resume] devam edilemedi: {e}")
    else:
        model = load_pretrained(args.model)
        aug = proto["augmentation"]["yolo"]
        model.train(
            data=str(ROOT / "data" / "yolo" / "lgg_seg.yaml"),
            epochs=epochs,
            batch=batch,
            imgsz=ycfg["imgsz"],
            device=args.device,
            seed=seed,
            deterministic=True,
            patience=ycfg["patience"],
            project=str(ROOT / "runs"),
            name=run_name,
            exist_ok=True,
            fraction=args.fraction,
            workers=args.workers,
            cache="ram",
            pretrained=True,
            single_cls=True,
            close_mosaic=0,
            plots=True,
            verbose=True,
            **aug,
        )
    dt = time.time() - t0
    info = summarize_run(run_dir, dt, dict(model_id=args.model, run_name=run_name, epochs=epochs, batch=batch,
                                           fraction=args.fraction, device=args.device, seed=seed, resumed=resumed,
                                           weights=proto["models"][args.model]["weights"]))
    write_json(info, run_dir / "train_info.json")
    print(info)
    if not (run_dir / "weights" / "best.pt").exists():
        sys.exit("best.pt bulunamadı")


if __name__ == "__main__":
    main()
