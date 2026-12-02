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

from common.utils import (assert_inside_project, load_protocol, seed_everything, setup_ultralytics,  # noqa: E402
                          write_json)

setup_ultralytics()  # ultralytics ayarlarını projeye izole et (global ayarlar başka projeyi gösterebilir)

YOLO_MODELS = ("yolo11s_seg", "yolov8s_seg", "yolo26s_seg")
WEIGHTS_DIR = ROOT / "runs" / "pretrained"
DATA_YAML = ROOT / "data" / "yolo" / "lgg_seg.yaml"


def pretrained_path(model_id: str) -> Path:
    proto = load_protocol()
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    return WEIGHTS_DIR / proto["models"][model_id]["weights"]


def load_pretrained(model_id: str):
    """Ön eğitimli COCO ağırlığını runs/pretrained/ altına indirip yükler."""
    from ultralytics import YOLO
    from ultralytics.utils.downloads import attempt_download_asset

    p = assert_inside_project(pretrained_path(model_id), "ön eğitimli ağırlık")
    if not p.exists():
        got = Path(attempt_download_asset(str(p)))  # tam yol verilir -> doğrudan runs/pretrained/ altına iner
        if got.exists() and got.resolve() != p.resolve():
            got.replace(p)
    return YOLO(str(p))


def checkpoint_paths_ok(path: Path) -> bool:
    """Yarıda kalmış checkpoint'in kayıtlı yolları (data, save_dir/project) proje içinde mi?"""
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    ta = ck.get("train_args") or {}
    for key in ("data", "save_dir", "project"):
        v = ta.get(key)
        if v and Path(v).is_absolute() and not Path(v).resolve().is_relative_to(ROOT.resolve()):
            print(f"[resume] checkpoint'teki {key}={v} proje dışında; devam ettirilmeyecek.")
            return False
    return True


def checkpoint_state(path: Path) -> str:
    """'resumable' (yarıda kalmış), 'finished' (optimizer'ı silinmiş, tamamlanmış) ya da 'none'."""
    import torch

    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        print(f"[resume] {path} okunamadı: {e}")
        return "none"
    if ck.get("epoch", -1) >= 0 and ck.get("optimizer") is not None:
        return "resumable"
    return "finished"


def add_timing_callbacks(model, run_dir: Path) -> None:
    """Epoch başına eğitim/doğrulama süresi ve medyan iterasyon süresi -> runs/<run>/epoch_times.csv
    (Faz 3'te tam veri epoch süresi tahmini için)."""
    import csv

    import numpy as np

    st: dict = {}
    out = run_dir / "epoch_times.csv"

    def on_epoch_start(trainer):
        st.update(t0=time.time(), tb=time.time(), iters=[])

    def on_batch_end(trainer):
        now = time.time()
        st["iters"].append(now - st["tb"])
        st["tb"] = now

    def on_train_epoch_end(trainer):
        st["t_train_end"] = time.time()

    def on_fit_epoch_end(trainer):
        it = st.get("iters", [])
        core = it[2:] if len(it) > 4 else it
        row = dict(epoch=int(trainer.epoch) + 1, train_sec=round(st["t_train_end"] - st["t0"], 3),
                   val_sec=round(time.time() - st["t_train_end"], 3), n_iters=len(it),
                   iter_median_sec=round(float(np.median(core)) if core else float("nan"), 4))
        new = not out.exists()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_train_epoch_end", on_train_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)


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
    # Bütün yollar açıkça proje içine verilir; global ultralytics ayarlarına (runs_dir/datasets_dir) hiç düşülmez.
    assert_inside_project(run_dir, "run klasörü")
    assert_inside_project(DATA_YAML, "veri yaml")
    state = checkpoint_state(last) if (args.resume and last.exists()) else "none"
    if state == "resumable" and not checkpoint_paths_ok(last):
        raise SystemExit(f"[resume] {last} proje dışını gösteriyor; güvenlik için durduruldu. Silip baştan eğitin.")
    if state == "resumable":
        print(f"[resume] {last}")
        resumed = True
        model = YOLO(str(last))
        model.train(resume=True, data=str(DATA_YAML), save_dir=str(run_dir))
        assert_inside_project(model.trainer.save_dir, "ultralytics save_dir")
    elif state == "finished" and (run_dir / "weights" / "best.pt").exists():
        # Bitmiş eğitimin last.pt'si optimizer'sız (stripped) olur; ultralytics bu durumda resume yerine
        # VARSAYILAN ayarlarla yeni eğitim başlatır. Bu yüzden eğitimi atlıyoruz.
        print(f"[resume] {last} tamamlanmış bir eğitime ait; eğitim atlanıyor.")
        resumed = True
    else:
        model = load_pretrained(args.model)
        (run_dir / "epoch_times.csv").unlink(missing_ok=True)
        add_timing_callbacks(model, run_dir)
        aug = proto["augmentation"]["yolo"]
        model.train(
            data=str(DATA_YAML),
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
            augmentations=[],  # ultralytics'in varsayılan albumentations eklerini (Blur, CLAHE, ...) kapat
            **aug,
        )
        assert_inside_project(model.trainer.save_dir, "ultralytics save_dir")
    dt = time.time() - t0
    if state == "finished":
        dt = 0.0
    info = summarize_run(run_dir, dt, dict(model_id=args.model, run_name=run_name, epochs=epochs, batch=batch,
                                           fraction=args.fraction, device=args.device, seed=seed, resumed=resumed,
                                           weights=proto["models"][args.model]["weights"]))
    write_json(info, run_dir / "train_info.json")
    print(info)
    if not (run_dir / "weights" / "best.pt").exists():
        sys.exit("best.pt bulunamadı")


if __name__ == "__main__":
    main()
