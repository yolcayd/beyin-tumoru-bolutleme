"""Ortak verimlilik ölçümü: parametre (M), GFLOPs, ms/görüntü -> results/efficiency.csv.

Ölçüm tanımı (her model için aynı):
- batch = 1, 256x256, 20 ısınma adımı, ardından TÜM test kesitleri üzerinde tek tek ölçüm.
- Zamanlanan bölge: bellekteki uint8 HxWx3 görüntü -> CPU'da ikili maske (numpy). Son işleme dahildir.
  * U-Net: tensöre çevirme + cihaza taşıma + ImageNet normalizasyonu + ileri geçiş + sigmoid + eşik + CPU'ya alma.
  * YOLO : ultralytics predict (letterbox, /255, ileri geçiş, NMS, maske üretimi, retina_masks) + OR birleşimi.
- CUDA'da her ölçümün başında ve sonunda torch.cuda.synchronize(). FP32 (iki aile için de).
- Diskten okuma zamanlamaya dahil değildir (görüntüler önceden belleğe yüklenir).

Örnek: python common/benchmark.py --models yolo11s_seg unet_effb0
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data import read_image  # noqa: E402
from common.utils import base_model_id, get_device, hardware_info, load_protocol, slices_for_split  # noqa: E402


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def count_params(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def unet_runner(model_id: str, run_name: str, device: str):
    from unet_yusuf_olcay_dirik.predict_unet import load_trained

    model = load_trained(model_id, ROOT / "runs" / run_name / "weights" / "best.pth", device)
    n = load_protocol()["normalization"]["unet"]
    thr = float(load_protocol()["thresholds"]["unet_sigmoid"])
    mean = torch.tensor(n["mean"], device=device).view(1, 3, 1, 1) * 255.0
    std = torch.tensor(n["std"], device=device).view(1, 3, 1, 1) * 255.0

    @torch.inference_mode()
    def run(img: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(img).to(device).permute(2, 0, 1).unsqueeze(0).float()
        x = (x - mean) / std
        prob = torch.sigmoid(model(x))
        return (prob[0, 0] > thr).to("cpu").numpy().astype(np.uint8)

    params = count_params(model)
    gflops = float("nan")
    try:
        from thop import profile

        macs, _ = profile(copy.deepcopy(model), inputs=(torch.zeros(1, 3, 256, 256, device=device),), verbose=False)
        gflops = 2 * macs / 1e9
    except Exception as e:  # noqa: BLE001
        print(f"[uyarı] GFLOPs hesaplanamadı: {e}")
    return run, params, gflops


def yolo_runner(model_id: str, run_name: str, device: str):
    from common.utils import setup_ultralytics

    setup_ultralytics()
    from yolo_nevin_cavusoglu.predict_yolo import load_model, predict_kwargs, result_to_mask

    model = load_model(ROOT / "runs" / run_name / "weights" / "best.pt")
    params = count_params(model.model)
    gflops = float("nan")
    try:
        from ultralytics.utils.torch_utils import get_flops

        gflops = float(get_flops(model.model, imgsz=256))
    except Exception as e:  # noqa: BLE001
        print(f"[uyarı] GFLOPs hesaplanamadı: {e}")
    kw = predict_kwargs("0" if device.startswith("cuda") else device)

    def run(img_rgb: np.ndarray) -> np.ndarray:
        res = model.predict(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), **kw)[0]
        return result_to_mask(res)

    return run, params, gflops


def benchmark(name: str, device: str, warmup: int) -> dict:
    mid = base_model_id(name)
    family = load_protocol()["models"][mid]["family"]
    images = [read_image(p) for p in slices_for_split("test")["image_path"]]
    run, params, gflops = (yolo_runner if family == "yolo" else unet_runner)(mid, name, device)

    for i in range(warmup):
        run(images[i % len(images)])
    _sync(device)
    times = []
    for img in images:
        _sync(device)
        t0 = time.perf_counter()
        run(img)
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    hw = hardware_info()
    return dict(model_id=name, family=family, params_M=round(params / 1e6, 3), gflops=round(gflops, 2),
                ms_per_image_mean=round(float(t.mean()), 3), ms_per_image_std=round(float(t.std(ddof=1)), 3),
                ms_per_image_median=round(float(np.median(t)), 3), fps=round(1000 / float(t.mean()), 1),
                n_images=len(t), warmup=warmup, batch=1, precision="fp32", device=device,
                gpu=hw.get("gpu", "") if device.startswith("cuda") else hw.get("cpu", ""),
                torch=torch.__version__, os=hw.get("os", ""), cpu=hw.get("cpu", ""),
                measured_at=time.strftime("%Y-%m-%d %H:%M"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="runs/ altındaki eğitim klasörü adları")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    proto = load_protocol()
    device = get_device(args.device if args.device != "0" else "cuda")
    out_csv = Path(args.out) / "efficiency.csv"
    rows = []
    for name in args.models:
        r = benchmark(name, device, int(proto["benchmark"]["warmup"]))
        rows.append(r)
        print(f"[{name}] {r['params_M']} M param, {r['gflops']} GFLOPs, {r['ms_per_image_mean']:.2f}"
              f"±{r['ms_per_image_std']:.2f} ms/görüntü ({r['fps']} FPS)")
    new = pd.DataFrame(rows)
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        new = pd.concat([old[~old["model_id"].isin(new["model_id"])], new], ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(out_csv, index=False)
    print(f"Yazıldı: {out_csv}")


if __name__ == "__main__":
    main()
