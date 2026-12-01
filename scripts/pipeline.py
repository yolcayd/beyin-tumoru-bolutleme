"""smoke_test.py ve run_overnight.py'nin paylaştığı adım komutları ve alt süreç çalıştırıcısı."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.utils import load_protocol  # noqa: E402

PY = sys.executable
ORDER_OVERNIGHT = ["yolo11s_seg", "unet_effb0", "yolov8s_seg", "unet_resnet50", "yolo26s_seg"]
ORDER_TABLE = ["yolov8s_seg", "yolo11s_seg", "yolo26s_seg", "unet_effb0", "unet_resnet50"]


def family(mid: str) -> str:
    return load_protocol()["models"][mid]["family"]


def display(mid: str) -> str:
    return load_protocol()["models"][mid]["display"]


def cmd_train(mid: str, run_name: str, epochs: int | None = None, fraction: float = 1.0, resume: bool = False,
              batch: int | None = None) -> list[str]:
    script = "yolo_nevin_cavusoglu/train_yolo.py" if family(mid) == "yolo" else "unet_yusuf_olcay_dirik/train_unet.py"
    c = [PY, str(ROOT / script), "--model", mid, "--run-name", run_name, "--fraction", str(fraction)]
    if epochs is not None:
        c += ["--epochs", str(epochs)]
    if batch is not None:
        c += ["--batch", str(batch)]
    if resume:
        c += ["--resume"]
    return c


def cmd_predict(mid: str, run_name: str, pred_name: str) -> list[str]:
    script = "yolo_nevin_cavusoglu/predict_yolo.py" if family(mid) == "yolo" else "unet_yusuf_olcay_dirik/predict_unet.py"
    return [PY, str(ROOT / script), "--model", mid, "--run-name", run_name, "--pred-name", pred_name]


def cmd_evaluate(names: list[str], out: Path | None = None) -> list[str]:
    c = [PY, str(ROOT / "common/evaluate.py"), "--models", *names]
    return c + (["--out", str(out)] if out else [])


def cmd_benchmark(names: list[str], out: Path | None = None) -> list[str]:
    c = [PY, str(ROOT / "common/benchmark.py"), "--models", *names]
    return c + (["--out", str(out)] if out else [])


def child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env["YOLO_CONFIG_DIR"] = str(ROOT / ".ultralytics")  # global ultralytics ayarlarından izole
    return env


def run_step(cmd: list[str], log_path: Path, append: bool = False) -> tuple[int, float]:
    """Komutu alt süreçte çalıştırır, stdout+stderr -> log. (dönüş kodu, saniye)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "a" if append else "w", encoding="utf-8", errors="replace") as f:
        f.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} $ {' '.join(cmd)}\n")
        f.flush()
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, env=child_env(),
                            stdin=subprocess.DEVNULL).returncode
        f.write(f"\n# çıkış kodu {rc}, süre {time.time() - t0:.1f} s\n")
    return rc, time.time() - t0


def log_tail(log_path: Path, n: int = 15) -> str:
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines()
        return "\n".join(l for l in lines if l.strip())[-3000:] if lines else ""
    except FileNotFoundError:
        return ""
