"""Ortak yardımcılar: proje kökü, protokol yükleme, seed, cihaz seçimi."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL_IDS = ["yolo11s_seg", "yolov8s_seg", "yolo26s_seg", "unet_effb0", "unet_resnet50"]


ULTRALYTICS_CONFIG_DIR = ROOT / ".ultralytics"


def setup_ultralytics() -> None:
    """Ultralytics ayarlarını bu projeye izole eder (ultralytics import edilmeden ÖNCE çağrılmalı).

    Kullanıcının global ayarları başka bir projeyi gösterebilir (runs_dir/datasets_dir); bu nedenle
    YOLO_CONFIG_DIR proje içindeki .ultralytics/ klasörüne yönlendirilir ve dizinler projeye sabitlenir.
    Analitik gönderimi (sync) kapatılır."""
    os.environ["YOLO_CONFIG_DIR"] = str(ULTRALYTICS_CONFIG_DIR)
    ULTRALYTICS_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    from ultralytics import settings

    want = dict(datasets_dir=str(ROOT / "data"), weights_dir=str(ROOT / "runs" / "pretrained"),
                runs_dir=str(ROOT / "runs"), sync=False)
    if any(settings.get(k) != v for k, v in want.items()):
        settings.update(want)


def assert_inside_project(path: str | Path, what: str = "yol") -> Path:
    """Yol proje klasörünün dışındaysa hata verir (başka projelere yanlışlıkla yazmayı önler)."""
    p = Path(path).resolve()
    if not p.is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"{what} proje klasörünün dışında: {p} (beklenen: {ROOT} altı)")
    return p


def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_protocol() -> dict:
    return load_yaml(ROOT / "configs" / "protocol.yaml")


def model_family(model_id: str) -> str:
    base = model_id.removesuffix("_smoke").removesuffix("_dry")
    return load_protocol()["models"][base]["family"]


def base_model_id(model_id: str) -> str:
    """'yolo11s_seg_smoke' -> 'yolo11s_seg'."""
    for m in MODEL_IDS:
        if model_id == m or model_id.startswith(m + "_"):
            return m
    raise ValueError(f"Bilinmeyen model kimliği: {model_id}")


def seed_everything(seed: int | None = None, deterministic: bool = False) -> int:
    if seed is None:
        seed = int(load_protocol()["seed"])
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


def get_device(requested: str | None = None) -> str:
    import torch

    if requested and requested != "auto":
        if requested.isdigit():
            return f"cuda:{requested}"
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware_info() -> dict:
    hw_path = ROOT / "configs" / "hardware.yaml"
    if hw_path.exists():
        return load_yaml(hw_path)
    return {}


def write_json(obj: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_split() -> "pd.DataFrame":  # noqa: F821
    import pandas as pd

    return pd.read_csv(ROOT / load_protocol()["split"]["csv"])


def read_index() -> "pd.DataFrame":  # noqa: F821
    import pandas as pd

    return pd.read_csv(ROOT / load_protocol()["data"]["index_csv"])


def slices_for_split(split: str) -> "pd.DataFrame":  # noqa: F821
    """index.csv + split.csv birleşimi; yalnızca istenen kümenin kesitleri (sıralı)."""
    idx = read_index()
    sp = read_split()
    df = idx.merge(sp, on="patient_id", how="inner")
    df = df[df["split"] == split].sort_values(["patient_id", "slice_no"]).reset_index(drop=True)
    for c in ("image_path", "mask_path"):
        df[c] = df[c].map(lambda p: str(ROOT / p))
    return df
