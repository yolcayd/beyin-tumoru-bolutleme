"""configs/epoch_time_estimates.yaml -> configs/train_budget.yaml (toplam bütçe 7 saat).

Kurallar (FAZLAR.md Faz 3.6): sınırlar YOLO 25–100, U-Net 20–80 epoch. Önce hepsi üst sınırda denenir.
Sığmazsa önce karşılaştırma modelleri (yolov8s_seg, yolo26s_seg, unet_resnet50) ortak bir oranla alt sınıra
kadar kısılır; yine sığmazsa ana modeller (yolo11s_seg, unet_effb0) kısılır.
Her model için tahmin/evaluate/benchmark ve süreç başlatma süreleri de bütçeden düşülür; tahminlere %10
güvenlik payı eklenir (tahminin içindeki %10'a ek olarak).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import load_protocol, load_yaml  # noqa: E402

BUDGET_H = 7.0
LIMITS = {"yolo": (25, 100), "unet": (20, 80)}
SAFETY = 1.10
MAIN = {"yolo11s_seg", "unet_effb0"}


def compute(est: dict, budget_sec: float) -> tuple[dict, float]:
    proto = load_protocol()
    fam = {m: proto["models"][m]["family"] for m in est}
    t = {m: est[m]["est_epoch_sec"] * SAFETY for m in est}
    fixed = sum(est[m].get("post_train_sec", 60) + max(est[m].get("startup_sec", 30), 30) + 60 for m in est)
    ep = {m: LIMITS[fam[m]][1] for m in est}

    def total(e):
        return fixed + sum(e[m] * t[m] for m in e)

    for group in ([m for m in est if m not in MAIN], [m for m in est if m in MAIN]):
        if total(ep) <= budget_sec:
            break
        lo, hi = 0.0, 1.0  # ortak oran: e = lo_lim + r*(hi_lim - lo_lim)
        for _ in range(50):
            mid = (lo + hi) / 2
            trial = dict(ep)
            for m in group:
                a, b = LIMITS[fam[m]]
                trial[m] = int(a + mid * (b - a))
            lo, hi = (mid, hi) if total(trial) <= budget_sec else (lo, mid)
        for m in group:
            a, b = LIMITS[fam[m]]
            ep[m] = int(a + lo * (b - a))
    return ep, total(ep)


def main() -> None:
    est = load_yaml("configs/epoch_time_estimates.yaml")["models"]
    budget = BUDGET_H * 3600
    ep, tot = compute(est, budget)
    doc = dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M"),
        total_budget_hours=BUDGET_H,
        estimated_total_hours=round(tot / 3600, 2),
        note=("Epoch sayilari olculen epoch surelerinden hesaplandi (scripts/make_budget.py). Erken durdurma "
              "(U-Net: ilk 40 epoch yok, sonra sabir 30 [protokol v2]; YOLO patience 20) gercek sureyi kisaltabilir."),
        limits={"yolo": list(LIMITS["yolo"]), "unet": list(LIMITS["unet"])},
        epochs=ep,
        est_epoch_sec={m: est[m]["est_epoch_sec"] for m in est},
        est_model_hours={m: round(ep[m] * est[m]["est_epoch_sec"] * SAFETY / 3600, 2) for m in est},
    )
    with open(ROOT / "configs" / "train_budget.yaml", "w", encoding="utf-8") as f:
        f.write("# Gece egitimi butcesi (7 saat). scripts/make_budget.py tarafindan uretildi.\n")
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
    print(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    if tot > budget:
        print("UYARI: alt sınırlarda bile bütçe aşılıyor!")


if __name__ == "__main__":
    main()
