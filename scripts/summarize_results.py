"""Faz 4: gece eğitimi sonuç kontrolü.

Üretir:
  results/training_status.md          model başına eğitim durumu + tutarlılık kontrolü
  results/results_table_extended.md   tümörlü kesit + tüm kesit + hasta 3B Dice + verimlilik (en iyiler kalın)
  results/figures/training_curves.png kayıp ve doğrulama eğrileri (YOLO / U-Net ayrı alt grafikler)

Kullanım:  python scripts/summarize_results.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.figstyle import MODEL_COLORS, apply_style, short_name  # noqa: E402
from scripts.pipeline import ORDER_TABLE, display, family  # noqa: E402

RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
RUNS = ROOT / "runs"
LOGS = ROOT / "logs"
PRED = ROOT / "predictions"


def load_budget() -> dict:
    import yaml
    with open(ROOT / "configs" / "train_budget.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def log_errors(mid: str) -> list[str]:
    errs = []
    for step in ("train", "predict", "evaluate", "benchmark"):
        p = LOGS / f"{mid}_{step}.log"
        if not p.exists():
            errs.append(f"{step}: log yok")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if re.search(r"Traceback|CUDA out of memory|RuntimeError", txt):
            errs.append(f"{step}: hata izi var")
    return errs


def training_status() -> tuple[str, list[str]]:
    lines = ["# Gece eğitimi durumu", "",
             f"Üretim: {time.strftime('%Y-%m-%d %H:%M')} (`scripts/summarize_results.py`). Kaynak: "
             "`logs/overnight_status.md`, `logs/<model>_<adım>.log`, `runs/<model>/train_info.json`.", "",
             "| Model | Durum | Epoch (tamamlanan / bütçe) | Erken durdu | En iyi epoch | En iyi doğrulama skoru | "
             "Eğitim süresi | s/epoch | Test tahmini | Hata |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    problems: list[str] = []
    for mid in ORDER_TABLE:
        info_p = RUNS / mid / "train_info.json"
        done = (RUNS / mid / "DONE").exists()
        n_pred = len(list((PRED / mid).glob("*.png"))) if (PRED / mid).exists() else 0
        errs = log_errors(mid)
        if not info_p.exists():
            lines.append(f"| {display(mid)} | {'tamam' if done else 'EKSİK'} | – | – | – | – | – | – | {n_pred} | "
                         f"{'; '.join(errs) or '–'} |")
            problems.append(f"{mid}: train_info.json yok")
            continue
        info = json.loads(info_p.read_text(encoding="utf-8"))
        if family(mid) == "yolo":
            score = (f"maske mAP50-95 {info['best_val_mask_mAP50_95']:.4f} / mAP50 {info['best_val_mask_mAP50']:.4f}")
        else:
            score = f"Dice (tümörlü kesitler) {info['best_val_dice_tumor']:.4f}"
        t = info["train_time_sec"]
        lines.append(
            f"| {display(mid)} | {'tamam (DONE)' if done else 'EKSİK'} | {info['epochs_completed']} / {info['epochs']} | "
            f"{'evet' if info.get('early_stopped') else 'hayır'} | {info['best_epoch']} | {score} | "
            f"{int(t // 60)} dk {int(t % 60)} sn | {info['sec_per_epoch']:.1f} | {n_pred}/681 | "
            f"{'; '.join(errs) or 'yok'} |")
        if not done:
            problems.append(f"{mid}: DONE yok")
        if n_pred != 681:
            problems.append(f"{mid}: {n_pred} tahmin (681 beklenir)")
        problems += [f"{mid}: {e}" for e in errs]
    lines += ["",
              "Notlar:",
              "- YOLO'nun `best.pt` seçimi ultralytics fitness'ı (0.1·mAP50 + 0.9·mAP50-95, kutu+maske) ile, U-Net'inki "
              "doğrulama Dice'ı (tümörlü kesitler, kesit başına ortalama) ile yapılır; iki sütun doğrudan karşılaştırılamaz.",
              "- Erken durdurma sabrı: YOLO 20, U-Net 15 epoch. Bütçe üst sınırına (YOLO 100, U-Net 80) hiçbir model ulaşmadı.",
              "- U-Net'te kosinüs takvimi 80 epoch'a göre kurulduğundan erken durmada öğrenme oranı neredeyse hiç "
              "azalmamıştı (aşağıdaki tabloya bakınız).", ""]
    # U-Net öğrenme oranı durma anında
    lines += ["| Model | Başlangıç lr | Son epoch lr | Doğrulama Dice ilk 10 epoch std |", "|---|---|---|---|"]
    for mid in ORDER_TABLE:
        h = RUNS / mid / "history.csv"
        if family(mid) != "unet" or not h.exists():
            continue
        df = pd.read_csv(h)
        lines.append(f"| {display(mid)} | {df['lr'].iloc[0]:.2e} | {df['lr'].iloc[-1]:.2e} | "
                     f"{df['val_dice_tumor'].iloc[:10].std():.3f} |")
    return "\n".join(lines) + "\n", problems


def consistency_check() -> tuple[str, list[str]]:
    """metrics_summary.csv ↔ per_slice/per_patient ↔ efficiency.csv ↔ results_table.md."""
    ms = pd.read_csv(RESULTS / "metrics_summary.csv").set_index("model_id")
    ef = pd.read_csv(RESULTS / "efficiency.csv").set_index("model_id")
    table = (RESULTS / "results_table.md").read_text(encoding="utf-8")
    issues: list[str] = []
    rows = ["| Model | Kontrol | Sonuç |", "|---|---|---|"]
    for mid in ORDER_TABLE:
        ps = pd.read_csv(RESULTS / "per_slice" / f"{mid}.csv")
        pp = pd.read_csv(RESULTS / "per_patient" / f"{mid}.csv")
        s = ms.loc[mid]
        tum = ps[ps["has_tumor"] == 1]
        checks = {
            "kesit sayısı 681 / tümörlü 240 / hasta 17": (len(ps) == 681 and len(tum) == 240 and len(pp) == 17
                                                         and s["n_slices"] == 681 and s["n_tumor_slices"] == 240),
            "tümörlü Dice ortalaması (per_slice ↔ özet)": abs(tum["dice"].mean() - s["dice_mean"]) < 1e-4,
            "tüm kesit Dice ortalaması": abs(ps["dice"].mean() - s["dice_all_mean"]) < 1e-4,
            "HD95 ortalaması (n_hd95)": (abs(tum["hd95"].dropna().mean() - s["hd95_mean"]) < 1e-3
                                        and tum["hd95"].notna().sum() == s["n_hd95"]),
            "tahmini boş tümörlü kesit": int(tum["pred_empty"].sum()) == s["n_tumor_slices_pred_empty"],
            "hasta 3B Dice ortalaması": abs(pp["dice_3d"].mean() - s["patient_dice3d_mean"]) < 1e-4,
            "HD95 n + boş tahmin ≤ 240": s["n_hd95"] + s["n_tumor_slices_pred_empty"] == 240,
            "results_table.md Dice/ms/param": (f"{s['dice_mean']:.4f} ± {s['dice_std']:.4f}" in table
                                               and f"{ef.loc[mid, 'ms_per_image_mean']:.2f}" in table
                                               and f"{ef.loc[mid, 'params_M']:.2f}" in table),
            "efficiency: 681 görüntü, batch 1, 20 ısınma": (ef.loc[mid, "n_images"] == 681 and ef.loc[mid, "batch"] == 1
                                                           and ef.loc[mid, "warmup"] == 20),
        }
        for k, ok in checks.items():
            if not ok:
                issues.append(f"{mid}: {k} TUTARSIZ")
        n_ok = sum(checks.values())
        rows.append(f"| {display(mid)} | {len(checks)} kontrol | {n_ok}/{len(checks)} geçti"
                    + ("" if n_ok == len(checks) else " — " + ", ".join(k for k, v in checks.items() if not v)) + " |")
    txt = ["", "## Tutarlılık kontrolü", "",
           "`metrics_summary.csv` değerleri `per_slice/` ve `per_patient/` dosyalarından yeniden hesaplandı; "
           "`results_table.md` ve `efficiency.csv` ile karşılaştırıldı.", ""] + rows
    return "\n".join(txt) + "\n", issues


def extended_table() -> str:
    ms = pd.read_csv(RESULTS / "metrics_summary.csv").set_index("model_id").loc[ORDER_TABLE]
    ef = pd.read_csv(RESULTS / "efficiency.csv").set_index("model_id").loc[ORDER_TABLE]
    # (başlık, değer serisi, std serisi|None, ondalık, yüksek-iyi mi)
    cols = [
        ("Dice (tümörlü)", ms["dice_mean"], ms["dice_std"], 4, True),
        ("IoU (tümörlü)", ms["iou_mean"], ms["iou_std"], 4, True),
        ("Precision", ms["precision_mean"], ms["precision_std"], 4, True),
        ("Recall", ms["recall_mean"], ms["recall_std"], 4, True),
        ("HD95 (px)", ms["hd95_mean"], ms["hd95_std"], 2, False),
        ("Boş tahminli tümörlü kesit (/240)", ms["n_tumor_slices_pred_empty"], None, 0, False),
        ("Dice (tüm kesitler)", ms["dice_all_mean"], ms["dice_all_std"], 4, True),
        ("Boş kesitte FP oranı", ms["empty_slice_fp_rate"], None, 4, False),
        ("Hasta 3B Dice", ms["patient_dice3d_mean"], ms["patient_dice3d_std"], 4, True),
        ("Hasta 3B Dice (medyan)", ms["patient_dice3d_median"], None, 4, True),
        ("ms/görüntü", ef["ms_per_image_mean"], ef["ms_per_image_std"], 2, False),
        ("Parametre (M)", ef["params_M"], None, 2, False),
        ("GFLOPs", ef["gflops"], None, 2, False),
    ]
    head = "| Model | " + " | ".join(c[0] for c in cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    lines = ["# Genişletilmiş sonuç tablosu (test kümesi: 17 hasta, 681 kesit, 240 tümörlü)", "", head, sep]
    for mid in ORDER_TABLE:
        cells = []
        for _, v, sd, d, hi in cols:
            best = v.max() if hi else v.min()
            rounded = round(float(v[mid]), d)
            txt = f"{v[mid]:.{d}f}" + (f" ± {sd[mid]:.{d}f}" if sd is not None else "")
            cells.append(f"**{txt}**" if rounded == round(float(best), d) else txt)
        lines.append(f"| {display(mid)} | " + " | ".join(cells) + " |")
    hw = ef.iloc[0]
    lines += ["",
              "- Kalın: sütundaki en iyi değer (Dice/IoU/Precision/Recall yüksek, HD95/FP/süre/parametre düşük iyi).",
              "- Tümörlü kesit sütunları: GT'de tümör olan 240 test kesitinde kesit başına ortalama ± std. HD95 yalnızca "
              "GT ve tahminin ikisi de boş olmadığında hesaplanır (n = 240 − boş tahminli kesit).",
              "- Tüm kesitler: GT ve tahmin ikisi de boşsa Dice = 1. Boş kesitte FP oranı: 441 tümörsüz kesitten "
              "tahmini boş olmayanların oranı.",
              "- Hasta 3B Dice: hastanın tüm kesitleri yığılarak hesaplanan Dice; 17 hasta üzerinden ortalama ± std.",
              f"- Hız: batch=1, 256×256, FP32, {hw['gpu']}, 20 ısınma, 681 test kesiti; bellekteki uint8 görüntü → "
              "CPU'da ikili maske (ön/son işleme dahil). GFLOPs 256×256 girdi için (2×MAC).",
              "- Tek seed (42) ve tek eğitim; farklar istatistiksel olarak sınanmalıdır (bkz. `results/stats.csv`).",
              "", f"Üretim: {time.strftime('%Y-%m-%d %H:%M')} (`scripts/summarize_results.py`)."]
    return "\n".join(lines) + "\n"


def training_curves(out: Path) -> None:
    import matplotlib.pyplot as plt
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    (a_yl, a_ym), (a_ul, a_ud) = axes
    for mid in ORDER_TABLE:
        c = MODEL_COLORS[mid]
        info = json.loads((RUNS / mid / "train_info.json").read_text(encoding="utf-8"))
        be = info["best_epoch"]
        if family(mid) == "yolo":
            df = pd.read_csv(RUNS / mid / "results.csv")
            df.columns = [x.strip() for x in df.columns]
            a_yl.plot(df["epoch"], df["train/seg_loss"], color=c, lw=1.6, label=f"{short_name(mid)} eğitim")
            a_yl.plot(df["epoch"], df["val/seg_loss"], color=c, lw=1.6, ls="--", label=f"{short_name(mid)} doğrulama")
            y = df["metrics/mAP50-95(M)"]
            a_ym.plot(df["epoch"], y, color=c, lw=1.6, label=short_name(mid))
            yb = float(y[df["epoch"] == be].iloc[0])
            a_ym.plot([be], [yb], marker="o", ms=8, color=c, mec="white", mew=1.5, zorder=5)
        else:
            df = pd.read_csv(RUNS / mid / "history.csv")
            a_ul.plot(df["epoch"], df["train_loss"], color=c, lw=1.6, label=f"{short_name(mid)} eğitim")
            a_ul.plot(df["epoch"], df["val_loss"], color=c, lw=1.6, ls="--", label=f"{short_name(mid)} doğrulama")
            a_ud.plot(df["epoch"], df["val_dice_tumor"], color=c, lw=1.6, label=short_name(mid))
            yb = float(df.loc[df["epoch"] == be, "val_dice_tumor"].iloc[0])
            a_ud.plot([be], [yb], marker="o", ms=8, color=c, mec="white", mew=1.5, zorder=5)
    a_yl.set(title="YOLO: maske (seg) kaybı", xlabel="Epoch", ylabel="Kayıp", ylim=(0, 6))
    a_yl.text(0.98, 0.62, "İlk epoch'lardaki doğrulama sıçramaları\n(YOLOv8s ≈ 12) eksen dışında kırpıldı",
              transform=a_yl.transAxes, ha="right", fontsize=7, color="#666666")
    a_ym.set(title="YOLO: doğrulama maske mAP50-95", xlabel="Epoch", ylabel="mAP50-95 (maske)")
    a_ul.set(title="U-Net: Dice + BCE kaybı", xlabel="Epoch", ylabel="Kayıp")
    a_ud.set(title="U-Net: doğrulama Dice (tümörlü kesitler)", xlabel="Epoch", ylabel="Dice")
    for ax in axes.ravel():
        ax.legend(fontsize=7.5, frameon=False)
    fig.text(0.5, 0.005, "Daire: kaydedilen en iyi checkpoint (YOLO: ultralytics fitness, U-Net: doğrulama Dice). "
             "Kesikli çizgi: doğrulama kaybı.", ha="center", fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main() -> None:
    status, problems = training_status()
    cons, issues = consistency_check()
    (RESULTS / "training_status.md").write_text(status + cons, encoding="utf-8")
    (RESULTS / "results_table_extended.md").write_text(extended_table(), encoding="utf-8")
    training_curves(FIGS / "training_curves.png")
    print(status + cons)
    print("SORUNLAR:", problems or "yok")
    print("TUTARSIZLIKLAR:", issues or "yok")


if __name__ == "__main__":
    main()
