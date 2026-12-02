"""Gece eğitim hattı (saf Python; Windows/macOS/Linux).

Sıra: yolo11s_seg -> unet_effb0 -> yolov8s_seg -> unet_resnet50 -> yolo26s_seg
Her model: eğit -> test tahmini -> evaluate -> benchmark (her adım ayrı alt süreç; log: logs/<model_id>_<adım>.log)
- Biten model runs/<model_id>/DONE ile işaretlenir; yeniden çalıştırılırsa atlanır.
- Yarıda kalan U-Net --resume (last.pth), YOLO ultralytics resume (last.pt) ile sürdürülür.
- Hata veren model loglanır, sıradakine geçilir.
- Her model sonunda logs/overnight_status.md'ye saat, süre, durum, özet metrik eklenir.
- Sonda results/results_table.md yazılır; ardından `claude` PATH'te varsa Faz 4–6 başlatılır.

Kullanım:
  python scripts/run_overnight.py                # gerçek gece çalışması (epoch'lar configs/train_budget.yaml)
  python scripts/run_overnight.py --dry-run      # her adım 1 epoch, fraction 0.02; claude çağrısı YOK
  python scripts/run_overnight.py --models unet_effb0 unet_resnet50 --no-claude --no-benchmark
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pipeline import (ORDER_OVERNIGHT, ORDER_TABLE, child_env, cmd_benchmark, cmd_evaluate,  # noqa: E402
                              cmd_predict, cmd_train, display, family, log_tail, run_step)

CLAUDE_PROMPT = "FAZLAR.md dosyasındaki Faz 4, Faz 5 ve Faz 6'yı gözetimsiz çalışma kurallarına uyarak uygula."


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def fmt_dur(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}sa {m:02d}dk {s:02d}sn"


def prevent_sleep() -> None:
    """Windows'ta çalışma süresince sistemin uykuya geçmesini engeller (ekran kapanabilir)."""
    if platform.system() == "Windows":
        try:
            import ctypes

            ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_AWAYMODE_REQUIRED = 0x80000000, 0x00000001, 0x00000040
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
        except Exception as e:  # noqa: BLE001
            print(f"[uyarı] uyku engellenemedi: {e}")


class Ctx:
    def __init__(self, dry: bool):
        self.dry = dry
        self.suffix = "_dry" if dry else ""
        self.logs = ROOT / "logs" / ("dry" if dry else "")
        self.results = (self.logs / "results") if dry else (ROOT / "results")
        self.status = self.logs / "overnight_status.md"
        self.table = self.results / "results_table.md"

    def status_write(self, text: str) -> None:
        self.status.parent.mkdir(parents=True, exist_ok=True)
        with open(self.status, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        print(text, flush=True)


def summary_line(ctx: Ctx, rn: str) -> str:
    parts = []
    ti = ROOT / "runs" / rn / "train_info.json"
    if ti.exists():
        info = json.loads(ti.read_text(encoding="utf-8"))
        parts.append(f"epoch {info.get('epochs_completed')}/{info.get('epochs')}"
                     f"{' (erken durdu)' if info.get('early_stopped') else ''}")
        if "best_val_dice_tumor" in info:
            parts.append(f"en iyi doğr. Dice {info['best_val_dice_tumor']:.4f} (epoch {info.get('best_epoch')})")
        if "best_val_mask_mAP50_95" in info:
            parts.append(f"en iyi doğr. maske mAP50-95 {info['best_val_mask_mAP50_95']:.4f} (epoch {info.get('best_epoch')})")
    ms = ctx.results / "metrics_summary.csv"
    if ms.exists():
        df = pd.read_csv(ms)
        r = df[df["model_id"] == rn]
        if len(r):
            r = r.iloc[0]
            parts.append(f"test Dice (tümörlü) {r['dice_mean']:.4f}±{r['dice_std']:.4f}, HD95 {r['hd95_mean']:.2f}, "
                         f"3B Dice {r['patient_dice3d_mean']:.4f}")
    ef = ctx.results / "efficiency.csv"
    if ef.exists():
        df = pd.read_csv(ef)
        r = df[df["model_id"] == rn]
        if len(r):
            parts.append(f"{r.iloc[0]['ms_per_image_mean']:.2f} ms/görüntü, {r.iloc[0]['params_M']} M param")
    return "; ".join(parts)


def run_model(ctx: Ctx, mid: str) -> str:
    rn = mid + ctx.suffix
    rd = ROOT / "runs" / rn
    done = rd / "DONE"
    if done.exists():
        ctx.status_write(f"- {now()} | **{mid}** | atlandı (DONE mevcut) | {summary_line(ctx, rn)}")
        return "skipped"

    t0 = time.time()
    last = rd / "weights" / ("last.pt" if family(mid) == "yolo" else "last.pth")
    resume = last.exists()
    if ctx.dry:
        train = cmd_train(mid, rn, epochs=1, fraction=0.02, resume=resume)
    else:
        train = cmd_train(mid, rn, resume=resume)
    steps = [("train", train), ("predict", cmd_predict(mid, rn, rn)),
             ("evaluate", cmd_evaluate([rn], ctx.results if ctx.dry else None))]
    if not ctx.no_benchmark:  # --no-benchmark: hız ölçümü tüm eğitim bitince boş GPU'da ayrıca yapılır
        steps.append(("benchmark", cmd_benchmark([rn], ctx.results if ctx.dry else None)))
    ctx.status_write(f"- {now()} | **{mid}** | başladı{' (devam/resume)' if resume else ''}")
    for step, cmd in steps:
        log = ctx.logs / f"{rn}_{step}.log"
        rc, dt = run_step(cmd, log, append=(step == "train" and resume))
        print(f"[{now()}] {mid} {step}: rc={rc} ({fmt_dur(dt)})", flush=True)
        if rc != 0:
            tail = log_tail(log).splitlines()[-8:]
            ctx.status_write(f"- {now()} | **{mid}** | HATA: `{step}` adımı rc={rc} | süre {fmt_dur(time.time() - t0)} "
                             f"| log: `{log.relative_to(ROOT).as_posix()}`\n  ```\n  " + "\n  ".join(tail) + "\n  ```")
            return "failed"
    dur = time.time() - t0
    done.write_text(json.dumps(dict(finished_at=now(), duration_sec=round(dur, 1)), ensure_ascii=False), encoding="utf-8")
    ctx.status_write(f"- {now()} | **{mid}** | TAMAMLANDI | süre {fmt_dur(dur)} | {summary_line(ctx, rn)}")
    return "done"


def write_table(ctx: Ctx) -> None:
    ms, ef = ctx.results / "metrics_summary.csv", ctx.results / "efficiency.csv"
    m = pd.read_csv(ms) if ms.exists() else pd.DataFrame(columns=["model_id"])
    e = pd.read_csv(ef) if ef.exists() else pd.DataFrame(columns=["model_id"])
    lines = ["# Sonuç tablosu (test kümesi, tümörlü kesitler, kesit başına ortalama ± std)", "",
             "| Model | Dice | IoU | Precision | Recall | HD95 (px) | ms/görüntü | Parametre (M) |",
             "|---|---|---|---|---|---|---|---|"]
    for mid in ORDER_TABLE:
        rn = mid + ctx.suffix
        mr, er = m[m["model_id"] == rn], e[e["model_id"] == rn]
        if not len(mr) and not len(er):
            lines.append(f"| {display(mid)} | – | – | – | – | – | – | – |")
            continue

        def f(col, d=4):
            if not len(mr):
                return "–"
            r = mr.iloc[0]
            return f"{r[col + '_mean']:.{d}f} ± {r[col + '_std']:.{d}f}"

        ms_txt = f"{er.iloc[0]['ms_per_image_mean']:.2f}" if len(er) else "–"
        p_txt = f"{er.iloc[0]['params_M']:.2f}" if len(er) else "–"
        lines.append(f"| {display(mid)} | {f('dice')} | {f('iou')} | {f('precision')} | {f('recall')} | "
                     f"{f('hd95', 2)} | {ms_txt} | {p_txt} |")
    hw = e.iloc[0] if len(e) else None
    lines += ["", f"Üretim: {now()}. HD95 yalnızca GT ve tahminin ikisi de boş olmadığı kesitlerde hesaplanır."]
    if hw is not None:
        lines.append(f"Hız: batch=1, 256×256, FP32, {hw.get('device', '')} ({hw.get('gpu', '')}), 20 ısınma, tüm test kesitleri.")
    ctx.table.parent.mkdir(parents=True, exist_ok=True)
    ctx.table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def find_claude() -> list[str] | None:
    exe = shutil.which("claude")
    if not exe:
        return None
    p = Path(exe)
    if p.suffix.lower() in (".cmd", ".bat"):
        # npm kabuğu yerine doğrudan ikili dosya (cmd.exe tırnak/kod sayfası sorunlarından kaçınmak için)
        direct = p.parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        if direct.exists():
            return [str(direct)]
    return [str(p)]


def launch_claude(ctx: Ctx) -> None:
    log = ROOT / "logs" / "claude_faz4_6.log"
    cl = find_claude()
    if cl is None:
        ctx.status_write(f"- {now()} | `claude` komutu PATH'te bulunamadı; Faz 4–6'yı sabah elle başlatın:\n"
                         f"  `claude -p \"{CLAUDE_PROMPT}\" --permission-mode auto`")
        return
    cmd = cl + ["-p", CLAUDE_PROMPT, "--permission-mode", "auto"]
    ctx.status_write(f"- {now()} | Faz 4–6 için claude başlatılıyor (log: `logs/claude_faz4_6.log`)")
    try:
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=child_env()).returncode
        ctx.status_write(f"- {now()} | claude bitti, çıkış kodu {rc}"
                         + ("" if rc == 0 else " — HATA; Faz 4–6'yı sabah elle başlatın."))
    except Exception as e:  # noqa: BLE001
        ctx.status_write(f"- {now()} | claude çalıştırılamadı: {e}. Faz 4–6'yı sabah elle başlatın.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--models", nargs="+", default=ORDER_OVERNIGHT)
    ap.add_argument("--no-claude", action="store_true", help="sondaki Faz 4–6 claude çağrısını yapma")
    ap.add_argument("--no-benchmark", action="store_true", help="model başına benchmark adımını atla")
    args = ap.parse_args()
    ctx = Ctx(args.dry_run)
    ctx.no_benchmark = args.no_benchmark
    ctx.logs.mkdir(parents=True, exist_ok=True)
    prevent_sleep()
    (ctx.logs / "overnight.pid").write_text(str(os.getpid()), encoding="utf-8")

    t0 = time.time()
    ctx.status_write(f"\n## Gece çalışması {'(DRY-RUN) ' if ctx.dry else ''}başladı: {now()} (PID {os.getpid()})\n")
    results = {}
    for mid in args.models:
        try:
            results[mid] = run_model(ctx, mid)
        except Exception as e:  # noqa: BLE001
            results[mid] = "failed"
            ctx.status_write(f"- {now()} | **{mid}** | BEKLENMEYEN HATA: {e!r}")
    try:
        write_table(ctx)
    except Exception as e:  # noqa: BLE001
        ctx.status_write(f"- {now()} | results_table.md yazılamadı: {e!r}")
    ctx.status_write(f"\n**Hat bitti: {now()}**, toplam {fmt_dur(time.time() - t0)}. Durum: "
                     + ", ".join(f"{k}={v}" for k, v in results.items()))
    if not ctx.dry and not args.no_claude:
        launch_claude(ctx)
    elif ctx.dry:
        cl = find_claude()
        ctx.status_write(f"- (dry-run) claude çağrısı yapılmadı; bulunan komut: {cl}")


if __name__ == "__main__":
    main()
