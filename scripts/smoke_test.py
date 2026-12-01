"""Duman testi: 5 modelin her biri için fraction 0.05, 1 epoch: eğit -> tahmin -> evaluate -> benchmark.

Çıktılar `_smoke` ekiyle: runs/<id>_smoke, predictions/<id>_smoke, logs/smoke/ (metrikler logs/smoke/results).
Sonda tam veri 1 epoch süresi tahmini -> configs/epoch_time_estimates.yaml ve bütçe -> configs/train_budget.yaml.

Tahmin yöntemi: est_epoch = (n_iter_tam * medyan_iterasyon_süresi + doğrulama_süresi) * 1.10
(ilk 2 iterasyon ısınma olarak dışlanır; doğrulama zaten tam doğrulama kümesi üzerinde ölçülür).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import hardware_info, read_split, read_index  # noqa: E402
from scripts.pipeline import ORDER_OVERNIGHT, cmd_benchmark, cmd_evaluate, cmd_predict, cmd_train, family, run_step  # noqa: E402

LOGS = ROOT / "logs" / "smoke"
OVERHEAD = 1.10


def n_train_slices() -> int:
    idx, sp = read_index(), read_split()
    return int(idx.merge(sp, on="patient_id").query("split == 'train'").shape[0])


def estimate(mid: str, run_name: str, batch: int = 16) -> dict:
    rd = ROOT / "runs" / run_name
    n = n_train_slices()
    if family(mid) == "yolo":
        et = pd.read_csv(rd / "epoch_times.csv").iloc[-1]
        n_iters = math.ceil(n / batch)
    else:
        et = pd.read_csv(rd / "history.csv").iloc[-1]
        n_iters = n // batch  # drop_last=True
    est = (n_iters * float(et["iter_median_sec"]) + float(et["val_sec"])) * OVERHEAD
    return dict(est_epoch_sec=round(est, 1), full_train_iters=n_iters, iter_median_sec=round(float(et["iter_median_sec"]), 4),
                smoke_train_sec=round(float(et["train_sec"]), 1), smoke_val_sec=round(float(et["val_sec"]), 1),
                smoke_iters=int(et["n_iters"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ORDER_OVERNIGHT)
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--keep", action="store_true", help="smoke çıktılarını silme")
    args = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    res_dir = LOGS / "results"
    report, estimates = [], {}
    for mid in args.models:
        rn = f"{mid}_smoke"
        rec = dict(model_id=mid)
        ok = True
        for step, cmd in (("train", cmd_train(mid, rn, epochs=1, fraction=args.fraction)),
                          ("predict", cmd_predict(mid, rn, rn)),
                          ("evaluate", cmd_evaluate([rn], res_dir)),
                          ("benchmark", cmd_benchmark([rn], res_dir))):
            rc, dt = run_step(cmd, LOGS / f"{rn}_{step}.log")
            rec[f"{step}_sec"] = round(dt, 1)
            rec[f"{step}_rc"] = rc
            print(f"[{mid}] {step}: rc={rc} {dt:.1f}s", flush=True)
            if rc != 0:
                ok = False
                break
        rec["ok"] = ok
        if ok:
            try:
                e = estimate(mid, rn)
                e["post_train_sec"] = round(rec["predict_sec"] + rec["evaluate_sec"] + rec["benchmark_sec"], 1)
                e["startup_sec"] = round(rec["train_sec"] - e["smoke_train_sec"] - e["smoke_val_sec"], 1)
                estimates[mid] = e
                rec.update(e)
            except Exception as ex:  # noqa: BLE001
                rec["estimate_error"] = str(ex)
        report.append(rec)

    df = pd.DataFrame(report)
    df.to_csv(LOGS / "smoke_report.csv", index=False)
    print(df.to_string(index=False))
    if estimates:
        hw = hardware_info()
        doc = dict(measured_at=time.strftime("%Y-%m-%d %H:%M"), gpu=hw.get("gpu"), method=(
            "fraction=0.05, 1 epoch duman testi; est_epoch_sec = (tam_iterasyon * medyan_iterasyon_suresi + "
            f"dogrulama_suresi) * {OVERHEAD}"), train_slices=n_train_slices(), models=estimates)
        with open(ROOT / "configs" / "epoch_time_estimates.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True)
        print(json.dumps(estimates, indent=1))
    if not args.keep:
        for mid in args.models:
            for d in (ROOT / "runs" / f"{mid}_smoke", ROOT / "predictions" / f"{mid}_smoke"):
                shutil.rmtree(d, ignore_errors=True)
    if not df["ok"].all():
        sys.exit("Bazı modeller duman testinden geçemedi: " + ", ".join(df.loc[~df["ok"], "model_id"]))


if __name__ == "__main__":
    main()
