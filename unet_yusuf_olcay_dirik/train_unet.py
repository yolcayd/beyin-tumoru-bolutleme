"""U-Net eğitimi (Yusuf Olcay Dirik).

smp.Unet (efficientnet-b0 / resnet50, ImageNet), Dice + BCE (eşit), AdamW lr=3e-4 wd=1e-4, kosinüs azalma,
CUDA'da AMP. Her epoch doğrulama Dice'ı (yalnızca tümörlü doğrulama kesitleri, kesit başına ortalama).
En iyi -> best.pth, her epoch -> last.pth. Erken durdurma (protokol v2): ilk 40 epoch yok, sonra sabır 30;
kosinüs takvimi T_max = toplam epoch. history.csv, train_info.json.

Örnek:
  python unet_yusuf_olcay_dirik/train_unet.py --model unet_effb0 --epochs 40
  python unet_yusuf_olcay_dirik/train_unet.py --model unet_effb0 --resume
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.metrics import dice_batch_torch  # noqa: E402
from common.utils import get_device, load_protocol, load_yaml, seed_everything, write_json  # noqa: E402
from unet_yusuf_olcay_dirik.dataset import LGGSliceDataset  # noqa: E402

UNET_MODELS = ("unet_effb0", "unet_resnet50")


def build_model(model_id: str, pretrained: bool = True) -> torch.nn.Module:
    import segmentation_models_pytorch as smp

    cfg = load_protocol()["models"][model_id]
    return smp.Unet(encoder_name=cfg["encoder"], encoder_weights=cfg["encoder_weights"] if pretrained else None,
                    in_channels=3, classes=1)


def safe_save(obj, path: Path, tries: int = 5) -> None:
    """Geçici dosyaya yazıp atomik olarak değiştirir; dosya kilidi (ör. OneDrive/antivirüs) olursa yeniden dener."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    for i in range(tries):
        try:
            torch.save(obj, tmp)
            tmp.replace(path)
            return
        except OSError as e:
            print(f"[uyarı] kaydetme denemesi {i + 1}/{tries} başarısız ({path.name}): {e}", flush=True)
            time.sleep(5 * (i + 1))
    raise OSError(f"{path} kaydedilemedi")


class DiceBCELoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.bce = torch.nn.BCEWithLogitsLoss()

    def forward(self, logits, target):
        return self.dice(logits, target) + self.bce(logits, target)


def should_stop(epochs_done: int, bad_epochs: int, ucfg: dict) -> bool:
    """Erken durdurma: en az `early_stopping_min_epochs` epoch tamamlanmadan durma; sonra sabır dolunca dur."""
    return (epochs_done >= int(ucfg.get("early_stopping_min_epochs", 0))
            and bad_epochs >= int(ucfg["early_stopping_patience"]))


@torch.no_grad()
def validate(model, loader, device, loss_fn, use_amp) -> dict:
    model.eval()
    dices, tumor, losses = [], [], []
    for x, y, _ in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        losses.append(loss_fn(logits, y).item() * len(x))
        dices.append(dice_batch_torch(torch.sigmoid(logits), y).cpu())
        tumor.append((y.flatten(1).sum(1) > 0).cpu())
    d, t = torch.cat(dices).numpy(), torch.cat(tumor).numpy()
    return dict(val_loss=sum(losses) / len(d), val_dice_tumor=float(d[t].mean()) if t.any() else float("nan"),
                val_dice_all=float(d.mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=UNET_MODELS)
    ap.add_argument("--epochs", type=int, default=None, help="Varsayılan: configs/train_budget.yaml")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    proto = load_protocol()
    ucfg = proto["training"]["unet"]
    seed = seed_everything()
    device = get_device(args.device if args.device != "0" else "cuda")
    use_amp = device.startswith("cuda")
    run_name = args.run_name or args.model
    run_dir = ROOT / "runs" / run_name
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or int(load_yaml("configs/train_budget.yaml")["epochs"][args.model])
    batch = args.batch or ucfg["batch"]

    train_ds = LGGSliceDataset("train", fraction=args.fraction, seed=seed)
    val_ds = LGGSliceDataset("val")
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=args.workers, drop_last=True,
                          pin_memory=use_amp, generator=g, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=args.workers, pin_memory=use_amp)
    print(f"[{run_name}] cihaz={device} eğitim={len(train_ds)} doğrulama={len(val_ds)} epoch={epochs} batch={batch}")

    model = build_model(args.model).to(device)
    loss_fn = DiceBCELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=float(ucfg["lr"]), weight_decay=float(ucfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best, bad_epochs, history, prev_time = 1, -math.inf, 0, [], 0.0
    last_path, best_path = run_dir / "weights" / "last.pth", run_dir / "weights" / "best.pth"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad_epochs = ck["epoch"] + 1, ck["best"], ck["bad_epochs"]
        history, prev_time = ck["history"], ck.get("train_time_sec", 0.0)
        epochs = ck.get("epochs", epochs)
        torch.set_rng_state(ck["torch_rng"].cpu().to(torch.uint8))
        np.random.set_state(ck["np_rng"])
        print(f"[resume] epoch {start_epoch}'den devam (en iyi {best:.4f})")

    t0 = time.time()
    stopped_early = False
    for epoch in range(start_epoch, epochs + 1):
        if should_stop(epoch - 1, bad_epochs, ucfg):
            stopped_early = True
            break
        model.train()
        te = time.time()
        run_loss, n = 0.0, 0
        iter_times, tb = [], time.time()
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(x)
            n += len(x)
            iter_times.append(time.time() - tb)
            tb = time.time()
        train_sec = time.time() - te
        lr = opt.param_groups[0]["lr"]
        sched.step()
        tv = time.time()
        v = validate(model, val_dl, device, loss_fn, use_amp)
        row = dict(epoch=epoch, train_loss=run_loss / max(n, 1), lr=lr, epoch_time_sec=time.time() - te,
                   train_sec=train_sec, val_sec=time.time() - tv, n_iters=len(iter_times),
                   iter_median_sec=float(np.median(iter_times[2:] if len(iter_times) > 4 else iter_times)), **v)
        history.append(row)
        improved = v["val_dice_tumor"] > best
        if improved:
            best, bad_epochs = v["val_dice_tumor"], 0
            safe_save(dict(model=model.state_dict(), epoch=epoch, val_dice_tumor=best, model_id=args.model), best_path)
        else:
            bad_epochs += 1
        elapsed = prev_time + time.time() - t0
        safe_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best=best, bad_epochs=bad_epochs, history=history,
                        epochs=epochs, train_time_sec=elapsed, torch_rng=torch.get_rng_state(),
                        np_rng=np.random.get_state()), last_path)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"epoch {epoch}/{epochs} loss={row['train_loss']:.4f} val_loss={v['val_loss']:.4f} "
              f"val_dice_tumor={v['val_dice_tumor']:.4f} val_dice_all={v['val_dice_all']:.4f} "
              f"lr={lr:.2e} süre={row['epoch_time_sec']:.1f}s{' *' if improved else ''}", flush=True)
    else:
        stopped_early = False  # döngü sonuna kadar koştu

    total = prev_time + time.time() - t0
    hist = pd.DataFrame(history)
    best_row = hist.loc[hist["val_dice_tumor"].idxmax()] if len(hist) else None
    info = dict(model_id=args.model, run_name=run_name, epochs=epochs, batch=batch, fraction=args.fraction,
                device=device, seed=seed, amp=use_amp, epochs_completed=int(len(hist)),
                early_stopped=bool(stopped_early or len(hist) < epochs),
                best_epoch=int(best_row["epoch"]) if best_row is not None else None,
                best_val_dice_tumor=float(best) if best_row is not None else None,
                train_time_sec=round(total, 1), protocol_version=ucfg.get("protocol_version", "v1"),
                early_stopping_patience=int(ucfg["early_stopping_patience"]),
                early_stopping_min_epochs=int(ucfg.get("early_stopping_min_epochs", 0)),
                final_lr=float(opt.param_groups[0]["lr"]),
                sec_per_epoch=round(float(hist["epoch_time_sec"].mean()), 1) if len(hist) else None)
    write_json(info, run_dir / "train_info.json")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
