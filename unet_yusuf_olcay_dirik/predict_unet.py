"""U-Net test tahmini (Yusuf Olcay Dirik): best.pth, sigmoid > 0.5 -> predictions/<pred_name>/<slice_id>.png."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import get_device, load_protocol  # noqa: E402
from unet_yusuf_olcay_dirik.dataset import LGGSliceDataset  # noqa: E402
from unet_yusuf_olcay_dirik.train_unet import build_model  # noqa: E402


def load_trained(model_id: str, weights: Path, device: str) -> torch.nn.Module:
    model = build_model(model_id, pretrained=False)
    ck = torch.load(weights, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["unet_effb0", "unet_resnet50"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--pred-name", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    run_name = args.run_name or args.model
    pred_name = args.pred_name or run_name
    device = get_device(args.device if args.device != "0" else "cuda")
    thr = float(load_protocol()["thresholds"]["unet_sigmoid"])

    model = load_trained(args.model, ROOT / "runs" / run_name / "weights" / "best.pth", device)
    ds = LGGSliceDataset(args.split, cache=False)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    out_dir = ROOT / "predictions" / pred_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    n_empty = 0
    with torch.no_grad():
        for x, _, ids in tqdm(dl, desc=f"predict {pred_name}"):
            probs = torch.sigmoid(model(x.to(device)).float())
            masks = (probs > thr).squeeze(1).cpu().numpy().astype(np.uint8)
            for sid, m in zip(ids, masks):
                n_empty += int(m.sum() == 0)
                cv2.imwrite(str(out_dir / f"{sid}.png"), m * 255)
    print(f"{len(ds)} tahmin yazıldı -> {out_dir} (boş tahmin: {n_empty})")


if __name__ == "__main__":
    main()
