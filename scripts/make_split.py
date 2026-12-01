"""Hasta bazlı, katmanlı %70/%15/%15 ayrım -> splits/split.csv (TEK ayrım kaynağı).

Katmanlar: hastanın tümörlü kesit oranının üçlükleri (düşük/orta/yüksek).
Hedef sayılar: train = round(0.70*N) (77), test = ceil(kalan/2) (17), val = kalan (16).
Her katmana düşen val/test sayısı en büyük kalan yöntemiyle dağıtılır; katman içinde seed=42 ile karıştırılır.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.utils import load_protocol, read_index  # noqa: E402


def largest_remainder(total: int, weights: np.ndarray) -> np.ndarray:
    raw = total * weights / weights.sum()
    base = np.floor(raw).astype(int)
    rem = total - base.sum()
    order = np.argsort(-(raw - base), kind="stable")
    base[order[:rem]] += 1
    return base


def make_split(seed: int, ratios: dict) -> pd.DataFrame:
    idx = read_index()
    pat = idx.groupby("patient_id").agg(n_slices=("slice_id", "size"), n_tumor=("has_tumor", "sum")).reset_index()
    pat["tumor_ratio"] = pat["n_tumor"] / pat["n_slices"]
    # Üçlükler (rank tabanlı -> eşit büyüklükte katmanlar, bağlarda kararlı)
    ranks = pat["tumor_ratio"].rank(method="first")
    pat["stratum"] = pd.qcut(ranks, 3, labels=["low", "mid", "high"]).astype(str)

    n = len(pat)
    n_train = int(round(ratios["train"] * n))
    n_test = math.ceil((n - n_train) / 2)
    n_val = n - n_train - n_test

    strata = ["low", "mid", "high"]
    sizes = np.array([(pat["stratum"] == s).sum() for s in strata])
    test_alloc = largest_remainder(n_test, sizes)
    val_alloc = largest_remainder(n_val, sizes)

    rng = np.random.default_rng(seed)
    pat["split"] = "train"
    for s, nt, nv in zip(strata, test_alloc, val_alloc):
        ids = pat.loc[pat["stratum"] == s, "patient_id"].sort_values().to_numpy()
        rng.shuffle(ids)
        pat.loc[pat["patient_id"].isin(ids[:nt]), "split"] = "test"
        pat.loc[pat["patient_id"].isin(ids[nt : nt + nv]), "split"] = "val"
    return pat


def main() -> None:
    proto = load_protocol()
    pat = make_split(int(proto["split"]["seed"]), proto["split"]["ratios"])
    out = ROOT / proto["split"]["csv"]
    out.parent.mkdir(parents=True, exist_ok=True)
    pat[["patient_id", "split", "stratum", "tumor_ratio", "n_slices", "n_tumor"]].sort_values("patient_id").to_csv(
        out, index=False, float_format="%.4f"
    )

    # Doğrulamalar
    sp = pd.read_csv(out)
    assert sp["patient_id"].is_unique, "Bir hasta birden fazla satırda!"
    assert sp.groupby("patient_id")["split"].nunique().max() == 1, "Hasta sızıntısı!"
    sets = {s: set(sp.loc[sp["split"] == s, "patient_id"]) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    idx = read_index()
    m = idx.merge(sp[["patient_id", "split"]], on="patient_id")
    assert len(m) == len(idx), "Ayrımda eksik hasta var"
    for s in ("train", "val", "test"):
        part = m[m["split"] == s]
        print(f"{s:5s}: {len(sets[s]):3d} hasta, {len(part):4d} kesit, tümörlü oran {part['has_tumor'].mean():.3f}")
    print(pd.crosstab(sp["stratum"], sp["split"]))
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
