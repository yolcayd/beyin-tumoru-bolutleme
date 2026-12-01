"""LGG MRI verisini data/raw/kaggle_3m altına hazırlar.

Öncelik sırası:
  1. data/raw/kaggle_3m zaten geçerliyse hiçbir şey yapma.
  2. data/raw altında daha önce açılmış bir kaggle_3m klasörü varsa (ör. data/raw/archive/kaggle_3m) onu taşı.
  3. data/raw/*.zip içinde kaggle_3m varsa yalnızca BİR kopyasını aç (iç içe çift kopya atlanır).
  4. kagglehub ile mateuszbuda/lgg-mri-segmentation indir.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "data" / "raw"
TARGET = RAW / "kaggle_3m"


def is_valid_kaggle_3m(p: Path) -> bool:
    if not p.is_dir():
        return False
    patients = [d for d in p.iterdir() if d.is_dir() and d.name.startswith("TCGA_")]
    return len(patients) >= 100


def find_extracted_copy() -> Path | None:
    """data/raw altında (TARGET dışında) en sığ geçerli kaggle_3m klasörü."""
    cands = [p for p in RAW.rglob("kaggle_3m") if p.is_dir() and p.resolve() != TARGET.resolve()]
    cands = [p for p in cands if is_valid_kaggle_3m(p)]
    if not cands:
        return None
    cands.sort(key=lambda p: len(p.relative_to(RAW).parts))
    return cands[0]


def extract_from_zip(zp: Path) -> bool:
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        # kaggle_3m'nin bulunduğu tüm önekler; en kısa olan seçilir (çift kopyanın biri)
        prefixes = sorted({n.split("kaggle_3m/")[0] + "kaggle_3m/" for n in names if "kaggle_3m/" in n}, key=len)
        if not prefixes:
            return False
        prefix = prefixes[0]
        if len(prefixes) > 1:
            print(f"[bilgi] Arşivde {len(prefixes)} kaggle_3m kopyası var; yalnızca '{prefix}' açılıyor.")
        members = [n for n in names if n.startswith(prefix) and not n.endswith("/")]
        TARGET.mkdir(parents=True, exist_ok=True)
        for i, n in enumerate(members):
            rel = n[len(prefix):]
            out = TARGET / rel
            if ".." in Path(rel).parts:
                continue  # güvenlik: yol dışına çıkmayı engelle
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(members)} dosya açıldı")
    return True


def download_with_kagglehub() -> bool:
    import kagglehub

    path = Path(kagglehub.dataset_download("mateuszbuda/lgg-mri-segmentation"))
    cands = sorted([p for p in path.rglob("kaggle_3m") if is_valid_kaggle_3m(p)], key=lambda p: len(p.parts))
    if not cands:
        return False
    shutil.copytree(cands[0], TARGET, dirs_exist_ok=True)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true", help="Açılmış kopyayı taşımak yerine kopyala")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    if is_valid_kaggle_3m(TARGET):
        print(f"[tamam] {TARGET} zaten mevcut.")
        return

    src = find_extracted_copy()
    if src is not None:
        print(f"[bilgi] Açılmış kopya bulundu: {src} -> {TARGET}")
        if args.copy:
            shutil.copytree(src, TARGET, dirs_exist_ok=True)
        else:
            shutil.move(str(src), str(TARGET))
        if is_valid_kaggle_3m(TARGET):
            print("[tamam] Veri hazır.")
            return

    for zp in sorted(RAW.glob("*.zip")):
        print(f"[bilgi] Zip açılıyor: {zp}")
        if extract_from_zip(zp) and is_valid_kaggle_3m(TARGET):
            print("[tamam] Veri hazır.")
            return

    print("[bilgi] Yerel veri yok; kagglehub ile indiriliyor...")
    try:
        if download_with_kagglehub() and is_valid_kaggle_3m(TARGET):
            print("[tamam] Veri hazır.")
            return
    except Exception as e:  # noqa: BLE001
        print(f"[hata] kagglehub indirmesi başarısız: {e}")
    sys.exit("ENGEL: Veri hazırlanamadı.")


if __name__ == "__main__":
    main()
