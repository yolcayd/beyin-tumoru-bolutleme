# Beyin Tümörü Bölütleme — YOLO-seg ve U-Net Karşılaştırması

Medikal Görüntüleme ve Görüntü İşleme dersi projesi. LGG MRI veri setinde (Buda vd., 2019) iki yaklaşım
**aynı veri, aynı hasta bazlı ayrım, aynı ön işleme ve aynı değerlendirme kodu** ile karşılaştırılır.

## Ekip ve görev dağılımı

| Üye | Klasör | Ana model | Karşılaştırma | Sorumluluk |
|---|---|---|---|---|
| Nevin Çavuşoğlu | `yolo_nevin_cavusoglu/` | YOLO11s-seg | YOLOv8s-seg, YOLO26s-seg | maske → YOLO poligon dönüşümü ve doğruluğu, YOLO eğitimi/tahmini, YOLO sürüm karşılaştırması |
| Yusuf Olcay Dirik | `unet_yusuf_olcay_dirik/` | U-Net + EfficientNet-B0 | U-Net + ResNet-50 | U-Net veri hattı, eğitim/tahmin, kodlayıcı karşılaştırması |

Ortak işler (`common/`, `scripts/`): veri hazırlığı, hasta bazlı ayrım, metrikler, değerlendirme, hız ölçümü,
görsel karşılaştırma. Deney protokolü: `CLAUDE.md` ve `configs/protocol.yaml`.

## Kurulum

Python 3.10–3.12 (geliştirme: 3.12.10). NVIDIA GPU varsa PyTorch'u CUDA wheel'iyle **önce** kurun
(Windows'ta düz `pip install torch` CPU sürümünü kurar):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
pip install -r requirements.txt
python -m pytest -q                     # metrik ve dönüşüm birim testleri
```

Ultralytics ayarları proje içine izole edilir (`YOLO_CONFIG_DIR=.ultralytics`, kod içinde otomatik).

## Veri

Kaggle `mateuszbuda/lgg-mri-segmentation` (`kaggle_3m`): 110 hasta, 3929 kesit, 256×256×3 `.tif` + `_mask.tif`.

```bash
python scripts/download_data.py         # data/raw/kaggle_3m (yerel kopya → zip → kagglehub sırasıyla)
```

Arşivdeki iç içe çift kopyanın yalnızca biri kullanılır. `data/` git'e girmez.

## Hattı yeniden üretme

```bash
# 1) Veri dizini, hasta bazlı ayrım (%70/15/15, seed 42), keşifsel analiz
python common/data.py                   # data/index.csv
python scripts/make_split.py            # splits/split.csv (TEK ayrım kaynağı; depoda mevcut)
python scripts/eda.py                   # results/data_summary.csv, results/figures/eda_*.png

# 2) YOLO etiketleri (Nevin)
python yolo_nevin_cavusoglu/convert_masks_to_yolo.py    # data/yolo/, results/yolo_label_fidelity.csv

# 3) Duman testi ve epoch bütçesi (kısa)
python scripts/smoke_test.py            # 5 model, fraction 0.05, 1 epoch → configs/epoch_time_estimates.yaml
python scripts/make_budget.py           # configs/train_budget.yaml

# 4) Tam eğitim + tahmin + değerlendirme + hız ölçümü (uzun; ayrı terminalde)
python scripts/run_overnight.py         # sıra: yolo11s_seg → unet_effb0 → yolov8s_seg → unet_resnet50 → yolo26s_seg
#    yarıda kalırsa aynı komut biten modelleri atlar, yarım kalanı sürdürür
#    --dry-run: her adım 1 epoch, fraction 0.02 (uçtan uca kontrol)

# 5) Özet tablolar ve figürler
python scripts/summarize_results.py     # training_status.md, results_table_extended.md, training_curves.png
python scripts/make_figures.py          # nitel ızgara, kutu grafikleri, boyut/hız figürleri, stats.csv, error_analysis.md
```

Tek bir modeli elle çalıştırmak için:

```bash
python yolo_nevin_cavusoglu/train_yolo.py --model yolo11s_seg            # epoch: configs/train_budget.yaml
python yolo_nevin_cavusoglu/predict_yolo.py --model yolo11s_seg          # predictions/yolo11s_seg/*.png
python unet_yusuf_olcay_dirik/train_unet.py --model unet_effb0
python unet_yusuf_olcay_dirik/predict_unet.py --model unet_effb0
python common/evaluate.py --models yolo11s_seg unet_effb0                # results/per_slice, per_patient, metrics_summary.csv
python common/benchmark.py --models yolo11s_seg unet_effb0               # results/efficiency.csv
```

Çıktı sözleşmesi: her model test kesitleri için `predictions/<model_id>/<slice_id>.png` (0/255) yazar.
Metrikler yalnızca `common/evaluate.py` ile hesaplanır.

## Sonuçlar (test: 17 hasta, 681 kesit, 240 tümörlü; tek seed)

Tümörlü kesitlerde kesit başına ortalama ± std; hız batch=1, FP32, NVIDIA GeForce RTX 4050 Laptop GPU.

| Model | Dice | IoU | Precision | Recall | HD95 (px) | Hasta 3B Dice | ms/görüntü | Parametre (M) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.7676 ± 0.2770 | 0.6817 | 0.7637 | 0.7957 | 8.85 | 0.8436 | 6.98 | 11.79 |
| YOLO11s-seg | 0.7445 ± 0.3160 | 0.6676 | 0.7305 | 0.7777 | 8.88 | 0.8585 | 8.48 | 10.08 |
| YOLO26s-seg | 0.7853 ± 0.2561 | 0.6987 | 0.7740 | 0.8212 | 8.44 | 0.8574 | 9.79 | 11.43 |
| U-Net+EfficientNet-B0 | 0.7937 ± 0.2243 | 0.6997 | 0.8389 | 0.7902 | 9.79 | 0.8558 | 8.40 | 6.25 |
| U-Net+ResNet-50 | 0.7777 ± 0.2654 | 0.6920 | 0.8319 | 0.7614 | 8.75 | 0.8539 | 6.74 | 32.52 |

- U-Net satırları protokol v2 (ilk 40 epoch erken durdurma yok, sonra sabır 30). v1 (sabır 15) sonuçları
  `results/v1_gece/`, karşılaştırma `results/unet_v1_vs_v2.md`.
- Ana modeller (YOLO11s-seg ve U-Net+EffB0) arasında hasta bazlı Wilcoxon testinde anlamlı fark yok (p = 0.89).
- Hız: beş model 2 Aralık 2026'da boş GPU'da tek oturumda ölçüldü; tekrar ölçümde ortalamalar < 0.25 ms değişti.
  Önceki iki oturumlu ölçüm `results/efficiency_eski_iki_oturum.csv`.
- Ayrıntılar: `results/results_table_extended.md`, `results/stats.csv`, `results/error_analysis.md`,
  `results/training_status.md`; figürler `results/figures/`.
- İlerleme raporu: `reports/ilerleme_raporu.md` · Sunum taslağı: `reports/sunum_taslagi.md` ·
  Ortak bildiri taslağı (IEEE kalıbı): `reports/bildiri/bildiri_taslagi.docx` (+ `.pdf`).

## Klasör yapısı

```
configs/      protocol.yaml, hardware.yaml, train_budget.yaml, epoch_time_estimates.yaml
splits/       split.csv (patient_id, split)
common/       data, transforms, metrics, evaluate, benchmark, viz, figstyle, utils
scripts/      download_data, make_split, eda, smoke_test, make_budget, run_overnight, summarize_results, make_figures
yolo_nevin_cavusoglu/, unet_yusuf_olcay_dirik/   modele özgü dönüşüm/eğitim/tahmin
tests/        metrik ve dönüşüm birim testleri
results/      metrik CSV'leri, tablolar, figürler (git'e girer)
reports/      ilerleme raporu, sunum taslağı, bildiri/ (ortak bildiri taslağı)
data/, runs/, predictions/, logs/   (git'e girmez)
```

## Atıf

Veri seti kullanılırken şu çalışmaya atıf yapılmalıdır:

Buda, M., Saha, A., Mazurowski, M. A. (2019). Association of genomic subtypes of lower-grade gliomas with shape
features automatically extracted by a deep learning algorithm. *Computers in Biology and Medicine*, 109, 218–225.
