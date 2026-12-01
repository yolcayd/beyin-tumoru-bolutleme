# PROGRESS — İlerleme günlüğü

## Faz 0 — Ortam kurulumu (2026-12-02 00:31 – 00:42)

**Yapılanlar**
- Ortam tespiti: Windows 11 Pro (10.0.26200), i7-12650H (16 mantıksal çekirdek), 15.7 GB RAM,
  NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, sürücü 610.74).
- `.venv` Python 3.12.10 ile oluşturuldu (sistemde 3.13 varsayılan; 3.12 seçildi çünkü protokol 3.10–3.12 istiyor).
- PyTorch 2.11.0+cu128 resmi index-url ile kuruldu; `torch.cuda.is_available() == True`.
- ultralytics 8.4.224, segmentation-models-pytorch 0.6.0, timm, albumentations 2.0.8 vb. kuruldu,
  `requirements.txt`'ye sabitlendi (torch için index-url notu dosya başında).
- `configs/hardware.yaml`, `configs/protocol.yaml`, `common/utils.py` (protokol yükleme, seed, cihaz),
  klasör yapısı, model README'leri, `.gitignore` (FAZLAR.md dahil), README iskeleti.

**KARAR:** Python 3.12 (3.13 yerine) — FAZLAR.md 3.10–3.12 aralığını şart koşuyor ve ultralytics/smp için en
güvenli sürüm.

**KARAR:** PyTorch CUDA 12.8 wheel'i (cu128) — sürücü CUDA 13.x destekliyor, cu128 geriye uyumlu ve RTX 40
serisi için resmi olarak desteklenen kararlı wheel.

**Not / olası sorun:** Oturum başında GPU'da başka bir projenin işi çalışıyordu
(`C:\projeler\carla-v2i-yaya-uyari ... run_detection_ext.py`, PID 18504, 00:26'da başlamış, GPU %70).
Bu sürece dokunulmadı. Kullanıcı notu (00:40 civarı): CARLA işi ~1 saatte bitecek; Faz 3'teki epoch süresi
ölçümü ve gece eğitiminin başlatılması bu iş bitene kadar (en fazla 90 dk, 5 dk aralıkla nvidia-smi kontrolü)
ertelenecek.

**Not:** Proje OneDrive klasöründe. `data/`, `runs/`, `.venv/` gibi büyük klasörler OneDrive tarafından
eşitlenebilir; eğitim sırasında dosya kilidi sorunları görülürse OneDrive eşitlemesini duraklatmak önerilir.

**Sonraki adım:** Faz 1 — veri hazırlığı ve hasta bazlı ayrım.

**KARAR:** Git global kimliği tanımlı değildi; yalnızca bu depo için yerel `user.name="Yusuf Olcay Dirik"` ve
kullanıcının e-postası ayarlandı (global ayarlara dokunulmadı). `core.autocrlf=false` (yerel).

## Faz 1 — Veri hazırlığı ve hasta bazlı ayrım (2026-12-02 00:42 – 00:44)

**Yapılanlar**
- `scripts/download_data.py`: yerel kopya → zip → kagglehub sırasıyla veri hazırlar.
  Veri zaten `data/raw/archive/` altına açılmıştı (iki kopya: `archive/kaggle_3m` ve iç içe
  `archive/lgg-mri-segmentation/kaggle_3m`). Üst düzeydeki kopya `data/raw/kaggle_3m`'ye **taşındı**.
- Doğrulama: **110 hasta, 3929 kesit**, hepsinin `_mask.tif` eşi var, görüntüler 256×256×3, maskeler 256×256 ve
  {0,255}; sapma yok. Tümörlü kesit: 1373 (%34.9).
- `common/data.py` → `data/index.csv` (slice_id = dosya adının uzantısız hali, ör. `TCGA_CS_4941_19960909_12`).
- `scripts/make_split.py` → `splits/split.csv`. Hasta sızıntısı yok (assert).

| Küme | Hasta | Kesit | Tümörlü kesit oranı |
|---|---|---|---|
| Eğitim | 77 | 2604 | 0.349 |
| Doğrulama | 16 | 644 | 0.349 |
| Test | 17 | 681 | 0.352 |

- `scripts/eda.py` → `results/data_summary.csv`, `results/figures/eda_example_slices.png`,
  `eda_tumor_area_hist.png`, `eda_patient_tumor_ratio.png` (300 dpi, Türkçe).

**KARAR:** Ayrım sayıları: 110 × 0.70 = 77 eğitim; kalan 33 hastanın 17'si test, 16'sı doğrulama (16.5 tam
bölünmediği için fazlalık teste verildi — test istatistiği biraz daha sağlam olsun). Katmanlar: hasta bazlı
tümörlü kesit oranının rank tabanlı üçlükleri (37/37/36 hasta); her katmana val/test payı en büyük kalan
yöntemiyle dağıtıldı, katman içinde `numpy.default_rng(42)` ile karıştırıldı.

**KARAR:** Arşivdeki iç içe ikinci kopya (`data/raw/archive/lgg-mri-segmentation/`) kullanılmıyor; silinmedi
(kullanıcı dosyası, ~1 GB, OneDrive'da yer kaplıyor — istenirse elle silinebilir).

**Not:** Test kümesinde ortalama tümör alanı (1653 px) eğitimden (1967 px) biraz küçük; raporda belirtilmeli.

**Sonraki adım:** Faz 2 — YOLO dönüşümü ve U-Net veri hattı.

## Faz 2 — YOLO veri dönüşümü (Nevin) + U-Net veri hattı (Yusuf) (2026-12-02 00:44 – 00:53)

**A) YOLO — Nevin Çavuşoğlu**
- `convert_masks_to_yolo.py` → `data/yolo/{images,labels}/{train,val,test}` (PNG, dosyada RGB kanal sırası
  pre/FLAIR/post; ultralytics BGR okuyup RGB'ye çevirdiğinden modele U-Net ile aynı kanal sırası gider).
  Her bağlı bileşen ayrı örnek (`RETR_EXTERNAL`, `CHAIN_APPROX_NONE`), sınıf 0 = tumor. Ortalama ~1.14 örnek/kesit.
- 3'ten az noktalı kontur: **23** (1–2 piksellik bileşen). Atılmadı; piksel kutusunu çevreleyen dikdörtgen
  poligonla yazıldı ve `data/yolo/small_contours_log.csv`'ye loglandı.
- **Etiket doğruluğu** (poligon → maske Dice, tümörlü kesitler) `results/yolo_label_fidelity.csv`:

| Küme | Tümörlü kesit | Ortalama Dice | Min Dice |
|---|---|---|---|
| Eğitim | 908 | 0.99993 | 0.9887 |
| Doğrulama | 225 | 0.99996 | 0.9927 |
| Test | 240 | 0.99961 | 0.9577 |

  (Kayıp yalnızca maskelerdeki deliklerden kaynaklanıyor; dış kontur delikleri doldurur.) 0.97 eşiğinin üstünde.
- `data/yolo/lgg_seg.yaml`, `train_yolo.py` (protokoldeki artırma parametreleri birebir, imgsz=256, seed=42,
  patience=20, `cache=ram`, `--resume`), `predict_yolo.py` (conf≥0.25, retina_masks, OR birleşimi).
- Ön eğitimli ağırlıklar `runs/pretrained/` altına indiriliyor.

**B) U-Net — Yusuf Olcay Dirik**
- `common/transforms.py` (albumentations: HorizontalFlip p=0.5 + Rotate ±15° p=1, maske en yakın komşu,
  kenar dolgusu 0; ImageNet normalizasyonu), `dataset.py` (bellek önbellekli), `train_unet.py`
  (Dice+BCE, AdamW, cosine, AMP, best/last.pth, erken durdurma 15, `--resume`), `predict_unet.py`.
- `common/metrics.py` ve `tests/test_metrics.py` U-Net doğrulama Dice'ı için bu fazda yazıldı (Faz 3.1);
  `tests/test_transforms.py` eklendi. **pytest: 15/15 geçti.**

**C) Uçtan uca kısa test (fraction 0.05, 1 epoch)** — her ikisi de başarılı, 681 test PNG'si (256×256, {0,255}):

| Model | 1 epoch (%5 eğitim = 130 kesit + 644 doğrulama) | Toplam süreç | Tahmin (681 kesit) |
|---|---|---|---|
| unet_effb0 | 16.4 s | 40 s | ~7 s |
| yolo11s_seg | 85 s (önbellek, AMP kontrolü, doğrulama dahil) | 89 s | 18 s |

Bu süreler GPU başka bir işle (CARLA) paylaşılırken ölçüldü; gerçek epoch süresi tahmini Faz 3'te yapılacak.
Test çıktıları silindi.

**KARAR:** YOLO'da `cache="ram"` kullanıldı. Ultralytics bunun tam determinizmi bozabileceği uyarısını veriyor;
fakat proje OneDrive klasöründe ve ultralytics "yavaş görüntü erişimi" (≈20 MB/s) uyardı. Tek seed'li deneyde
GPU kaynaklı nondeterminizm zaten var; hız kazancı tercih edildi.

**KARAR:** Rotate p=1.0 (her görüntü U(−15°,15°) döner) — YOLO'nun `degrees=15` davranışıyla aynı. Fark:
YOLO döndürmede boşalan kenarı gri (114) ile doldurur, U-Net 0 ile; ultralytics içinde değiştirilemediği için
raporda belirtilecek. Ayrıca YOLO maske kaybını 64×64'e (mask_ratio=4) indirgenmiş maskelerle hesaplar ve
`best.pt`'yi doğrulama Dice yerine kendi fitness'ına (0.1·mAP50 + 0.9·mAP50-95, kutu+maske) göre seçer;
optimizer `auto` (bu veri boyutunda AdamW lr≈0.002). Bunlar YOLO'nun standart tarifidir, raporda belirtilmeli.

**Not:** CARLA süreçleri ~00:51'de sonlandı (GPU %0, 0 MiB). Faz 3'teki ölçümden önce tekrar kontrol edilecek.

**Sonraki adım:** Faz 3 — evaluate, benchmark, viz, smoke test, bütçe, run_overnight.
