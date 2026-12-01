# PROGRESS — İlerleme günlüğü

## Faz 0 — Ortam kurulumu (2026-12-02 00:31 – 00:50)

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

## Faz 1 — Veri hazırlığı ve hasta bazlı ayrım (2026-12-02 00:50 – 01:00)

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
