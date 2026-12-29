# PROGRESS — İlerleme günlüğü

## ☀️ SABAH ÖZETİ (2026-12-02, Faz 4–6 sonrası)

**Ne bitti:** Faz 0–6 tamamlandı. Gece eğitimi 01:28–02:54 arasında sorunsuz bitti (**5/5 model**, hepsi erken
durdurmayla; hiçbir logda hata yok). Sonuç tabloları, figürler, istatistik, hata analizi, ilerleme raporu, sunum
taslağı ve README hazır. Push yapılmadı.

**Sonuç tablosu** (test: 17 hasta, 681 kesit, 240 tümörlü; tümörlü kesitlerde ortalama ± std; tek seed)

| Model | Dice | IoU | Precision | Recall | HD95 (px) | Hasta 3B Dice | ms/görüntü | Param (M) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.768 ± 0.277 | 0.682 | 0.764 | 0.796 | 8.85 | 0.844 | **7.37** | 11.79 |
| YOLO11s-seg | 0.745 ± 0.316 | 0.668 | 0.731 | 0.778 | 8.88 | **0.859** | 8.42 | 10.08 |
| YOLO26s-seg | **0.785 ± 0.256** | **0.699** | 0.774 | **0.821** | **8.44** | 0.857 | 9.32 | 11.43 |
| U-Net+EfficientNet-B0 | 0.759 ± 0.275 | 0.669 | 0.776 | 0.786 | 9.25 | 0.851 | 8.56 | **6.25** |
| U-Net+ResNet-50 | 0.757 ± 0.302 | 0.679 | **0.792** | 0.776 | 9.10 | 0.830 | 7.59 | 32.52 |

Kalın: sütundaki en iyi değer. Ana modeller arasında anlamlı fark yok (Wilcoxon, hasta düzeyi p = 0.28).

**Öne çıkanlar**
- Tümör boyutu baskın etken: küçük (< 500 px) Dice 0.41–0.47, büyük (≥ 2000 px) 0.89–0.91.
- YOLO11s-seg iki hastada 5 büyük tümörlü kesiti tamamen kaçırdı (tespit güveni < 0.25 → maske yok);
  U-Net+EffB0'de böyle bir kaçırma yok.
- U-Net+ResNet-50 tek hastada (TCGA_DU_7306) 3B Dice 0.19 → hasta ortalaması 0.83 (medyan 0.87).

**Engeller:** Yok (bloklayan hata yok). Dikkat edilecekler (Faz 4 notları):
- U-Net'ler çok erken durdu (EffB0 en iyi epoch 7, 22 epoch'ta durdu). Kosinüs takvimi 80 epoch'a kurulu olduğundan
  öğrenme oranı durduğunda hâlâ başlangıcın %84'ü (EffB0) / %65'i (ResNet-50) idi. Muhtemelen eksik eğitildiler. Protokol sabit olduğu için yeniden eğitilmedi.
- Literatür tablosundaki 4 çalışmanın ayrım yöntemi ve tam künyesi bilinmiyor; raporda "belirtilmemiş/doğrulanmalı"
  yazıldı.

**Kullanıcının yapması gerekenler**
1. `reports/ilerleme_raporu.md` ve `reports/sunum_taslagi.md` dosyalarını gözden geçirin; literatür tablosunu
   makalelerden doğrulayın (§8) ve tam künyeleri ekleyin.
2. Ekip kararı: (a) ek seed'ler (≈ 1.5 saat/seed), (b) U-Net erken durdurma ile kosinüs süresinin uyumu,
   (c) YOLO güven eşiğinin doğrulama kümesinde ayarlanması. Bunlar protokol değişikliği olduğu için uygulanmadı.
3. GitHub'a **private** repo olarak gönderme (henüz remote yok, dal adı `master`):
   ```bash
   # Seçenek A — GitHub CLI ile (gh auth login yapılmış olmalı)
   gh repo create beyin-tumoru-bolutleme --private --source . --remote origin
   git push -u origin master

   # Seçenek B — web arayüzü: github.com/new → ad: beyin-tumoru-bolutleme, Private, README EKLEMEYİN
   git remote add origin https://github.com/<kullanici-adi>/beyin-tumoru-bolutleme.git
   git push -u origin master
   # Ardından Settings → Collaborators ile Nevin Çavuşoğlu'nu ekleyin.
   ```
   Depoya veri, ağırlık, `runs/`, `predictions/`, `logs/`, `.venv/` ve `FAZLAR.md` girmez (`.gitignore`; kontrol edildi:
   depo ≈ 6 MB). İstenirse `git branch -m master main` ile dal adı değiştirilebilir (push'tan önce).
4. İsteğe bağlı disk temizliği: `data/raw/archive/` (kullanılmayan ikinci veri kopyası, ≈ 1 GB, OneDrive'da).

---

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

## Faz 3 — Ortak değerlendirme, hız ölçümü, duman testi, gece eğitimi (2026-12-02 00:53 – 01:30)

**Yapılanlar**
- `common/metrics.py` (Dice, IoU, Precision, Recall, HD95 — `distance_transform_edt` ile yüzey mesafeleri,
  MedPy tarzı max(p95(A→B), p95(B→A))), boş maske kuralları modül başında belgelendi. `tests/` → **15/15 geçti**.
- `common/evaluate.py`: `results/per_slice/<model>.csv`, `results/per_patient/<model>.csv` (3B Dice),
  `results/metrics_summary.csv` (model_id'ye göre satır günceller; tümörlü kesit ort±std, tüm kesitler,
  hasta 3B Dice, boş kesitlerde FP oranı, tahmini boş kalan tümörlü kesit sayısı, ek olarak mikro Dice).
- `common/benchmark.py`: parametre (M), GFLOPs (U-Net: thop, YOLO: ultralytics get_flops; 2×MAC), ms/görüntü
  (batch=1, 20 ısınma, 681 test kesiti, bellekteki uint8 görüntü → CPU'da ikili maske, FP32, CUDA synchronize)
  → `results/efficiency.csv` (donanım bilgisiyle).
- `common/viz.py` (FLAIR + GT konturu yeşil + tahmin kırmızı), `scripts/pipeline.py` (ortak adım çalıştırıcı),
  `scripts/smoke_test.py`, `scripts/make_budget.py`, `scripts/run_overnight.py`, `scripts/launch_overnight.py`.
- **Duman testi (5 model, fraction 0.05, 1 epoch): 5/5 geçti** (YOLO26s-seg ağırlığı ultralytics 8.4.224 ile
  sorunsuz yüklendi). Ayrıntı: `logs/smoke/smoke_report.csv`.

| Model | Tahmini tam epoch (s) | Medyan iterasyon (s) | Parametre (M) | GFLOPs (256²) | ms/görüntü (smoke) |
|---|---|---|---|---|---|
| yolo11s_seg | 50.3 | 0.091 | 10.08 | 5.29 | 12.1 |
| unet_effb0 | 28.6 | 0.130 | 6.25 | 6.02 | 12.2 |
| yolov8s_seg | 44.3 | 0.091 | 11.79 | – | 9.6–10.0 |
| unet_resnet50 | 37.0 | 0.191 | 32.52 | – | 8.9 |
| yolo26s_seg | 69.0 | 0.191 | 11.43 | – | 11.9–12.3 |

  (YOLO tahminleri ilk epoch'un doğrulama süresini (~25–31 s, eğitilmemiş modelde çok sayıda aday kutu) içerdiği
  için muhtemelen kötümserdir.) → `configs/epoch_time_estimates.yaml`.
- **Bütçe (`configs/train_budget.yaml`)**: 5 modelin hepsi üst sınırda sığıyor — YOLO 100 epoch, U-Net 80 epoch;
  tahmini toplam 6.8 saat (7 saatlik bütçe; %10+%10 güvenlik payı ve model başına tahmin/evaluate/benchmark dahil).
  Hiçbir modelin epoch'u kısılmadı.
- `run_overnight.py --dry-run` (1 epoch, fraction 0.02): 5/5 başarılı; DONE atlama, yarıda kesilen eğitimi
  sürdürme (YOLO ve U-Net'i 1. epoch sonunda öldürüp `--resume`) ve tamamlanmış modelin yeniden çalıştırılması
  test edildi. Dry-run çıktıları silindi. `claude` ikilisi bulundu
  (`...\npm\node_modules\@anthropic-ai\claude-code\bin\claude.exe`; .cmd kabuğu yerine doğrudan çağrılıyor).

**KARAR (kullanıcı notu — CARLA bekleme):** Kullanıcı, epoch süresi ölçümünün ve gece eğitiminin GPU'daki CARLA işi
bitene kadar (en fazla 90 dk) ertelenmesini istemişti. CARLA süreçleri (PID 18504/18748) ~00:51'de kendiliğinden
sonlandı; ölçümden hemen önce (00:54) GPU %0 / 0 MiB doğrulandı, duman testi ve süre ölçümü boş GPU'da yapıldı.
Bekleme süresi aşılmadığı için koşullu istenen "CUDA OOM'da batch'i yarıya indirip yeniden deneme" özelliği
**eklenmedi** (talimat 90 dk dolarsa eklenmesini söylüyordu; ayrıca batch 16 ile en büyük model ~1–2 GB VRAM
kullanıyor, 6 GB'da OOM beklenmiyor ve batch değişikliği protokolü bozardı).

**ENGEL → ÇÖZÜLDÜ (önemli):** İlk dry-run'ın ikinci geçişinde iki hata çıktı:
1. U-Net `--resume`: RNG durumu `map_location=cuda` ile GPU'ya taşınıyordu → `TypeError`. Düzeltildi (`.cpu()`).
2. YOLO: tamamlanmış eğitimin `last.pt`'si (optimizer silinmiş) ile `resume=True` verilince ultralytics 8.4
   "resumable değil" deyip **varsayılan ayarlarla (coco8-seg) yeni bir eğitim başlattı**. Kullanıcının global
   Ultralytics ayarları (`%APPDATA%\Ultralytics\settings.json`) `runs_dir`/`datasets_dir` olarak CARLA projesini
   gösterdiğinden bu istem dışı eğitim `C:\projeler\carla-v2i-yaya-uyari\runs\segment\train` ve
   `C:\projeler\datasets\coco8-seg` altına yazdı. Bu iki klasör **tamamen bu süreç tarafından 01:11'de
   oluşturulmuştu** (öncesinde yoktular; zaman damgalarıyla doğrulandı) ve silindi; CARLA deposunun
   `git status`'u temiz. Kalıcı düzeltmeler:
   - `train_yolo.py` artık checkpoint'i inceliyor: yalnızca gerçekten yarıda kalmışsa resume; tamamlanmışsa eğitimi atlıyor.
   - `common.utils.setup_ultralytics()` + `YOLO_CONFIG_DIR=<proje>/.ultralytics`: ultralytics ayarları projeye
     izole (datasets/weights/runs proje içinde, analitik `sync=False`). Kullanıcının global ayar dosyasına dokunulmadı.
   - Not: ilk YOLO çalıştırmasında ultralytics çizim fontu `Arial.ttf`'yi global `%APPDATA%\Ultralytics\`
     klasörüne indirdi (zararsız önbellek; bırakıldı).

**ENGEL → ÇÖZÜLDÜ (protokol uyumu):** ultralytics, albumentations kurulu olduğunda eğitimde varsayılan olarak
Blur, MedianBlur, ToGray, CLAHE (her biri p=0.01) uyguluyordu — protokol "başka artırma yok" diyor.
`model.train(..., augmentations=[])` ile kapatıldı (log'da `albumentations:` satırı artık boş). Duman testi süre
ölçümü bu düzeltmeden önce yapıldı; p=0.01'lik eklerin süreye etkisi ihmal edilebilir.

**KARAR:** U-Net checkpoint'leri geçici dosyaya yazılıp atomik olarak değiştiriliyor, kilit hatasında 5 kez
yeniden deneniyor (proje OneDrive altında; OneDrive istemcisi şu an çalışmıyor ama ileride çalışabilir).

**KARAR:** `run_overnight.py` Windows'ta `SetThreadExecutionState` ile sistemin uykuya geçmesini engelliyor.
Dizüstü bilgisayarın kapağı kapatılırsa/pil biterse eğitim durur; yeniden `python scripts/run_overnight.py`
çalıştırılırsa kaldığı yerden devam eder.

**KARAR:** Değerlendirme kuralları — Precision: tahmin boş + GT dolu → 0; Recall: GT boş + tahmin dolu → NaN
(ortalamaya girmez; ana tablo yalnızca tümörlü kesitler olduğundan etkisi yok).

### Gece eğitimi başlatıldı

- **Başlangıç:** 2026-12-02 01:28:13 — `scripts/launch_overnight.py` ile bağımsız (DETACHED_PROCESS +
  CREATE_BREAKAWAY_FROM_JOB) süreç. **PID 29036** (asıl Python süreci; venv başlatıcısı PID 20948).
  Çıktı: `logs/overnight.log`, durum: `logs/overnight_status.md`, adım logları: `logs/<model_id>_<adım>.log`.
- **Doğrulama (01:31):** yolo11s_seg 10 epoch tamamladı; kararlı durumda ~14 s/epoch (11 s eğitim + 2.7 s
  doğrulama), GPU %77, 1.3 GB VRAM. Doğrulama metrikleri yükseliyor. Log'da `albumentations:` satırı boş
  (protokol dışı artırma yok).
- **Tahmini bitiş:** Bütçe tahmini (kötümser) 6.8 saat → en geç ~08:15. Gerçek hızlara göre (YOLO ~13–25 s/epoch,
  U-Net ~24–34 s/epoch) beş modelin bitişi **~04:30** civarı beklenir; erken durdurma daha da kısaltabilir.
  Ardından `run_overnight.py`, `claude -p "... Faz 4, Faz 5 ve Faz 6 ..." --permission-mode auto` komutunu
  çalıştırıp çıktısını `logs/claude_faz4_6.log`'a yazacak.
- **Kullanıcıya not:** Bilgisayar prize takılı ve kapağı açık kalmalı. Süreç durursa
  `.venv\Scripts\python.exe scripts\run_overnight.py` biten modelleri atlayıp yarıda kalanı sürdürür.

**Sonraki adım:** Faz 4 (gece eğitimi bitince otomatik ya da sabah elle).

## Faz 4 — Gece eğitimi sonuçları ve sonuç tablosu (2026-12-02 02:55 – 03:05)

**Gece çalışması:** 01:28 – 02:54 (toplam 1 sa 26 dk). **5/5 model tamamlandı**, hepsi erken durdurmayla durdu;
hiçbir logda hata izi yok; her modelin 681 test tahmini mevcut. Ayrıntı: `results/training_status.md`.

| Model | Epoch (tamamlanan/bütçe) | En iyi epoch | En iyi doğrulama skoru |
|---|---|---|---|
| YOLOv8s-seg | 53/100 | 33 | maske mAP50-95 0.4926 |
| YOLO11s-seg | 70/100 | 50 | maske mAP50-95 0.4953 |
| YOLO26s-seg | 55/100 | 35 | maske mAP50-95 0.5124 |
| U-Net+EfficientNet-B0 | 22/80 | 7 | Dice 0.8162 |
| U-Net+ResNet-50 | 33/80 | 18 | Dice 0.7920 |

**Yapılanlar**
- `scripts/summarize_results.py` → `results/training_status.md` (durum + tutarlılık kontrolü),
  `results/results_table_extended.md` (tümörlü/tüm kesit Dice, boş kesit FP oranı, hasta 3B Dice, hız, parametre,
  GFLOPs; en iyiler kalın), `results/figures/training_curves.png`. `common/figstyle.py`: tüm figürlerde model başına
  sabit renk (renk körlüğü için doğrulanmış palet) ve ortak stil.
- **Tutarlılık:** `metrics_summary.csv` per_slice/per_patient dosyalarından yeniden hesaplandı; `results_table.md` ve
  `efficiency.csv` ile 5 model × 9 kontrol — **hepsi geçti**. Yeniden çalıştırma gerekmedi.

**Şüpheli / dikkat çeken sonuçlar**
1. **U-Net+ResNet-50, hasta TCGA_DU_7306_19930512:** 3B Dice **0.19** (diğer modeller 0.71–0.80). 13 tümörlü kesitin
   8'inde boş tahmin, büyük tümörde (GT 2600 px) bile en fazla 1100 px tahmin. Bu tek hasta ResNet-50'nin hasta
   bazlı ortalamasını 0.83'e çekiyor (medyan 0.87, diğerleriyle aynı düzeyde). Kod hatası bulgusu yok (diğer
   modeller aynı hastada makul); model başarısızlığı olarak hata analizinde incelenecek.
2. **U-Net doğrulama Dice'ı epoch'tan epoch'a çok oynak** (EffB0 0.69–0.82, ResNet-50 0.59–0.79). En iyi epoch
   erken (EffB0: 7) geldiği ve sabır 15 olduğu için U-Net'ler 22/33 epoch'ta durdu; kosinüs takvimi 80 epoch'a göre
   kurulu olduğundan öğrenme oranı durduğunda hâlâ 2.5e-4 / 2.0e-4 idi (azalma fazı hiç yaşanmadı). U-Net'ler
   muhtemelen eksik eğitildi; protokol sabit olduğundan yeniden eğitim yapılmadı. Raporda sınırlılık olarak
   belirtilecek. Olası iyileştirme (ekip kararı gerektirir): erken durdurmayı kosinüs süresiyle uyumlu hale getirmek
   ya da en iyi checkpoint'i hareketli ortalamaya göre seçmek.
3. **YOLO ilk epoch kararsızlığı:** YOLO11s-seg epoch 2–3'te doğrulama maske mAP50-95 ≈ 0.00'a düştü, YOLOv8s-seg'in
   doğrulama seg kaybı epoch 6'da 12.1'e sıçradı; ikisi de birkaç epoch içinde toparlandı (ısınma fazı + optimizer
   `auto` = AdamW lr≈0.002). Nihai sonuçları etkilemiyor.
4. **Boş YOLO tahmini:** tümörlü kesitlerde tahmini boş kalan oran YOLO11s-seg'de en yüksek (33/240, %13.8;
   diğerleri 19–24). Boş kalan kesitlerin medyan GT alanı küçük (157–376 px) → küçük tümör hatası. YOLO11s'in
   tümörlü kesit Dice'ını düşüren ana etken bu (ama hasta 3B Dice'ta en iyi: 0.8585).
5. **Hız:** tüm modeller 7.4–9.3 ms/görüntü; ResNet-50 (21.4 GFLOPs) EffB0'dan (6.0 GFLOPs) hızlı. batch=1'de
   süre hesaplama değil çekirdek çağrısı/aktarım/son işleme yükü tarafından belirleniyor; EfficientNet'in
   derinlemesine (depthwise) konvolüsyonları GPU'da FLOP başına yavaştır. Mantıksız değil; raporda yorumlanacak.
6. Aşırı yüksek Dice yok (hiçbir tümörlü kesit > 0.99 değil); test Dice'ı doğrulamadan düşük (EffB0 0.759 vs 0.816) —
   test kümesindeki tümörlerin daha küçük olmasıyla (Faz 1 notu) uyumlu.

**Sonraki adım:** Faz 5 — görsel karşılaştırma ve hata analizi.

## Faz 5 — Görsel karşılaştırma ve hata analizi (2026-12-02 03:05 – 03:25)

**Yapılanlar** (`scripts/make_figures.py`; yalnızca hazır tahmin ve metrik dosyalarını okur, test kümesiyle
hiçbir ayar yapılmadı). Figürler 300 dpi, Türkçe, model renkleri tüm figürlerde sabit (`common/figstyle.py`):
- `qualitative_grid.png` — 6 kesit (U-Net+EffB0 Dice'ına göre iyi/orta/kötü ikişer, her biri farklı hastadan;
  biri küçük tümör: TCGA_HT_A616_19991226_20, 352 px). Sütunlar: FLAIR, GT, 5 model.
- `dice_boxplot.png` (kesit Dice + hasta 3B Dice), `dice_vs_tumor_size.png`, `speed_accuracy.png`,
  `yolo_versions.png` (Nevin), `unet_encoders.png` (Yusuf), ek olarak `error_examples.png`.
- `results/stats.csv`, `results/dice_by_tumor_size.csv`, `results/error_analysis.md`.

**KARAR — tümör boyutu eşikleri:** küçük < 500 px ≤ orta < 2000 px ≤ büyük (256×256 kesitte; ≈ %0.8 ve %3.1 alan).
Yuvarlak, yorumlanabilir eşikler seçildi (tertiller 895/2137 px idi). Test: 45 / 107 / 88 kesit.

**KARAR — istatistik:** Wilcoxon işaretli sıra testi, iki taraflı; birincil düzey hasta 3B Dice (n = 17),
ikincil düzey tümörlü kesit Dice (n = 240; kesitler hasta içinde bağımsız olmadığından yalnızca destekleyici).
Her düzeyde 4 karşılaştırma için Holm düzeltmesi.

| Karşılaştırma | Hasta 3B Dice p (Holm) | Kesit Dice p (Holm) |
|---|---|---|
| YOLO11s-seg vs U-Net+EffB0 (ana modeller) | 0.284 (0.852) | 0.049 (0.147) |
| YOLOv8s-seg vs YOLO11s-seg | 0.145 (0.582) | 0.815 (1.0) |
| YOLO26s-seg vs YOLO11s-seg | 0.927 (0.927) | 0.833 (1.0) |
| U-Net+ResNet-50 vs U-Net+EffB0 | 0.353 (0.852) | 0.00005 (0.0002) |

Ana modeller arasında anlamlı fark yok. Tek anlamlı sonuç kesit düzeyinde ResNet-50 lehine (138'e 86 kesitte daha
iyi) — ortalamalar neredeyse aynı (0.757 vs 0.759) çünkü ResNet-50'nin daha çok tam kaçırması var; hasta düzeyinde
anlamlı değil.

**Bulgular (hata analizi):**
- Tüm modellerde küçük tümörlerde Dice ≈ 0.41–0.47, orta 0.75–0.82, büyük 0.89–0.91. Küçük tümörlerin 15–19/45'i
  tamamen kaçırılıyor. Farkı en çok orta boyut ayırıyor (YOLO26s 0.82 en iyi, YOLO11s 0.75 en kötü).
- U-Net+EffB0'nin boş tahminlerinin %90'ı tümörün üst/alt uç kesitlerinde, medyan alan 157 px.
- YOLO11s-seg ise 5 büyük tümörlü kesiti (≥ 1000 px; TCGA_DU_7306 ve TCGA_HT_A61A) tamamen kaçırdı — örnek
  tabanlı modelde tespit güveni 0.25'in altında kalınca maske hiç oluşmuyor. Aynı tür kaçırma U-Net+ResNet-50'de 4,
  YOLOv8s'de 2, YOLO26s ve U-Net+EffB0'de 0.
- Tümörsüz kesitlerde FP oranı %1–2.

**Not:** Rapor/sunum metinlerinde 'ana modeller arasında anlamlı fark yok' ifadesi kullanılmalı; sıralama tek
seed'e dayanıyor.

**Sonraki adım:** Faz 6 — ilerleme raporu, sunum taslağı, README.

## Faz 6 — İlerleme raporu ve sunum taslağı (2026-12-02 03:25 – 03:45)

**Yapılanlar**
- `reports/ilerleme_raporu.md`: amaç, veri ve hasta bazlı ayrım (sayılarla), ortak protokol, YOLO tarafı (Nevin:
  etiket dönüşümü ve doğruluğu, 3 sürüm), U-Net tarafı (Yusuf: 2 kodlayıcı), ön sonuç tablosu ve figürler, ilk
  bulgular, literatürle konumlandırma, sınırlılıklar, kalan adımlar.
- `reports/sunum_taslagi.md`: 12 slayt; her slaytta başlık, 4 madde, figür yolu, konuşmacı notu ve anlatan kişi
  (Nevin 6, Yusuf 6).
- `README.md`: kurulum, veri indirme, hattı sırayla yeniden üretme komutları, sonuç tablosu, ekip ve görev
  dağılımı, veri seti atfı.
- PROGRESS.md başına SABAH ÖZETİ eklendi.

**KARAR — literatür tablosu:** FAZLAR.md'de verilen dört skor (Chen & Quan 2024 Dice 0.918; Yadav vd. 2024 Dice
0.939; Hang vd. 2026 maske mAP@0.5 0.806; Asiri vd. 2023 Dice 0.95) olduğu gibi kullanıldı. Bu çalışmaların ayrım
yöntemi, model ayrıntısı ve tam künyesi doğrulanamadığı için "belirtilmemiş/doğrulanmalı" yazıldı. Web'de arama
yapılmadı; uydurma bilgi eklenmedi.

**KARAR — slayt dağılımı:** 12 slayt; her üye kendi yöntem/sonuç slaytlarını ve ortak slaytların yarısını anlatıyor.

**Sonraki adım:** Kullanıcı incelemesi, literatür doğrulaması, push (SABAH ÖZETİ'ne bakın).

---

## Sabah kontrolü — yeniden başlatma sonrası (2026-12-02 09:15 – 09:45)

**Bağlam:** Kullanıcı, gece 3–4 civarı Windows güncellemesinin bilgisayarı yeniden başlattığını ve eğitimin yarıda
kaldığını düşünerek kontrol istedi.

**Bulgular**
- Sistem olay günlüğü: yeniden başlatma **05:29:52**'de (olay 1074, TrustedInstaller, Windows 11 26H2 güncellemesi),
  düzenli kapanış (6006); ani güç kesilmesi (41/6008) yok.
- Gece hattı **02:54:18**'de 5/5 model DONE ile bitmişti; Faz 4–6 `claude` çağrısı **03:07:21**'de çıkış kodu 0 ile
  bitti (commit'ler 02:57, 03:03, 03:07). Yeniden başlatmadan etkilenen eğitim yok.
- Bütünlük kontrolü (CPU'da, GPU kullanılmadan): 10 checkpoint'in hepsi `torch.load` ile açıldı, hiçbirinde
  NaN/Inf tensör yok; YOLO best/last optimizer'sız (tamamlanmış), U-Net last.pth epoch 22 / 33. Her modelin
  681 test tahmini mevcut.
- **KARAR:** Kesilen model olmadığı için hiçbir checkpoint silinmedi ve `run_overnight.py` yeniden başlatılmadı
  (çalıştırılsaydı 5 modeli DONE diye atlayacaktı). Sondaki claude çağrısı için zaten `--no-claude` bayrağı var;
  ileride yeniden çalıştırma gerekirse `python scripts/run_overnight.py --no-claude` kullanılmalı.

**YOLO yol güvenliği (CARLA olayının tekrarını önlemek için)**
- `common/utils.py`: `assert_inside_project()` eklendi.
- `train_yolo.py`: yeni eğitim zaten `data`/`project`/`name` mutlak proje yollarıyla çağrılıyordu. Açık kalan yer
  resume yoluydu (ultralytics checkpoint içindeki yolları kullanır): artık resume'a `data` ve `save_dir` açıkça
  veriliyor, checkpoint'teki `data/save_dir/project` proje dışını gösteriyorsa resume reddediliyor, eğitim sonrası
  `trainer.save_dir` proje içinde mi kontrol ediliyor. Ön eğitimli ağırlık indirmesi tam yolla
  `runs/pretrained/`'a yapılıyor (çalışma dizinine değil).
- `predict_yolo.py`: `save=False` ve proje içi `project/name` açıkça veriliyor (diske yazılmıyor; doğrulandı).
- Global ultralytics ayarlarına dokunulmadı.

**CARLA klasörleri:** `C:\projeler\carla-v2i-yaya-uyari\runs\segment\train` ve `C:\projeler\datasets\coco8-seg`
dün gece 01:11'de dry-run tarafından oluşturulmuş ve aynı gece (~01:14) silinmişti; bu sabah ikisi de yok.
`C:\projeler` altında (CARLA `.git` ve `data/processed_ext` hariç) 00:55–05:00 arasında değişen tek şey, silme
işleminin mtime'ını güncellediği iki üst klasör (`C:\projeler`, `carla-v2i-yaya-uyari`, 01:14:41). Silinecek
başka iz yok; hiçbir şey silinmedi. CARLA'nın kendi gece çıktıları (`data/processed_ext/*`, 23:14–00:53) bize ait
değil, dokunulmadı.

**Sonraki adım:** Faz 4–6 gece otomatik çalıştı (commit c11f0e2, 854e3a1, 039cb1c). Kullanıcıyla birlikte
gözden geçirilecek; benchmark'ın GPU boşken yeniden ölçülüp ölçülmeyeceğine kullanıcı karar verecek.

---

## Benchmark yeniden ölçümü (2026-12-02 ~09:50)

- Gece sonuçları (tüm `results/` içeriği, rapor ve sunum taslağı) `results/v1_gece/` altına kopyalandı; v1 U-Net
  ağırlıkları/tahminleri `runs/<model>_v1/`, `predictions/<model>_v1/`, logları `logs/v1_gece/` altına taşındı.
- GPU boş (%0, 0 MiB, 32 °C). Önce 5 modelin tam benchmark'ı bir kez ısınma turu olarak çalıştırılıp atıldı, sonra
  3 YOLO ölçüldü (`results/efficiency.csv`); U-Net v1 ağırlıklarının ölçümü
  `results/v1_gece/efficiency_unet_v1_sabah_bos_gpu.csv` (U-Net'ler v2 ile yeniden ölçülecek).

| Model | Gece (eğitimden hemen sonra) ms | Sabah (boş GPU) ms ± std |
|---|---|---|
| YOLO11s-seg | 8.42 | 11.46 ± 3.06 |
| YOLOv8s-seg | 7.37 | 9.24 ± 2.88 |
| YOLO26s-seg | 9.32 | 12.69 ± 3.23 |
| U-Net+EffB0 (v1) | 8.56 | 10.00 ± 2.45 |
| U-Net+ResNet-50 (v1) | 7.59 | 7.57 ± 1.70 |

**Gözlem:** Sabah ölçümleri daha yavaş ve daha dağınık. Prizde (pil durumu 2 = AC), güç planı "Office". Gece makine
boştayken sabah kullanıcı oturumu açık (Chrome, VS Code, ses servisi CPU kullanıyor). batch=1 ölçümünde CPU tarafı
(YOLO'da letterbox/NMS/maske üretimi, U-Net'te tensör dönüşümü) belirleyici olduğu için CPU yükü YOLO'yu daha çok
etkiliyor. ms/görüntü ±2–3 ms belirsizlikle okunmalı. Kesin sıralama için ölçümün arka plan uygulamaları
kapalıyken tekrarlanması önerilir (raporda sınırlılık olarak yazılacak).

## PROTOKOL DEĞİŞİKLİĞİ — U-Net erken durdurma (v2, 2026-12-02 ~10:00, kullanıcı onayıyla)

**Teşhis (v1 history.csv):**
- Kod hatası yok: doğrulama `model.eval()` + değerlendirme dönüşümleriyle, eşiklenmiş Dice (`common/metrics.py` ile
  aynı tanım) üzerinden yapılıyor.
- Aşırı öğrenme yok: eğitim kaybı sürekli düşüyor (EffB0 0.18 → 0.10, ResNet-50 0.27 → 0.13), doğrulama kaybı
  yükselme eğilimi göstermiyor (EffB0 son 5 ort. 0.130; en iyi 0.117).
- Sorun doğrulama Dice'ının gürültüsü: epoch 7'den sonra EffB0 0.71–0.82 (std 0.029, ardışık epoch farkı medyan 0.027),
  ResNet-50 0.59–0.79 (std 0.053, tek epoch'ta 0.20'ye varan düşüş; düşüşler doğrulama kaybı sıçramalarıyla eş zamanlı).
  EffB0'nin "en iyi" epoch'u (0.816) plato ortalamasının (0.775) ~1.4 std üstünde, yani şanslı bir tepe.
- Neden: LR hiç azalmadı. Kosinüs T_max=80 olduğu için durduklarında LR başlangıcın %84'ü (EffB0) / %65'i (ResNet-50)
  idi; yüksek sabit LR'de ağırlıklar epoch'tan epoch'a salınıyor. Sabır 15 bu gürültüde dolup eğitimi kesti.

**Değişiklik (kullanıcının varsayılan önerisi; teşhis bunu destekliyor):**
- İlk **40 epoch erken durdurma yok**, sonra **sabır 30** (v1: sabır 15, alt sınır yok).
- Kosinüs: `T_max = toplam epoch` (= `train_budget.yaml`, 80), `eta_min = 0`. Eğitim artık en az 40 epoch, pratikte
  büyük olasılıkla 80'e yakın koşacağı için LR gerçekten sıfıra iniyor. Durma ancak en iyi epoch ≤ 50 ise mümkün.
- Seçim ölçütü değişmedi: en iyi doğrulama Dice'ı (tümörlü kesitler).
- Dosyalar: `configs/protocol.yaml` (`early_stopping_patience: 30`, `early_stopping_min_epochs: 40`,
  `protocol_version: v2`), `CLAUDE.md`, `unet_yusuf_olcay_dirik/train_unet.py` (`should_stop`), `train_info.json`'a
  protokol sürümü ve son LR yazılıyor. `run_overnight.py`'ye `--no-benchmark` eklendi.
- **YOLO'ya dokunulmadı.** Sınırlılık olarak raporda kalıyor: YOLO en iyi checkpoint'i ultralytics fitness'ına
  (ağırlıklı mAP) göre, U-Net doğrulama Dice'ına göre seçiyor; YOLO patience 20, U-Net v2 kuralı farklı.
- Doğrulama: `should_stop` 6 senaryoda kontrol edildi; CPU'da 2 epoch'luk küçük eğitim sorunsuz (final_lr=0).
- Yürütme: ilk başlatma 10:03:14'te düştü — benim `train_budget.yaml` notuma eklediğim "U-Net:" ifadesi YAML'ı
  bozmuştu (CPU denemesi `--epochs` verdiği için yakalanmadı). Not düzeltildi (`make_budget.py` dahil),
  `yaml.safe_load` ile doğrulandı, 10:03:48'de yeniden başlatıldı.

## U-Net v2 sonuçları — 2026-12-02 11:40

**Eğitim:**
- `unet_effb0`: 10:03:48–10:37:28, 61/80 epoch'ta erken durdu (en iyi epoch 31, doğr. Dice 0.8124), 31.4 s/epoch.
  Son LR başlangıcın %13'ü.
- `unet_resnet50`: 10:37:29'da başladı; **11:10:38'de 50. epoch'tan sonra dışarıdan sonlandırıldı** (çıkış kodu −1).
  Neden: aynı makinedeki CARLA projesinin Claude oturumu kullanıcının bir cevabını yanlış yorumlayıp süreci kapattı ve
  GPU'da `run_noise.py` başlattı (o oturum bunu teyit etti, bir daha süreçlerimize dokunmayacağını bildirdi).
  `last.pth` CPU'da kontrol edildi (epoch 50, sonlu olmayan tensör yok), GPU boşalınca 11:19:33'te `--resume` ile
  51. epoch'tan sürdürüldü; 73/80 epoch'ta erken durdu (en iyi 43, doğr. Dice 0.8003), toplam 47.1 dk. Son LR %2.
  Sınırlılık: resume model/optimizer/takvim/ölçekleyici/CPU-NumPy RNG'yi yükler, DataLoader karıştırma sırasını ve
  CUDA RNG'yi yüklemez. GPU eğitimi zaten deterministik değil (aynı ayarlı v1/v2'nin 1. epoch'u bile farklı).
- Öngörümün aksine LR sıfıra inmedi: iki model de en iyi epoch'tan 30 epoch sonra durdu (min. 40 kuralı EffB0'de
  devreye girmedi çünkü en iyi epoch 31'di).

**Test (tümörlü kesit Dice, v1 → v2):** EffB0 0.7594 → **0.7937**, ResNet-50 0.7567 → **0.7777**. Boş tahminli
tümörlü kesit 21 → 12 ve 23 → 19. EffB0'de tümörsüz kesit FP 8 → 25 (oran 0.057). ResNet-50'nin v1'de 0.19 aldığı
TCGA_DU_7306 hastası 0.73'e çıktı; hasta 3B Dice 0.830 → 0.854. Tam tablo `results/unet_v1_vs_v2.md`,
figür `results/figures/unet_v1_vs_v2.png`. Tek seed; fark kesin iyileşme değil, erken kesmenin sonucu
etkileyebildiğinin göstergesi olarak raporlandı.

**İstatistik:** YOLO11s vs EffB0 hasta 3B p = 0.89 (Holm 1.00), kesit p = 0.072 (Holm 0.29). v1'de anlamlı çıkan
ResNet-50 vs EffB0 kesit farkı (Holm 0.0002) v2'de yok (p = 0.77).

**Benchmark (boş GPU, ısınma turundan sonra, 11:35–11:37):** EffB0 9.08 ± 1.30 ms, ResNet-50 7.40 ± 1.45 ms
(log: `logs/unet_*_benchmark.log`). YOLO değerleri sabah ölçümü (9.24–12.69 ms, std ≈ 3 ms). Ölçümler arka planda
kullanıcı uygulamaları açıkken alındı; sunumdan önce tümünün tek oturumda temiz koşulda yeniden ölçülmesi önerilir.

**Üretilenler:** `summarize_results.py` (results_table, training_status, extended table, training_curves,
unet_v1_vs_v2.md/png; tutarlılık kontrolü 45/45 geçti) ve `make_figures.py` (stats, boyut tablosu, figürler,
error_analysis.md — v1'e özgü elle yazılmış cümleler artık veriden hesaplanıyor). `reports/ilerleme_raporu.md`
(§3, §5, §6, yeni §6.1 v1↔v2, §7, §8, §9, §10), `reports/sunum_taslagi.md` (slayt 5–12) ve README sonuç tablosu
güncellendi.

**Depo:** GitHub uzak deposu eklendi (`origin` = `yolcayd/beyin-tumoru-bolutleme`), dal `master` → `main`.
Kullanıcı isteğiyle CLAUDE.md kuralı "commit'ten sonra `git push origin main`" olarak değişti.

**Sonraki adım:** literatür doğrulaması, temiz koşulda hız ölçümü, ek seed'ler, YOLO eşik ayarı (doğrulamada).

## 2026-12-02 17:20 — Faz 6: ortak bildiri taslağı, tek oturum hız ölçümü, literatür doğrulaması

**Bildiri:** Hocanın IEEE kalıbıyla (`Bildiri-Yazim-Kalibi 07.10.2026.docx`, repoya eklenmedi) ortak bildiri
taslağı `reports/bildiri/bildiri_taslagi.docx` (+ `.pdf`). Kalıbın stilleri, sütunları ve numaralandırması korundu;
5 çizelge, 3 şekil, 3 denklem, 20 kaynak (IEEE). Tüm sayılar `results/` dosyalarından; hata analizi cümleleri
per_slice CSV'lerinden tek tek doğrulandı. Açık kalan: yazarların e-posta/ORCID alanı.

**Hız (yeniden ölçüm):** 17:00'de GPU boşken (işlemci yükü ≈ %10) beş model tek oturumda `common/benchmark.py`
ile ölçüldü ve ölçüm tekrarlandı (fark < 0.25 ms, sıralama aynı). Yeni `results/efficiency.csv`:
YOLOv8s 6.98, YOLO11s 8.48, YOLO26s 9.79, U-Net+EffB0 8.40, U-Net+ResNet-50 6.74 ms (std 1.1–1.5).
Eski iki oturumlu ölçüm `results/efficiency_eski_iki_oturum.csv`. `summarize_results.py` ve `make_figures.py`
yeniden çalıştırıldı (yalnızca hız sütunları ve tarih satırları değişti); `speed_accuracy.png` eksen/etiket
konumları yeni aralığa göre düzeltildi. README, ilerleme raporu ve sunum taslağındaki hız değerleri güncellendi.

**Literatür:** Künyeler yayıncı sayfaları/Crossref ile doğrulandı: Buda vd. 2019 (22×5 hasta ÇD, olgu başına
Dice 0.82), Tamil Priya & Jagadeesan 2026 (Front. Neurol., hasta bazlı ÇD, U-Net 0.709; sızıntı vurgusu),
Chen vd. 2024 (Technol. Health Care, U-Net++/EfficientNet, Dice 0.918), Asiri vd. 2023 (Life, DSC 0.95),
Elsharkawy 2026 (YOLOv8 tabanlı LGG bölütleme). Chen ve Elsharkawy tam metinlerine erişilemedi (ayrım yöntemi
doğrulanamadı); "Yadav 2024" ve "Hang 2026" eşleşen yayın bulunamadığı için çıkarıldı.

**Sonraki adım:** e-posta/ORCID; ek seed'ler; YOLO güven eşiğinin doğrulama kümesinde ayarlanması (ekip kararı).

## 2026-12-29 — Faz 6: bildiri literatür karşılaştırması ve sonuç bölümü

**Literatür (5 yeni kaynak, künye ve sayılar yayıncı sayfası/PDF'ten doğrulandı):** Naser & Deen 2020
(Comput. Biol. Med., 110 LGG hastası, U-Net Dice 0.84), Alkahtani & Dardouri 2026 (Int. J. Biomed. Imaging,
aynı Kaggle verisi, ResNet-50 U-Net Dice 0.966; ayrımın hasta bazlı olduğu belirtilmemiş), Mostafa vd. 2026
(PLoS ONE, hasta bazlı 79/19/12, GA-U-Net + graph cut, tümörlü kesit Dice 0.913), Gündoğdu & Akın 2025 (NWSA,
Roboflow 834 görüntü, YOLOv8s-seg/YOLOv11s-seg maske mAP50 0.980/0.986), Xiong vd. 2025 (Sensors, YOLO-BT,
Figshare 3064 görüntü, Dice 0.926; aynı veride U-Net 0.823).

**Bildiri:** Tartışma dört alt bölüme ayrıldı (bulguların yorumu, iki yaklaşımın güçlü/zayıf yönleri,
literatürle karşılaştırma, sınırlılıklar); 10 çalışmayı karşılaştıran Çizelge VI eklendi; Sonuç bölümü YOLO-seg
ve U-Net bulgularını ayrı ayrı bağlayacak şekilde yeniden yazıldı; Öz/Abstract ve katkılar listesine literatür
karşılaştırması cümlesi eklendi. Kaynak sayısı 25, sayfa sayısı 7. Bizim sonuçlarımızda değişiklik yok.

**Sonraki adım:** sunum ve soru-cevap dosyaları (repo dışı), teslim.
