# Beyin Tümörü Bölütleme — Proje Kuralları (Claude Code bu dosyayı her oturumda okur)

Medikal Görüntüleme ve Görüntü İşleme dersi projesi. Sonunda ortak bir bildiri yazılacak.
Bu nedenle **iki yaklaşım birebir aynı veri, aynı ayrım, aynı ön işleme ve aynı değerlendirme kodu** ile çalışmak ZORUNDADIR.

## Ekip ve modeller

| Üye | Klasör | Ana model | Karşılaştırma |
|---|---|---|---|
| Nevin Çavuşoğlu | `yolo_nevin_cavusoglu/` | YOLO11s-seg | YOLOv8s-seg, YOLO26s-seg |
| Yusuf Olcay Dirik | `unet_yusuf_olcay_dirik/` | U-Net + EfficientNet-B0 (ImageNet) | U-Net + ResNet-50 (ImageNet) |

Ortak işler (`common/`, `scripts/`): veri hazırlığı, hasta bazlı ayrım, metrikler, değerlendirme, görsel karşılaştırma.
Hız ve parametre ölçümü her model için aynı `common/benchmark.py` ile yapılır.

Model kimlikleri (dosya/klasör adlarında hep bunlar kullanılır):
`yolo11s_seg`, `yolov8s_seg`, `yolo26s_seg`, `unet_effb0`, `unet_resnet50`

## Klasör yapısı

```
beyin-tumoru-bolutleme/
├── CLAUDE.md, README.md, PROGRESS.md, requirements.txt, .gitignore
├── configs/            protocol.yaml (sabit deney protokolü), hardware.yaml, train_budget.yaml
├── data/               (git'e girmez) raw/ = Kaggle verisi, yolo/ = YOLO formatı
├── splits/split.csv    TEK ayrım kaynağı (patient_id, split)
├── common/             data.py, transforms.py, metrics.py, evaluate.py, benchmark.py, viz.py, utils.py
├── yolo_nevin_cavusoglu/      convert_masks_to_yolo.py, train_yolo.py, predict_yolo.py, README.md
├── unet_yusuf_olcay_dirik/    dataset.py, train_unet.py, predict_unet.py, README.md
├── scripts/            download_data.py, make_split.py, eda.py, smoke_test.py, run_overnight.py
├── tests/              metrik ve dönüşüm birim testleri
├── runs/               (git'e girmez) ağırlıklar, eğitim logları
├── predictions/        (git'e girmez) predictions/<model_id>/<slice_id>.png
├── results/            metrik CSV'leri, tablolar, figürler (git'e girer)
├── logs/               (git'e girmez)
└── reports/            ilerleme raporu, sunum taslağı
```

## Sabit deney protokolü (değiştirmeden önce kullanıcıya sor)

- **Veri:** Kaggle `mateuszbuda/lgg-mri-segmentation`, `kaggle_3m` klasörü. 110 hasta, 3929 kesit, 256×256, 3 kanal
  (pre-contrast, FLAIR, post-contrast) `.tif` + `_mask.tif`. Arşivde iç içe çift kopya varsa yalnızca birini kullan.
- **Ayrım:** hasta bazında %70 / %15 / %15, `seed=42`. Hastalar tümörlü kesit oranına göre katmanlanır
  (oran üçlüklerine göre). Ayrım yalnızca `splits/split.csv` dosyasından okunur; hiçbir kod kendi ayrımını yapmaz.
- **Girdi:** 256×256, 3 kanal, orijinal çözünürlük (yeniden boyutlandırma yok).
- **Veri artırma (yalnızca eğitimde, iki model için aynı):** yatay çevirme p=0.5, döndürme ±15°. Başka artırma yok.
  YOLO'da karşılığı: `fliplr=0.5, flipud=0.0, degrees=15, mosaic=0.0, mixup=0.0, copy_paste=0.0,
  hsv_h=0, hsv_s=0, hsv_v=0, translate=0.0, scale=0.0, shear=0, perspective=0`.
- **Normalizasyon:** U-Net'te ImageNet ortalama/std; YOLO kendi içinde /255 yapar. Bu fark raporda belirtilir.
- **Eğitim:** `seed=42`. U-Net: Dice + BCE kaybı, AdamW lr=3e-4, weight_decay=1e-4, cosine azalma, batch 16,
  en iyi **doğrulama Dice** checkpoint'i saklanır; erken durdurma ilk 40 epoch yok, sonra sabır 30; kosinüs
  T_max = toplam epoch (protokol v2, 2026-12-02; v1'de sabır 15 idi, bkz. PROGRESS.md "PROTOKOL DEĞİŞİKLİĞİ"). YOLO: önceden eğitilmiş COCO ağırlıkları
  (`yolo11s-seg.pt`, `yolov8s-seg.pt`, `yolo26s-seg.pt`), `imgsz=256`, batch 16, `patience=20`, `best.pt` kullanılır.
  Epoch sayıları `configs/train_budget.yaml` dosyasından gelir.
- **Tahmini ikili maskeye çevirme:** U-Net: sigmoid > 0.5. YOLO: `conf>=0.25`, `retina_masks=True`,
  tüm örnek maskelerinin birleşimi (OR) → 256×256 tek ikili maske. Tahmin yoksa boş maske.
- **Çıktı sözleşmesi:** her model test kesitleri için `predictions/<model_id>/<slice_id>.png` (0/255) yazar.
  Değerlendirme YALNIZCA `common/evaluate.py` ile yapılır; model klasörlerinde ayrı metrik kodu olmaz.

## Metrikler (`common/metrics.py` tek kaynak)

Dice (ana metrik), IoU, Precision, Recall, HD95 (piksel), çıkarım süresi (ms/görüntü), parametre sayısı (M).

Raporlama düzeyleri (hepsi `results/` altına yazılır):
1. **Tümörlü kesitler (ana tablo):** GT'de tümör olan test kesitlerinde kesit başına ortalama ± std.
2. **Tüm kesitler:** GT ve tahmin ikisi de boşsa Dice=IoU=1 sayılır; ayrıca boş kesitlerde yanlış pozitif oranı.
3. **Hasta bazlı 3B Dice:** hastanın kesitleri yığılarak.
- HD95 yalnızca GT ve tahmin ikisi de boş değilse hesaplanır; tahmini boş kalan tümörlü kesit sayısı ayrıca raporlanır.
- Hız: batch=1, 256×256, 20 ısınma adımı, tüm test kesitleri üzerinde ortalama; girdi tensörü → ikili maske
  (son işleme dahil), CUDA'da `torch.cuda.synchronize()`. Donanım bilgisi sonuç dosyasına yazılır.

## Çalışma kuralları

- Test kümesine eğitim, hiperparametre ayarı veya eşik seçimi sırasında **dokunma**.
- Uzun eğitimleri (birkaç dakikadan uzun) Claude Code içinden çalıştırma. Uzun işler `scripts/run_overnight.py`
  ile ayrı bir terminalde çalışır. Claude Code yalnızca kısa duman testleri çalıştırır.
- Windows/macOS/Linux uyumlu yaz: `pathlib`, `if __name__ == "__main__":`, Windows'ta DataLoader `num_workers`
  sorun çıkarırsa 0'a düş. Dosya yollarında Türkçe karakter ve boşluk kullanma.
- Veri, ağırlık (`*.pt`, `*.pth`), `runs/`, `predictions/`, `logs/`, `.venv/` git'e girmez.
- Kod, değişken ve dosya adları İngilizce; README, rapor ve açıklamalar Türkçe.
- Her fazın sonunda `PROGRESS.md` dosyasına tarih-saat, yapılanlar, sorunlar ve sonraki adımı yaz ve
  `git commit` at (mesaj: `Faz N: ...`). Commit'ten sonra `git push origin main`
  (GitHub: `yolcayd/beyin-tumoru-bolutleme`; kullanıcı 2026-12-02'de istedi). Force push yapma.
- Bir faz içinde bir şey başarısız olursa nedenini bul ve düzelt; düzeltemiyorsan PROGRESS.md'ye yaz ve devam
  edebileceğin işlere geç. Sessizce atlama, sahte/uydurma sonuç yazma.
