# Gece eğitimi durumu

Üretim: 2026-12-02 11:37 (`scripts/summarize_results.py`). Kaynak: `logs/overnight_status.md`, `logs/<model>_<adım>.log`, `runs/<model>/train_info.json`.

| Model | Durum | Epoch (tamamlanan / bütçe) | Erken durdu | En iyi epoch | En iyi doğrulama skoru | Eğitim süresi | s/epoch | Test tahmini | Hata |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | tamam (DONE) | 53 / 100 | evet | 33 | maske mAP50-95 0.4926 / mAP50 0.7810 | 13 dk 1 sn | 14.8 | 681/681 | yok |
| YOLO11s-seg | tamam (DONE) | 70 / 100 | evet | 50 | maske mAP50-95 0.4953 / mAP50 0.7844 | 17 dk 52 sn | 15.3 | 681/681 | yok |
| YOLO26s-seg | tamam (DONE) | 55 / 100 | evet | 35 | maske mAP50-95 0.5124 / mAP50 0.7972 | 22 dk 10 sn | 24.2 | 681/681 | yok |
| U-Net+EfficientNet-B0 | tamam (DONE) | 61 / 80 | evet | 31 | Dice (tümörlü kesitler) 0.8124 | 32 dk 13 sn | 31.4 | 681/681 | yok |
| U-Net+ResNet-50 | tamam (DONE) | 73 / 80 | evet | 43 | Dice (tümörlü kesitler) 0.8003 | 47 dk 7 sn | 38.1 | 681/681 | yok |

Notlar:
- YOLO'nun `best.pt` seçimi ultralytics fitness'ı (0.1·mAP50 + 0.9·mAP50-95, kutu+maske) ile, U-Net'inki doğrulama Dice'ı (tümörlü kesitler, kesit başına ortalama) ile yapılır; iki sütun doğrudan karşılaştırılamaz.
- Erken durdurma: YOLO patience 20; U-Net (protokol v2) ilk 40 epoch yok, sonra sabır 30. Bütçe üst sınırına (YOLO 100, U-Net 80) ulaşan model: yok.
- U-Net v1 (sabır 15) sonuçları `results/v1_gece/` altında; karşılaştırma `results/unet_v1_vs_v2.md`.

| Model | Başlangıç lr | Son epoch lr | Son epoch lr / başlangıç | Doğrulama Dice ilk 10 epoch std |
|---|---|---|---|---|
| U-Net+EfficientNet-B0 | 3.00e-04 | 4.39e-05 | 14.6% | 0.034 |
| U-Net+ResNet-50 | 3.00e-04 | 7.34e-06 | 2.4% | 0.041 |

## Tutarlılık kontrolü

`metrics_summary.csv` değerleri `per_slice/` ve `per_patient/` dosyalarından yeniden hesaplandı; `results_table.md` ve `efficiency.csv` ile karşılaştırıldı.

| Model | Kontrol | Sonuç |
|---|---|---|
| YOLOv8s-seg | 9 kontrol | 9/9 geçti |
| YOLO11s-seg | 9 kontrol | 9/9 geçti |
| YOLO26s-seg | 9 kontrol | 9/9 geçti |
| U-Net+EfficientNet-B0 | 9 kontrol | 9/9 geçti |
| U-Net+ResNet-50 | 9 kontrol | 9/9 geçti |
