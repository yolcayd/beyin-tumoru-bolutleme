# Gece eğitimi durumu

Üretim: 2026-12-02 02:56 (`scripts/summarize_results.py`). Kaynak: `logs/overnight_status.md`, `logs/<model>_<adım>.log`, `runs/<model>/train_info.json`.

| Model | Durum | Epoch (tamamlanan / bütçe) | Erken durdu | En iyi epoch | En iyi doğrulama skoru | Eğitim süresi | s/epoch | Test tahmini | Hata |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | tamam (DONE) | 53 / 100 | evet | 33 | maske mAP50-95 0.4926 / mAP50 0.7810 | 13 dk 1 sn | 14.8 | 681/681 | yok |
| YOLO11s-seg | tamam (DONE) | 70 / 100 | evet | 50 | maske mAP50-95 0.4953 / mAP50 0.7844 | 17 dk 52 sn | 15.3 | 681/681 | yok |
| YOLO26s-seg | tamam (DONE) | 55 / 100 | evet | 35 | maske mAP50-95 0.5124 / mAP50 0.7972 | 22 dk 10 sn | 24.2 | 681/681 | yok |
| U-Net+EfficientNet-B0 | tamam (DONE) | 22 / 80 | evet | 7 | Dice (tümörlü kesitler) 0.8162 | 10 dk 0 sn | 27.0 | 681/681 | yok |
| U-Net+ResNet-50 | tamam (DONE) | 33 / 80 | evet | 18 | Dice (tümörlü kesitler) 0.7920 | 19 dk 32 sn | 34.9 | 681/681 | yok |

Notlar:
- YOLO'nun `best.pt` seçimi ultralytics fitness'ı (0.1·mAP50 + 0.9·mAP50-95, kutu+maske) ile, U-Net'inki doğrulama Dice'ı (tümörlü kesitler, kesit başına ortalama) ile yapılır; iki sütun doğrudan karşılaştırılamaz.
- Erken durdurma sabrı: YOLO 20, U-Net 15 epoch. Bütçe üst sınırına (YOLO 100, U-Net 80) hiçbir model ulaşmadı.
- U-Net'te kosinüs takvimi 80 epoch'a göre kurulduğundan erken durmada öğrenme oranı neredeyse hiç azalmamıştı (aşağıdaki tabloya bakınız).

| Model | Başlangıç lr | Son epoch lr | Doğrulama Dice ilk 10 epoch std |
|---|---|---|---|
| U-Net+EfficientNet-B0 | 3.00e-04 | 2.52e-04 | 0.063 |
| U-Net+ResNet-50 | 3.00e-04 | 1.96e-04 | 0.050 |

## Tutarlılık kontrolü

`metrics_summary.csv` değerleri `per_slice/` ve `per_patient/` dosyalarından yeniden hesaplandı; `results_table.md` ve `efficiency.csv` ile karşılaştırıldı.

| Model | Kontrol | Sonuç |
|---|---|---|
| YOLOv8s-seg | 9 kontrol | 9/9 geçti |
| YOLO11s-seg | 9 kontrol | 9/9 geçti |
| YOLO26s-seg | 9 kontrol | 9/9 geçti |
| U-Net+EfficientNet-B0 | 9 kontrol | 9/9 geçti |
| U-Net+ResNet-50 | 9 kontrol | 9/9 geçti |
