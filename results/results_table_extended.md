# Genişletilmiş sonuç tablosu (test kümesi: 17 hasta, 681 kesit, 240 tümörlü)

| Model | Dice (tümörlü) | IoU (tümörlü) | Precision | Recall | HD95 (px) | Boş tahminli tümörlü kesit (/240) | Dice (tüm kesitler) | Boş kesitte FP oranı | Hasta 3B Dice | Hasta 3B Dice (medyan) | ms/görüntü | Parametre (M) | GFLOPs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.7676 ± 0.2770 | 0.6817 ± 0.2666 | 0.7637 ± 0.2831 | 0.7957 ± 0.2937 | 8.85 ± 6.69 | 24 | 0.9063 ± 0.2214 | 0.0181 | 0.8436 ± 0.0693 | 0.8659 | 9.24 ± 2.88 | 11.79 | 6.43 |
| YOLO11s-seg | 0.7445 ± 0.3160 | 0.6676 ± 0.3007 | 0.7305 ± 0.3164 | 0.7777 ± 0.3317 | 8.88 ± 8.18 | 33 | 0.9026 ± 0.2366 | **0.0113** | **0.8585 ± 0.0579** | **0.8751** | 11.46 ± 3.06 | 10.08 | **5.29** |
| YOLO26s-seg | 0.7853 ± 0.2561 | 0.6987 ± 0.2527 | 0.7740 ± 0.2629 | **0.8212 ± 0.2696** | **8.44 ± 8.11** | 19 | 0.9111 ± 0.2113 | 0.0204 | 0.8574 ± 0.0425 | 0.8518 | 12.69 ± 3.23 | 11.43 | 5.94 |
| U-Net+EfficientNet-B0 | **0.7937 ± 0.2243** | **0.6997 ± 0.2297** | **0.8389 ± 0.2307** | 0.7902 ± 0.2489 | 9.79 ± 6.74 | **12** | 0.8906 ± 0.2398 | 0.0567 | 0.8558 ± 0.0437 | 0.8559 | 9.08 ± 1.30 | **6.25** | 6.02 |
| U-Net+ResNet-50 | 0.7777 ± 0.2654 | 0.6920 ± 0.2620 | 0.8319 ± 0.2695 | 0.7614 ± 0.2795 | 8.75 ± 7.78 | 19 | **0.9143 ± 0.2054** | **0.0113** | 0.8539 ± 0.0575 | 0.8562 | **7.40 ± 1.45** | 32.52 | 21.41 |

- Kalın: sütundaki en iyi değer (Dice/IoU/Precision/Recall yüksek, HD95/FP/süre/parametre düşük iyi).
- Tümörlü kesit sütunları: GT'de tümör olan 240 test kesitinde kesit başına ortalama ± std. HD95 yalnızca GT ve tahminin ikisi de boş olmadığında hesaplanır (n = 240 − boş tahminli kesit).
- Tüm kesitler: GT ve tahmin ikisi de boşsa Dice = 1. Boş kesitte FP oranı: 441 tümörsüz kesitten tahmini boş olmayanların oranı.
- Hasta 3B Dice: hastanın tüm kesitleri yığılarak hesaplanan Dice; 17 hasta üzerinden ortalama ± std.
- Hız: batch=1, 256×256, FP32, NVIDIA GeForce RTX 4050 Laptop GPU, 20 ısınma, 681 test kesiti; bellekteki uint8 görüntü → CPU'da ikili maske (ön/son işleme dahil). GFLOPs 256×256 girdi için (2×MAC).
- Tek seed (42) ve tek eğitim; farklar istatistiksel olarak sınanmalıdır (bkz. `results/stats.csv`).

Üretim: 2026-12-02 11:37 (`scripts/summarize_results.py`).
