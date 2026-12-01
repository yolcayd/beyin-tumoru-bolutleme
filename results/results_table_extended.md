# Genişletilmiş sonuç tablosu (test kümesi: 17 hasta, 681 kesit, 240 tümörlü)

| Model | Dice (tümörlü) | IoU (tümörlü) | Precision | Recall | HD95 (px) | Boş tahminli tümörlü kesit (/240) | Dice (tüm kesitler) | Boş kesitte FP oranı | Hasta 3B Dice | Hasta 3B Dice (medyan) | ms/görüntü | Parametre (M) | GFLOPs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.7676 ± 0.2770 | 0.6817 ± 0.2666 | 0.7637 ± 0.2831 | 0.7957 ± 0.2937 | 8.85 ± 6.69 | 24 | 0.9063 ± 0.2214 | 0.0181 | 0.8436 ± 0.0693 | 0.8659 | **7.37 ± 1.95** | 11.79 | 6.43 |
| YOLO11s-seg | 0.7445 ± 0.3160 | 0.6676 ± 0.3007 | 0.7305 ± 0.3164 | 0.7777 ± 0.3317 | 8.88 ± 8.18 | 33 | 0.9026 ± 0.2366 | **0.0113** | **0.8585 ± 0.0579** | **0.8751** | 8.42 ± 1.52 | 10.08 | **5.29** |
| YOLO26s-seg | **0.7853 ± 0.2561** | **0.6987 ± 0.2527** | 0.7740 ± 0.2629 | **0.8212 ± 0.2696** | **8.44 ± 8.11** | **19** | **0.9111 ± 0.2113** | 0.0204 | 0.8574 ± 0.0425 | 0.8518 | 9.32 ± 1.09 | 11.43 | 5.94 |
| U-Net+EfficientNet-B0 | 0.7594 ± 0.2746 | 0.6695 ± 0.2641 | 0.7759 ± 0.2757 | 0.7859 ± 0.2917 | 9.25 ± 5.51 | 21 | 0.9035 ± 0.2222 | 0.0181 | 0.8514 ± 0.0444 | 0.8622 | 8.56 ± 1.48 | **6.25** | 6.02 |
| U-Net+ResNet-50 | 0.7567 ± 0.3023 | 0.6789 ± 0.2938 | **0.7916 ± 0.2895** | 0.7759 ± 0.3179 | 9.10 ± 7.94 | 23 | 0.9010 ± 0.2376 | 0.0204 | 0.8301 ± 0.1738 | 0.8702 | 7.59 ± 1.73 | 32.52 | 21.41 |

- Kalın: sütundaki en iyi değer (Dice/IoU/Precision/Recall yüksek, HD95/FP/süre/parametre düşük iyi).
- Tümörlü kesit sütunları: GT'de tümör olan 240 test kesitinde kesit başına ortalama ± std. HD95 yalnızca GT ve tahminin ikisi de boş olmadığında hesaplanır (n = 240 − boş tahminli kesit).
- Tüm kesitler: GT ve tahmin ikisi de boşsa Dice = 1. Boş kesitte FP oranı: 441 tümörsüz kesitten tahmini boş olmayanların oranı.
- Hasta 3B Dice: hastanın tüm kesitleri yığılarak hesaplanan Dice; 17 hasta üzerinden ortalama ± std.
- Hız: batch=1, 256×256, FP32, NVIDIA GeForce RTX 4050 Laptop GPU, 20 ısınma, 681 test kesiti; bellekteki uint8 görüntü → CPU'da ikili maske (ön/son işleme dahil). GFLOPs 256×256 girdi için (2×MAC).
- Tek seed (42) ve tek eğitim; farklar istatistiksel olarak sınanmalıdır (bkz. `results/stats.csv`).

Üretim: 2026-12-02 02:56 (`scripts/summarize_results.py`).
