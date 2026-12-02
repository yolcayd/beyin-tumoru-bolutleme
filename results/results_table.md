# Sonuç tablosu (test kümesi, tümörlü kesitler, kesit başına ortalama ± std)

| Model | Dice | IoU | Precision | Recall | HD95 (px) | ms/görüntü | Parametre (M) |
|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.7676 ± 0.2770 | 0.6817 ± 0.2666 | 0.7637 ± 0.2831 | 0.7957 ± 0.2937 | 8.85 ± 6.69 | 9.24 | 11.79 |
| YOLO11s-seg | 0.7445 ± 0.3160 | 0.6676 ± 0.3007 | 0.7305 ± 0.3164 | 0.7777 ± 0.3317 | 8.88 ± 8.18 | 11.46 | 10.08 |
| YOLO26s-seg | 0.7853 ± 0.2561 | 0.6987 ± 0.2527 | 0.7740 ± 0.2629 | 0.8212 ± 0.2696 | 8.44 ± 8.11 | 12.69 | 11.43 |
| U-Net+EfficientNet-B0 | 0.7937 ± 0.2243 | 0.6997 ± 0.2297 | 0.8389 ± 0.2307 | 0.7902 ± 0.2489 | 9.79 ± 6.74 | 9.08 | 6.25 |
| U-Net+ResNet-50 | 0.7777 ± 0.2654 | 0.6920 ± 0.2620 | 0.8319 ± 0.2695 | 0.7614 ± 0.2795 | 8.75 ± 7.78 | 7.40 | 32.52 |

Üretim: 2026-12-02 11:37:08. HD95 yalnızca GT ve tahminin ikisi de boş olmadığı kesitlerde hesaplanır.
Hız: batch=1, 256×256, FP32, cuda (NVIDIA GeForce RTX 4050 Laptop GPU), 20 ısınma, tüm test kesitleri.
