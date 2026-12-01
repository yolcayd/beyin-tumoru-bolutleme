# Sonuç tablosu (test kümesi, tümörlü kesitler, kesit başına ortalama ± std)

| Model | Dice | IoU | Precision | Recall | HD95 (px) | ms/görüntü | Parametre (M) |
|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.7676 ± 0.2770 | 0.6817 ± 0.2666 | 0.7637 ± 0.2831 | 0.7957 ± 0.2937 | 8.85 ± 6.69 | 7.37 | 11.79 |
| YOLO11s-seg | 0.7445 ± 0.3160 | 0.6676 ± 0.3007 | 0.7305 ± 0.3164 | 0.7777 ± 0.3317 | 8.88 ± 8.18 | 8.42 | 10.08 |
| YOLO26s-seg | 0.7853 ± 0.2561 | 0.6987 ± 0.2527 | 0.7740 ± 0.2629 | 0.8212 ± 0.2696 | 8.44 ± 8.11 | 9.32 | 11.43 |
| U-Net+EfficientNet-B0 | 0.7594 ± 0.2746 | 0.6695 ± 0.2641 | 0.7759 ± 0.2757 | 0.7859 ± 0.2917 | 9.25 ± 5.51 | 8.56 | 6.25 |
| U-Net+ResNet-50 | 0.7567 ± 0.3023 | 0.6789 ± 0.2938 | 0.7916 ± 0.2895 | 0.7759 ± 0.3179 | 9.10 ± 7.94 | 7.59 | 32.52 |

Üretim: 2026-12-02 02:54:18. HD95 yalnızca GT ve tahminin ikisi de boş olmadığı kesitlerde hesaplanır.
Hız: batch=1, 256×256, FP32, cuda (NVIDIA GeForce RTX 4050 Laptop GPU), 20 ısınma, tüm test kesitleri.
