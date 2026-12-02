# U-Net v1 ↔ v2 karşılaştırması (protokol değişikliği)

- **v1 (gece, 01:46–02:31):** erken durdurma sabrı 15, alt sınır yok; kosinüs T_max = 80.
- **v2 (2026-12-02 sabah):** ilk 40 epoch erken durdurma yok, sonra sabır 30; kosinüs T_max = 80, eta_min = 0.
- Diğer her şey aynı (veri, ayrım, artırma, kayıp, optimizer, lr, batch, seed 42, seçim ölçütü). v2 kuralı v1'in doğrulama eğrilerine bakılarak seçildi; test sonuçları bu seçimde kullanılmadı.

| Ölçüt | U-Net+EffB0 v1 | U-Net+EffB0 v2 | U-Net+R50 v1 | U-Net+R50 v2 |
|---|---|---|---|---|
| Tamamlanan epoch / bütçe | 22 / 80 | 61 / 80 | 33 / 80 | 73 / 80 |
| En iyi epoch | 7 | 31 | 18 | 43 |
| Durduğunda lr / başlangıç | 84% | 15% | 65% | 2% |
| En iyi doğrulama Dice (tümörlü) | 0.8162 | 0.8124 | 0.7920 | 0.8003 |
| Doğr. Dice son 10 epoch ort. ± std | 0.7694 ± 0.0311 | 0.7876 ± 0.0104 | 0.7164 ± 0.0583 | 0.7718 ± 0.0078 |
| Test Dice (tümörlü) | 0.7594 ± 0.2746 | 0.7937 ± 0.2243 | 0.7567 ± 0.3023 | 0.7777 ± 0.2654 |
| Test IoU (tümörlü) | 0.6695 | 0.6997 | 0.6789 | 0.6920 |
| Test Precision / Recall | 0.7759 / 0.7859 | 0.8389 / 0.7902 | 0.7916 / 0.7759 | 0.8319 / 0.7614 |
| Test HD95 (px) | 9.25 | 9.79 | 9.10 | 8.75 |
| Boş tahminli tümörlü kesit (/240) | 21 | 12 | 23 | 19 |
| Boş kesitte FP oranı | 0.0181 | 0.0567 | 0.0204 | 0.0113 |
| Hasta 3B Dice (ort. / medyan) | 0.8514 / 0.8622 | 0.8558 / 0.8559 | 0.8301 / 0.8702 | 0.8539 / 0.8562 |
| Eğitim süresi (dk) | 10.0 | 32.2 | 19.5 | 47.1 |

Test Dice farkı (v2 − v1): U-Net+EffB0 +0.0343, U-Net+R50 +0.0210 (tek seed; küçük farklar seed gürültüsü içinde kalabilir).

Üretim: 2026-12-02 11:37 (`scripts/summarize_results.py`).
