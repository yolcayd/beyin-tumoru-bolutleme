# v1_gece — ilk gece çalıştırmasının arşivi (2026-12-02 01:28–03:07)

Bu klasör, protokol değişikliğinden (U-Net erken durdurma / kosinüs takvimi, bkz. PROGRESS.md
"PROTOKOL DEĞİŞİKLİĞİ") ÖNCEKİ sonuçların değiştirilmemiş kopyasıdır.

- `efficiency.csv`: hız ölçümleri her modelin eğitiminden hemen sonra (GPU sıcakken) alınmıştı.
- U-Net sonuçları (`unet_effb0`, `unet_resnet50`) erken durmuş v1 eğitimlerine aittir
  (EffB0 en iyi epoch 7 / durdu 22; ResNet-50 en iyi epoch 18 / durdu 33).
- YOLO sonuçları v2 ile aynı eğitimlerdir (YOLO yeniden eğitilmedi).
- `ilerleme_raporu.md`, `sunum_taslagi.md`: o anki rapor ve sunum taslağının kopyası.
- v1 ağırlıkları ve tahminleri (git dışı): `runs/<model>_v1/`, `predictions/<model>_v1/`.
