# U-Net tarafı — Yusuf Olcay Dirik

**Sorumlu:** Yusuf Olcay Dirik
**Ana model:** U-Net + EfficientNet-B0 (`unet_effb0`) · **Karşılaştırma:** U-Net + ResNet-50 (`unet_resnet50`)
(her iki kodlayıcı ImageNet ön eğitimli, `segmentation-models-pytorch`)

## Görevler
1. `dataset.py` — `data/index.csv` + `splits/split.csv`'den okuyan PyTorch Dataset (ortak `common/transforms.py`).
2. `train_unet.py` — Dice + BCE, AdamW (lr=3e-4, wd=1e-4), kosinüs azalma, AMP; en iyi doğrulama Dice'ı `best.pth`.
3. `predict_unet.py` — sigmoid > 0.5 ile test kesitleri için `predictions/<model_id>/<slice_id>.png` (0/255).

Değerlendirme bu klasörde yapılmaz; yalnızca `common/evaluate.py` kullanılır.
