# YOLO tarafı — Nevin Çavuşoğlu

**Sorumlu:** Nevin Çavuşoğlu
**Ana model:** YOLO11s-seg (`yolo11s_seg`) · **Karşılaştırma:** YOLOv8s-seg (`yolov8s_seg`), YOLO26s-seg (`yolo26s_seg`)

## Görevler
1. `convert_masks_to_yolo.py` — ikili maskeleri YOLO poligon etiketlerine çevirir (`data/yolo/`), dönüşüm
   doğruluğunu (poligon → maske Dice) `results/yolo_label_fidelity.csv`'ye yazar.
2. `train_yolo.py` — COCO ön eğitimli ağırlıklarla ince ayar (ortak protokoldeki artırma parametreleri birebir).
3. `predict_yolo.py` — test kesitleri için `predictions/<model_id>/<slice_id>.png` (0/255) üretir.

Değerlendirme bu klasörde yapılmaz; yalnızca `common/evaluate.py` kullanılır.
