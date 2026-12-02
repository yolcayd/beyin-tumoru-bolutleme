# İlerleme Raporu — LGG MRI Görüntülerinde Beyin Tümörü Bölütleme: YOLO-seg ve U-Net Karşılaştırması

**Ders:** Medikal Görüntüleme ve Görüntü İşleme · **Ekip:** Nevin Çavuşoğlu (YOLO), Yusuf Olcay Dirik (U-Net)
**Tarih:** 2 Aralık 2026 · **Durum:** ilk tam deney turu tamamlandı (5 model, tek seed)

## 1. Amaç

Alt derece gliom (LGG) hastalarının FLAIR anormalliklerini 2B MR kesitlerinde bölütlemek ve iki farklı paradigmayı
**birebir aynı koşullarda** karşılaştırmak: örnek (instance) tabanlı tek aşamalı bölütleme ailesi **YOLO-seg** ile
piksel tabanlı kodlayıcı-kod çözücü **U-Net**. Karşılaştırma doğruluk (Dice, IoU, Precision, Recall, HD95) ve
verimlilik (parametre sayısı, çıkarım süresi) eksenlerinde yapılmaktadır. Sonuçlar ortak bir bildiriye
dönüştürülecektir.

## 2. Veri ve hasta bazlı ayrım

- **Veri seti:** Kaggle `mateuszbuda/lgg-mri-segmentation` (`kaggle_3m`; Buda vd., 2019). 110 hasta, 3929 kesit,
  256×256, 3 kanal (kontrast öncesi T1, FLAIR, kontrast sonrası T1) ve uzman maskesi. Arşivdeki iç içe ikinci kopya
  kullanılmadı. Doğrulama: tüm kesitlerin maskesi mevcut, boyut ve değer aralığı sapması yok.
- Tümörlü kesit: 1373 (%34.9). Ortalama tümör alanı 1931 px (kesit alanının ≈ %2.9'u).
- **Ayrım:** hasta bazında %70/%15/%15, `seed=42`; hastalar tümörlü kesit oranının üçlüklerine göre katmanlandı.
  Tek kaynak `splits/split.csv`; hiçbir kod kendi ayrımını yapmaz; hasta sızıntısı yoktur (kodda doğrulanıyor).

| Küme | Hasta | Kesit | Tümörlü kesit | Tümörlü oran | Ort. tümör alanı (px) |
|---|---|---|---|---|---|
| Eğitim | 77 | 2604 | 908 | 0.349 | 1967 |
| Doğrulama | 16 | 644 | 225 | 0.349 | 2085 |
| Test | 17 | 681 | 240 | 0.352 | 1653 |

Test kümesindeki tümörler eğitimdekilerden ortalama biraz daha küçüktür; bu, test skorlarının doğrulama
skorlarından düşük çıkmasının bir nedenidir.

## 3. Ortak protokol

- **Girdi:** 256×256, 3 kanal, yeniden boyutlandırma yok. **Artırma (yalnız eğitim, iki aile için aynı):** yatay
  çevirme p=0.5 ve ±15° döndürme; başka artırma yok (ultralytics'in albumentations varsayılan ekleri de kapatıldı).
- **Normalizasyon farkı:** U-Net ImageNet ortalama/std, YOLO kendi içinde /255. Döndürmede boşalan kenar U-Net'te 0,
  YOLO'da gri (114) ile doldurulur (ultralytics içinde değiştirilemiyor).
- **Eğitim:** `seed=42`, batch 16. Epoch bütçesi (YOLO ≤ 100, U-Net ≤ 80) ölçülen epoch sürelerinden 7 saatlik
  toplam bütçeye göre hesaplandı; tüm modeller erken durdurmayla bütçeden önce durdu.
- **İkili maske:** U-Net sigmoid > 0.5; YOLO `conf ≥ 0.25`, `retina_masks=True`, tüm örnek maskelerinin birleşimi.
- **Değerlendirme:** her model test kesitleri için PNG maske yazar; tüm metrikler yalnızca `common/evaluate.py` ile
  hesaplanır. Üç düzey: (1) tümörlü kesitler (ana tablo), (2) tüm kesitler (boş-boş = 1), (3) hasta bazlı 3B Dice.
  HD95 yalnızca GT ve tahmin ikisi de boş değilken hesaplanır. Hız: batch=1, 20 ısınma, 681 test kesiti, uint8 girdi
  → ikili maske (ön/son işleme dahil), FP32, RTX 4050 Laptop GPU, CUDA senkronizasyonlu.

## 4. Nevin Çavuşoğlu — YOLO tarafı

- **Etiket dönüşümü:** ikili maskelerin her bağlı bileşeni ayrı bir örnek olarak poligona çevrildi (`RETR_EXTERNAL`,
  `CHAIN_APPROX_NONE`), ortalama 1.14 örnek/kesit. 3'ten az noktalı 23 küçük kontur atılmadı, çevreleyen dikdörtgen
  olarak yazıldı ve loglandı.
- **Dönüşüm doğruluğu** (poligon → maske Dice, tümörlü kesitler): eğitim 0.99993, doğrulama 0.99996, test 0.99961
  (en düşük 0.958). Kayıp yalnızca maskelerdeki iç deliklerden kaynaklanır. Etiket dönüşümü sonuçları etkilemez.
- **Modeller:** YOLOv8s-seg, YOLO11s-seg (ana model), YOLO26s-seg; COCO ön eğitimli, `imgsz=256`, `patience=20`.
  Optimizasyon ultralytics'in standart tarifiyle (optimizer `auto`) yapıldı; `best.pt` ultralytics fitness'ına
  (maske/kutu mAP) göre seçilir.
- Eğitim: YOLOv8s 53 epoch (en iyi 33), YOLO11s 70 (en iyi 50), YOLO26s 55 (en iyi 35); doğrulama maske mAP50-95
  sırasıyla 0.493 / 0.495 / 0.512. İlk birkaç epoch'ta geçici kararsızlık görüldü, sonra toparlandı.

## 5. Yusuf Olcay Dirik — U-Net tarafı

- **Modeller:** U-Net + EfficientNet-B0 (ana model, 6.3 M parametre) ve U-Net + ResNet-50 (32.5 M), ImageNet ön
  eğitimli kodlayıcılar (`segmentation-models-pytorch`).
- **Eğitim:** Dice + BCE kaybı, AdamW (lr 3e-4, wd 1e-4), kosinüs azalma, AMP; en iyi doğrulama Dice'ı (tümörlü
  kesitler) checkpoint'i, erken durdurma sabrı 15.
- EffB0 22 epoch'ta durdu (en iyi epoch 7, doğrulama Dice 0.816); ResNet-50 33 epoch'ta durdu (en iyi 18, 0.792).
  Doğrulama Dice'ı epoch'tan epoch'a belirgin biçimde oynadı ve kosinüs takvimi 80 epoch'a kurulu olduğundan
  öğrenme oranı durma anında hâlâ başlangıcın ≈ %65–85'iydi. U-Net'ler muhtemelen tam yakınsamadı (bkz. §8).

## 6. Ön sonuçlar (test kümesi: 17 hasta, 681 kesit, 240 tümörlü)

| Model | Dice (tümörlü) | IoU | Precision | Recall | HD95 (px) | Hasta 3B Dice | ms/görüntü | Param. (M) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.768 ± 0.277 | 0.682 | 0.764 | 0.796 | 8.85 | 0.844 | **7.37** | 11.79 |
| YOLO11s-seg | 0.745 ± 0.316 | 0.668 | 0.731 | 0.778 | 8.88 | **0.859** | 8.42 | 10.08 |
| YOLO26s-seg | **0.785 ± 0.256** | **0.699** | 0.774 | **0.821** | **8.44** | 0.857 | 9.32 | 11.43 |
| U-Net+EfficientNet-B0 | 0.759 ± 0.275 | 0.669 | 0.776 | 0.786 | 9.25 | 0.851 | 8.56 | **6.25** |
| U-Net+ResNet-50 | 0.757 ± 0.302 | 0.679 | **0.792** | 0.776 | 9.10 | 0.830 | 7.59 | 32.52 |

Tüm kesitler düzeyinde Dice 0.901–0.911, tümörsüz kesitlerde yanlış pozitif oranı %1.1–2.0. Ayrıntılı tablo:
`results/results_table_extended.md`; istatistik: `results/stats.csv`; hata analizi: `results/error_analysis.md`.

Figürler (`results/figures/`): `training_curves.png`, `qualitative_grid.png`, `dice_boxplot.png`,
`dice_vs_tumor_size.png`, `speed_accuracy.png`, `yolo_versions.png`, `unet_encoders.png`, `error_examples.png`.

## 7. İlk bulgular

1. **Beş model birbirine çok yakın.** Tümörlü kesit Dice'ı 0.745–0.785, hasta 3B Dice'ı 0.830–0.859 aralığında.
   Ana modeller (YOLO11s-seg ve U-Net+EffB0) arasında hasta bazlı Wilcoxon testinde anlamlı fark yok (p = 0.28;
   Holm düzeltmeli 0.85). Kesit düzeyinde ham p = 0.049, düzeltme sonrası 0.15. Sürüm/kodlayıcı karşılaştırmalarında
   da hasta düzeyinde anlamlı fark yok.
2. **Tümör boyutu baskın etken.** Küçük tümörlerde (< 500 px) Dice 0.41–0.47, büyüklerde (≥ 2000 px) 0.89–0.91.
   Küçük tümörlü 45 kesitin 15–19'unda modeller hiç tahmin üretmiyor; bu kesitler çoğunlukla tümörün üst/alt uç
   kesitleri. Kesit başına ortalama Dice bu nedenle hasta 3B Dice'tan belirgin biçimde düşük.
3. **Hata profilleri farklı.** U-Net+EffB0'nin kaçırdıkları neredeyse yalnızca küçük uç kesitler. YOLO11s-seg ise
   iki hastada beş büyük tümörlü kesiti (≥ 1000 px) tamamen kaçırdı: örnek tabanlı modelde tespit güveni eşiğin
   altında kalınca maske hiç oluşmuyor. YOLO11s'in kesit Dice'ı en düşük (240 tümörlü kesitin 33'ünde boş tahmin) olmasına karşın hasta 3B Dice'ı en yüksek; hacimce baskın orta kesitleri iyi bölütlüyor.
4. **Hız benzer, model boyutu çok farklı.** Tüm modeller 7.4–9.3 ms/görüntü (≈ 107–136 FPS). batch=1'de süreyi
   hesaplama değil çekirdek çağrısı ve ön/son işleme belirliyor; 32.5 M parametreli ResNet-50 U-Net, 6.3 M
   parametreli EffB0'dan bile hızlı. En küçük model U-Net+EffB0 (6.3 M param, 6.0 GFLOPs).
5. **Tek hastada başarısızlık:** U-Net+ResNet-50, TCGA_DU_7306 hastasında 3B Dice 0.19 aldı (diğer modeller
   0.71–0.80); bu tek hasta ortalamasını 0.83'e çekiyor (medyan 0.87).

## 8. Literatürle konumlandırma

| Çalışma | Bildirilen skor | Model / yaklaşım | Ayrım yöntemi |
|---|---|---|---|
| Chen & Quan (2024) | Dice 0.918 | belirtilmemiş/doğrulanmalı | belirtilmemiş/doğrulanmalı |
| Yadav vd. (2024) | Dice 0.939 | belirtilmemiş/doğrulanmalı | belirtilmemiş/doğrulanmalı |
| Hang vd. (2026) | maske mAP@0.5 0.806 | belirtilmemiş/doğrulanmalı | belirtilmemiş/doğrulanmalı |
| Asiri vd. (2023) | Dice 0.95 | belirtilmemiş/doğrulanmalı | belirtilmemiş/doğrulanmalı |
| **Bu çalışma** | Dice 0.745–0.785 (tümörlü kesit), 0.901–0.911 (tüm kesitler), 0.830–0.859 (hasta 3B) | YOLO-seg ×3, U-Net ×2 | **hasta bazlı** %70/15/15 |

Notlar: (i) Yukarıdaki çalışmaların ayrım yöntemleri ve Dice'ın hangi kesitler üzerinden hesaplandığı ekip
tarafından makalelerden doğrulanmalıdır; bu raporda tahmin yürütülmemiştir. (ii) Kesit bazlı rastgele ayrımda aynı
hastanın komşu ve birbirine çok benzeyen kesitleri hem eğitim hem testte bulunur (hasta sızıntısı); bu skorları
şişirebilir. (iii) Tümörsüz kesitleri "boş-boş = 1" sayarak dahil eden ortalamalar, tümörlü kesit ortalamasından
belirgin biçimde yüksektir: bizim modellerimizde fark 0.13–0.16'dır. Doğrudan karşılaştırma bu iki fark netleşmeden
yapılmamalıdır. Hang vd.'nin mAP@0.5 değeri YOLO doğrulama mAP50 (maske) değerlerimizle (0.78–0.80, doğrulama
kümesi) yalnızca kabaca kıyaslanabilir.

## 9. Sınırlılıklar

- **Tek seed ve tek eğitim:** model sıralaması tohum değişkenliğine duyarlı olabilir; farklar istatistiksel olarak
  anlamlı değildir.
- **Bütçeyle sınırlı eğitim:** epoch sayıları 7 saatlik bütçeye göre belirlendi. Bütçe yetti ama U-Net'te erken
  durdurma kosinüs takviminin azalma fazından önce devreye girdi. Doğrulama Dice'ının oynaklığı en iyi checkpoint
  seçimini gürültülü yapıyor.
- **2B kesit bazlı yaklaşım:** komşu kesit bağlamı kullanılmıyor; uç kesitlerdeki küçük tümörler bu yüzden zor.
- **Normalizasyon ve artırma ayrıntısındaki farklar:** ImageNet normalizasyonu vs /255, döndürme dolgu rengi, YOLO'nun
  maske kaybını düşük çözünürlükte hesaplaması ve checkpoint'i mAP'e göre seçmesi. Bunlar her ailenin standart
  tarifinin parçası olarak bırakıldı.
- **Küçük test kümesi:** 17 hasta; hasta düzeyindeki testlerin gücü düşüktür.
- Hız ölçümü tek bir dizüstü GPU'da (RTX 4050 Laptop) FP32 olarak yapıldı.

## 10. İş planındaki konum ve kalan adımlar

**Tamamlanan:** ortam kurulumu, veri doğrulama ve hasta bazlı ayrım, YOLO etiket dönüşümü ve U-Net veri hattı, ortak
değerlendirme/hız ölçümü kodu ve birim testleri, beş modelin tam eğitimi, test değerlendirmesi, istatistik, hata
analizi ve figürler.

**Kalan (öneri sırası):**
1. Literatür tablosundaki dört çalışmanın ayrım yöntemlerinin ve metrik tanımlarının makalelerden doğrulanması.
2. Sağlamlık için ek seed'ler (ör. 3 seed). Gece bütçesiyle toplam ≈ 1.5 saat/seed sürüyor.
3. Ekip kararı gerektiren protokol iyileştirmeleri (yalnızca doğrulama kümesiyle): U-Net'te erken durdurma ile
   kosinüs süresinin uyumlu hale getirilmesi; YOLO güven eşiğinin doğrulama kümesinde ayarlanması.
4. İsteğe bağlı: 2.5B girdi (komşu kesitler) ile küçük/uç kesit performansının iyileştirilmesi.
5. Bildiri metninin yazımı ve sunum.

## Kaynak

Buda, M., Saha, A., Mazurowski, M. A. (2019). Association of genomic subtypes of lower-grade gliomas with shape
features automatically extracted by a deep learning algorithm. *Computers in Biology and Medicine*, 109, 218–225.
(Literatür tablosundaki diğer çalışmaların tam künyeleri ekip tarafından eklenecektir.)
