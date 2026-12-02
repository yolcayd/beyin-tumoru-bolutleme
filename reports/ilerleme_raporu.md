# İlerleme Raporu — LGG MRI Görüntülerinde Beyin Tümörü Bölütleme: YOLO-seg ve U-Net Karşılaştırması

**Ders:** Medikal Görüntüleme ve Görüntü İşleme · **Ekip:** Nevin Çavuşoğlu (YOLO), Yusuf Olcay Dirik (U-Net)
**Tarih:** 2 Aralık 2026 · **Durum:** tam deney turu tamamlandı (5 model, tek seed; U-Net'ler protokol v2 ile
yeniden eğitildi, bkz. §5 ve §6.1)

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
  toplam bütçeye göre hesaplandı; tüm modeller erken durdurmayla bütçeden önce durdu. Erken durdurma: YOLO
  `patience=20`; U-Net (protokol v2) ilk 40 epoch durdurma yok, sonra sabır 30.
- **Checkpoint seçim ölçütü farklı:** YOLO `best.pt`'yi ultralytics fitness'ına (0.1·mAP50 + 0.9·mAP50-95, kutu +
  maske), U-Net en iyi checkpoint'i doğrulama Dice'ına (tümörlü kesitler) göre seçer. Her ailenin standart tarifi
  korundu; bu fark bir sınırlılık olarak §9'da yer alır.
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
- **Eğitim:** Dice + BCE kaybı, AdamW (lr 3e-4, wd 1e-4), kosinüs azalma (T_max = 80 epoch, eta_min = 0), AMP;
  en iyi doğrulama Dice'ı (tümörlü kesitler) checkpoint'i.
- **Protokol değişikliği (v1 → v2).** İlk turda (v1) erken durdurma sabrı 15'ti. EffB0 22. epoch'ta (en iyi 7),
  ResNet-50 33. epoch'ta (en iyi 18) durdu; öğrenme oranı durma anında hâlâ başlangıcın %84 / %65'iydi.
  Eğitim geçmişi incelendiğinde kodda hata ya da aşırı öğrenme bulunmadı: eğitim kaybı düzenli düştü, doğrulama
  kaybı yükselmedi. Sorun doğrulama Dice'ının yüksek öğrenme oranında epoch'tan epoch'a çok oynamasıydı (EffB0 epoch
  7 sonrası 0.71–0.82, ResNet-50 0.59–0.79). Sabır 15 bu gürültüde doldu ve kosinüs takviminin azalma fazına hiç
  gelinmedi. **v2:** ilk 40 epoch erken durdurma yok, sonra sabır 30; diğer her şey aynı. Kural yalnızca doğrulama
  eğrilerine dayanarak seçildi; v1 test sonuçları o sırada biliniyordu ama karara girdi olarak kullanılmadı.
- **v2 eğitimi:** EffB0 61 epoch'ta durdu (en iyi epoch 31, doğrulama Dice 0.812, 32 dk); ResNet-50 73 epoch'ta
  durdu (en iyi 43, 0.800, 47 dk). Öğrenme oranı durma anında başlangıcın %15 / %2'sine inmişti; son 10 epoch'un
  doğrulama Dice std'si 0.031 / 0.058'den (v1) 0.010 / 0.008'e düştü. ResNet-50 eğitimi 50. epoch'ta dışarıdan
  sonlandırıldı (aynı GPU'yu kullanan başka bir proje) ve `last.pth`'ten sürdürüldü; model, optimizer, takvim,
  AMP ölçekleyici ve CPU/NumPy RNG durumu geri yüklendi, DataLoader karıştırma sırası ve CUDA RNG durumu yüklenmedi.
  GPU eğitimi zaten bit düzeyinde deterministik değil (aynı ayarlarla v1 ve v2'nin ilk epoch'ları bile farklı), bu
  yüzden etkinin koşudan koşuya değişkenlik içinde kaldığı değerlendirildi.

## 6. Ön sonuçlar (test kümesi: 17 hasta, 681 kesit, 240 tümörlü)

| Model | Dice (tümörlü) | IoU | Precision | Recall | HD95 (px) | Hasta 3B Dice | ms/görüntü | Param. (M) |
|---|---|---|---|---|---|---|---|---|
| YOLOv8s-seg | 0.768 ± 0.277 | 0.682 | 0.764 | 0.796 | 8.85 | 0.844 | 6.98 | 11.79 |
| YOLO11s-seg | 0.745 ± 0.316 | 0.668 | 0.731 | 0.778 | 8.88 | **0.859** | 8.48 | 10.08 |
| YOLO26s-seg | 0.785 ± 0.256 | 0.699 | 0.774 | **0.821** | **8.44** | 0.857 | 9.79 | 11.43 |
| U-Net+EfficientNet-B0 | **0.794 ± 0.224** | **0.700** | **0.839** | 0.790 | 9.79 | 0.856 | 8.40 | **6.25** |
| U-Net+ResNet-50 | 0.778 ± 0.265 | 0.692 | 0.832 | 0.761 | 8.75 | 0.854 | **6.74** | 32.52 |

U-Net satırları protokol v2'dir. Tüm kesitler düzeyinde Dice 0.891–0.914; tümörsüz kesitlerde yanlış pozitif oranı
%1.1–5.7 (en yüksek U-Net+EffB0: 441 kesitin 25'i). Ayrıntılı tablo: `results/results_table_extended.md`;
istatistik: `results/stats.csv`; hata analizi: `results/error_analysis.md`.

**Hız ölçümü notu:** Beş modelin süresi 2 Aralık 2026 17:00'de, başka GPU işi yokken (işlemci yükü ≈ %10) tek
oturumda art arda ölçüldü; ölçüm tekrarlandığında model ortalamaları 0.25 ms'den az değişti ve sıralama korundu
(std 1.1–1.5 ms). Önceki iki ayrı oturumda alınan ölçüm (YOLO'lar sabah, U-Net'ler öğlen; YOLO std ≈ 3 ms)
`results/efficiency_eski_iki_oturum.csv` dosyasında arşivlendi.

Figürler (`results/figures/`): `training_curves.png`, `unet_v1_vs_v2.png`, `qualitative_grid.png`, `dice_boxplot.png`,
`dice_vs_tumor_size.png`, `speed_accuracy.png`, `yolo_versions.png`, `unet_encoders.png`, `error_examples.png`.

### 6.1 U-Net v1 (erken durmuş) ile v2 karşılaştırması

| Ölçüt | EffB0 v1 | EffB0 v2 | ResNet-50 v1 | ResNet-50 v2 |
|---|---|---|---|---|
| Epoch (en iyi) | 22 (7) | 61 (31) | 33 (18) | 73 (43) |
| Test Dice (tümörlü) | 0.759 | **0.794** | 0.757 | **0.778** |
| Boş tahminli tümörlü kesit (/240) | 21 | 12 | 23 | 19 |
| Tümörsüz kesitte FP oranı | 0.018 | 0.057 | 0.020 | 0.011 |
| Hasta 3B Dice (ort. / medyan) | 0.851 / 0.862 | 0.856 / 0.856 | 0.830 / 0.870 | 0.854 / 0.856 |

Uzun eğitim iki U-Net'te de tümörlü kesit Dice'ını artırdı (+0.034 / +0.021) ve kaçırılan tümörlü kesit sayısını
azalttı. ResNet-50'nin v1'de 3B Dice 0.19 aldığı TCGA_DU_7306 hastası v2'de 0.73'e çıktı; ResNet-50'nin hasta
ortalamasını aşağı çeken tek aykırı hasta artık yok. Bedeli EffB0'de tümörsüz kesitlerdeki yanlış pozitiflerin
artması (8 → 25 kesit); ResNet-50'de ise azaldı (9 → 5). Hasta 3B Dice ortalaması EffB0'de neredeyse değişmedi,
ResNet-50'de aykırı hastanın düzelmesiyle 0.830'dan 0.854'e çıktı. Tek seed ile koşudan koşuya değişkenlik ayrılamadığı
için bu farklar kesin bir iyileşme olarak değil, eğitimin yarıda kesilmesinin sonuçları belirgin biçimde
etkileyebildiğinin göstergesi olarak okunmalıdır. Tam tablo: `results/unet_v1_vs_v2.md`; eğriler:
`results/figures/unet_v1_vs_v2.png`; v1 çıktıları: `results/v1_gece/`.

## 7. İlk bulgular

1. **Beş model birbirine çok yakın.** Tümörlü kesit Dice'ı 0.745–0.794, hasta 3B Dice'ı 0.844–0.859 aralığında.
   Kesit Dice'ında U-Net+EffB0, hasta 3B Dice'ında YOLO11s-seg önde; sıralama metriğe göre değişiyor. Ana modeller
   (YOLO11s-seg ve U-Net+EffB0) arasında hasta bazlı Wilcoxon testinde anlamlı fark yok (p = 0.89; Holm düzeltmeli
   1.00). Kesit düzeyinde EffB0 137 kesitte, YOLO11s 96 kesitte daha iyi; ham p = 0.072, düzeltme sonrası 0.29.
   Sürüm ve kodlayıcı karşılaştırmalarında da anlamlı fark yok.
2. **Tümör boyutu baskın etken.** Küçük tümörlerde (< 500 px) Dice 0.42–0.55, orta (500–1999 px) 0.75–0.83,
   büyüklerde (≥ 2000 px) 0.88–0.91. Küçük tümörlü 45 kesitin 10–19'unda modeller hiç tahmin üretmiyor; bu kesitler
   çoğunlukla tümörün üst/alt uç kesitleri (U-Net+EffB0'nin boş bıraktığı 12 kesitin tamamı uç kesit). Kesit
   başına ortalama Dice bu nedenle hasta 3B Dice'tan belirgin biçimde düşük.
3. **Hata profilleri farklı.** U-Net+EffB0 en az tümörlü kesiti kaçıran model (12/240) ve en yüksek precision'a
   (0.839) sahip, ama tümörsüz kesitlerde en çok yanlış pozitif üreten model de o (%5.7). YOLO11s-seg iki hastada
   beş büyük tümörlü kesiti (≥ 1000 px) tamamen kaçırdı (U-Net'lerde birer kesit): örnek tabanlı modelde tespit
   güveni eşiğin altında kalınca maske hiç oluşmuyor. YOLO11s'in kesit Dice'ı en düşük (33 boş tahmin) olmasına
   karşın hasta 3B Dice'ı en yüksek; hacimce baskın orta kesitleri iyi bölütlüyor.
4. **Model boyutu çok farklı, hızlar birbirine yakın.** Modeller 6.7–9.8 ms/görüntü (≈ 102–148 FPS).
   batch=1'de süreyi hesaplama değil çekirdek çağrısı ve ön/son işleme belirliyor; 32.5 M parametreli ResNet-50
   U-Net en hızlı model, onu YOLOv8s-seg izliyor. En küçük model U-Net+EffB0 (6.3 M parametre, 6.0 GFLOPs).
   Ölçüm koşulları için §6'daki nota bakınız.
5. **Eğitim süresi sonucu belirgin biçimde etkiliyor:** U-Net'lerin erken durdurulan v1 eğitimleri, v2'ye göre
   0.02–0.03 daha düşük kesit Dice'ı verdi (§6.1). Beş modelin kıyaslanmasında eğitimin yakınsamış olması, model
   farkları kadar önemli bir etken.

## 8. Literatürle konumlandırma

| Çalışma | Bildirilen skor | Model / yaklaşım | Ayrım / değerlendirme |
|---|---|---|---|
| Buda vd. (2019), Comput. Biol. Med. 109 | Dice 0.82 (olgu başına ort.), medyan 0.85 | U-Net; kafatası çıkarma, en büyük 3B bileşen | 22 kat × 5 hasta çapraz doğrulama (hasta bazlı) |
| Tamil Priya & Jagadeesan (2026), Front. Neurol. 17:1942005 | U-Net hasta başına Dice 0.709 (5 kat ÇD) | U-Net / ResUNet / Attention U-Net + sınıflandırıcı kapısı | hasta bazlı 5 kat ÇD; ayrıca sabit 71/17/22 hasta |
| Chen vd. (2024), Technol. Health Care 32:183–195 | Dice 0.918 | U-Net++ + EfficientNet kodlayıcı | özette belirtilmemiş (tam metne erişilemedi) |
| Asiri vd. (2023), Life 13(7):1449 | DSC 0.95, IoU 0.91 | ResNet-50 (sınıflandırma) + U-Net | 22 küme × 5 hasta ÇD; Dice'ın düzeyi açık değil |
| Elsharkawy (2026), NMAHIB 15:148 | (tam metne erişilemedi) | YOLOv8 + Gold-YOLO + dinamik yılan evrişimi | doğrulanamadı |
| **Bu çalışma** | Dice 0.745–0.794 (tümörlü kesit), 0.891–0.914 (tüm kesitler), 0.844–0.859 (hasta 3B) | YOLO-seg ×3, U-Net ×2 | **hasta bazlı** %70/15/15, tek ayrım |

Notlar: (i) Künyeler 2 Aralık 2026'da yayıncı sayfaları ve Crossref kayıtlarından doğrulandı. Daha önceki taslakta
geçen "Yadav vd. (2024, Dice 0.939)" ve "Hang vd. (2026, mAP@0.5 0.806)" bu veri setiyle eşleşen bir yayın olarak
bulunamadığı için çıkarıldı. (ii) Kesit bazlı rastgele ayrımda aynı hastanın komşu ve birbirine çok benzeyen
kesitleri hem eğitim hem testte bulunur (hasta sızıntısı); Tamil Priya & Jagadeesan bu sızıntının incelenen
çalışmalarda nadiren denetlendiğini belirtiyor. (iii) Tümörsüz kesitleri "boş-boş = 1" sayarak dahil eden
ortalamalar tümörlü kesit ortalamasından belirgin biçimde yüksektir: bizim modellerimizde fark 0.10–0.16'dır.
Doğrudan karşılaştırma yalnızca aynı ayrım ve metrik tanımıyla anlamlıdır.

## 9. Sınırlılıklar

- **Tek seed ve tek eğitim:** model sıralaması tohum değişkenliğine duyarlı olabilir; farklar istatistiksel olarak
  anlamlı değildir. GPU eğitimi bit düzeyinde deterministik olmadığından aynı seed'le bile koşular farklılaşıyor.
- **U-Net protokolü sonradan değiştirildi (v1 → v2):** değişiklik ilk tam turdan sonra, doğrulama eğrilerine
  dayanarak yapıldı (§5). YOLO'lar yeniden eğitilmedi (sabır 20; en iyi epoch'lar 33–50, durma 53–70). YOLO'da da
  öğrenme oranı takvimi bütçeye (100 epoch) göre kurulu olduğundan durma anında tam azalmamış olabilir; daha uzun
  YOLO eğitiminin etkisi test edilmedi. v2 ResNet-50 eğitimi bir kez kesilip checkpoint'ten sürdürüldü (§5).
- **Checkpoint seçim ölçütü farkı:** YOLO `best.pt`'yi doğrulama mAP'ine dayalı fitness'la, U-Net doğrulama
  Dice'ıyla seçiyor. Ana metriğimiz Dice olduğundan bu, U-Net lehine küçük bir avantaj olabilir. Doğrulama Dice'ının
  epoch'tan epoch'a oynaklığı her iki ailede de en iyi checkpoint seçimini gürültülü yapıyor.
- **Hız ölçümü:** batch=1 süreleri CPU yüküne duyarlı; YOLO ve U-Net ölçümleri aynı gün ama farklı saatlerde,
  arka planda kullanıcı uygulamaları açıkken alındı (§6 notu). Tek bir dizüstü GPU (RTX 4050 Laptop), FP32.
- **2B kesit bazlı yaklaşım:** komşu kesit bağlamı kullanılmıyor; uç kesitlerdeki küçük tümörler bu yüzden zor.
- **Normalizasyon ve artırma ayrıntısındaki farklar:** ImageNet normalizasyonu vs /255, döndürme dolgu rengi, YOLO'nun
  maske kaybını düşük çözünürlükte hesaplaması ve checkpoint'i mAP'e göre seçmesi. Bunlar her ailenin standart
  tarifinin parçası olarak bırakıldı.
- **Küçük test kümesi:** 17 hasta; hasta düzeyindeki testlerin gücü düşüktür.

## 10. İş planındaki konum ve kalan adımlar

**Tamamlanan:** ortam kurulumu, veri doğrulama ve hasta bazlı ayrım, YOLO etiket dönüşümü ve U-Net veri hattı, ortak
değerlendirme/hız ölçümü kodu ve birim testleri, beş modelin tam eğitimi, U-Net'lerin protokol v2 ile yeniden
eğitimi, test değerlendirmesi, istatistik, hata analizi ve figürler.

**Kalan (öneri sırası):**
1. Literatür: Buda vd. (2019), Tamil Priya ve Jagadeesan (2026), Chen vd. (2024), Asiri vd. (2023) ve Elsharkawy
   (2026) künyeleri doğrulandı ve bildiriye eklendi. Chen vd. ile Asiri vd.'nin Dice tanımı (kesit/hasta düzeyi)
   tam metinden doğrulanamadı; "Yadav 2024" ve "Hang 2026" bu veri setiyle eşleşecek biçimde bulunamadı.
2. (Tamamlandı) Beş modelin hızı tek oturumda yeniden ölçüldü.
3. Sağlamlık için ek seed'ler (ör. 3 seed). v2 U-Net'lerle birlikte ≈ 2–2.5 saat/seed sürüyor.
4. Ekip kararı gerektiren protokol iyileştirmesi (yalnızca doğrulama kümesiyle): YOLO güven eşiğinin doğrulama
   kümesinde ayarlanması.
5. İsteğe bağlı: 2.5B girdi (komşu kesitler) ile küçük/uç kesit performansının iyileştirilmesi.
6. Bildiri metninin yazımı ve sunum.

## Kaynak

Buda, M., Saha, A., Mazurowski, M. A. (2019). Association of genomic subtypes of lower-grade gliomas with shape
features automatically extracted by a deep learning algorithm. *Computers in Biology and Medicine*, 109, 218–225.
(Literatür tablosundaki diğer çalışmaların tam künyeleri ekip tarafından eklenecektir.)
