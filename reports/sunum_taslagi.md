# Sunum Taslağı — LGG MRI'da Beyin Tümörü Bölütleme: YOLO-seg ve U-Net

12 slayt, ≈ 12–15 dakika. Anlatım iki üyeye eşit dağıtılmıştır: **Nevin Çavuşoğlu 6 slayt**
(1, 3, 4, 7, 8, 11), **Yusuf Olcay Dirik 6 slayt** (2, 5, 6, 9, 10, 12).
Figür yolları depo köküne göredir. Sayılar `results/` dosyalarından alınmıştır.

---

## Slayt 1 — Başlık ve amaç
**Anlatan:** Nevin Çavuşoğlu
- LGG hastalarında FLAIR anormalliklerinin 2B MR kesitlerinde otomatik bölütlenmesi
- İki paradigma: örnek tabanlı **YOLO-seg** ile piksel tabanlı **U-Net**
- Aynı veri, aynı hasta bazlı ayrım, aynı ön işleme ve aynı değerlendirme kodu
- Ekip: Nevin Çavuşoğlu (YOLO) · Yusuf Olcay Dirik (U-Net)

**Figür:** — (başlık slaytı; isteğe bağlı `results/figures/eda_example_slices.png`'den bir kesit)
**Konuşmacı notu:** Bölütlemenin klinik önemi (hacim takibi, cerrahi planlama) ve neden iki farklı ailenin adil
koşullarda karşılaştırılmasının ilginç olduğu. "Adil" kelimesinin altını çiz: tüm fark modelden gelsin.

## Slayt 2 — Veri seti ve hasta bazlı ayrım
**Anlatan:** Yusuf Olcay Dirik
- Kaggle LGG MRI (Buda vd., 2019): 110 hasta, 3929 kesit, 256×256, 3 kanal (T1 öncesi, FLAIR, T1 sonrası)
- Tümörlü kesit oranı %34.9; tümör ortalama kesit alanının ≈ %3'ü
- Hasta bazlı %70/15/15 (77/16/17 hasta), tümör oranına göre katmanlı, seed 42
- Tek ayrım dosyası (`splits/split.csv`), hasta sızıntısı kodla engelleniyor

**Figür:** `results/figures/eda_example_slices.png`, `results/figures/eda_patient_tumor_ratio.png`
**Konuşmacı notu:** Kesit bazlı rastgele ayrımda aynı hastanın komşu kesitleri hem eğitimde hem testte olur; bu
skorları şişirir. Bizim skorlarımızın literatürden düşük görünmesinin bir nedeni bu (Slayt 12'ye köprü).

## Slayt 3 — Ortak deney protokolü ve metrikler
**Anlatan:** Nevin Çavuşoğlu
- Artırma yalnızca yatay çevirme + ±15° döndürme (iki aile için aynı; YOLO'nun mozaik/renk vb. kapatıldı)
- İkili maske: U-Net sigmoid > 0.5 · YOLO conf ≥ 0.25, tüm örnek maskelerinin birleşimi
- Metrikler: Dice (ana), IoU, Precision, Recall, HD95, ms/görüntü, parametre — tek değerlendirme kodu
- Üç düzey: tümörlü kesitler, tüm kesitler, hasta bazlı 3B Dice

**Figür:** — (protokolü özetleyen küçük bir akış şeması: veri → ayrım → model → PNG maske → `common/evaluate.py`)
**Konuşmacı notu:** Her model yalnızca PNG maske üretir; metrik kodu ortak. Bilinen farklar: normalizasyon
(ImageNet vs /255) ve YOLO'nun checkpoint'i mAP'e göre seçmesi. Bunları açıkça söyle.

## Slayt 4 — YOLO yaklaşımı: maskeden poligona
**Anlatan:** Nevin Çavuşoğlu
- Her bağlı bileşen ayrı bir örnek → poligon etiketi (ortalama 1.14 örnek/kesit)
- Dönüşüm doğruluğu (poligon → maske Dice): eğitim 0.9999, test 0.9996
- 3 sürüm: YOLOv8s-seg, **YOLO11s-seg (ana)**, YOLO26s-seg; COCO ön eğitimli, imgsz 256
- Eğitim: 53 / 70 / 55 epoch'ta erken durdu, doğrulama maske mAP50-95 0.49 / 0.50 / 0.51

**Figür:** `results/figures/training_curves.png` (üst satır, YOLO paneli)
**Konuşmacı notu:** Etiket dönüşümünün sonuçları etkilemediğini göster (kayıp yalnızca maskelerdeki iç delikler).
23 çok küçük kontur atılmadı, dikdörtgen olarak korundu.

## Slayt 5 — U-Net yaklaşımı
**Anlatan:** Yusuf Olcay Dirik
- U-Net + **EfficientNet-B0 (ana, 6.3 M)** ve U-Net + ResNet-50 (32.5 M), ImageNet ön eğitimli
- Dice + BCE, AdamW (3e-4), kosinüs azalma, AMP, batch 16
- En iyi doğrulama Dice checkpoint'i, erken durdurma sabrı 15
- EffB0: 22 epoch (en iyi 7, doğr. Dice 0.816) · ResNet-50: 33 epoch (en iyi 18, 0.792)

**Figür:** `results/figures/training_curves.png` (alt satır, U-Net paneli)
**Konuşmacı notu:** Doğrulama Dice'ının oynaklığına dikkat çek. Erken durdurma, kosinüs takviminin azalma
fazından önce devreye girdi; bu bir sınırlılık ve iyileştirme fırsatı.

## Slayt 6 — Eğitim süreci ve verimlilik
**Anlatan:** Yusuf Olcay Dirik
- Beş modelin tam eğitimi tek gecede ≈ 1 sa 26 dk (RTX 4050 Laptop)
- YOLO ≈ 15–24 s/epoch, U-Net ≈ 27–35 s/epoch
- Hiçbir model epoch bütçesinin üst sınırına ulaşmadı (erken durdurma)
- Tüm çıktılar (ağırlık, log, tahmin) kaldığı yerden sürdürülebilir hatla üretildi

**Figür:** `results/figures/training_curves.png`
**Konuşmacı notu:** Yeniden üretilebilirlik: tek komutla (`scripts/run_overnight.py`) eğit → tahmin → değerlendir →
hız ölç. Bütçe ölçülen epoch sürelerinden otomatik hesaplandı.

## Slayt 7 — Ana sonuç tablosu
**Anlatan:** Nevin Çavuşoğlu
- Tümörlü kesit Dice: 0.745 (YOLO11s) – **0.785 (YOLO26s)**; U-Net'ler 0.757–0.759
- Hasta 3B Dice: 0.830 – **0.859 (YOLO11s)**; tüm kesitler Dice ≈ 0.90–0.91
- HD95 8.4–9.3 piksel; tümörsüz kesitte yanlış pozitif oranı %1–2
- Ana modeller arasında anlamlı fark yok (Wilcoxon, hasta düzeyi p = 0.28)

**Figür:** `results/results_table.md` (tablo olarak), `results/figures/dice_boxplot.png`
**Konuşmacı notu:** Sıralamanın metriğe göre değiştiğini vurgula (kesit Dice'ta YOLO26s, hasta 3B Dice'ta
YOLO11s önde). Tek seed; farklar istatistiksel olarak anlamlı değil. Kutu grafiğinde Dice = 0 yığılmasını göster.

## Slayt 8 — YOLO sürümleri karşılaştırması
**Anlatan:** Nevin Çavuşoğlu
- YOLO26s-seg kesit düzeyinde en iyi (Dice 0.785, Recall 0.821, en az boş tahmin: 19/240)
- YOLO11s-seg hasta 3B Dice'ta en iyi (0.859), ama 33 tümörlü kesitte hiç tahmin yok
- YOLOv8s-seg en hızlı (7.4 ms); YOLO26s en yavaş (9.3 ms)
- Hasta düzeyinde sürümler arası fark anlamlı değil (p = 0.15 ve 0.93)

**Figür:** `results/figures/yolo_versions.png`
**Konuşmacı notu:** Sağ paneldeki hasta çizgileri: sürümler arası fark hastadan hastaya yön değiştiriyor.
Daha yeni sürüm her zaman daha iyi değil.

## Slayt 9 — U-Net kodlayıcı karşılaştırması
**Anlatan:** Yusuf Olcay Dirik
- EffB0 ve ResNet-50 neredeyse aynı Dice (0.759 vs 0.757), ResNet-50 5 kat büyük
- ResNet-50 kesit bazında daha çok kesitte iyi (138'e 86; p < 0.001), ama daha çok tam kaçırma yapıyor
- Tek hasta (TCGA_DU_7306) ResNet-50'de 3B Dice 0.19 → hasta ortalaması 0.83 (medyan 0.87)
- Verimlilik: EffB0 6.0 GFLOPs, ResNet-50 21.4 GFLOPs, ama ResNet-50 GPU'da daha hızlı (7.6 vs 8.6 ms)

**Figür:** `results/figures/unet_encoders.png`
**Konuşmacı notu:** Ortalama ile medyan arasındaki farkı tek aykırı hastayla açıkla. FLOP sayısının GPU gecikmesini
belirlemediğini anlat (depthwise konvolüsyonlar, batch=1).

## Slayt 10 — Nitel sonuçlar ve tümör boyutu
**Anlatan:** Yusuf Olcay Dirik
- Büyük tümörlerde (≥ 2000 px) tüm modeller Dice ≈ 0.89–0.91
- Orta (500–1999 px) 0.75–0.82; küçük (< 500 px) yalnızca 0.41–0.47
- Küçük tümörlü 45 kesitin 15–19'u tamamen kaçırılıyor
- Görsel örnekler: iyi / orta / kötü kesitler, beş model yan yana

**Figür:** `results/figures/qualitative_grid.png`, `results/figures/dice_vs_tumor_size.png`
**Konuşmacı notu:** Izgaradaki yeşil kontur uzman maskesi, kırmızı tahmin. "Kötü" satırdaki kesitte YOLO'ların kısmen
bulup U-Net'lerin tamamen kaçırdığı durumu göster.

## Slayt 11 — Hata analizi ve hız–doğruluk dengesi
**Anlatan:** Nevin Çavuşoğlu
- Baskın hata türü yanlış negatif: kaçırılan tümörler çoğunlukla tümörün üst/alt uç kesitlerinde ve küçük
- YOLO'da "ya hep ya hiç": tespit güveni < 0.25 ise büyük tümör bile tamamen kaybolabiliyor (YOLO11s: 5 kesit ≥ 1000 px)
- U-Net+EffB0 hiçbir büyük tümörü tamamen kaçırmadı, kısmi maske üretti (ResNet-50: 4 kesit, çoğu tek hastada)
- Tüm modeller 107–136 FPS; en iyi denge YOLOv8s (hız) ve U-Net+EffB0 (boyut)

**Figür:** `results/figures/error_examples.png`, `results/figures/speed_accuracy.png`
**Konuşmacı notu:** Örnek tabanlı ve piksel tabanlı yaklaşımların hata mekanizması farkını vurgula. Bu, YOLO güven
eşiğinin doğrulama kümesinde ayarlanması fikrine götürür (test kümesine dokunmadan).

## Slayt 12 — Literatür, sınırlılıklar ve sonraki adımlar
**Anlatan:** Yusuf Olcay Dirik
- Literatür (aynı veri seti): Dice 0.918–0.95, maske mAP@0.5 0.806. Ayrım yöntemleri doğrulanmalı;
  kesit bazlı ayrım ve "tüm kesitler" Dice'ı skorları yükseltir (bizde tüm kesitler Dice ≈ 0.90–0.91)
- Sınırlılıklar: tek seed, bütçeyle sınırlı eğitim, 2B kesit bazlı, normalizasyon farkı, 17 test hastası
- Sonraki adımlar: ek seed'ler, U-Net erken durdurma/kosinüs uyumu, YOLO eşik ayarı (doğrulamada), 2.5B girdi
- Ortak bildiri hazırlığı

**Figür:** — (literatür tablosu: `reports/ilerleme_raporu.md` §8)
**Konuşmacı notu:** Skorlarımızın düşük görünmesinin büyük kısmı metrik tanımı ve ayrım farkından geliyor;
karşılaştırmayı aynı tanımla yapmanın önemini vurgula. Sorulara geçiş.
