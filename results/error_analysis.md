# Hata analizi — ana modeller (YOLO11s-seg ve U-Net+EfficientNet-B0)

Üretim: 2026-12-02 17:00 (`scripts/make_figures.py`). Test kümesi: 17 hasta, 681 kesit (240 tümörlü). Görsel: `results/figures/error_examples.png`.

**Hata türü tanımları** (tümörlü kesitler): *yanlış negatif* = tahmin boş ya da recall < 0.2 (precision ≥ 0.2); *yanlış pozitif* = precision < 0.2 (recall ≥ 0.2); *yanlış konum* = ikisi de < 0.2; *sınır hatası* = tahmin tümörle örtüşüyor ama kontur uyuşmuyor (recall ve precision ≥ 0.2). Tümörsüz kesitlerdeki yanlış pozitifler ayrıca sayılmıştır.

## YOLO11s-seg

### En kötü 5 tümörlü kesit (Dice artan; eşitlikte büyük tümör önce)

| # | Kesit | GT alanı (px) | Tahmin alanı (px) | Dice | Precision | Recall | HD95 | Tümörün ucu mu | Tür |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TCGA_DU_7306_19930512_23 | 2405 | 0 | 0.000 | 0.000 | 0.000 | – | hayır | yanlış negatif (tahmin boş) |
| 2 | TCGA_DU_7306_19930512_24 | 1888 | 0 | 0.000 | 0.000 | 0.000 | – | hayır | yanlış negatif (tahmin boş) |
| 3 | TCGA_DU_7306_19930512_18 | 1760 | 0 | 0.000 | 0.000 | 0.000 | – | hayır | yanlış negatif (tahmin boş) |
| 4 | TCGA_HT_A61A_20000127_32 | 1730 | 0 | 0.000 | 0.000 | 0.000 | – | hayır | yanlış negatif (tahmin boş) |
| 5 | TCGA_HT_A61A_20000127_31 | 1535 | 0 | 0.000 | 0.000 | 0.000 | – | hayır | yanlış negatif (tahmin boş) |

**Dice < 0.5 olan tümörlü kesitler: 37/240.** Tür dağılımı: yanlış negatif (tahmin boş): 33, sınır hatası (kısmi örtüşme): 4.

- Tahmini boş kalan 33 tümörlü kesit: medyan GT alanı 376 px (tüm tümörlü kesitlerde 1422 px); 21 tanesi (%64) tümörün üst/alt uç kesitlerinde (hastanın tümörlü aralığının ilk/son 2 kesiti; bu uç kesitler tüm tümörlü kesitlerin yüzde 28'ini oluşturur).
- Sınır hatası türündeki Dice < 0.5 kesitler: 4; bunlarda ortalama precision 0.61, recall 0.44 (model tümörü küçük bölütlüyor).
- Tümörsüz 441 kesitin 5'inde yanlış pozitif (oran 0.0113); en büyük FP alanları: TCGA_DU_8164_19970111_11 (506 px), TCGA_FG_6689_20020326_16 (476 px), TCGA_FG_6689_20020326_19 (303 px).
- Tümör boyutuna göre Dice: küçük 0.417 (boş tahmin 19/45), orta 0.750, büyük 0.906.
- GT alanı ≥ 1000 px olduğu hâlde tahmini tamamen boş kalan kesit: **5** (TCGA_DU_7306_19930512_18 (1760 px), TCGA_DU_7306_19930512_23 (2405 px), TCGA_DU_7306_19930512_24 (1888 px), TCGA_HT_A61A_20000127_31 (1535 px), TCGA_HT_A61A_20000127_32 (1730 px)).

### Kategori başına en kötü örnekler

| Kategori | Kesit | GT (px) | Tahmin (px) | Dice | Precision | Recall | HD95 |
|---|---|---|---|---|---|---|---|
| sınır hatası (kısmi örtüşme) | TCGA_FG_8189_20030516_16 | 221 | 65 | 0.343 | 0.754 | 0.222 | 21.5 |
| sınır hatası (kısmi örtüşme) | TCGA_DU_8164_19970111_20 | 712 | 459 | 0.369 | 0.471 | 0.303 | 30.4 |
| sınır hatası (kısmi örtüşme) | TCGA_FG_6689_20020326_20 | 214 | 745 | 0.398 | 0.256 | 0.893 | 90.9 |
| yanlış pozitif (tümörsüz kesit) | TCGA_DU_8164_19970111_11 | 0 | 506 | – | 0.000 | – | – |
| yanlış pozitif (tümörsüz kesit) | TCGA_FG_6689_20020326_16 | 0 | 476 | – | 0.000 | – | – |
| yanlış pozitif (tümörsüz kesit) | TCGA_FG_6689_20020326_19 | 0 | 303 | – | 0.000 | – | – |

## U-Net+EfficientNet-B0

### En kötü 5 tümörlü kesit (Dice artan; eşitlikte büyük tümör önce)

| # | Kesit | GT alanı (px) | Tahmin alanı (px) | Dice | Precision | Recall | HD95 | Tümörün ucu mu | Tür |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TCGA_CS_6290_20000917_7 | 1162 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |
| 2 | TCGA_DU_7306_19930512_16 | 904 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |
| 3 | TCGA_DU_7306_19930512_15 | 463 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |
| 4 | TCGA_HT_7473_19970826_24 | 376 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |
| 5 | TCGA_FG_5962_20000626_46 | 314 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |

**Dice < 0.5 olan tümörlü kesitler: 19/240.** Tür dağılımı: yanlış negatif (tahmin boş): 12, sınır hatası (kısmi örtüşme): 5, yanlış negatif (tümörün çoğu kaçırıldı): 2.

- Tahmini boş kalan 12 tümörlü kesit: medyan GT alanı 232 px (tüm tümörlü kesitlerde 1422 px); 12 tanesi (%100) tümörün üst/alt uç kesitlerinde (hastanın tümörlü aralığının ilk/son 2 kesiti; bu uç kesitler tüm tümörlü kesitlerin yüzde 28'ini oluşturur).
- Sınır hatası türündeki Dice < 0.5 kesitler: 5; bunlarda ortalama precision 0.79, recall 0.41 (model tümörü küçük bölütlüyor).
- Tümörsüz 441 kesitin 25'inde yanlış pozitif (oran 0.0567); en büyük FP alanları: TCGA_HT_7877_19980917_9 (449 px), TCGA_DU_A5TT_19980318_7 (373 px), TCGA_FG_6689_20020326_19 (268 px).
- Tümör boyutuna göre Dice: küçük 0.548 (boş tahmin 10/45), orta 0.828, büyük 0.877.
- GT alanı ≥ 1000 px olduğu hâlde tahmini tamamen boş kalan kesit: **1** (TCGA_CS_6290_20000917_7 (1162 px)).

### Kategori başına en kötü örnekler

| Kategori | Kesit | GT (px) | Tahmin (px) | Dice | Precision | Recall | HD95 |
|---|---|---|---|---|---|---|---|
| yanlış negatif (tümörün çoğu kaçırıldı) | TCGA_HT_8106_19970727_20 | 156 | 10 | 0.120 | 1.000 | 0.064 | 19.9 |
| yanlış negatif (tümörün çoğu kaçırıldı) | TCGA_HT_7877_19980917_28 | 147 | 15 | 0.185 | 1.000 | 0.102 | 9.9 |
| sınır hatası (kısmi örtüşme) | TCGA_DU_7306_19930512_17 | 1334 | 322 | 0.374 | 0.963 | 0.232 | 24.1 |
| yanlış pozitif (tümörsüz kesit) | TCGA_HT_7877_19980917_9 | 0 | 449 | – | 0.000 | – | – |
| yanlış pozitif (tümörsüz kesit) | TCGA_DU_A5TT_19980318_7 | 0 | 373 | – | 0.000 | – | – |
| yanlış pozitif (tümörsüz kesit) | TCGA_FG_6689_20020326_19 | 0 | 268 | – | 0.000 | – | – |

## İki ana modelin karşılaştırmalı hata profili

- Dice < 0.5 olan tümörlü kesitler: ikisinde birden **14**, yalnız YOLO11s-seg'de 23, yalnız U-Net+EffB0'de 5. Tahmini boş kalan kesitler: ortak 7, yalnız YOLO11s-seg 26, yalnız U-Net+EffB0 5. Bu grupların medyan GT alanı: ortak 210 px, yalnız YOLO11s-seg 547 px, yalnız U-Net+EffB0 314 px.
- Wilcoxon (hasta 3B Dice, n = 17): p = 0.890 (Holm 1.000); kesit Dice (n = 240): p = 0.072 (Holm 0.289). Çoklu karşılaştırma düzeltmesinden sonra ana modeller arasında anlamlı fark yok; kesit düzeyindeki test aynı hastanın kesitlerini bağımsız saydığı için ikincil kabul edilmelidir (ayrıntı `results/stats.csv`).

## Aykırı hastalar (bir model < 0.5 3B Dice, diğerlerinin medyanı ≥ 0.7)

- Yok: hiçbir model, diğerlerinin iyi bölütlediği bir hastada tek başına başarısız olmadı.

## Nitel ızgarada kullanılan kesitler (`qualitative_grid.png`)

| Grup | Kesit | GT alanı (px) | YOLOv8s-seg | YOLO11s-seg | YOLO26s-seg | U-Net+EffB0 | U-Net+R50 |
|---|---|---|---|---|---|---|---|
| İyi | TCGA_FG_6689_20020326_31 | 4812 | 0.836 | 0.949 | 0.960 | 0.978 | 0.979 |
| İyi | TCGA_DU_8164_19970111_27 | 2614 | 0.958 | 0.959 | 0.957 | 0.975 | 0.971 |
| Orta | TCGA_FG_6690_20020226_28 | 509 | 0.743 | 0.789 | 0.712 | 0.872 | 0.731 |
| Orta | TCGA_CS_6188_20010812_16 | 495 | 0.883 | 0.872 | 0.912 | 0.873 | 0.938 |
| Kötü | TCGA_CS_6290_20000917_7 | 1162 | 0.907 | 0.870 | 0.780 | 0.000 | 0.807 |
| Kötü | TCGA_DU_7306_19930512_16 | 904 | 0.000 | 0.931 | 0.000 | 0.000 | 0.000 |

## Çıkarımlar

1. Baskın hata türü **yanlış negatif** (tahmin boş). U-Net+EffB0: tahmini boş tümörlü kesit 12; bunlarda küçük tümör (< 500 px) oranı %83, tümörün üst/alt uç kesiti olma oranı %100. Kesit başına ortalama Dice bu kesitlerde 0 aldığından ortalamayı belirgin biçimde düşürür; hasta bazlı 3B Dice bu kesitlere daha az duyarlıdır.
2. **Büyük tümörün tamamen kaçırılması:** alanı ≥ 1000 px olup tahmini tamamen boş kalan tümörlü kesit sayısı: YOLO11s-seg 5, U-Net+EffB0 1 (tüm modeller: YOLOv8s-seg 2, YOLO11s-seg 5, YOLO26s-seg 0, U-Net+EffB0 1, U-Net+R50 1; 9 vakanın 5'i tek hastada (TCGA_DU_7306_19930512)). YOLO'da maske ancak tespit güveni ≥ 0.25 ise oluşur; tespit eşiğin altında kalırsa tümör kısmen değil tamamen kaybolur. U-Net'te piksel bazlı karar olduğundan zor kesitlerde genellikle kısmi maske üretilir.
3. Tümör tespit edildiğinde iki yaklaşım da benzer başarıdadır; farklar sınır ayrıntısındadır (YOLO maskeleri düşük çözünürlüklü prototip maskelerden yukarı örneklenir, konturlar daha yuvarlaktır).
4. Tümörsüz kesitlerde yanlış pozitif oranı modellerde %1.1–%5.7 aralığında; FP alanının medyanı 122 px.
5. 2B kesit bazlı modeller komşu kesit bağlamını kullanmadığından uç kesitlerdeki küçük tümörlerde zorlanıyor; 2.5B (komşu kesitleri kanal olarak verme) veya 3B yaklaşımlar ileriki çalışma olabilir. YOLO için daha düşük güven eşiği doğrulama kümesinde ayarlanabilir (test kümesine dokunmadan).
