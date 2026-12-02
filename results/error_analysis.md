# Hata analizi — ana modeller (YOLO11s-seg ve U-Net+EfficientNet-B0)

Üretim: 2026-12-02 03:03 (`scripts/make_figures.py`). Test kümesi: 17 hasta, 681 kesit (240 tümörlü). Görsel: `results/figures/error_examples.png`.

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
| 1 | TCGA_FG_8189_20030516_17 | 898 | 0 | 0.000 | 0.000 | 0.000 | – | hayır | yanlış negatif (tahmin boş) |
| 2 | TCGA_DU_8164_19970111_20 | 712 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |
| 3 | TCGA_DU_7306_19930512_15 | 463 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |
| 4 | TCGA_HT_7473_19970826_24 | 376 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |
| 5 | TCGA_FG_5962_20000626_46 | 314 | 0 | 0.000 | 0.000 | 0.000 | – | evet | yanlış negatif (tahmin boş) |

**Dice < 0.5 olan tümörlü kesitler: 27/240.** Tür dağılımı: yanlış negatif (tahmin boş): 21, yanlış negatif (tümörün çoğu kaçırıldı): 4, sınır hatası (kısmi örtüşme): 1, yanlış pozitif (tahmin taşıyor / yanlış bölge): 1.

- Tahmini boş kalan 21 tümörlü kesit: medyan GT alanı 157 px (tüm tümörlü kesitlerde 1422 px); 19 tanesi (%90) tümörün üst/alt uç kesitlerinde (hastanın tümörlü aralığının ilk/son 2 kesiti; bu uç kesitler tüm tümörlü kesitlerin yüzde 28'ini oluşturur).
- Sınır hatası türündeki Dice < 0.5 kesitler: 1; bunlarda ortalama precision 0.86, recall 0.22 (model tümörü küçük bölütlüyor).
- Tümörsüz 441 kesitin 8'inde yanlış pozitif (oran 0.0181); en büyük FP alanları: TCGA_FG_8189_20030516_52 (156 px), TCGA_FG_6690_20020226_37 (99 px), TCGA_DU_7300_19910814_29 (60 px).
- Tümör boyutuna göre Dice: küçük 0.410 (boş tahmin 19/45), orta 0.792, büyük 0.899.
- GT alanı ≥ 1000 px olduğu hâlde tahmini tamamen boş kalan kesit: **0**.

### Kategori başına en kötü örnekler

| Kategori | Kesit | GT (px) | Tahmin (px) | Dice | Precision | Recall | HD95 |
|---|---|---|---|---|---|---|---|
| yanlış negatif (tümörün çoğu kaçırıldı) | TCGA_DU_A5TT_19980318_54 | 567 | 6 | 0.021 | 1.000 | 0.011 | 19.6 |
| yanlış negatif (tümörün çoğu kaçırıldı) | TCGA_DU_7306_19930512_16 | 904 | 24 | 0.052 | 1.000 | 0.027 | 27.9 |
| yanlış negatif (tümörün çoğu kaçırıldı) | TCGA_DU_7300_19910814_13 | 985 | 30 | 0.059 | 1.000 | 0.030 | 27.1 |
| yanlış pozitif (tümörsüz kesit) | TCGA_FG_8189_20030516_52 | 0 | 156 | – | 0.000 | – | – |
| yanlış pozitif (tümörsüz kesit) | TCGA_FG_6690_20020226_37 | 0 | 99 | – | 0.000 | – | – |
| yanlış pozitif (tümörsüz kesit) | TCGA_DU_7300_19910814_29 | 0 | 60 | – | 0.000 | – | – |

## İki ana modelin karşılaştırmalı hata profili

- Dice < 0.5 olan tümörlü kesitler: ikisinde birden **21**, yalnız YOLO11s-seg'de 16, yalnız U-Net+EffB0'de 6. Tahmini boş kalan kesitler: ortak 15, yalnız YOLO11s-seg 18, yalnız U-Net+EffB0 6. Zor kesitlerin önemli bir kısmı ortak (küçük, düşük kontrastlı uç kesitler); YOLO11s-seg'in ek hataları ise büyük ölçüde orta/büyük tümörlü kesitlerin tamamen kaçırılmasından geliyor (aşağıda madde 2).
- Wilcoxon (hasta 3B Dice, n = 17): p = 0.284 (Holm 0.852); kesit Dice (n = 240): p = 0.049 (Holm 0.147). Çoklu karşılaştırma düzeltmesinden sonra ana modeller arasında anlamlı fark yok; kesit düzeyindeki test aynı hastanın kesitlerini bağımsız saydığı için ikincil kabul edilmelidir (ayrıntı `results/stats.csv`).

## Diğer modellerde dikkat çeken durum

- **U-Net+ResNet-50, TCGA_DU_7306_19930512:** 3B Dice 0.19; 13 tümörlü kesitin 8'inde tahmin boş, büyük tümörlü orta kesitlerde bile tümörün küçük bir kısmı bulunuyor. Aynı hastada diğer modeller 0.71–0.80. Model bu hastanın görüntü özelliklerine (yoğunluk/kontrast) genelleme yapamamış; tek bir hasta ResNet-50'nin hasta bazlı ortalamasını 0.83'e çekiyor (medyan 0.87).

## Nitel ızgarada kullanılan kesitler (`qualitative_grid.png`)

| Grup | Kesit | GT alanı (px) | YOLOv8s-seg | YOLO11s-seg | YOLO26s-seg | U-Net+EffB0 | U-Net+R50 |
|---|---|---|---|---|---|---|---|
| İyi | TCGA_FG_6689_20020326_31 | 4812 | 0.836 | 0.949 | 0.960 | 0.975 | 0.972 |
| İyi | TCGA_CS_6290_20000917_8 | 1941 | 0.948 | 0.953 | 0.938 | 0.970 | 0.962 |
| Orta | TCGA_HT_8106_19970727_8 | 822 | 0.807 | 0.787 | 0.790 | 0.860 | 0.823 |
| Orta | TCGA_HT_A616_19991226_20 | 352 | 0.776 | 0.839 | 0.722 | 0.873 | 0.690 |
| Kötü | TCGA_FG_8189_20030516_17 | 898 | 0.679 | 0.771 | 0.791 | 0.000 | 0.710 |
| Kötü | TCGA_DU_8164_19970111_20 | 712 | 0.389 | 0.369 | 0.364 | 0.000 | 0.000 |

## Çıkarımlar

1. Baskın hata türü **yanlış negatif** (tahmin boş). U-Net+EffB0'de kaçırılan tümörler neredeyse tamamen küçük ve tümörün üst/alt uç kesitlerinde. Kesit başına ortalama Dice bu kesitlerde 0 aldığından ortalamayı belirgin biçimde düşürür; hasta bazlı 3B Dice bu kesitlere daha az duyarlıdır.
2. **Büyük tümörün tamamen kaçırılması:** YOLO11s-seg, alanı ≥ 1000 px olan 5 tümörlü kesitte hiç tahmin üretmedi (U-Net+EffB0: 0). Tüm modellerde bu sayı: YOLOv8s-seg 2, YOLO11s-seg 5, YOLO26s-seg 0, U-Net+EffB0 0, U-Net+R50 4; vakalar büyük ölçüde tek hastada (TCGA_DU_7306_19930512) toplanıyor, yani bu hasta veri açısından zor. YOLO'da ek bir mekanizma da var: maske ancak tespit güveni ≥ 0.25 ise oluşur, tespit eşiğin altında kalırsa tümör kısmen değil tamamen kaybolur. U-Net+EffB0'de aynı hastada kısmi maskeler üretiliyor (Dice düşük ama sıfır değil). Bu tür kesitler az sayıda olduğundan hasta 3B Dice ortalamasını sınırlı etkiliyor.
3. Tümör tespit edildiğinde iki yaklaşım da benzer başarıdadır; farklar sınır ayrıntısındadır (YOLO maskeleri düşük çözünürlüklü prototip maskelerden yukarı örneklenir, konturlar daha yuvarlaktır).
4. Tümörsüz kesitlerde yanlış pozitif oranı tüm modellerde %1–2 düzeyindedir; FP alanları küçüktür.
5. 2B kesit bazlı modeller komşu kesit bağlamını kullanmadığından uç kesitlerdeki küçük tümörlerde zorlanıyor; 2.5B (komşu kesitleri kanal olarak verme) veya 3B yaklaşımlar ileriki çalışma olabilir. YOLO için daha düşük güven eşiği doğrulama kümesinde ayarlanabilir (test kümesine dokunmadan).
