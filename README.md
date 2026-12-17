# 🌍 Türkiye Deprem Örüntü Madenciliği (1990–2026)

> **Proje Hakkında:** Bu proje, **Veri Madenciliği** dersi kapsamında gerçek dünya verisi üzerinde uçtan uca bir veri madenciliği süreci geliştirmek amacıyla hazırlanmıştır. Projede 1990–2026 yılları arasında Türkiye ve çevresinde kaydedilen **25.802 gerçek deprem** verisi **Python (`pandas`, `numpy`, `scikit-learn`, `scipy`, `mlxtend`, `matplotlib`, `seaborn`, `plotly`, `folium`, `streamlit`)** kullanılarak işlenmiş; **HDBSCAN** mekânsal kümeleme, **ST-DBSCAN** uzay–zaman sekans madenciliği, **K-Means** profilleme, **Apriori** birliktelik kuralları ve istatistiksel sismoloji yöntemleriyle (Gutenberg–Richter, Gardner–Knopoff, Omori–Utsu) analiz edilerek etkileşimli bir web uygulamasına dönüştürülmüştür.

> **Önemli Not:** Bu projede elde edilen istatistiksel ilişkiler, birliktelik kuralları ve tekrarlanma süreleri geçmiş verideki örüntüleri betimler; **deprem tahmini (zaman/yer öngörüsü) değildir.**

---

## 🎯 Proje Kapsamı ve Veri Madenciliği Yöntemleri

| Alan | Yöntem / Algoritma | Çözdüğü Problem |
| :--- | :--- | :--- |
| **Veri Toplama & Ön İşleme** | USGS FDSN API + GEM Active Faults + `BallTree` (Haversine) | 25.802 depremin temizlenmesi, 486 aktif faya en kısa uzaklık ve sismik enerji hesabı |
| **İstatistiksel Sismoloji** | Gutenberg–Richter (Aki–Utsu MLE), MAXC | Katalog tamamlanma eşiği ($M_c$) ve gerilme göstergesi $b$-değeri kestirimi |
| **Artçı Ayıklama** | Gardner–Knopoff (1974) uzay–zaman penceresi + Båth yasası | Ana şok, öncü ve artçıların ayrıştırılması (declustering) |
| **Mekânsal Kümeleme** | **HDBSCAN** (Haversine metriği, `leaf` seçimi) | Farklı yoğunluktaki fay zonlarını tek parametreyle otomatik keşfetme |
| **Uzay–Zaman Kümeleme** | **ST-DBSCAN** (Birant & Kut, 2007) + **K-Means** (Silhouette) | Deprem sekanslarının tespiti ve *Ana şok–Artçı* vs. *Deprem Fırtınası (Swarm)* profillemesi |
| **Birliktelik Kuralları** | **Apriori** (`mlxtend`) + Poisson Binom Testi (Benjamini–Hochberg FDR) | Sismik zonların eşzamanlı aktivite kuralları ve ardışık tetiklenme hipotez testi |
| **Zaman Serisi / Bozunma** | **Omori–Utsu Yasası** (Ogata MLE, `L-BFGS-B`) | Büyük depremler sonrası artçı bozunma hızı ($p$) ve ilk 10 günle 1 yıllık artçı tahmini |
| **Etkileşimli Ürün** | **Streamlit + Plotly + Folium** | Filtrelenebilir harita, canlı Omori simülatörü ve zaman animasyonlu HTML haritalar |

---

## 📊 Temel Bulgular

### 1. Katalog Özeti ve Aktif Fay Yakınlığı
- **Dönem:** `1990-01-01` – `2026-12-16` (**25.802** temizlenmiş deprem, $M \ge 2.5$)
- **En büyük olay:** **M 7.8** Pazarcık, Kahramanmaraş (`2023-02-06 01:17 UTC`)
- **Aktif fay yakınlığı:** Tüm depremlerin **%58.8'i** GEM veritabanındaki haritalanmış aktif faylara **10 km ve daha yakın** mesafede gerçekleşmiştir (İzmir zonunda %80.2, Çanakkale'de %73.0, Bingöl'de %70.6).

![Türkiye Deprem Merkez Üsleri](reports/figures/01_merkez_usleri.png)

### 2. Veri Kalitesi Bulgusu: 2009 USGS Raporlama Eşiği Kayması ve Gutenberg–Richter
Katalog zaman içinde incelendiğinde **1990–2008** arasında bölgesel ağların aktarımıyla $M_c = 2.9$ iken, **2009 sonrasında** USGS'nin küresel eşiğe geçmesiyle tamamlanma büyüklüğünün $M_c = 4.3$ seviyesine yükseldiği tespit edilmiştir.
- **Homojen dönem ($M \ge 4.3$, $N=3.493$):** $b = 1.18 \pm 0.02$
- **Artçılardan arındırılmış katalog ($M \ge 4.3$, $N=1.305$):** $b = 0.98 \pm 0.03$ — teorik küresel değer olan $b \approx 1.0$ ile birebir örtüşmektedir.
- **Gardner–Knopoff ayıklama:** Olayların **%67.5'i** (17.406) öncü/artçı, **%32.5'i** (8.396) bağımsız/ana şok olarak ayrıştırılmıştır.

![Gutenberg-Richter Karşılaştırması](reports/figures/04_gutenberg_richter.png)

### 3. HDBSCAN ile Keşfedilen 17 Sismik Zon
Sadece ana şok koordinatları üzerinden HDBSCAN algoritması, Anadolu ve Ege'nin bilinen tektonik yapısını (KAF, DAF, Ege graben sistemi, Helenik–Kıbrıs dalma-batma yayı) kendiliğinden **17 sismik zon** olarak ortaya çıkarmıştır:

| Zon | Ana Şok ($M\ge4$) | Maks. $M$ | Ort. Derinlik (km) | Faya $\le10$ km | $b$-değeri |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bingöl** | 153 | 6.7 | 11.3 | %70.6 | 1.01 |
| **Kahramanmaraş** | 102 | 7.8 | 10.5 | %56.9 | 1.27 |
| **Girit** | 91 | 6.5 | 29.7 | %35.2 | 1.18 |
| **Van** | 89 | 7.1 | 16.2 | %38.2 | 1.19 |
| **İzmir** | 86 | 7.0 | 13.8 | %80.2 | 1.03 |
| **Antalya** | 81 | 5.9 | **53.1** *(dalma-batma)* | %6.2 | 1.25 |
| **Rodos-2** | 69 | 6.6 | **85.7** *(derin yay)* | %58.0 | 1.21 |
| **Kıbrıs** | 65 | 6.8 | 30.3 | %40.0 | 1.00 |
| **Çanakkale** | 63 | 6.9 | 15.6 | %73.0 | 1.04 |

![HDBSCAN Sismik Zonlar](reports/figures/05_sismik_zonlar.png)

### 4. ST-DBSCAN Deprem Sekansları
Uzayda **25 km**, zamanda **5 gün** eşikleriyle **147 deprem sekansı** tespit edilmiştir:
- **Deprem Fırtınası (Swarm):** 86 sekans
- **Ana şok–Artçı:** 47 sekans
- **Öncülü Ana şok:** 14 sekans

![ST-DBSCAN Deprem Sekansları](reports/figures/06_deprem_sekanslari.png)

### 5. Birliktelik Kuralları (Apriori) vs. İstatistiksel Tetiklenme Testi
- **Apriori** (aylık pencereler, $M \ge 4.0$ ana şoklar): **7 kural** bulunmuştur (ör. `Rodos-2 → İzmir`, lift = `1.66`, güven = `%29.2`; `Çanakkale → Girit-2`, lift = `1.57`; `Kıbrıs → Antalya`, lift = `1.44`).
- **Ardışık tetiklenme testi** (30 gün içinde $M\ge5 \rightarrow M\ge4$, Benjamini–Hochberg çoklu test düzeltmesi): **$q < 0.05$ düzeyinde anlamlı tetiklenme çifti bulunmamıştır (0 çift).** Bu negatif sonuç, saf eşzamanlılık kurallarının kısa vadeli fiziksel tetiklenme kanıtı olmadığını göstermektedir.

### 6. Omori–Utsu Artçı Bozunması (Büyük Depremler)

| Deprem | $M$ | $p$ (Bozunma Hızı) | $c$ (gün) | Artçı Sayısı ($M \ge M_c$) |
| :--- | :---: | :---: | :---: | :---: |
| **2023 Kahramanmaraş** | 7.8 | 1.24 | 0.135 | 135 ($M\ge4.6$) |
| **1999 İzmit** | 7.6 | 0.83 | 0.005 | 229 ($M\ge2.9$) |
| **2011 Van** | 7.1 | 1.16 | 0.382 | 85 ($M\ge4.4$) |
| **2020 Sisam** | 7.0 | 1.01 | 0.005 | 14 ($M\ge4.4$) |

![2023 Kahramanmaraş Omori-Utsu](reports/figures/07_omori_kahramanmaras.png)

---

## 📁 Proje Yapısı

```text
deprem-oruntu-madenciligi/
├── app/
│   └── streamlit_app.py              # 6 sekmeli etkileşimli Streamlit paneli
├── data/
│   ├── raw/                          # USGS ham deprem kataloğu (CSV)
│   ├── external/                     # Natural Earth sınırları ve GEM aktif fayları (GeoJSON)
│   └── processed/                    # İşlenmiş katalog, zonlar, sekanslar, kurallar, özet JSON
├── notebooks/
│   └── 01_deprem_oruntu_madenciligi.ipynb  # Adım adım keşif ve analiz defteri
├── reports/
│   ├── figures/                      # 8 adet yüksek çözünürlüklü PNG grafik
│   └── maps/                         # Zaman animasyonlu ve ısı haritalı Folium HTML haritalar
├── src/
│   ├── config.py                     # Bölge sınırları, yollar ve sabitler
│   ├── data_loader.py                # USGS API + Natural Earth + GEM fay indirici
│   ├── preprocessing.py              # Temizlik, projeksiyon, fay/şehir mesafesi, enerji
│   ├── seismology.py                 # Gutenberg-Richter, Gardner-Knopoff, Omori-Utsu, Båth
│   ├── clustering.py                 # HDBSCAN zonlar, ST-DBSCAN sekanslar, K-Means profilleme
│   ├── association.py                # Apriori kuralları ve zonlar arası tetiklenme testi
│   ├── visualization.py              # Matplotlib statik figürler + Folium HTML haritalar
│   ├── pipeline.py                   # Uçtan uca analiz hattı
│   └── generate_figures.py           # Rapor grafiklerini üreten betik
├── requirements.txt
└── README.md
```

---

## 🚀 Kurulum ve Çalıştırma

```bash
# 1. Bağımlılıkları kur
pip install -r requirements.txt

# 2. Verileri indir (USGS + Natural Earth + GEM Aktif Faylar)
python -m src.data_loader

# 3. Uçtan uca analiz hattını çalıştır (~12 sn)
python -m src.pipeline

# 4. Statik rapor grafiklerini üret
python -m src.generate_figures

# 5. Etkileşimli Streamlit panelini başlat
streamlit run app/streamlit_app.py
```

Etkileşimli HTML haritalar `reports/maps/zaman_animasyonu.html` ve `reports/maps/isi_haritasi_ve_zonlar.html` dosyalarından doğrudan tarayıcıda açılabilir.

---

## 📚 Veri Kaynakları ve Akademik Referanslar
- **USGS ANSS ComCat:** FDSN Event Web Service (`earthquake.usgs.gov`)
- **GEM Global Active Faults Database:** Styron & Pagani (2020)
- **Gardner & Knopoff (1974):** *Is the sequence of earthquakes in Southern California, with aftershocks removed, Poissonian?* BSSA.
- **Birant & Kut (2007):** *ST-DBSCAN: An algorithm for clustering spatial–temporal data.* Data & Knowledge Engineering.
- **Ogata (1983):** *Estimation of the parameters in the modified Omori formula for aftershock frequencies by the maximum likelihood procedure.* JPE.
