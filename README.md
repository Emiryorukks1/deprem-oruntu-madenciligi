# 🌍 Türkiye Deprem Örüntü Madenciliği (1990–2026)

[![Canlı Demo](https://img.shields.io/badge/🚀_Canlı_Demo-Streamlit_App-FF4B4B?style=for-the-badge)](https://veri-madenciligi-deprem-oruntu-uneyfpsw5m7rmebzrwjhyq.streamlit.app/)
[![CI](https://github.com/Emiryorukks1/veri-madenciligi-deprem-oruntu/actions/workflows/ci.yml/badge.svg)](https://github.com/Emiryorukks1/veri-madenciligi-deprem-oruntu/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)

> **Proje Hakkında:** Bu proje, **Veri Madenciliği** dersi kapsamında gerçek dünya verisi üzerinde uçtan uca bir veri madenciliği süreci kurgulamak amacıyla geliştirilmiştir. Projede 1990–2026 yılları arasında Türkiye ve çevresinde kaydedilen **25.802 gerçek deprem** verisi; **Python (`pandas`, `scikit-learn`, `scipy`, `mlxtend`, `plotly`, `folium`, `streamlit`, `pytest`)** kullanılarak temizlenmiş, **HDBSCAN / DBSCAN / K-Means / GMM** kümeleme karşılaştırmaları, **ST-DBSCAN** uzay–zaman sekans madenciliği, **Apriori** birliktelik kuralları, **Extra Trees / Random Forest / Logistic Regression / HistGradientBoosting** ile gözetimli artçı riski tahmini, **Isolation Forest & LOF** anomali tespiti ve istatistiksel sismoloji yasalarıyla analiz edilmiştir. Tüm veri ve algoritmalar otomatik birim testleri (`pytest`) ve GitHub Actions CI ile doğrulanmaktadır.

> **Bilimsel Not:** Bu projede elde edilen istatistiksel ilişkiler, birliktelik kuralları ve risk skorları geçmiş verideki örüntüleri betimler; **deprem tahmini (yer/zaman öngörüsü) değildir.**

---

## 🎯 Yöntemler ve Doğrulama Çerçevesi

| Aşama | Yöntem / Algoritma | Doğrulama / Test Yöntemi |
| :--- | :--- | :--- |
| **Veri Toplama & Ön İşleme** | USGS FDSN API + GEM Active Faults + `BallTree` | Şema, koordinat/derinlik sınırları ve tekillik testleri (`pytest`) |
| **İstatistiksel Sismoloji** | Gutenberg–Richter (Aki–Utsu MLE), Gardner–Knopoff, Båth | Sentetik veriyle $b$-değeri geri kazanım testi; 2009 eşik kayması analizi |
| **Mekânsal Kümeleme** | **HDBSCAN** vs. **DBSCAN**, **K-Means**, **GMM** | Silhouette, Davies–Bouldin, Calinski–Harabasz + ARI duyarlılık analizi |
| **Uzay–Zaman Kümeleme** | **ST-DBSCAN** (Birant & Kut, 2007) + **K-Means** | Silhouette ile $k$ seçimi; `eps_km` / `eps_days` duyarlılık taraması |
| **Birliktelik & Etkileşim** | **Apriori** (`mlxtend`) + Poisson Binom Testi | Benjamini–Hochberg (FDR) çoklu hipotez testi düzeltmesi |
| **Gözetimli ML** | **Extra Trees**, **Random Forest**, **LogReg**, **HGB**, **Dummy** | Veri sızıntısız kronolojik `TimeSeriesSplit` (5 kat) + son %20 test seti + Permütasyon Önemi |
| **Anomali Tespiti** | **Isolation Forest** + **Local Outlier Factor (LOF)** | Uzlaşı (consensus) anomalileri ve tarihsel $M \ge 6.5$ yakalama oranı |
| **Artçı Bozunma & Hata Analizi** | **Omori–Utsu** (Ogata MLE, `L-BFGS-B`) | İlk 10 gün → 30/90/180/365. gün ileriye dönük testi + ikincil şok hata analizi |
| **Etkileşimli Ürün** | **Streamlit (9 sekme) + Plotly + Folium + Docker** | Canlı USGS akışı, interaktif artçı riski hesaplayıcı ve tek komutla Docker kurulumu |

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

### 3. Sismik Zon Keşfi ve Kümeleme Algoritmaları Karşılaştırması
Yalnızca ana şok koordinatlarından **HDBSCAN (`leaf`)** algoritması Türkiye ve çevresindeki **17 sismik zonu** (Bingöl, Kahramanmaraş, İzmir, Van, Çanakkale, Antalya, Kıbrıs, Rodos, Girit vb.) otomatik olarak ortaya çıkarmıştır. 5 yöntem aynı veri üzerinde kıyaslandığında HDBSCAN tüm metriklerde en iyi ayrışmayı sağlamıştır:

| Algoritma | Zon Sayısı | Gürültü (%) | Silhouette (↑) | Davies–Bouldin (↓) | Calinski–Harabasz (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **HDBSCAN (`leaf`, mcs=35)** | **17** | 48.3 | **0.540** | **0.606** | **5266.6** |
| HDBSCAN (`eom`, mcs=35) | 6 | 15.0 | 0.498 | 0.481 | 1443.2 |
| K-Means (`k=17`) | 17 | 0.0 | 0.407 | 0.776 | 5010.7 |
| GMM (`k=17`) | 17 | 0.0 | 0.377 | 0.815 | 4132.7 |
| DBSCAN (`eps=45km`) | 12 | 9.4 | 0.030 | 0.813 | 730.3 |

*Duyarlılık analizi:* `min_cluster_size` 30–45 aralığında değiştirildiğinde referans kümelemeyle uyum **ARI = 0.904 – 0.946** olarak kalmaktadır.

![HDBSCAN Sismik Zonlar](reports/figures/05_sismik_zonlar.png)
![Kümeleme Karşılaştırması ve Duyarlılık](reports/figures/09_kumeleme_karsilastirma.png)

### 4. Gözetimli ML: 30 Günlük Büyük Artçı Riski Tahmini (Veri Sızıntısız)
**Problem:** Homojen katalogdaki ($M \ge 4.3$) bir ana şokun ardından yalnızca **ilk 24 saatte** gözlenen özelliklere bakarak, 1–30. günler arasında aynı bölgede en az bir $M \ge 4.3$ artçı olup olmayacağını tahmin etmek.
- **Doğrulama:** 5 katlı kronolojik `TimeSeriesSplit` + son %20 gelecek zaman test seti (sıfır gelecek verisi sızıntısı).

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Brier (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extra Trees** | **0.838** | **0.582** | **0.849** | **0.598** | **0.500** | 0.146 |
| Logistic Regression | 0.833 | 0.507 | 0.830 | 0.524 | 0.442 | 0.171 |
| Random Forest | 0.829 | 0.554 | 0.817 | 0.546 | 0.493 | **0.122** |
| HistGradientBoosting | 0.816 | 0.463 | 0.766 | 0.491 | 0.434 | 0.134 |
| Taban (Dummy) | 0.500 | 0.105 | 0.500 | 0.141 | 0.000 | 0.123 |

*Açıklanabilirlik (Permütasyon Önemi):* En belirleyici 3 öznitelik **ana şok büyüklüğü (`main_mag`)**, **ilk 24 saatteki en büyük artçı (`max_after_24h`)** ve **ilk 24 saatte açığa çıkan toplam enerji (`energy_24h_log`)** olmuştur — sismoloji fiziğiyle tamamen uyumludur.

![ML Model Karşılaştırması ve Öznitelik Önemi](reports/figures/10_ml_model_karsilastirma.png)

### 5. Haftalık Sismik Anomali Tespiti (`IsolationForest` ∩ `LOF`)
1990–2026 arasındaki 1.929 haftalık homojen ($M \ge 4.3$) aktivite serisinde **Isolation Forest** ve **LOF** birlikte çalıştırılmıştır:
- **Uzlaşı anomalisi:** 12 olağandışı aktivite haftası
- **Tarihsel doğrulama:** $M \ge 6.5$ büyük deprem içeren **14 haftanın 14'ü (%100)** Isolation Forest tarafından otomatik anomali olarak yakalanmıştır.

![Haftalık Sismik Anomali Tespiti](reports/figures/11_anomali_tespiti.png)

### 6. ST-DBSCAN Sekansları, Birliktelik Kuralları ve Omori–Utsu Hata Analizi
- **ST-DBSCAN (25 km, 5 gün):** **147 deprem sekansı** (*86 Deprem Fırtınası / Swarm*, *47 Ana şok–Artçı*, *14 Öncülü Ana şok*).
- **Apriori vs. Hipotez Testi:** Aylık pencerelerde **7 birliktelik kuralı** (`Rodos-2 → İzmir`, lift `1.66`; `Çanakkale → Girit-2`, lift `1.57`) bulunmuş; ancak Benjamini–Hochberg FDR düzeltmeli Poisson testinde **$q < 0.05$ düzeyinde 0 anlamlı tetiklenme çifti** çıkmıştır (*korelasyon ≠ nedensellik*).
- **Omori–Utsu Hata Analizi:** 1999 İzmit ($p=0.83$) ve 2023 Kahramanmaraş ($p=1.24$) depremlerinde ilk 10 günle yapılan 1 yıllık tahminlerin eksik kalmasının temel nedeni, pencere içinde gerçekleşen **ikincil büyük şoklardır** (1999'da 87. günde **Düzce M7.2**; 2023'te 9. saatte **Elbistan M7.5** ve 14. günde **Hatay M6.4**).

![Omori-Utsu Hata Analizi](reports/figures/12_omori_hata_analizi.png)

---

## 📁 Proje Yapısı

```text
deprem-oruntu-madenciligi/
├── .github/workflows/ci.yml          # GitHub Actions otomatik test hattı
├── app/
│   └── streamlit_app.py              # 7 sekmeli etkileşimli Streamlit paneli
├── data/
│   ├── raw/                          # USGS ham deprem kataloğu (CSV)
│   ├── external/                     # Natural Earth sınırları ve GEM aktif fayları (GeoJSON)
│   └── processed/                    # İşlenmiş katalog, zonlar, sekanslar, ML ve benchmark çıktıları
├── notebooks/
│   └── 01_deprem_oruntu_madenciligi.ipynb  # Adım adım analiz defteri
├── reports/
│   ├── figures/                      # 12 adet yüksek çözünürlüklü PNG grafik
│   └── maps/                         # Zaman animasyonlu ve ısı haritalı Folium HTML haritalar
├── src/
│   ├── config.py                     # Bölge sınırları, yollar ve sabitler
│   ├── data_loader.py                # USGS API + Natural Earth + GEM fay indirici
│   ├── preprocessing.py              # Temizlik, projeksiyon, fay/şehir mesafesi, enerji
│   ├── seismology.py                 # Gutenberg-Richter, Gardner-Knopoff, Omori-Utsu, Båth
│   ├── clustering.py                 # HDBSCAN zonlar, ST-DBSCAN sekanslar, K-Means profilleme
│   ├── association.py                # Apriori kuralları ve zonlar arası tetiklenme testi
│   ├── evaluation.py                 # Kümeleme karşılaştırması, duyarlılık ve Omori hata analizi
│   ├── modeling.py                   # Gözetimli ML (artçı riski) ve haftalık anomali tespiti
│   ├── visualization.py              # Matplotlib statik figürler + Folium HTML haritalar
│   ├── pipeline.py                   # Uçtan uca analiz hattı
│   └── generate_figures.py           # 12 rapor grafiğini üreten betik
├── tests/                            # pytest birim, veri kalitesi ve veri sızıntısı testleri
├── requirements.txt
└── README.md
```

---

## 🚀 Kurulum, Çalıştırma ve Testler

```bash
# 1. Bağımlılıkları kur
pip install -r requirements.txt

# 2. Verileri indir (USGS + Natural Earth + GEM Aktif Faylar)
python -m src.data_loader

# 3. Uçtan uca analiz ve ML hattını çalıştır
python -m src.pipeline

# 4. 12 adet statik rapor grafiğini üret
python -m src.generate_figures

# 5. Birim, veri kalitesi ve veri sızıntısı testlerini çalıştır
pytest -v

# 6. Etkileşimli Streamlit panelini başlat
streamlit run app/streamlit_app.py

# Alternatif: Docker ile tek komutta çalıştır
docker build -t deprem-oruntu-madenciligi .
docker run -p 8501:8501 deprem-oruntu-madenciligi
```

---

## 📚 Veri Kaynakları ve Akademik Referanslar
- **USGS ANSS ComCat:** FDSN Event Web Service (`earthquake.usgs.gov`)
- **GEM Global Active Faults Database:** Styron & Pagani (2020)
- **Gardner & Knopoff (1974):** *Is the sequence of earthquakes in Southern California, with aftershocks removed, Poissonian?* BSSA.
- **Birant & Kut (2007):** *ST-DBSCAN: An algorithm for clustering spatial–temporal data.* Data & Knowledge Engineering.
- **Ogata (1983):** *Estimation of the parameters in the modified Omori formula for aftershock frequencies by the maximum likelihood procedure.* JPE.
