"""Proje genel ayarları: dosya yolları, bölge sınırları ve sabitler."""
from pathlib import Path

# --------------------------------------------------------------------------
# Dosya yolları
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MAPS_DIR = REPORTS_DIR / "maps"
MODELS_DIR = ROOT / "models"

RAW_CATALOG = RAW_DIR / "usgs_turkiye_katalog.csv"
PROCESSED_CATALOG = PROCESSED_DIR / "katalog_islenmis.csv"
SEQUENCES_FILE = PROCESSED_DIR / "deprem_sekanslari.csv"
ZONES_FILE = PROCESSED_DIR / "sismik_zonlar.csv"
RULES_FILE = PROCESSED_DIR / "birliktelik_kurallari.csv"
SUMMARY_FILE = PROCESSED_DIR / "ozet_metrikler.json"
COUNTRIES_FILE = EXTERNAL_DIR / "ulkeler.geojson"
FAULTS_FILE = EXTERNAL_DIR / "aktif_faylar.geojson"
AFTERSHOCK_MODEL_FILE = MODELS_DIR / "aftershock_risk_model.joblib"

for _d in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR, FIGURES_DIR, MAPS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Çalışma alanı (Türkiye ve yakın çevresi)
# --------------------------------------------------------------------------
BBOX = dict(min_lat=34.0, max_lat=43.0, min_lon=25.0, max_lon=45.0)
START_YEAR = 1990
MIN_MAGNITUDE = 2.5

# Veri kaynakları
USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
COUNTRIES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/"
    "geojson/ne_50m_admin_0_countries.geojson"
)
FAULTS_URL = (
    "https://raw.githubusercontent.com/GEMScienceTools/gem-global-active-faults/"
    "master/geojson/gem_active_faults_harmonized.geojson"
)

EARTH_RADIUS_KM = 6371.0088

# Zon isimlendirmesi için referans şehirler (enlem, boylam)
REFERENCE_CITIES = {
    "İstanbul": (41.01, 28.98), "Bursa": (40.19, 29.06), "İzmit": (40.77, 29.92),
    "Düzce": (40.84, 31.16), "Çanakkale": (40.15, 26.41), "Balıkesir": (39.65, 27.88),
    "İzmir": (38.42, 27.14), "Manisa": (38.61, 27.43), "Aydın": (37.85, 27.85),
    "Muğla": (37.22, 28.36), "Denizli": (37.78, 29.09), "Afyon": (38.76, 30.54),
    "Kütahya": (39.42, 29.98), "Antalya": (36.90, 30.70), "Isparta": (37.76, 30.55),
    "Konya": (37.87, 32.48), "Ankara": (39.93, 32.86), "Çankırı": (40.60, 33.61),
    "Çorum": (40.55, 34.95), "Tokat": (40.31, 36.55), "Sivas": (39.75, 37.02),
    "Erzincan": (39.75, 39.49), "Erzurum": (39.90, 41.27), "Kars": (40.60, 43.10),
    "Van": (38.50, 43.38), "Bingöl": (38.88, 40.50), "Muş": (38.74, 41.49),
    "Elazığ": (38.67, 39.22), "Malatya": (38.35, 38.31), "Adıyaman": (37.76, 38.28),
    "Kahramanmaraş": (37.58, 36.94), "Gaziantep": (37.07, 37.38), "Hatay": (36.20, 36.16),
    "Adana": (37.00, 35.32), "Mersin": (36.80, 34.64), "Kayseri": (38.73, 35.48),
    "Samsun": (41.29, 36.33), "Trabzon": (41.00, 39.72), "Diyarbakır": (37.91, 40.24),
    "Hakkari": (37.57, 43.74), "Siirt": (37.93, 41.94),
    # Komşu bölgeler
    "Atina": (37.98, 23.73), "Selanik": (40.64, 22.94), "Girit": (35.24, 24.90),
    "Rodos": (36.43, 28.22), "Sisam": (37.75, 26.97), "Midilli": (39.11, 26.55),
    "Kıbrıs": (35.17, 33.36), "Tebriz": (38.08, 46.29), "Urmiye": (37.55, 45.08),
    "Erivan": (40.18, 44.51), "Tiflis": (41.72, 44.79), "Halep": (36.20, 37.16),
    "Musul": (36.34, 43.13), "Sofya": (42.70, 23.32), "Varna": (43.21, 27.91),
}

PLOT_STYLE = dict(dpi=150, figsize=(11, 7))
