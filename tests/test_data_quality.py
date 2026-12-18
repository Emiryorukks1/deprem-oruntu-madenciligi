"""İşlenmiş katalog ve çıktı dosyaları için veri kalitesi ve şema testleri."""
import json

import pandas as pd

from src import config as C


def test_processed_catalog_schema_and_bounds():
    assert C.PROCESSED_CATALOG.exists(), "İşlenmiş katalog bulunamadı"
    df = pd.read_csv(C.PROCESSED_CATALOG)
    required = {
        "id", "time", "latitude", "longitude", "depth", "mag",
        "fault_dist_km", "energy_J", "is_mainshock", "event_role", "zone", "zone_name",
    }
    assert required.issubset(df.columns)
    assert len(df) > 10000
    assert df["id"].is_unique
    assert df["latitude"].between(C.BBOX["min_lat"], C.BBOX["max_lat"]).all()
    assert df["longitude"].between(C.BBOX["min_lon"], C.BBOX["max_lon"]).all()
    assert (df["depth"] >= 0).all()
    assert (df["mag"] >= C.MIN_MAGNITUDE).all()
    assert df["energy_J"].gt(0).all()


def test_summary_metrics_integrity():
    assert C.SUMMARY_FILE.exists()
    s = json.loads(C.SUMMARY_FILE.read_text(encoding="utf-8"))
    assert 0.5 < s["gutenberg_richter"]["b"] < 2.0
    assert 0.5 < s["gutenberg_richter_declustered"]["b"] < 2.0
    assert s["n_zones"] >= 5
    assert s["n_sequences"] >= 20
    assert "ml_aftershock" in s
    assert 0.5 < s["ml_aftershock"]["best_test_roc_auc"] <= 1.0
