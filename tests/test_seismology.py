"""Sismoloji ve mesafe algoritmalarının matematiksel doğrulama testleri."""
import numpy as np
import pandas as pd

from src import seismology as S
from src.preprocessing import haversine_km


def test_haversine_known_distance():
    # İstanbul (41.01, 28.98) – Ankara (39.93, 32.86) ≈ 350 km
    d = haversine_km(41.01, 28.98, 39.93, 32.86)
    assert 340.0 < d < 360.0


def test_gutenberg_richter_recovers_synthetic_b():
    """Sentetik üstel büyüklük verisinden (gerçek b=1.0) doğru b-değerini geri bulmalı."""
    rng = np.random.default_rng(42)
    b_true = 1.0
    mc_true = 3.0
    # Gerçek kataloglar gibi 0.1 aralığına yuvarlanmış (mc - 0.05 tabanlı) sentetik veri
    mags = (mc_true - 0.05) + rng.exponential(scale=np.log10(np.e) / b_true, size=5000)
    mags = np.round(mags, 1)
    gr = S.gutenberg_richter(mags, mc=mc_true)
    assert abs(gr.b - b_true) < 0.05
    assert gr.n == len(mags)


def test_omori_recovers_decay_parameters():
    """Sentetik Omori-Utsu serisinden p parametresini makul hata payıyla geri bulmalı."""
    rng = np.random.default_rng(7)
    p_true, c_true = 1.1, 0.1
    # Ters dönüşüm örneklemesi: F(t) ∝ (t+c)^(1-p) - c^(1-p)
    t_end = 100.0
    u = rng.uniform(0, 1, size=600)
    a = c_true ** (1 - p_true)
    b = (t_end + c_true) ** (1 - p_true)
    t = (a + u * (b - a)) ** (1 / (1 - p_true)) - c_true
    fit = S.fit_omori(t, t_start=0.0, t_end=t_end)
    assert abs(fit.p - p_true) < 0.18
    assert fit.expected_count(0, t_end) > 0


def test_gardner_knopoff_identifies_mainshock_and_aftershocks():
    """Tek bir büyük ana şok + yakın artçılarını tek kümede toplamalı."""
    df = pd.DataFrame({
        "id": ["m1", "a1", "a2", "ind"],
        "time": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 12:00", "2020-01-03 00:00", "2022-03-11 00:00"], utc=True),
        "t_days": [100.0, 100.5, 102.0, 800.0],
        "latitude": [38.0, 38.05, 38.1, 41.0],
        "longitude": [37.0, 37.05, 37.08, 29.0],
        "mag": [6.5, 4.8, 4.2, 5.0],
    })
    out = S.decluster_gardner_knopoff(df)
    assert out.loc[out["id"] == "m1", "is_mainshock"].iloc[0]
    assert not out.loc[out["id"] == "a1", "is_mainshock"].iloc[0]
    assert not out.loc[out["id"] == "a2", "is_mainshock"].iloc[0]
    assert out.loc[out["id"] == "ind", "is_mainshock"].iloc[0]
    assert out.loc[out["id"] == "a1", "event_role"].iloc[0] == "Artçı"
