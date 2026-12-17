"""Kümeleme analizleri.

1. **Sismik zon keşfi** - HDBSCAN (haversine) ile ana şokların mekânsal yoğunluk kümeleri
2. **Deprem sekansı tespiti** - ST-DBSCAN (uzay-zaman yoğunluk tabanlı kümeleme)
3. **Sekans profilleme** - sekans özellikleri üzerinde K-Means + Silhouette
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C
from .preprocessing import haversine_km, nearest_city
from .seismology import gutenberg_richter

# --------------------------------------------------------------------------
# 1) Sismik zonlar
# --------------------------------------------------------------------------

def find_seismic_zones(df: pd.DataFrame, min_mag: float = 4.0, min_cluster_size: int = 35,
                       min_samples: int = 8) -> pd.DataFrame:
    """Artçılardan arındırılmış katalog üzerinde HDBSCAN ile sismik zonlar.

    DBSCAN'in aksine HDBSCAN farklı yoğunluktaki kümeleri tek parametreyle bulabilir;
    Türkiye'de hem çok aktif (Ege) hem seyrek (İç Anadolu) bölgeler olduğu için uygundur.
    `leaf` seçimi, büyük bölgelerin tek kümede birleşmesi yerine yerel fay zonlarını ayırır.
    """
    d = df[(df["is_mainshock"]) & (df["mag"] >= min_mag)].copy()
    X = np.radians(d[["latitude", "longitude"]].to_numpy())
    model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples,
                    metric="haversine", cluster_selection_method="leaf", copy=True)
    d["zone"] = model.fit_predict(X)
    d["zone_prob"] = model.probabilities_
    return d


def zone_summary(zoned: pd.DataFrame, full: pd.DataFrame, mc: float) -> tuple[pd.DataFrame, dict]:
    """Zon istatistikleri + okunabilir zon isimleri."""
    rows = []
    for z, g in zoned[zoned["zone"] >= 0].groupby("zone"):
        lat, lon = g["latitude"].median(), g["longitude"].median()
        rows.append(dict(zone=z, lat=lat, lon=lon, n_mainshocks=len(g), max_mag=g["mag"].max(),
                         mean_depth=g["depth"].mean(),
                         near_fault_pct=100 * (g["fault_dist_km"] <= 10).mean()))
    zs = pd.DataFrame(rows)
    cities, _ = nearest_city(zs["lat"], zs["lon"])
    names, seen = [], {}
    for c in cities:
        seen[c] = seen.get(c, 0) + 1
        names.append(c if seen[c] == 1 else f"{c}-{seen[c]}")
    zs["name"] = names

    # Her zon için tüm katalogdan (artçılar dahil) b-değeri: zonun dışbükey bölgesine yakın olaylar
    b_vals = []
    for _, r in zs.iterrows():
        pts = zoned[zoned["zone"] == r["zone"]]
        radius = np.percentile(haversine_km(r["lat"], r["lon"], pts["latitude"], pts["longitude"]), 90)
        near = full[haversine_km(r["lat"], r["lon"], full["latitude"], full["longitude"]) <= radius]
        m = near.loc[near["mag"] >= mc, "mag"].to_numpy()
        b_vals.append(gutenberg_richter(m, mc=mc).b if len(m) >= 50 else np.nan)
    zs["b_value"] = b_vals
    zs = zs.sort_values("n_mainshocks", ascending=False).reset_index(drop=True)
    return zs, dict(zip(zs["zone"], zs["name"]))


# --------------------------------------------------------------------------
# 2) ST-DBSCAN ile deprem sekansları
# --------------------------------------------------------------------------

def st_dbscan(df: pd.DataFrame, eps_km: float = 25.0, eps_days: float = 5.0,
              min_samples: int = 8) -> np.ndarray:
    """Uzay-zaman DBSCAN (Birant & Kut, 2007 yaklaşımı).

    Her eksen kendi eşiğine bölünerek ölçeklenir ve Chebyshev metriği kullanılır;
    böylece iki olay ancak |Δx|≤eps_km, |Δy|≤eps_km ve |Δt|≤eps_days ise komşu sayılır.
    """
    X = np.c_[df["x_km"] / eps_km, df["y_km"] / eps_km, df["t_days"] / eps_days]
    return DBSCAN(eps=1.0, min_samples=min_samples, metric="chebyshev",
                  algorithm="kd_tree").fit_predict(X)


def sequence_features(df: pd.DataFrame, label_col: str = "st_cluster") -> pd.DataFrame:
    """Her sekans için özellik vektörü (profilleme ve sınıflandırma için)."""
    rows = []
    for k, g in df[df[label_col] >= 0].groupby(label_col):
        g = g.sort_values("t_days")
        mags = np.sort(g["mag"].to_numpy())[::-1]
        imax = g["mag"].to_numpy().argmax()
        t0, t1 = g["t_days"].iloc[0], g["t_days"].iloc[-1]
        dur = max(t1 - t0, 1e-3)
        lat_c, lon_c = g["latitude"].median(), g["longitude"].median()
        spread = haversine_km(lat_c, lon_c, g["latitude"], g["longitude"])
        rows.append(dict(
            sequence=k, start=g["time"].iloc[0], end=g["time"].iloc[-1],
            lat=lat_c, lon=lon_c, n_events=len(g), duration_days=dur,
            max_mag=mags[0], mag_gap=mags[0] - mags[1] if len(mags) > 1 else 0.0,
            # En büyük olayın sekans içindeki göreli zamanı: 0 = başta (ana şok), 1 = sonda
            max_rel_time=(g["t_days"].iloc[imax] - t0) / dur,
            # En büyük olaydan önce gelen olayların oranı (öncü aktivitesi)
            pre_max_frac=imax / len(g),
            spread_km=float(np.percentile(spread, 90)),
            mean_depth=g["depth"].mean(),
            rate_per_day=len(g) / dur,
            energy_J=g["energy_J"].sum(),
        ))
    seq = pd.DataFrame(rows)
    seq["region"], _ = nearest_city(seq["lat"], seq["lon"])
    # Fiziksel kurala dayalı etiket (Mogi, 1963 sınıflaması basitleştirilmiş)
    seq["rule_type"] = np.select(
        [(seq["pre_max_frac"] <= 0.15) & (seq["mag_gap"] >= 0.5),
         (seq["pre_max_frac"] > 0.15) & (seq["pre_max_frac"] <= 0.5) & (seq["mag_gap"] >= 0.5)],
        ["Ana şok-Artçı", "Öncülü Ana şok"], default="Deprem Fırtınası (Swarm)")
    return seq


# --------------------------------------------------------------------------
# 3) Sekans profilleme
# --------------------------------------------------------------------------

PROFILE_FEATURES = ["log_n", "log_duration", "max_mag", "mag_gap", "pre_max_frac",
                    "log_spread", "mean_depth", "log_rate"]


def _profile_matrix(seq: pd.DataFrame) -> np.ndarray:
    f = pd.DataFrame({
        "log_n": np.log10(seq["n_events"]),
        "log_duration": np.log10(seq["duration_days"] + 0.01),
        "max_mag": seq["max_mag"], "mag_gap": seq["mag_gap"],
        "pre_max_frac": seq["pre_max_frac"],
        "log_spread": np.log10(seq["spread_km"] + 1),
        "mean_depth": seq["mean_depth"],
        "log_rate": np.log10(seq["rate_per_day"]),
    })
    return StandardScaler().fit_transform(f[PROFILE_FEATURES])


def choose_k(seq: pd.DataFrame, k_range=range(2, 9), seed: int = 42) -> pd.DataFrame:
    X = _profile_matrix(seq)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
        rows.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_)))
    return pd.DataFrame(rows)


def profile_sequences(seq: pd.DataFrame, k: int, seed: int = 42) -> pd.DataFrame:
    seq = seq.copy()
    X = _profile_matrix(seq)
    seq["profile"] = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(X)
    return seq
