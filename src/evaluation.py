"""Değerlendirme, algoritma karşılaştırması, duyarlılık ve hata analizi modülü.

1. Kümeleme karşılaştırması: HDBSCAN vs DBSCAN vs K-Means vs GMM
   (Silhouette, Davies-Bouldin, Calinski-Harabasz, gürültü oranı)
2. Hiperparametre duyarlılık analizi (HDBSCAN min_cluster_size & ST-DBSCAN eps_km/eps_days)
3. Omori-Utsu hata analizi: ikincil büyük şokların (1999 Düzce M7.2, 2023 Elbistan M7.5 & Hatay M6.4)
   tek-ana-şok modelinde yarattığı eksik tahminin nicel analizi
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from . import clustering as CL
from . import config as C
from . import seismology as S
from .preprocessing import haversine_km


def _cluster_metrics(X_km: np.ndarray, labels: np.ndarray, name: str) -> dict:
    mask = labels >= 0
    n_clusters = len(set(labels) - {-1})
    noise_pct = 100.0 * (~mask).mean()
    if n_clusters >= 2 and mask.sum() > n_clusters:
        sil = float(silhouette_score(X_km[mask], labels[mask]))
        db = float(davies_bouldin_score(X_km[mask], labels[mask]))
        ch = float(calinski_harabasz_score(X_km[mask], labels[mask]))
    else:
        sil, db, ch = np.nan, np.nan, np.nan
    return dict(
        algorithm=name,
        n_clusters=int(n_clusters),
        noise_pct=round(noise_pct, 1),
        silhouette=round(sil, 3) if np.isfinite(sil) else np.nan,
        davies_bouldin=round(db, 3) if np.isfinite(db) else np.nan,
        calinski_harabasz=round(ch, 1) if np.isfinite(ch) else np.nan,
    )


def benchmark_clustering(df: pd.DataFrame, min_mag: float = 4.0, seed: int = 42) -> pd.DataFrame:
    """Ana şoklar (M>=min_mag) üzerinde 4 farklı kümeleme algoritmasını kıyaslar."""
    d = df[(df["is_mainshock"]) & (df["mag"] >= min_mag)].copy()
    X_rad = np.radians(d[["latitude", "longitude"]].to_numpy())
    X_km = d[["x_km", "y_km"]].to_numpy()

    rows = []

    # 1) HDBSCAN (haversine, leaf) - seçili yöntem
    lbl_hdb = HDBSCAN(
        min_cluster_size=35, min_samples=8, metric="haversine",
        cluster_selection_method="leaf", copy=True,
    ).fit_predict(X_rad)
    rows.append(_cluster_metrics(X_km, lbl_hdb, "HDBSCAN (leaf, mcs=35)"))
    k_ref = max(len(set(lbl_hdb) - {-1}), 5)

    # 2) HDBSCAN (eom)
    lbl_eom = HDBSCAN(
        min_cluster_size=35, min_samples=8, metric="haversine",
        cluster_selection_method="eom", copy=True,
    ).fit_predict(X_rad)
    rows.append(_cluster_metrics(X_km, lbl_eom, "HDBSCAN (eom, mcs=35)"))

    # 3) DBSCAN (haversine, eps=45 km)
    lbl_db = DBSCAN(
        eps=45.0 / C.EARTH_RADIUS_KM, min_samples=10, metric="haversine",
    ).fit_predict(X_rad)
    rows.append(_cluster_metrics(X_km, lbl_db, "DBSCAN (eps=45km)"))

    # 4) K-Means (k = HDBSCAN küme sayısı)
    lbl_km = KMeans(n_clusters=k_ref, n_init=20, random_state=seed).fit_predict(X_km)
    rows.append(_cluster_metrics(X_km, lbl_km, f"K-Means (k={k_ref})"))

    # 5) Gaussian Mixture Model (k = HDBSCAN küme sayısı)
    lbl_gmm = GaussianMixture(n_components=k_ref, covariance_type="full", random_state=seed).fit_predict(X_km)
    rows.append(_cluster_metrics(X_km, lbl_gmm, f"GMM (k={k_ref})"))

    return pd.DataFrame(rows)


def sensitivity_hdbscan(df: pd.DataFrame, min_mag: float = 4.0,
                        mcs_values=(20, 25, 30, 35, 45, 60)) -> pd.DataFrame:
    """HDBSCAN min_cluster_size değişimine karşı kararlılık (ARI + küme sayısı + Silhouette)."""
    d = df[(df["is_mainshock"]) & (df["mag"] >= min_mag)].copy()
    X_rad = np.radians(d[["latitude", "longitude"]].to_numpy())
    X_km = d[["x_km", "y_km"]].to_numpy()

    ref_lbl = HDBSCAN(
        min_cluster_size=35, min_samples=8, metric="haversine",
        cluster_selection_method="leaf", copy=True,
    ).fit_predict(X_rad)

    rows = []
    for mcs in mcs_values:
        lbl = HDBSCAN(
            min_cluster_size=mcs, min_samples=8, metric="haversine",
            cluster_selection_method="leaf", copy=True,
        ).fit_predict(X_rad)
        m = _cluster_metrics(X_km, lbl, f"mcs={mcs}")
        m["min_cluster_size"] = mcs
        m["ari_vs_ref"] = round(float(adjusted_rand_score(ref_lbl, lbl)), 3)
        rows.append(m)
    return pd.DataFrame(rows)


def sensitivity_stdbscan(df: pd.DataFrame, min_mag: float = 3.0) -> pd.DataFrame:
    """ST-DBSCAN uzay/zaman penceresi duyarlılık analizi."""
    dc = df[df["mag"] >= min_mag].copy()
    rows = []
    for eps_km in (15.0, 25.0, 35.0):
        for eps_days in (3.0, 5.0, 7.0):
            lbl = CL.st_dbscan(dc, eps_km=eps_km, eps_days=eps_days, min_samples=8)
            n_seq = len(set(lbl) - {-1})
            clustered_pct = 100.0 * (lbl >= 0).mean()
            rows.append(dict(
                eps_km=eps_km, eps_days=eps_days,
                n_sequences=int(n_seq), clustered_pct=round(clustered_pct, 1),
            ))
    return pd.DataFrame(rows)


def omori_error_analysis(df: pd.DataFrame, main_id: str, radius_km: float,
                         days: float = 365, train_days: float = 10) -> dict:
    """Omori eksik tahmininin nedenini (ikincil büyük şoklar M>=6.0) nicel olarak analiz eder."""
    main = df.loc[df["id"] == main_id].iloc[0]
    aft = S.aftershock_sequence(df, main_id, radius_km=radius_km, days=days)
    mc_seq = S.magnitude_of_completeness(aft["mag"].to_numpy())
    aft_c = aft[aft["mag"] >= mc_seq].copy()
    t = aft_c["t_after"].to_numpy()

    fit_train = S.fit_omori(t[t <= train_days], t_start=0.1, t_end=train_days)
    obs_post = int((t > train_days).sum())
    pred_post = float(fit_train.expected_count(train_days, days))

    # Pencere içindeki ikincil büyük şoklar (M >= 6.0)
    sec = aft[aft["mag"] >= 6.0].sort_values("t_after")
    secondary_events = [
        dict(
            id=r["id"], mag=float(r["mag"]), t_after_days=round(float(r["t_after"]), 2),
            dist_km=round(float(r["dist_km"]), 1), place=r["place"],
        )
        for _, r in sec.iterrows()
    ]

    # İkincil büyük şok (t > train_days) sonrasındaki 30 günde gelen olay payı
    late_sec = sec[sec["t_after"] > train_days]
    post_sec_events = 0
    if len(late_sec):
        mask = np.zeros(len(aft_c), dtype=bool)
        for _, sr in late_sec.iterrows():
            dt = aft_c["t_after"] - sr["t_after"]
            d_km = haversine_km(sr["latitude"], sr["longitude"], aft_c["latitude"], aft_c["longitude"])
            mask |= (dt >= 0) & (dt <= 30) & (d_km <= 80)
        post_sec_events = int(mask.sum())

    return dict(
        main_id=main_id, main_mag=float(main["mag"]), place=main["place"],
        mc_sequence=mc_seq, train_days=train_days,
        observed_after_train=obs_post, predicted_after_train=round(pred_post, 1),
        error_pct=round(100.0 * (pred_post - obs_post) / max(obs_post, 1), 1),
        n_secondary_m6=len(secondary_events),
        secondary_events=secondary_events,
        events_near_late_secondary=post_sec_events,
    )
