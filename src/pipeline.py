"""Uçtan uca analiz hattı.

    python -m src.pipeline

Adımlar:
 1. Ham katalog → temizlik + özellik mühendisliği
 2. Gutenberg-Richter (Mc, b-değeri)
 3. Gardner-Knopoff artçı ayıklama
 4. HDBSCAN ile sismik zonlar
 5. ST-DBSCAN ile deprem sekansları + K-Means profilleme
 6. Apriori birliktelik kuralları + zonlar arası tetiklenme analizi
 7. Büyük depremler için Omori-Utsu modeli ve artçı tahmini doğrulaması
 8. Çıktılar: data/processed/*.csv, ozet_metrikler.json, reports/maps/*.html
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import association as A
from . import clustering as CL
from . import config as C
from . import seismology as S
from . import visualization as V
from .preprocessing import build


def big_event_ids(df: pd.DataFrame) -> dict:
    """Analiz edilecek simge depremler (veriden otomatik bulunur)."""
    out = {}
    k = df[(df["year"] == 2023) & df["latitude"].between(36.5, 38.5) & df["longitude"].between(36, 38.5)]
    if len(k):
        out["kahramanmaras_2023"] = k.loc[k["mag"].idxmax(), "id"]
    iz = df[(df["year"] == 1999) & df["latitude"].between(40.3, 41.2) & df["longitude"].between(29.3, 31.5)]
    if len(iz):
        out["izmit_1999"] = iz.loc[iz["mag"].idxmax(), "id"]
    van = df[(df["year"] == 2011) & df["latitude"].between(38.3, 39.0) & df["longitude"].between(43, 44)]
    if len(van):
        out["van_2011"] = van.loc[van["mag"].idxmax(), "id"]
    sam = df[(df["year"] == 2020) & df["latitude"].between(37.5, 38.2) & df["longitude"].between(26.3, 27.2)]
    if len(sam):
        out["sisam_2020"] = sam.loc[sam["mag"].idxmax(), "id"]
    return out


def omori_experiment(df: pd.DataFrame, main_id: str, radius_km: float, train_days: float = 10,
                     horizon_days: float = 365, t_start: float = 0.1) -> dict:
    """İlk `train_days` günle Omori modelini eğit, kalan süre için artçı sayısını tahmin et."""
    seq = S.aftershock_sequence(df, main_id, radius_km=radius_km, days=horizon_days)
    mc_seq = S.magnitude_of_completeness(seq["mag"].to_numpy())
    seq = seq[seq["mag"] >= mc_seq]
    t = seq["t_after"].to_numpy()
    fit_full = S.fit_omori(t, t_start=t_start, t_end=horizon_days)
    fit_train = S.fit_omori(t[t <= train_days], t_start=t_start, t_end=train_days)
    checkpoints = [30, 90, 180, 365]
    fc = []
    for cp in checkpoints:
        if cp > horizon_days:
            continue
        obs = int(((t > train_days) & (t <= cp)).sum())
        pred = float(fit_train.expected_count(train_days, cp))
        fc.append(dict(until_day=cp, observed=obs, predicted=round(pred, 1),
                       error_pct=round(100 * (pred - obs) / max(obs, 1), 1)))
    main = df.loc[df["id"] == main_id].iloc[0]
    return dict(main_id=main_id, mag=float(main["mag"]), time=str(main["time"]), place=main["place"],
                radius_km=radius_km, mc_sequence=mc_seq, n_aftershocks=int(len(seq)),
                omori_full=dict(K=fit_full.K, c=fit_full.c, p=fit_full.p),
                omori_train=dict(K=fit_train.K, c=fit_train.c, p=fit_train.p, train_days=train_days),
                forecast=fc)


def run() -> dict:
    t0 = time.time()
    print("1) Ön işleme...")
    df = build()

    print("2) Gutenberg-Richter (homojen tamamlanma eşiği)...")
    # USGS 2009 sonrasında küresel eşik (~4.3) kullanır; tüm 1990-2026 döneminin homojen Mc'si:
    mc_early = S.magnitude_of_completeness(df.loc[df["year"] <= 2008, "mag"].to_numpy())
    mc_recent = S.magnitude_of_completeness(df.loc[df["year"] >= 2009, "mag"].to_numpy())
    gr = S.gutenberg_richter(df["mag"].to_numpy(), mc=mc_recent)
    print(f"    1990-2008 Mc={mc_early} | 2009+ Mc={mc_recent} | Homojen: {gr}")

    print("3) Gardner-Knopoff artçı ayıklama...")
    df = S.decluster_gardner_knopoff(df)
    n_main = int(df["is_mainshock"].sum())
    print(f"    {n_main} ana/bağımsız olay, {len(df) - n_main} öncü/artçı")
    gr_decl = S.gutenberg_richter(df.loc[df["is_mainshock"], "mag"].to_numpy(), mc=gr.mc)

    print("4) HDBSCAN sismik zonlar...")
    zoned = CL.find_seismic_zones(df, min_mag=4.0)
    zs, zone_names = CL.zone_summary(zoned, df, gr.mc)
    df["zone"] = df["id"].map(zoned.set_index("id")["zone"])
    # Artçılar ana şoklarının zonunu devralır
    main_zone = df[df["is_mainshock"]].set_index("gk_cluster")["zone"]
    df["zone"] = df["zone"].fillna(df["gk_cluster"].map(main_zone)).fillna(-1).astype(int)
    df["zone_name"] = df["zone"].map(zone_names).fillna("Zon dışı")
    print(f"    {len(zs)} zon bulundu")

    print("5) ST-DBSCAN sekanslar...")
    dc = df[df["mag"] >= 3.0].copy()
    dc["st_cluster"] = CL.st_dbscan(dc)
    df["st_cluster"] = df["id"].map(dc.set_index("id")["st_cluster"]).fillna(-1).astype(int)
    seq = CL.sequence_features(dc)
    k_scores = CL.choose_k(seq)
    best_k = int(k_scores.loc[k_scores["silhouette"].idxmax(), "k"])
    seq = CL.profile_sequences(seq, best_k)
    print(f"    {len(seq)} sekans, en iyi k={best_k}")

    print("6) Birliktelik kuralları ve tetiklenme...")
    zoned_all = df[df["is_mainshock"]].copy()
    basket = A.build_transactions(zoned_all, zone_names, min_mag=4.0)
    itemsets, rules = A.mine_rules(basket, min_support=0.03, min_lift=1.15, min_confidence=0.25)
    trig = A.triggering_matrix(zoned_all, zone_names)
    print(f"    {len(itemsets)} sık öğe kümesi, {len(rules)} kural")

    print("7) Omori-Utsu deneyleri...")
    events = big_event_ids(df)
    radii = dict(kahramanmaras_2023=200, izmit_1999=120, van_2011=80, sisam_2020=80)
    omori = {}
    for name, eid in events.items():
        try:
            omori[name] = omori_experiment(df, eid, radius_km=radii[name])
            print(f"    {name}: p={omori[name]['omori_full']['p']:.2f}")
        except Exception as exc:  # pragma: no cover
            print(f"    {name}: atlandı ({exc})")
    bath = S.bath_difference(df)

    print("8) Çıktılar kaydediliyor...")
    df.drop(columns=["time_local"]).to_csv(C.PROCESSED_CATALOG, index=False)
    seq.to_csv(C.SEQUENCES_FILE, index=False)
    zs.to_csv(C.ZONES_FILE, index=False)
    rules.to_csv(C.RULES_FILE, index=False)
    trig.to_csv(C.PROCESSED_DIR / "zon_tetiklenme.csv", index=False)
    k_scores.to_csv(C.PROCESSED_DIR / "kmeans_secimi.csv", index=False)
    V.folium_time_map(df)
    V.folium_heat_zone_map(df, zs)

    summary = dict(
        n_events=int(len(df)), period=f"{df['time'].min():%Y-%m-%d} – {df['time'].max():%Y-%m-%d}",
        max_event=dict(mag=float(df["mag"].max()), place=df.loc[df["mag"].idxmax(), "place"],
                       time=str(df.loc[df["mag"].idxmax(), "time"])),
        gutenberg_richter=dict(mc=gr.mc, mc_1990_2008=mc_early, mc_2009_plus=mc_recent,
                               b=gr.b, b_err=gr.b_err, a=gr.a, n=gr.n),
        gutenberg_richter_declustered=dict(b=gr_decl.b, b_err=gr_decl.b_err, n=gr_decl.n),
        declustering=dict(n_mainshocks=n_main, n_dependent=int(len(df) - n_main),
                          dependent_pct=round(100 * (len(df) - n_main) / len(df), 1)),
        near_fault_pct_10km=round(float(100 * (df["fault_dist_km"] <= 10).mean()), 1)
        if df["fault_dist_km"].notna().any() else None,
        n_zones=int(len(zs)), n_sequences=int(len(seq)), best_k=best_k,
        sequence_types=seq["rule_type"].value_counts().to_dict(),
        bath_mean_delta=round(float(bath["delta"].mean()), 2) if len(bath) else None,
        bath_median_delta=round(float(bath["delta"].median()), 2) if len(bath) else None,
        n_rules=int(len(rules)),
        n_significant_triggers=int((trig["q_value"] < 0.05).sum()) if len(trig) else 0,
        omori=omori, runtime_sec=round(time.time() - t0, 1),
    )
    C.SUMMARY_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Bitti ({summary['runtime_sec']} sn).")
    return summary


if __name__ == "__main__":
    run()
