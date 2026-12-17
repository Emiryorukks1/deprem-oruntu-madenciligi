"""README ve rapor için tüm statik grafikleri (PNG) üretir.

Kullanım:
    python -m src.generate_figures
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C
from . import seismology as S
from . import visualization as V
from .pipeline import big_event_ids


def generate_all() -> list[str]:
    df = pd.read_csv(C.PROCESSED_CATALOG)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    seq = pd.read_csv(C.SEQUENCES_FILE)
    seq["start"] = pd.to_datetime(seq["start"], format="ISO8601", utc=True)
    seq["end"] = pd.to_datetime(seq["end"], format="ISO8601", utc=True)
    zs = pd.read_csv(C.ZONES_FILE)
    trig = pd.read_csv(C.PROCESSED_DIR / "zon_tetiklenme.csv")
    summary = json.loads(C.SUMMARY_FILE.read_text(encoding="utf-8"))
    mc = summary["gutenberg_richter"]["mc"]

    saved = []

    print("1/8 Merkez üsleri haritası...")
    fig = V.plot_epicenters(df, title=f"Türkiye ve Çevresi Deprem Merkez Üsleri ({summary['period']}, N={len(df):,})")
    saved.append(str(V.save(fig, "01_merkez_usleri")))
    plt.close(fig)

    print("2/8 Zamansal özet...")
    fig = V.plot_temporal_overview(df, mc=mc)
    saved.append(str(V.save(fig, "02_zamansal_ozet")))
    plt.close(fig)

    print("3/8 Büyüklük, derinlik ve fay uzaklığı dağılımları...")
    fig = V.plot_depth_mag(df)
    saved.append(str(V.save(fig, "03_buyukluk_derinlik_fay")))
    plt.close(fig)

    print("4/8 Gutenberg-Richter karşılaştırması...")
    gr_all = S.gutenberg_richter(df["mag"].to_numpy(), mc=mc)
    gr_dec = S.gutenberg_richter(df.loc[df["is_mainshock"], "mag"].to_numpy(), mc=mc)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    V.plot_gutenberg_richter(df["mag"].to_numpy(), gr_all, ax=axes[0], label="Tüm katalog")
    axes[0].set_title("Gutenberg-Richter (Tüm Katalog)")
    V.plot_gutenberg_richter(df.loc[df["is_mainshock"], "mag"].to_numpy(), gr_dec, ax=axes[1],
                             label="Ayıklanmış", color="#16a085")
    axes[1].set_title("Gutenberg-Richter (Gardner-Knopoff Sonrası)")
    fig.tight_layout()
    saved.append(str(V.save(fig, "04_gutenberg_richter")))
    plt.close(fig)

    print("5/8 Sismik zonlar (HDBSCAN)...")
    zoned = df[(df["is_mainshock"]) & (df["mag"] >= 4.0)].copy()
    fig = V.plot_zones(zoned, zs)
    saved.append(str(V.save(fig, "05_sismik_zonlar")))
    plt.close(fig)

    print("6/8 Deprem sekansları (ST-DBSCAN)...")
    fig = V.plot_sequences_map(seq)
    saved.append(str(V.save(fig, "06_deprem_sekanslari")))
    plt.close(fig)

    print("7/8 Omori-Utsu artçı bozunması (2023 Kahramanmaraş)...")
    events = big_event_ids(df)
    if "kahramanmaras_2023" in events:
        km_id = events["kahramanmaras_2023"]
        aft = S.aftershock_sequence(df, km_id, radius_km=200, days=365)
        mc_seq = S.magnitude_of_completeness(aft["mag"].to_numpy())
        aft = aft[aft["mag"] >= mc_seq]
        t = aft["t_after"].to_numpy()
        fit_train = S.fit_omori(t[t <= 10], t_start=0.1, t_end=10)
        fig = V.plot_omori(t, fit_train, fit_until=10,
                           title=f"2023 Kahramanmaraş Artçı Bozunması — İlk 10 Günle 1 Yıllık Tahmin (M≥{mc_seq})")
        saved.append(str(V.save(fig, "07_omori_kahramanmaras")))
        plt.close(fig)

    print("8/8 Zonlar arası tetiklenme ısı haritası...")
    if len(trig):
        fig = V.plot_trigger_heatmap(trig)
        saved.append(str(V.save(fig, "08_zon_tetiklenme")))
        plt.close(fig)

    print(f"Toplam {len(saved)} grafik kaydedildi → {C.FIGURES_DIR}")
    return saved


if __name__ == "__main__":
    generate_all()
