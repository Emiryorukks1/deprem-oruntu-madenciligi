"""README ve rapor için tüm statik grafikleri (PNG) üretir.

Kullanım:
    python -m src.generate_figures
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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

    print("8/12 Zonlar arası tetiklenme ısı haritası...")
    if len(trig):
        fig = V.plot_trigger_heatmap(trig)
        saved.append(str(V.save(fig, "08_zon_tetiklenme")))
        plt.close(fig)

    print("9/12 Kümeleme algoritmaları karşılaştırması ve duyarlılık...")
    bench_p = C.PROCESSED_DIR / "kumeleme_karsilastirma.csv"
    sens_p = C.PROCESSED_DIR / "hdbscan_duyarlilik.csv"
    if bench_p.exists() and sens_p.exists():
        bench = pd.read_csv(bench_p)
        sens = pd.read_csv(sens_p)
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        colors = ["#16a085" if "leaf" in a else "#7f8c8d" for a in bench["algorithm"]]
        axes[0].barh(bench["algorithm"], bench["silhouette"], color=colors)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Silhouette Skoru (yüksek = daha iyi)")
        axes[0].set_title("Kümeleme Algoritmaları Karşılaştırması")
        for i, v in enumerate(bench["silhouette"]):
            axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9, weight="bold")

        ax2 = axes[1].twinx()
        l1 = axes[1].plot(sens["min_cluster_size"], sens["ari_vs_ref"], "o-", color="#2c3e50",
                          lw=2, label="Kararlılık (ARI vs mcs=35)")
        l2 = axes[1].plot(sens["min_cluster_size"], sens["silhouette"], "s--", color="#16a085",
                          lw=2, label="Silhouette")
        l3 = ax2.plot(sens["min_cluster_size"], sens["n_clusters"], "^:", color="#c0392b",
                      lw=2, label="Zon sayısı")
        axes[1].set_xlabel("HDBSCAN min_cluster_size")
        axes[1].set_ylabel("ARI / Silhouette")
        ax2.set_ylabel("Zon sayısı", color="#c0392b")
        axes[1].set_title("HDBSCAN Hiperparametre Duyarlılık Analizi")
        lines = l1 + l2 + l3
        axes[1].legend(lines, [ln.get_label() for ln in lines], loc="lower left")
        fig.tight_layout()
        saved.append(str(V.save(fig, "09_kumeleme_karsilastirma")))
        plt.close(fig)

    print("10/12 Gözetimli ML ROC / PR eğrileri ve öznitelik önemi...")
    curves_p = C.PROCESSED_DIR / "ml_egriler.json"
    imp_p = C.PROCESSED_DIR / "ml_oznitelik_onemi.csv"
    if curves_p.exists() and imp_p.exists():
        curves = json.loads(curves_p.read_text(encoding="utf-8"))
        imp = pd.read_csv(imp_p).head(8)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for name, c in curves.items():
            ls = "--" if "Dummy" in name else "-"
            lw = 2.5 if name == summary["ml_aftershock"]["best_model"] else 1.5
            axes[0].plot(c["fpr"], c["tpr"], ls=ls, lw=lw, label=f"{name} ({c['roc_auc']:.3f})")
            axes[1].plot(c["recall"], c["precision"], ls=ls, lw=lw, label=f"{name} ({c['pr_auc']:.3f})")
        axes[0].set_title("ROC Eğrisi (Kronolojik Test)")
        axes[0].set_xlabel("Yanlış Pozitif Oranı")
        axes[0].set_ylabel("Doğru Pozitif Oranı")
        axes[0].legend(fontsize=8)
        axes[1].set_title("Precision–Recall Eğrisi")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend(fontsize=8)
        axes[2].barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"], color="#2980b9")
        axes[2].invert_yaxis()
        axes[2].set_xlabel("ROC-AUC Düşüşü (Permütasyon Önemi)")
        axes[2].set_title(f"Öznitelik Önemi ({summary['ml_aftershock']['best_model']})")
        fig.tight_layout()
        saved.append(str(V.save(fig, "10_ml_model_karsilastirma")))
        plt.close(fig)

    print("11/12 Haftalık sismik anomali tespiti (IsolationForest + LOF)...")
    anom_p = C.PROCESSED_DIR / "haftalik_anomaliler.csv"
    if anom_p.exists():
        wk = pd.read_csv(anom_p)
        wk["week"] = pd.to_datetime(wk["week"])
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(wk["week"], wk["n_events"], color="#7f8c8d", lw=0.9, label="Haftalık olay (M≥4.3)")
        iso = wk[wk["iso_anomaly"]]
        cons = wk[wk["consensus_anomaly"]]
        ax.scatter(iso["week"], iso["n_events"], s=35, c="#e67e22", alpha=0.8, label="IsolationForest anomalisi", zorder=3)
        ax.scatter(cons["week"], cons["n_events"], s=70, c="#c0392b", edgecolors="k", lw=0.6,
                   label="Uzlaşı (IsoForest ∩ LOF)", zorder=4)
        for _, r in wk[wk["max_mag"] >= 7.0].iterrows():
            ax.annotate(f"{r['week'].year} M{r['max_mag']:.1f}", (r["week"], r["n_events"]),
                        xytext=(4, 6), textcoords="offset points", fontsize=8, weight="bold")
        ax.set_ylabel("Haftalık M ≥ 4.3 olay sayısı")
        ax.set_title("Haftalık Sismik Anomali Tespiti (1990–2026)")
        ax.legend()
        fig.tight_layout()
        saved.append(str(V.save(fig, "11_anomali_tespiti")))
        plt.close(fig)

    print("12/12 Omori-Utsu hata analizi (ikincil büyük şokların etkisi)...")
    if "izmit_1999" in events and "kahramanmaras_2023" in events:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        for ax, (key, title, rad) in zip(
            axes,
            [("izmit_1999", "1999 İzmit M7.6 (+87. gün Düzce M7.2)", 120),
             ("kahramanmaras_2023", "2023 Kahramanmaraş M7.8 (+Elbistan M7.5 & Hatay M6.4)", 200)],
        ):
            aft = S.aftershock_sequence(df, events[key], radius_km=rad, days=365)
            mc_s = S.magnitude_of_completeness(aft["mag"].to_numpy())
            aft_c = aft[aft["mag"] >= mc_s]
            t = aft_c["t_after"].to_numpy()
            fit = S.fit_omori(t[t <= 10], t_start=0.1, t_end=10)
            tt = np.linspace(0, 365, 300)
            pred = [fit.expected_count(0.1, x) if x > 0.1 else 0 for x in tt]
            ax.plot(np.sort(t), range(1, len(t) + 1), color="#2c3e50", lw=2, label="Gözlenen")
            ax.plot(tt, pred, "--", color="#c0392b", lw=2, label="10 günlük Omori tahmini")
            for _, sr in aft[aft["mag"] >= 6.0].iterrows():
                ax.axvline(sr["t_after"], ls=":", color="#8e44ad", lw=1.4)
                ax.text(sr["t_after"] + 3, len(t) * 0.78, f"M{sr['mag']:.1f}\n({sr['t_after']:.0f}. gün)",
                        fontsize=8, color="#8e44ad", weight="bold")
            ax.set_title(title)
            ax.set_xlabel("Ana şoktan sonra geçen gün")
            ax.set_ylabel(f"Kümülatif artçı (M≥{mc_s})")
            ax.legend(loc="lower right")
        fig.tight_layout()
        saved.append(str(V.save(fig, "12_omori_hata_analizi")))
        plt.close(fig)

    print(f"Toplam {len(saved)} grafik kaydedildi → {C.FIGURES_DIR}")
    return saved


if __name__ == "__main__":
    generate_all()
