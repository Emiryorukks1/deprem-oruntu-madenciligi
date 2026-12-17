"""Türkiye Deprem Örüntü Madenciliği - interaktif panel.

Çalıştırma:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import live_feed as LF  # noqa: E402
from src import modeling as M  # noqa: E402
from src import seismology as S  # noqa: E402

st.set_page_config(page_title="Türkiye Deprem Örüntü Madenciliği", page_icon="🌍", layout="wide")


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Katalog yükleniyor...")
def load():
    if not C.PROCESSED_CATALOG.exists():
        return None
    df = pd.read_csv(C.PROCESSED_CATALOG)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    seq = pd.read_csv(C.SEQUENCES_FILE)
    seq["start"] = pd.to_datetime(seq["start"], format="ISO8601", utc=True)
    seq["end"] = pd.to_datetime(seq["end"], format="ISO8601", utc=True)
    zones = pd.read_csv(C.ZONES_FILE)
    rules = pd.read_csv(C.RULES_FILE) if C.RULES_FILE.stat().st_size > 5 else pd.DataFrame()
    trig = pd.read_csv(C.PROCESSED_DIR / "zon_tetiklenme.csv")
    summary = json.loads(C.SUMMARY_FILE.read_text(encoding="utf-8"))
    return df, seq, zones, rules, trig, summary


data = load()
if data is None:
    st.error("İşlenmiş veri bulunamadı. Önce `python -m src.data_loader` ve `python -m src.pipeline` çalıştırın.")
    st.stop()
df, seq, zones, rules, trig, summary = data

# --------------------------------------------------------------------------
# Kenar çubuğu filtreleri
# --------------------------------------------------------------------------
st.sidebar.title("🌍 Filtreler")
y0, y1 = int(df["year"].min()), int(df["year"].max())
years = st.sidebar.slider("Yıl aralığı", y0, y1, (y0, y1))
mags = st.sidebar.slider("Büyüklük", float(C.MIN_MAGNITUDE), float(np.ceil(df["mag"].max())),
                         (float(summary["gutenberg_richter"]["mc"]), float(np.ceil(df["mag"].max()))), 0.1)
depth_max = st.sidebar.slider("Maks. derinlik (km)", 0, int(df["depth"].max()) + 1, int(df["depth"].max()) + 1)
roles = st.sidebar.multiselect("Olay rolü (Gardner-Knopoff)", sorted(df["event_role"].unique()),
                               default=sorted(df["event_role"].unique()))
zone_opts = ["Tümü"] + sorted(zones["name"].tolist())
zone_sel = st.sidebar.selectbox("Sismik zon", zone_opts)

f = df[df["year"].between(*years) & df["mag"].between(*mags) & (df["depth"] <= depth_max)
       & df["event_role"].isin(roles)]
if zone_sel != "Tümü":
    f = f[f["zone_name"] == zone_sel]

st.sidebar.markdown("---")
st.sidebar.caption("Veri: USGS ANSS ComCat · Faylar: GEM Global Active Faults")

# --------------------------------------------------------------------------
# Başlık + KPI
# --------------------------------------------------------------------------
st.title("Türkiye Deprem Örüntü Madenciliği")
st.caption(f"{summary['period']} · {summary['n_events']:,} deprem · Türkiye ve çevresi")

k = st.columns(5)
k[0].metric("Seçili olay", f"{len(f):,}")
k[1].metric("En büyük", f"M{f['mag'].max():.1f}" if len(f) else "-")
k[2].metric("Ortalama derinlik", f"{f['depth'].mean():.1f} km" if len(f) else "-")
k[3].metric("Artçı/öncü oranı", f"%{100 * (f['event_role'].isin(['Artçı', 'Öncü'])).mean():.0f}" if len(f) else "-")
k[4].metric("Faya ≤10 km", f"%{100 * (f['fault_dist_km'] <= 10).mean():.0f}" if len(f) else "-")

tabs = st.tabs(["🗺️ Harita", "📈 Gutenberg-Richter", "🔁 Artçı Tahmini (Omori)",
                "🧩 Deprem Sekansları", "🔗 Zon İlişkileri", "🤖 ML & Doğrulama",
                "🎯 Artçı Riski Hesaplayıcı", "🔴 Canlı Depremler", "📊 Keşifsel Analiz"])

# --------------------------------------------------------------------------
# 1) Harita
# --------------------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns([3, 1])
    color_by = c2.radio("Renklendirme", ["Derinlik", "Olay rolü", "Sismik zon", "Yıl"])
    max_pts = c2.number_input("Maks. nokta", 1000, 100000, 25000, 1000)
    show = f.nlargest(int(max_pts), "mag") if len(f) > max_pts else f
    col = {"Derinlik": "depth", "Olay rolü": "event_role", "Sismik zon": "zone_name", "Yıl": "year"}[color_by]
    fig = px.scatter_map(show.sort_values("mag"), lat="latitude", lon="longitude", color=col,
                         size=np.clip(2.0 ** (show.sort_values("mag")["mag"] - 2), 1, 80),
                         hover_name="place",
                         hover_data={"mag": ":.1f", "depth": ":.0f", "time": True, "latitude": False,
                                     "longitude": False},
                         color_continuous_scale="Viridis_r", zoom=4.8, center=dict(lat=38.8, lon=35),
                         height=650, map_style="carto-positron", opacity=0.7)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    c1.plotly_chart(fig, width="stretch")
    c2.markdown("**Hazır haritalar**")
    c2.caption("`reports/maps/` klasöründe zaman animasyonlu ve ısı haritalı HTML haritalar bulunur.")

# --------------------------------------------------------------------------
# 2) Gutenberg-Richter
# --------------------------------------------------------------------------
with tabs[1]:
    st.markdown("**Gutenberg-Richter yasası:** log₁₀ N(≥M) = a − b·M. Düşük *b* değeri, büyük depremlerin "
                "küçüklere oranla daha sık olduğunu (yüksek gerilme) gösterebilir.")
    if len(f) < 100:
        st.warning("b-değeri hesabı için en az 100 olay gerekir; filtreleri genişletin.")
    else:
        sel = df[df["year"].between(*years) & (df["depth"] <= depth_max) & df["event_role"].isin(roles)]
        if zone_sel != "Tümü":
            sel = sel[sel["zone_name"] == zone_sel]
        m = sel["mag"].to_numpy()
        gr = S.gutenberg_richter(m)
        c1, c2 = st.columns([2, 1])
        bins = np.round(np.arange(m.min(), m.max() + 0.1, 0.1), 1)
        cum = np.array([(m >= b - 1e-9).sum() for b in bins])
        noncum = np.array([((m >= b - 1e-9) & (m < b + 0.1 - 1e-9)).sum() for b in bins])
        fig = go.Figure()
        fig.add_scatter(x=bins, y=cum, mode="markers", name="Kümülatif N(≥M)")
        fig.add_scatter(x=bins, y=noncum, mode="markers", name="Aralık başına N", marker_symbol="triangle-up")
        ml = np.linspace(gr.mc, m.max(), 50)
        fig.add_scatter(x=ml, y=10 ** (gr.a - gr.b * ml), mode="lines", name=f"b = {gr.b:.2f}",
                        line=dict(color="crimson", width=3))
        fig.add_vline(x=gr.mc, line_dash="dash", annotation_text=f"Mc={gr.mc}")
        fig.update_yaxes(type="log", title="Olay sayısı")
        fig.update_xaxes(title="Büyüklük")
        fig.update_layout(height=480)
        c1.plotly_chart(fig, width="stretch")
        c2.metric("b-değeri", f"{gr.b:.2f} ± {gr.b_err:.2f}")
        c2.metric("Tamamlanma büyüklüğü (Mc)", f"{gr.mc}")
        c2.metric("a-değeri", f"{gr.a:.2f}")
        years_span = max((sel["time"].max() - sel["time"].min()).days / 365.25, 1)
        for M in (6.0, 7.0):
            rate = 10 ** (gr.a - gr.b * M) / years_span
            c2.metric(f"M≥{M:.0f} için ortalama tekrarlanma", f"{1 / rate:.1f} yıl" if rate > 0 else "-")
        c2.caption("Tekrarlanma süreleri G-R ilişkisinin ekstrapolasyonudur; tahmin değil, istatistiksel ortalamadır.")

        rb = S.rolling_b_value(sel, gr.mc, window=min(250, max(len(sel[sel['mag'] >= gr.mc]) // 4, 50)))
        if len(rb):
            fig = go.Figure()
            fig.add_scatter(x=rb["time"], y=rb["b"], mode="lines", name="b")
            fig.add_scatter(x=pd.concat([rb["time"], rb["time"][::-1]]),
                            y=pd.concat([rb["b"] + rb["b_err"], (rb["b"] - rb["b_err"])[::-1]]),
                            fill="toself", line=dict(width=0), opacity=0.25, name="±1σ")
            for _, r in df[(df["mag"] >= 6.5) & df["year"].between(*years)].iterrows():
                fig.add_vline(x=r["time"], line_color="crimson", line_dash="dot")
            fig.update_layout(title="Zaman içinde b-değeri (kırmızı: M≥6.5 depremler)", height=350)
            st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# 3) Omori
# --------------------------------------------------------------------------
with tabs[2]:
    st.markdown("**Omori-Utsu yasası:** n(t) = K / (t + c)ᵖ. Modeli ana şoktan sonraki ilk günlerle eğitip "
                "sonraki aylarda kaç artçı olacağını tahmin ediyoruz.")
    bigs = df[df["mag"] >= 6.0].sort_values("mag", ascending=False)
    labels = {r["id"]: f"M{r['mag']:.1f} · {r['time']:%Y-%m-%d} · {r['place']}" for _, r in bigs.iterrows()}
    c1, c2, c3, c4 = st.columns(4)
    eid = c1.selectbox("Ana şok", list(labels), format_func=labels.get)
    radius = c2.slider("Yarıçap (km)", 20, 300, 100 if bigs.set_index("id").loc[eid, "mag"] < 7.5 else 200)
    train = c3.slider("Eğitim süresi (gün)", 1, 60, 10)
    horizon = c4.slider("Tahmin ufku (gün)", 30, 730, 365)
    aft = S.aftershock_sequence(df, eid, radius_km=radius, days=horizon)
    if len(aft) < 30:
        st.warning("Bu ana şok için yeterli artçı yok (≥30 gerekli).")
    else:
        mc_seq = S.magnitude_of_completeness(aft["mag"].to_numpy())
        aft = aft[aft["mag"] >= mc_seq]
        t = aft["t_after"].to_numpy()
        if (t <= train).sum() < 20:
            st.warning("Eğitim penceresinde yeterli artçı yok; eğitim süresini artırın.")
        else:
            fit = S.fit_omori(t[t <= train], t_start=0.1, t_end=train)
            tt = np.linspace(train, horizon, 300)
            pred = (t <= train).sum() + np.array([fit.expected_count(train, x) for x in tt])
            fig = go.Figure()
            fig.add_scatter(x=np.sort(t), y=np.arange(1, len(t) + 1), name="Gözlenen", line=dict(width=3))
            fig.add_scatter(x=tt, y=pred, name="Omori tahmini", line=dict(dash="dash", color="crimson", width=3))
            fig.add_vrect(x0=0, x1=train, fillcolor="gray", opacity=0.12, annotation_text="Eğitim")
            fig.update_layout(xaxis_title="Ana şoktan sonra geçen gün", yaxis_title=f"Kümülatif artçı (M≥{mc_seq})",
                              height=450)
            c1, c2 = st.columns([3, 1])
            c1.plotly_chart(fig, width="stretch")
            obs_end = int((t > train).sum())
            pred_end = fit.expected_count(train, horizon)
            c2.metric("p (bozunma hızı)", f"{fit.p:.2f}")
            c2.metric("c (gün)", f"{fit.c:.3f}")
            c2.metric(f"{train}-{horizon}. gün gözlenen", f"{obs_end}")
            c2.metric("Tahmin", f"{pred_end:.0f}", f"{100 * (pred_end - obs_end) / max(obs_end, 1):+.0f}% hata",
                      delta_color="off")
            mp = px.scatter_map(aft, lat="latitude", lon="longitude", color="t_after", size=2 ** (aft["mag"] - 2),
                                color_continuous_scale="Turbo", zoom=6, height=400, map_style="carto-positron",
                                hover_data={"mag": True, "t_after": ":.1f"})
            mp.update_layout(margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(mp, width="stretch")

# --------------------------------------------------------------------------
# 4) Sekanslar
# --------------------------------------------------------------------------
with tabs[3]:
    st.markdown("ST-DBSCAN, uzayda (**25 km**) ve zamanda (**5 gün**) yoğunlaşan depremleri tek bir *sekans* "
                "olarak gruplar. Her sekans fiziksel kurallarla (ana şok-artçı / fırtına) ve K-Means ile profillenir.")
    s = seq[pd.to_datetime(seq["start"]).dt.year.between(*years)]
    types = st.multiselect("Sekans tipi", sorted(s["rule_type"].unique()), default=sorted(s["rule_type"].unique()))
    s = s[s["rule_type"].isin(types)]
    c1, c2 = st.columns([2, 1])
    fig = px.scatter_map(s, lat="lat", lon="lon", color="rule_type", size="n_events", size_max=40,
                         hover_name="region",
                         hover_data={"max_mag": True, "n_events": True, "duration_days": ":.1f", "start": True},
                         zoom=4.8, center=dict(lat=38.8, lon=35), height=550, map_style="carto-positron")
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    c1.plotly_chart(fig, width="stretch")
    c2.plotly_chart(px.pie(s, names="rule_type", hole=0.45, title="Sekans tipleri"), width="stretch")
    st.dataframe(s.sort_values("n_events", ascending=False)[
        ["start", "region", "rule_type", "profile", "n_events", "max_mag", "mag_gap", "duration_days",
         "spread_km", "mean_depth"]].round(2), width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 5) Zon ilişkileri
# --------------------------------------------------------------------------
with tabs[4]:
    st.markdown("**Apriori:** Her ay bir *sepet*, o ay M≥4 deprem üreten zonlar *ürün*. "
                "**Tetiklenme analizi:** A zonundaki M≥5 depremden sonraki 30 günde B zonunda M≥4 olma olasılığı, "
                "rastgele beklentiyle (Poisson) kıyaslanır.")
    st.info("Bu ilişkiler istatistiksel birlikteliklerdir; nedensellik ya da deprem tahmini değildir.")
    c1, c2 = st.columns(2)
    c1.subheader("Birliktelik kuralları")
    if len(rules):
        c1.dataframe(rules.round(3), width="stretch", hide_index=True, height=420)
    else:
        c1.write("Eşikleri sağlayan kural bulunamadı.")
    c2.subheader("Anlamlı tetiklenme ilişkileri (q < 0.05)")
    sig = trig[trig["q_value"] < 0.05].sort_values("lift", ascending=False)
    c2.dataframe(sig[["trigger_zone", "target_zone", "n_triggers", "hits", "p_observed", "p_baseline", "lift",
                      "q_value"]].round(3), width="stretch", hide_index=True, height=420)
    st.subheader("Sismik zonlar")
    st.dataframe(zones.round(2), width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 6) ML & Doğrulama
# --------------------------------------------------------------------------
with tabs[5]:
    st.markdown("**Gözetimli ML (30 Günlük Büyük Artçı Riski):** İlk 24 saatlik veriden 1–30. günler arasında "
                "M ≥ 4.3 artçı riski (`TimeSeriesSplit` + son %20 kronolojik test seti, veri sızıntısız).")
    ml_p = C.PROCESSED_DIR / "ml_model_karsilastirma.csv"
    imp_p = C.PROCESSED_DIR / "ml_oznitelik_onemi.csv"
    bench_p = C.PROCESSED_DIR / "kumeleme_karsilastirma.csv"
    anom_p = C.PROCESSED_DIR / "haftalik_anomaliler.csv"
    if ml_p.exists() and imp_p.exists():
        ml_res = pd.read_csv(ml_p)
        imp = pd.read_csv(imp_p)
        c1, c2 = st.columns([1.2, 1])
        c1.subheader("Model Karşılaştırması")
        c1.dataframe(ml_res, width="stretch", hide_index=True)
        c2.subheader("Öznitelik Önemi (Permütasyon)")
        c2.plotly_chart(px.bar(imp.sort_values("importance_mean"), x="importance_mean", y="feature",
                               orientation="h", error_x="importance_std",
                               labels={"importance_mean": "ROC-AUC Düşüşü", "feature": "Öznitelik"}),
                        width="stretch")
    if bench_p.exists():
        st.subheader("Kümeleme Algoritmaları Karşılaştırması")
        st.dataframe(pd.read_csv(bench_p), width="stretch", hide_index=True)
    if anom_p.exists():
        wk = pd.read_csv(anom_p)
        wk["week"] = pd.to_datetime(wk["week"])
        st.subheader("Haftalık Sismik Anomali Tespiti (IsolationForest ∩ LOF)")
        fig = go.Figure()
        fig.add_scatter(x=wk["week"], y=wk["n_events"], mode="lines", name="Haftalık olay (M≥4.3)",
                        line=dict(color="#7f8c8d", width=1))
        cons = wk[wk["consensus_anomaly"]]
        fig.add_scatter(x=cons["week"], y=cons["n_events"], mode="markers", name="Uzlaşı anomalisi",
                        marker=dict(color="crimson", size=9, line=dict(color="black", width=1)),
                        text=cons["max_mag"].map(lambda v: f"Maks M{v:.1f}"))
        fig.update_layout(height=380, yaxis_title="Olay sayısı / hafta")
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# 7) Artçı Riski Hesaplayıcı (Canlı ML Tahmini)
# --------------------------------------------------------------------------
with tabs[6]:
    st.markdown("**İnteraktif 30 Günlük Büyük Artçı Riski Hesaplayıcı:** Eğitilmiş model (`Extra Trees`) ile "
                "bir ana şokun ardından ilk 24 saatteki gözlemleri girerek önümüzdeki 1–30 günde "
                "**M ≥ 4.3 artçı olma olasılığını** ve her özniteliğin skora katkısını inceleyin.")
    if not C.AFTERSHOCK_MODEL_FILE.exists():
        st.warning("Kayıtlı model bulunamadı. Önce `python -m src.pipeline` çalıştırın.")
    else:
        bundle = M.load_model_bundle(C.AFTERSHOCK_MODEL_FILE)
        med = bundle["medians"]
        c1, c2, c3 = st.columns(3)
        main_mag = c1.slider("Ana şok büyüklüğü (M)", 4.3, 8.0, 5.8, 0.1)
        depth = c1.slider("Derinlik (km)", 1.0, 120.0, float(round(med["depth"], 1)), 1.0)
        fault_dist = c1.slider("En yakın aktif faya uzaklık (km)", 0.0, 100.0, float(round(med["fault_dist_km"], 1)), 1.0)

        lat = c2.slider("Enlem (°K)", 34.0, 43.0, 38.5, 0.1)
        lon = c2.slider("Boylam (°D)", 25.0, 45.0, 35.0, 0.1)
        local_1y = c2.slider("Son 1 yılda 100 km içinde M≥4.3 sayısı", 0, 50, int(med["local_rate_1y"]))

        n_24h = c3.slider("İlk 24 saatte M≥4.3 artçı sayısı", 0, 40, 2)
        max_24h = c3.slider("İlk 24 saatte en büyük artçı (M)", 0.0, 7.5, 4.7 if n_24h > 0 else 0.0, 0.1)
        n_fore = c3.slider("Son 7 gündeki öncü (M≥4.3) sayısı", 0, 15, 0)

        e_24h_log = float(np.log10(max(n_24h, 1) * (10 ** (1.5 * max_24h + 4.8)) + 1.0)) if n_24h > 0 and max_24h > 0 else 0.0
        out = M.predict_aftershock_risk(bundle, dict(
            main_mag=main_mag, depth=depth, fault_dist_km=fault_dist,
            latitude=lat, longitude=lon, n_after_24h=n_24h, max_after_24h=max_24h,
            energy_24h_log=e_24h_log, n_fore_7d=n_fore, local_rate_1y=local_1y,
        ))
        r1, r2 = st.columns([1, 2])
        r1.metric("30 Günlük M≥4.3 Artçı Olasılığı", f"%{100 * out['probability']:.1f}")
        r1.metric("Risk Seviyesi", out["risk_tier"])
        r1.caption(f"Model: {bundle['model_name']} · Test ROC-AUC: {bundle['test_roc_auc']:.3f} · PR-AUC: {bundle['test_pr_auc']:.3f}")

        cdf = out["contributions"].head(8).sort_values("delta_prob")
        cdf["yön"] = np.where(cdf["delta_prob"] >= 0, "Riski artırır", "Riski azaltır")
        fig = px.bar(cdf, x="delta_prob", y="feature", color="yön", orientation="h",
                     color_discrete_map={"Riski artırır": "#c0392b", "Riski azaltır": "#16a085"},
                     title="Özniteliklerin Bu Senaryoya Katkısı (Medyana Göre Δ Olasılık)",
                     labels={"delta_prob": "Olasılık Farkı", "feature": "Öznitelik"})
        r2.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# 8) Canlı Depremler (USGS Son N Gün)
# --------------------------------------------------------------------------
with tabs[7]:
    st.markdown("**USGS FDSN Canlı Akış:** Türkiye ve yakın çevresindeki güncel depremleri USGS sunucusundan anlık çeker.")
    c1, c2, c3 = st.columns([1, 1, 2])
    live_days = c1.selectbox("Zaman aralığı (gün)", [7, 14, 30, 60], index=2)
    live_mag = c2.slider("Min. büyüklük", 2.5, 5.0, 3.0, 0.5, key="live_mag")
    if c3.button("🔄 USGS'den Güncel Veriyi Çek", type="primary"):
        with st.spinner("USGS canlı verisi çekiliyor..."):
            try:
                live_df = LF.fetch_recent_earthquakes(days=live_days, min_mag=live_mag)
                st.session_state["live_df"] = live_df
            except Exception as exc:
                st.error(f"USGS bağlantısı kurulamadı: {exc}")
    if "live_df" in st.session_state:
        ldf = st.session_state["live_df"]
        if ldf.empty:
            st.info("Seçili aralıkta kayıt bulunamadı.")
        else:
            lk = st.columns(4)
            lk[0].metric("Güncel olay", f"{len(ldf)}")
            lk[1].metric("En büyük", f"M{ldf['mag'].max():.1f}")
            lk[2].metric("Ort. derinlik", f"{ldf['depth'].mean():.1f} km")
            lk[3].metric("Faya ≤10 km", f"%{100 * (ldf['fault_dist_km'] <= 10).mean():.0f}")
            fig = px.scatter_map(ldf, lat="latitude", lon="longitude", color="mag",
                                 size=np.clip(2.2 ** (ldf["mag"] - 2), 3, 60),
                                 hover_name="place",
                                 hover_data={"mag": ":.1f", "depth": ":.0f", "nearest_city": True,
                                             "fault_dist_km": ":.1f"},
                                 color_continuous_scale="Turbo", zoom=4.8,
                                 center=dict(lat=38.8, lon=35), height=500, map_style="carto-positron")
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig, width="stretch")
            st.dataframe(ldf[["time", "mag", "depth", "nearest_city", "fault_dist_km", "place"]].round(2),
                         width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 9) Keşifsel analiz
# --------------------------------------------------------------------------
with tabs[8]:
    c1, c2 = st.columns(2)
    yearly = f.groupby(["year", "event_role"]).size().reset_index(name="n")
    c1.plotly_chart(px.bar(yearly, x="year", y="n", color="event_role", title="Yıllık olay sayısı"),
                    width="stretch")
    c2.plotly_chart(px.histogram(f, x="depth", nbins=80, title="Derinlik dağılımı", range_x=[0, 150]),
                    width="stretch")
    c1.plotly_chart(px.histogram(f, x="fault_dist_km", nbins=60, title="En yakın aktif faya uzaklık (km)",
                                 range_x=[0, 100]), width="stretch")
    c2.plotly_chart(px.density_heatmap(f, x="mag", y="depth", nbinsx=40, nbinsy=40, range_y=[0, 100],
                                       title="Büyüklük-derinlik yoğunluğu"), width="stretch")
