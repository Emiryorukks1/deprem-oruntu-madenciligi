"""Görselleştirme yardımcıları (statik matplotlib figürleri + interaktif folium haritaları)."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Polygon

from . import config as C

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})

PALETTE = sns.color_palette("tab20", 20)


def save(fig, name: str):
    path = C.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    return path


# --------------------------------------------------------------------------
# Temel harita
# --------------------------------------------------------------------------

def _load_geojson(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


_COUNTRIES = None
_FAULTS = None


def base_map(ax=None, faults: bool = True, figsize=(13, 7), extent=None):
    global _COUNTRIES, _FAULTS
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if _COUNTRIES is None:
        _COUNTRIES = _load_geojson(C.COUNTRIES_FILE)
    if _FAULTS is None:
        _FAULTS = _load_geojson(C.FAULTS_FILE)
    ax.set_facecolor("#dfe9f3")
    if _COUNTRIES:
        patches = []
        for f in _COUNTRIES["features"]:
            g = f["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            for poly in polys:
                patches.append(Polygon(np.asarray(poly[0]), closed=True))
        ax.add_collection(PatchCollection(patches, facecolor="#f7f4ee", edgecolor="#9a9a9a",
                                          linewidth=0.6, zorder=0))
    if faults and _FAULTS:
        segs = [np.asarray(line)[:, :2] for f in _FAULTS["features"] for line in f["geometry"]["coordinates"]]
        ax.add_collection(LineCollection(segs, colors="#c0392b", linewidths=0.6, alpha=0.55, zorder=1,
                                         label="Aktif faylar (GEM)"))
    b = C.BBOX
    ext = extent or (b["min_lon"], b["max_lon"], b["min_lat"], b["max_lat"])
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect(1 / np.cos(np.radians(np.mean(ext[2:]))))
    ax.set_xlabel("Boylam (°)")
    ax.set_ylabel("Enlem (°)")
    ax.grid(alpha=0.3)
    return ax


def mag_size(m, scale: float = 1.0):
    return scale * 2.2 ** (np.asarray(m) - 2)


# --------------------------------------------------------------------------
# Keşifsel analiz grafikleri
# --------------------------------------------------------------------------

def plot_epicenters(df: pd.DataFrame, title: str = "Deprem merkez üsleri"):
    fig, ax = plt.subplots(figsize=(13, 7))
    base_map(ax)
    d = df.sort_values("mag")
    sc = ax.scatter(d["longitude"], d["latitude"], s=mag_size(d["mag"], 0.6), c=d["depth"].clip(upper=100),
                    cmap="viridis_r", alpha=0.6, linewidths=0, zorder=2)
    big = df[df["mag"] >= 6.5]
    ax.scatter(big["longitude"], big["latitude"], marker="*", s=260, c="gold", edgecolors="k",
               linewidths=0.8, zorder=3, label="M ≥ 6.5")
    for _, r in big.iterrows():
        ax.annotate(f"{r['time'].year} M{r['mag']:.1f}", (r["longitude"], r["latitude"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=8, weight="bold", zorder=4)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="Derinlik (km)")
    ax.legend(loc="lower left")
    ax.set_title(title)
    return fig


def plot_temporal_overview(df: pd.DataFrame, mc: float):
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    d = df.set_index(df["time"].dt.tz_localize(None))
    yearly = d.resample("YS").size()
    yearly_c = d[d["mag"] >= mc].resample("YS").size()
    axes[0].bar(yearly.index.year, yearly.values, color="#95a5a6", label=f"Tümü (M≥{C.MIN_MAGNITUDE})")
    axes[0].bar(yearly_c.index.year, yearly_c.values, color="#2c3e50", label=f"M≥Mc ({mc})")
    axes[0].set_ylabel("Olay sayısı / yıl")
    axes[0].legend()
    axes[0].set_title("Yıllık deprem sayısı")

    energy = d["energy_J"].resample("YS").sum()
    axes[1].bar(energy.index.year, energy.values, color="#e67e22")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Enerji (J, log)")
    axes[1].set_title("Yıllık açığa çıkan sismik enerji")

    big = df[df["mag"] >= 5]
    axes[2].vlines(big["time"].dt.year + big["time"].dt.dayofyear / 365, 5, big["mag"], color="#c0392b", lw=1)
    axes[2].scatter(big["time"].dt.year + big["time"].dt.dayofyear / 365, big["mag"], s=12, color="#c0392b")
    axes[2].set_ylim(5, max(8, big["mag"].max() + 0.2))
    axes[2].set_ylabel("Büyüklük")
    axes[2].set_title("M ≥ 5 depremler")
    axes[2].set_xlabel("Yıl")
    fig.tight_layout()
    return fig


def plot_depth_mag(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.histplot(df["mag"], bins=np.arange(2.5, df["mag"].max() + 0.1, 0.1), ax=axes[0], color="#34495e")
    axes[0].set_yscale("log")
    axes[0].set_title("Büyüklük dağılımı")
    sns.histplot(df["depth"].clip(upper=150), bins=60, ax=axes[1], color="#16a085")
    axes[1].set_title("Derinlik dağılımı (km)")
    sns.histplot(df["fault_dist_km"].clip(upper=100), bins=50, ax=axes[2], color="#c0392b", stat="percent")
    axes[2].axvline(10, ls="--", c="k")
    axes[2].set_title("En yakın aktif faya uzaklık (km)")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Sismoloji grafikleri
# --------------------------------------------------------------------------

def plot_gutenberg_richter(mags, gr, ax=None, label: str = "", color="#2c3e50"):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    mags = np.asarray(mags)
    bins = np.round(np.arange(mags.min(), mags.max() + 0.1, 0.1), 1)
    cum = np.array([(mags >= m - 1e-9).sum() for m in bins])
    ax.semilogy(bins, cum, "o", ms=4, color=color, alpha=0.8, label=f"{label} Kümülatif N(≥M)")
    m_line = np.linspace(gr.mc, mags.max(), 50)
    ax.semilogy(m_line, 10 ** (gr.a - gr.b * m_line), "-", color="#c0392b", lw=2,
                label=f"{label} b = {gr.b:.2f} ± {gr.b_err:.2f}")
    ax.axvline(gr.mc, ls="--", color="gray")
    ax.text(gr.mc + 0.05, cum.max() * 0.6, f"Mc = {gr.mc}", color="gray")
    ax.set_xlabel("Büyüklük (M)")
    ax.set_ylabel("Kümülatif olay sayısı")
    ax.legend()
    return ax


def plot_omori(t_after, fit, fit_until: float | None = None, title: str = ""):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    t = np.sort(np.asarray(t_after))
    edges = np.logspace(np.log10(max(t.min(), 1e-3)), np.log10(t.max()), 35)
    counts, _ = np.histogram(t, bins=edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    rate = counts / np.diff(edges)
    axes[0].loglog(centers[counts > 0], rate[counts > 0], "o", color="#2c3e50", label="Gözlenen")
    tt = np.logspace(np.log10(edges[0]), np.log10(t.max()), 200)
    axes[0].loglog(tt, fit.rate(tt), "-", color="#c0392b", lw=2,
                   label=f"Omori-Utsu: p={fit.p:.2f}, c={fit.c:.3f}")
    if fit_until:
        axes[0].axvline(fit_until, ls="--", color="gray", label=f"Eğitim sınırı ({fit_until:g} gün)")
    axes[0].set_xlabel("Ana şoktan sonra geçen süre (gün)")
    axes[0].set_ylabel("Artçı oranı (olay/gün)")
    axes[0].legend()
    axes[0].set_title("Artçı oranı (log-log)")

    axes[1].plot(t, np.arange(1, len(t) + 1), color="#2c3e50", lw=2, label="Gözlenen kümülatif")
    tt = np.linspace(0, t.max(), 400)
    axes[1].plot(tt, [fit.expected_count(fit.t_start, x) if x > fit.t_start else 0 for x in tt],
                 "--", color="#c0392b", lw=2, label="Omori tahmini")
    if fit_until:
        axes[1].axvline(fit_until, ls=":", color="gray")
    axes[1].set_xlabel("Ana şoktan sonra geçen süre (gün)")
    axes[1].set_ylabel("Kümülatif artçı sayısı")
    axes[1].legend()
    axes[1].set_title("Kümülatif artçı sayısı")
    fig.suptitle(title, weight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Kümeleme grafikleri
# --------------------------------------------------------------------------

def plot_zones(zoned: pd.DataFrame, zs: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13, 7))
    base_map(ax)
    noise = zoned[zoned["zone"] < 0]
    ax.scatter(noise["longitude"], noise["latitude"], s=3, c="lightgray", zorder=2, label="Gürültü")
    for i, r in zs.iterrows():
        g = zoned[zoned["zone"] == r["zone"]]
        ax.scatter(g["longitude"], g["latitude"], s=6, color=PALETTE[i % 20], zorder=3, alpha=0.8)
        ax.annotate(r["name"], (r["lon"], r["lat"]), fontsize=8, weight="bold", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75, lw=0))
    ax.set_title(f"HDBSCAN ile keşfedilen {len(zs)} sismik zon (ana şoklar)")
    return fig


def plot_sequences_map(seq: pd.DataFrame, color_col: str = "rule_type"):
    fig, ax = plt.subplots(figsize=(13, 7))
    base_map(ax)
    cats = seq[color_col].astype(str).unique()
    colors = dict(zip(sorted(cats), sns.color_palette("Set1", len(cats))))
    for cat, g in seq.groupby(seq[color_col].astype(str)):
        ax.scatter(g["lon"], g["lat"], s=np.sqrt(g["n_events"]) * 12, color=colors[cat], alpha=0.65,
                   edgecolors="k", linewidths=0.4, label=f"{cat} ({len(g)})", zorder=3)
    ax.legend(loc="lower left", title="Sekans tipi")
    ax.set_title("ST-DBSCAN ile tespit edilen deprem sekansları (daire boyutu ∝ √olay sayısı)")
    return fig


def plot_trigger_heatmap(trig: pd.DataFrame, value: str = "lift", max_zones: int = 15):
    zones = trig.groupby("trigger_zone")["n_triggers"].first().sort_values(ascending=False).index[:max_zones]
    m = trig[trig["trigger_zone"].isin(zones)].pivot(index="trigger_zone", columns="target_zone", values=value)
    sig = trig[trig["trigger_zone"].isin(zones)].pivot(index="trigger_zone", columns="target_zone",
                                                       values="q_value")
    fig, ax = plt.subplots(figsize=(14, 7))
    annot = m.round(1).astype(str).where(sig < 0.05, "")
    sns.heatmap(m, cmap="RdBu_r", center=1, vmax=min(np.nanpercentile(m.values, 98), 10),
                annot=annot, fmt="", linewidths=0.4, ax=ax, cbar_kws=dict(label="Lift"))
    ax.set_xlabel("Hedef zon (M≥4, 30 gün içinde)")
    ax.set_ylabel("Tetikleyici zon (M≥5)")
    ax.set_title("Zonlar arası ardışık aktivite (sayılar: q < 0.05 olan anlamlı lift değerleri)")
    return fig


# --------------------------------------------------------------------------
# Folium (interaktif HTML) haritalar
# --------------------------------------------------------------------------

def folium_time_map(df: pd.DataFrame, min_mag: float = 4.0, path=None):
    """Zaman kaydırıcılı animasyonlu harita (TimestampedGeoJson)."""
    import folium
    from folium.plugins import TimestampedGeoJson

    d = df[df["mag"] >= min_mag].sort_values("time")
    m = folium.Map(location=[38.8, 35.0], zoom_start=6, tiles="OpenStreetMap")
    cmap = plt.get_cmap("plasma")
    feats = []
    for _, r in d.iterrows():
        col = "#%02x%02x%02x" % tuple(int(255 * c) for c in cmap(min((r["mag"] - min_mag) / 3.5, 1))[:3])
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [r["longitude"], r["latitude"]]},
            "properties": {
                "time": r["time"].strftime("%Y-%m-%d"),
                "popup": f"<b>M{r['mag']:.1f}</b><br>{r['time']:%Y-%m-%d %H:%M} UTC<br>"
                         f"Derinlik: {r['depth']:.0f} km<br>{r['place']}",
                "icon": "circle",
                "iconstyle": {"fillColor": col, "fillOpacity": 0.8, "stroke": False,
                              "radius": float(1.6 ** (r["mag"] - 2))},
            },
        })
    TimestampedGeoJson({"type": "FeatureCollection", "features": feats}, period="P1M", duration="P6M",
                       add_last_point=False, auto_play=False, loop=False, max_speed=20,
                       loop_button=True, date_options="YYYY-MM", time_slider_drag_update=True).add_to(m)
    path = path or (C.MAPS_DIR / "zaman_animasyonu.html")
    m.save(str(path))
    return path


def folium_heat_zone_map(df: pd.DataFrame, zs: pd.DataFrame, path=None):
    import folium
    from folium.plugins import HeatMap

    m = folium.Map(location=[38.8, 35.0], zoom_start=6, tiles="OpenStreetMap")
    HeatMap(df[["latitude", "longitude", "mag"]].assign(w=lambda x: x["mag"] - 2)[["latitude", "longitude", "w"]]
            .values.tolist(), radius=8, blur=10, name="Yoğunluk ısı haritası").add_to(m)
    if C.FAULTS_FILE.exists():
        folium.GeoJson(str(C.FAULTS_FILE), name="Aktif faylar",
                       style_function=lambda _: {"color": "#c0392b", "weight": 1.2, "opacity": 0.7}).add_to(m)
    zg = folium.FeatureGroup(name="Sismik zonlar")
    for _, r in zs.iterrows():
        folium.Marker([r["lat"], r["lon"]], tooltip=r["name"],
                      popup=(f"<b>{r['name']}</b><br>Ana şok: {r['n_mainshocks']}<br>"
                             f"Maks. M: {r['max_mag']:.1f}<br>b-değeri: {r['b_value']:.2f}<br>"
                             f"Ort. derinlik: {r['mean_depth']:.0f} km"),
                      icon=folium.Icon(color="darkred", icon="info-sign")).add_to(zg)
    zg.add_to(m)
    big = folium.FeatureGroup(name="M ≥ 6")
    for _, r in df[df["mag"] >= 6].iterrows():
        folium.CircleMarker([r["latitude"], r["longitude"]], radius=2 * (r["mag"] - 4), color="black",
                            fill=True, fill_color="gold", fill_opacity=0.9,
                            popup=f"M{r['mag']:.1f} - {r['time']:%Y-%m-%d}<br>{r['place']}").add_to(big)
    big.add_to(m)
    folium.LayerControl().add_to(m)
    path = path or (C.MAPS_DIR / "isi_haritasi_ve_zonlar.html")
    m.save(str(path))
    return path
