"""Veri indirme modülü.

- USGS FDSN Event Web Service üzerinden Türkiye ve çevresi deprem kataloğu
- Natural Earth ülke sınırları (statik haritalar için)
- GEM Global Active Faults aktif fay veritabanı (bölgeye kırpılmış)

Kullanım:
    python -m src.data_loader            # eksik olan her şeyi indirir
    python -m src.data_loader --force    # her şeyi yeniden indirir
"""
from __future__ import annotations

import argparse
import io
import json
import time
from datetime import date

import pandas as pd
import requests

from . import config as C


def _get(url: str, params: dict | None = None, retries: int = 8, timeout: int = 120) -> requests.Response:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:  # pragma: no cover - ağ hatası
            if attempt == retries:
                raise
            wait = 2 ** attempt
            print(f"  ! İstek başarısız ({exc}); {wait} sn sonra tekrar denenecek...")
            time.sleep(wait)
    raise RuntimeError("ulaşılamaz")


def download_catalog(force: bool = False) -> pd.DataFrame:
    """USGS kataloğunu yıllık parçalar halinde indirir (API limiti: 20.000 olay/istek)."""
    if C.RAW_CATALOG.exists() and not force:
        print(f"Katalog zaten mevcut: {C.RAW_CATALOG.name}")
        return pd.read_csv(C.RAW_CATALOG)

    frames = []
    end_year = date.today().year
    chunk_dir = C.RAW_DIR / "parcalar"
    chunk_dir.mkdir(exist_ok=True)
    for year in range(C.START_YEAR, end_year + 1):
        # Yoğun yıllarda limit aşılmasın diye yılı iki yarıya bölüyoruz
        for half, (start, end) in enumerate(((f"{year}-01-01", f"{year}-07-01"),
                                             (f"{year}-07-01", f"{year + 1}-01-01"))):
            chunk = chunk_dir / f"{year}_{half + 1}.csv"
            # Yarım kalan indirmeler kaldığı yerden devam eder (içinde bulunulan yıl hariç)
            if chunk.exists() and not force and year < end_year:
                frames.append(pd.read_csv(chunk))
                continue
            params = dict(
                format="csv", starttime=start, endtime=end,
                minlatitude=C.BBOX["min_lat"], maxlatitude=C.BBOX["max_lat"],
                minlongitude=C.BBOX["min_lon"], maxlongitude=C.BBOX["max_lon"],
                minmagnitude=C.MIN_MAGNITUDE, orderby="time-asc",
            )
            r = _get(C.USGS_URL, params)
            if r.text.strip():
                df = pd.read_csv(io.StringIO(r.text))
                df.to_csv(chunk, index=False)
                frames.append(df)
                print(f"  {start} → {end}: {len(df):>6} olay")
    catalog = pd.concat(frames, ignore_index=True).drop_duplicates("id")
    catalog.to_csv(C.RAW_CATALOG, index=False)
    print(f"Toplam {len(catalog)} olay kaydedildi → {C.RAW_CATALOG}")
    return catalog


def download_countries(force: bool = False) -> None:
    if C.COUNTRIES_FILE.exists() and not force:
        return
    print("Ülke sınırları indiriliyor...")
    gj = _get(C.COUNTRIES_URL).json()
    pad = 6
    keep = []
    for feat in gj["features"]:
        coords = json.dumps(feat["geometry"]["coordinates"])
        # Kaba bir kutu filtresi: bölgeye yakın ülkeleri tut
        nums = [float(x) for x in coords.replace("[", " ").replace("]", " ").replace(",", " ").split()]
        lons, lats = nums[0::2], nums[1::2]
        if (min(lons) < C.BBOX["max_lon"] + pad and max(lons) > C.BBOX["min_lon"] - pad
                and min(lats) < C.BBOX["max_lat"] + pad and max(lats) > C.BBOX["min_lat"] - pad):
            keep.append({"type": "Feature",
                         "properties": {"name": feat["properties"].get("NAME", "")},
                         "geometry": feat["geometry"]})
    C.COUNTRIES_FILE.write_text(json.dumps({"type": "FeatureCollection", "features": keep}), encoding="utf-8")
    print(f"  {len(keep)} ülke kaydedildi.")


def download_faults(force: bool = False) -> None:
    """GEM aktif fay veritabanını indirip çalışma alanına kırpar."""
    if C.FAULTS_FILE.exists() and not force:
        return
    print("GEM aktif fay veritabanı indiriliyor (birkaç dakika sürebilir)...")
    gj = _get(C.FAULTS_URL, timeout=600).json()
    b = C.BBOX
    keep = []
    for feat in gj["features"]:
        geom = feat.get("geometry")
        if not geom:
            continue
        lines = [geom["coordinates"]] if geom["type"] == "LineString" else geom["coordinates"]
        lines = [ln for ln in lines
                 if any(b["min_lon"] <= p[0] <= b["max_lon"] and b["min_lat"] <= p[1] <= b["max_lat"] for p in ln)]
        if not lines:
            continue
        props = feat.get("properties", {})
        keep.append({"type": "Feature",
                     "properties": {"name": props.get("name"), "slip_type": props.get("slip_type"),
                                    "catalog": props.get("catalog_name")},
                     "geometry": {"type": "MultiLineString", "coordinates": lines}})
    C.FAULTS_FILE.write_text(json.dumps({"type": "FeatureCollection", "features": keep}), encoding="utf-8")
    print(f"  {len(keep)} fay kaydedildi.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="Var olan dosyaları yeniden indir")
    args = ap.parse_args()
    download_catalog(args.force)
    for fn in (download_countries, download_faults):
        try:
            fn(args.force)
        except requests.RequestException as exc:
            print(f"! {fn.__name__} başarısız oldu ({exc}). Bu dosya opsiyoneldir; daha sonra tekrar deneyin.")


if __name__ == "__main__":
    main()
