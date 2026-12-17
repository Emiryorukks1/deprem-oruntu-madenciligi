"""Birliktelik kuralı madenciliği ve zonlar arası etkileşim analizi.

1. **Apriori**: Her zaman penceresi bir "sepet", o pencerede aktif olan sismik zonlar
   "ürün" kabul edilir → "X zonu aktifken Y zonu da aktif olur" kuralları.
2. **Ardışık tetiklenme analizi**: A zonundaki M≥5 bir depremden sonraki N gün içinde
   B zonunda M≥4 deprem olma olasılığı, Poisson taban çizgisiyle karşılaştırılır (lift)
   ve binom testiyle anlamlılığı ölçülür.

Not: Bulunan ilişkiler istatistiksel birlikteliklerdir; nedensellik veya deprem tahmini
anlamına gelmez.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from scipy.stats import binomtest


def build_transactions(zoned: pd.DataFrame, zone_names: dict, min_mag: float = 4.0,
                       freq: str = "MS") -> pd.DataFrame:
    """Zaman pencerelerini (varsayılan: aylık) one-hot sepet matrisine dönüştürür."""
    d = zoned[(zoned["zone"] >= 0) & (zoned["mag"] >= min_mag)].copy()
    d["zone_name"] = d["zone"].map(zone_names)
    d["window"] = d["time"].dt.tz_localize(None).dt.to_period(freq[0]).dt.start_time
    basket = pd.crosstab(d["window"], d["zone_name"]).astype(bool)
    # Hiç olay olmayan pencereleri de ekle (destek değerleri doğru hesaplansın)
    all_windows = pd.date_range(basket.index.min(), basket.index.max(), freq=freq)
    return basket.reindex(all_windows, fill_value=False)


def mine_rules(basket: pd.DataFrame, min_support: float = 0.05, min_lift: float = 1.2,
               min_confidence: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    itemsets = apriori(basket, min_support=min_support, use_colnames=True)
    if itemsets.empty:
        return itemsets, pd.DataFrame()
    rules = association_rules(itemsets, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence].copy()
    for col in ("antecedents", "consequents"):
        rules[col] = rules[col].apply(lambda s: ", ".join(sorted(s)))
    cols = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
    return itemsets, rules[cols].sort_values("lift", ascending=False).reset_index(drop=True)


def triggering_matrix(zoned: pd.DataFrame, zone_names: dict, trigger_mag: float = 5.0,
                      target_mag: float = 4.0, window_days: float = 30.0) -> pd.DataFrame:
    """A zonundaki tetikleyici depremden sonra B zonunda deprem olma lift'i ve p-değeri."""
    d = zoned[zoned["zone"] >= 0]
    total_days = d["t_days"].max() - d["t_days"].min()
    rows = []
    for za, na in zone_names.items():
        triggers = d.loc[(d["zone"] == za) & (d["mag"] >= trigger_mag), "t_days"].to_numpy()
        if len(triggers) < 3:
            continue
        for zb, nb in zone_names.items():
            if za == zb:
                continue
            tb = np.sort(d.loc[(d["zone"] == zb) & (d["mag"] >= target_mag), "t_days"].to_numpy())
            if len(tb) == 0:
                continue
            # Her tetikleyiciden sonraki pencerede en az bir hedef olay var mı?
            lo = np.searchsorted(tb, triggers, side="right")
            hi = np.searchsorted(tb, triggers + window_days, side="right")
            hits = int(np.sum(hi > lo))
            # Poisson taban çizgisi: rastgele bir pencerede en az bir olay olasılığı
            p0 = 1 - np.exp(-len(tb) / total_days * window_days)
            obs = hits / len(triggers)
            rows.append(dict(trigger_zone=na, target_zone=nb, n_triggers=len(triggers), hits=hits,
                             p_observed=obs, p_baseline=p0, lift=obs / p0 if p0 > 0 else np.nan,
                             p_value=binomtest(hits, len(triggers), p0, alternative="greater").pvalue))
    out = pd.DataFrame(rows)
    if not out.empty:
        # Çoklu test düzeltmesi (Benjamini-Hochberg)
        p = out["p_value"].to_numpy()
        order = np.argsort(p)
        ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
        q = np.minimum.accumulate(ranked[::-1])[::-1]
        out.loc[out.index[order], "q_value"] = np.minimum(q, 1)
    return out.sort_values("lift", ascending=False).reset_index(drop=True)
