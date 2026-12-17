"""Gözetimli Makine Öğrenmesi ve Anomali Tespiti modülü.

1. **Büyük Artçı Riski Tahmini (Gözetimli Sınıflandırma):**
   - Problem: Homojen katalogdaki (M ≥ 4.3) bir ana şokun ardından ilk 24 saatte
     gözlenen özelliklere bakarak, 1–30. günler arasında aynı bölgede en az bir
     M ≥ 4.3 artçı olup olmayacağını tahmin etmek.
   - Veri sızıntısı önleme: Tüm öznitelikler yalnızca t ≤ t0 + 1 gün verisinden
     ve homojen M ≥ 4.3 alt kümesinden üretilir (2009 USGS eşik kayması sızıntısı
     engellenir). Doğrulama yalnızca kronolojik `TimeSeriesSplit` + son %20
     zamansal test seti ile yapılır.
   - Karşılaştırılan modeller: Dummy (taban), Logistic Regression, Random Forest,
     Extra Trees, HistGradientBoosting.
   - Metrikler: ROC-AUC, PR-AUC (Average Precision), F1, Brier Skoru.
   - Açıklanabilirlik: Test seti üzerinde Permütasyon Önem Analizi.

2. **Sismik Anomali Tespiti (Gözetimsiz):**
   - Haftalık homojen (M ≥ 4.3) aktivite serisi üzerinde `IsolationForest` ve
     `LocalOutlierFactor` (LOF) uzlaşı (consensus) anomalileri.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import seismology as S
from .preprocessing import haversine_km

FEATURE_COLS = [
    "main_mag",
    "depth",
    "fault_dist_km",
    "latitude",
    "longitude",
    "n_after_24h",
    "max_after_24h",
    "energy_24h_log",
    "n_fore_7d",
    "local_rate_1y",
]


def build_aftershock_dataset(df: pd.DataFrame, min_mag: float = 4.3,
                             lookahead_days: float = 30.0) -> pd.DataFrame:
    """Ana şoklar için veri sızıntısız (t ≤ t0 + 1 gün) ML veri seti oluşturur."""
    # Homojen eşik üstü olaylar (2009 eşik kayması sızıntısını önlemek için)
    dh = df[df["mag"] >= min_mag].sort_values("t_days").reset_index(drop=True)
    t = dh["t_days"].to_numpy()
    lat = dh["latitude"].to_numpy()
    lon = dh["longitude"].to_numpy()
    mag = dh["mag"].to_numpy()
    energy = dh["energy_J"].to_numpy()
    max_t = t.max() - lookahead_days

    mains = dh[(dh["is_mainshock"]) & (dh["t_days"] >= 365.0) & (dh["t_days"] <= max_t)].copy()
    rows = []
    for _, r in mains.iterrows():
        t0 = r["t_days"]
        la0, lo0, m0 = r["latitude"], r["longitude"], r["mag"]
        rad_km = float(S.gk_window(m0)[0])

        # 1) Geçmiş 1 yıl yerel arka plan aktivitesi (t0 - 365 .. t0, <= 100 km)
        lo_1y = np.searchsorted(t, t0 - 365.0, side="left")
        hi_0 = np.searchsorted(t, t0, side="left")
        idx_1y = np.arange(lo_1y, hi_0)
        d_1y = haversine_km(la0, lo0, lat[idx_1y], lon[idx_1y]) if len(idx_1y) else np.array([])
        local_1y = int((d_1y <= 100.0).sum())

        # 2) Öncü aktivite (son 7 gün, <= rad_km)
        lo_7d = np.searchsorted(t, t0 - 7.0, side="left")
        idx_7d = np.arange(lo_7d, hi_0)
        d_7d = haversine_km(la0, lo0, lat[idx_7d], lon[idx_7d]) if len(idx_7d) else np.array([])
        n_fore = int((d_7d <= rad_km).sum())

        # 3) İlk 24 saat artçıları (t0 < t <= t0 + 1, <= rad_km)
        lo_after = np.searchsorted(t, t0, side="right")
        hi_24h = np.searchsorted(t, t0 + 1.0, side="right")
        idx_24h = np.arange(lo_after, hi_24h)
        if len(idx_24h):
            d_24h = haversine_km(la0, lo0, lat[idx_24h], lon[idx_24h])
            m_24h = idx_24h[d_24h <= rad_km]
        else:
            m_24h = np.array([], dtype=int)
        n_24h = int(len(m_24h))
        max_24h = float(mag[m_24h].max()) if n_24h else 0.0
        e_24h_log = float(np.log10(energy[m_24h].sum() + 1.0)) if n_24h else 0.0

        # 4) Hedef (y): t0 + 1 < t <= t0 + 30 gün içinde M >= min_mag artçı var mı?
        hi_30d = np.searchsorted(t, t0 + lookahead_days, side="right")
        idx_fut = np.arange(hi_24h, hi_30d)
        if len(idx_fut):
            d_fut = haversine_km(la0, lo0, lat[idx_fut], lon[idx_fut])
            y = int(np.any(d_fut <= rad_km))
        else:
            y = 0

        rows.append(dict(
            id=r["id"], time=r["time"], t_days=t0,
            main_mag=m0, depth=r["depth"], fault_dist_km=r["fault_dist_km"],
            latitude=la0, longitude=lo0,
            n_after_24h=n_24h, max_after_24h=max_24h, energy_24h_log=e_24h_log,
            n_fore_7d=n_fore, local_rate_1y=local_1y,
            target=y,
        ))
    return pd.DataFrame(rows).sort_values("t_days").reset_index(drop=True)


def _make_models(seed: int = 42) -> dict:
    return {
        "Taban (Dummy)": DummyClassifier(strategy="prior"),
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300, max_depth=6, min_samples_leaf=8,
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
            ),
        ),
        "Extra Trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=300, max_depth=7, min_samples_leaf=6,
                class_weight="balanced", random_state=seed, n_jobs=-1,
            ),
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, max_depth=4, learning_rate=0.05,
            min_samples_leaf=15, l2_regularization=1.0,
            class_weight="balanced", random_state=seed,
        ),
    }


def train_and_evaluate(ds: pd.DataFrame, seed: int = 42) -> dict:
    """Kronolojik TimeSeriesSplit (5 kat) + son %20 holdout test ile model karşılaştırması."""
    ds = ds.sort_values("t_days").reset_index(drop=True)
    split = int(len(ds) * 0.8)
    train_df, test_df = ds.iloc[:split], ds.iloc[split:]

    X_tr, y_tr = train_df[FEATURE_COLS], train_df["target"].to_numpy()
    X_te, y_te = test_df[FEATURE_COLS], test_df["target"].to_numpy()

    tscv = TimeSeriesSplit(n_splits=5)
    models = _make_models(seed)
    results = []
    curves = {}
    fitted = {}

    for name, model in models.items():
        cv_roc, cv_pr = [], []
        for tr_i, va_i in tscv.split(X_tr):
            if len(np.unique(y_tr[va_i])) < 2:
                continue
            model.fit(X_tr.iloc[tr_i], y_tr[tr_i])
            p_va = model.predict_proba(X_tr.iloc[va_i])[:, 1]
            cv_roc.append(roc_auc_score(y_tr[va_i], p_va))
            cv_pr.append(average_precision_score(y_tr[va_i], p_va))

        # Tüm eğitim setiyle eğit, kronolojik test setinde değerlendir
        model.fit(X_tr, y_tr)
        p_te = model.predict_proba(X_te)[:, 1]
        # F1 için eğitim setinde basit 0.5 eşiği (dengeli ağırlıklı olasılıklar)
        y_pred = (p_te >= 0.5).astype(int)
        roc = float(roc_auc_score(y_te, p_te))
        pr = float(average_precision_score(y_te, p_te))
        f1 = float(f1_score(y_te, y_pred, zero_division=0))
        brier = float(brier_score_loss(y_te, p_te))

        results.append(dict(
            model=name,
            cv_roc_auc=round(float(np.mean(cv_roc)), 3),
            cv_pr_auc=round(float(np.mean(cv_pr)), 3),
            test_roc_auc=round(roc, 3),
            test_pr_auc=round(pr, 3),
            test_f1=round(f1, 3),
            test_brier=round(brier, 3),
        ))
        fpr, tpr, _ = roc_curve(y_te, p_te)
        prec, rec, _ = precision_recall_curve(y_te, p_te)
        curves[name] = dict(fpr=fpr.tolist(), tpr=tpr.tolist(),
                            precision=prec.tolist(), recall=rec.tolist(),
                            roc_auc=roc, pr_auc=pr)
        fitted[name] = model

    res_df = pd.DataFrame(results).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    best_name = res_df.loc[res_df["model"] != "Taban (Dummy)", "model"].iloc[0]
    best_model = fitted[best_name]

    # Test seti üzerinde Permütasyon Önem Analizi (ROC-AUC düşüşü)
    perm = permutation_importance(
        best_model, X_te, y_te, scoring="roc_auc", n_repeats=30, random_state=seed, n_jobs=-1,
    )
    imp_df = pd.DataFrame(dict(
        feature=FEATURE_COLS,
        importance_mean=perm.importances_mean,
        importance_std=perm.importances_std,
    )).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return dict(
        n_total=int(len(ds)),
        n_train=int(len(train_df)),
        n_test=int(len(test_df)),
        positive_rate=round(float(ds["target"].mean()), 3),
        test_period=f"{test_df['time'].min():%Y-%m-%d} – {test_df['time'].max():%Y-%m-%d}",
        best_model=best_name,
        best_model_obj=best_model,
        feature_medians=X_tr.median().to_dict(),
        results=res_df,
        importance=imp_df,
        curves=curves,
    )


def save_model_bundle(ml_out: dict, path: Path) -> Path:
    """En iyi modeli, öznitelik medyanlarını ve test metriklerini diske kaydeder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    best_row = ml_out["results"].loc[ml_out["results"]["model"] == ml_out["best_model"]].iloc[0]
    bundle = dict(
        model=ml_out["best_model_obj"],
        model_name=ml_out["best_model"],
        features=list(FEATURE_COLS),
        medians=ml_out["feature_medians"],
        positive_rate=ml_out["positive_rate"],
        test_roc_auc=float(best_row["test_roc_auc"]),
        test_pr_auc=float(best_row["test_pr_auc"]),
    )
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: Path) -> dict:
    return joblib.load(path)


def predict_aftershock_risk(bundle: dict, inputs: dict) -> dict:
    """Tek bir ana şok senaryosu için 30 günlük M≥4.3 artçı olasılığı ve özellik katkıları."""
    feats = bundle["features"]
    medians = bundle["medians"]
    model = bundle["model"]

    row = {f: float(inputs.get(f, medians[f])) for f in feats}
    X = pd.DataFrame([row], columns=feats)
    prob = float(model.predict_proba(X)[0, 1])

    # Her özelliğin bu senaryodaki marjinal katkısı (medyana çekildiğindeki olasılık farkı)
    contribs = []
    for f in feats:
        X_alt = X.copy()
        X_alt[f] = medians[f]
        p_alt = float(model.predict_proba(X_alt)[0, 1])
        contribs.append(dict(feature=f, value=row[f], median=medians[f], delta_prob=prob - p_alt))
    contrib_df = pd.DataFrame(contribs).sort_values("delta_prob", key=np.abs, ascending=False).reset_index(drop=True)

    tier = "Yüksek" if prob >= 0.55 else ("Orta" if prob >= 0.25 else "Düşük")
    return dict(probability=prob, risk_tier=tier, contributions=contrib_df)


def detect_weekly_anomalies(df: pd.DataFrame, min_mag: float = 4.3,
                            contamination: float = 0.03, seed: int = 42) -> pd.DataFrame:
    """Haftalık homojen sismik aktivite serisinde IsolationForest + LOF anomali tespiti."""
    dh = df[df["mag"] >= min_mag].copy()
    dh = dh.set_index(dh["time"].dt.tz_localize(None))
    wk = pd.DataFrame({
        "n_events": dh["mag"].resample("W").size(),
        "max_mag": dh["mag"].resample("W").max().fillna(0),
        "log_energy": np.log10(dh["energy_J"].resample("W").sum() + 1.0),
        "mean_depth": dh["depth"].resample("W").mean(),
    })
    wk["mean_depth"] = wk["mean_depth"].fillna(wk["mean_depth"].median())
    wk = wk.reset_index().rename(columns={"time": "week"})

    feats = ["n_events", "max_mag", "log_energy", "mean_depth"]
    X = StandardScaler().fit_transform(wk[feats])

    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed)
    wk["iso_anomaly"] = iso.fit_predict(X) == -1
    wk["iso_score"] = -iso.decision_function(X)

    lof = LocalOutlierFactor(n_neighbors=25, contamination=contamination)
    wk["lof_anomaly"] = lof.fit_predict(X) == -1
    wk["lof_score"] = -lof.negative_outlier_factor_

    wk["consensus_anomaly"] = wk["iso_anomaly"] & wk["lof_anomaly"]
    return wk
