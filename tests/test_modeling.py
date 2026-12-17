"""ML veri setinde veri sızıntısı (data leakage) ve kronolojik ayrım testleri."""
import pandas as pd

from src import config as C
from src import modeling as M


def test_aftershock_dataset_no_leakage_and_chronological():
    df = pd.read_csv(C.PROCESSED_CATALOG)
    df["time"] = pd.to_datetime(df["time"], format="ISO8601", utc=True)
    ds = M.build_aftershock_dataset(df, min_mag=4.3)

    assert len(ds) >= 500
    assert ds["t_days"].is_monotonic_increasing
    assert set(ds["target"].unique()).issubset({0, 1})
    assert ds["n_after_24h"].ge(0).all()
    assert ds["local_rate_1y"].ge(0).all()

    # Kronolojik %80/%20 ayrımında eğitim zamanları test zamanlarından kesinlikle küçük olmalı
    split = int(len(ds) * 0.8)
    assert ds.iloc[:split]["t_days"].max() <= ds.iloc[split:]["t_days"].min()


def test_ml_outperforms_dummy_baseline():
    res = pd.read_csv(C.PROCESSED_DIR / "ml_model_karsilastirma.csv")
    dummy_roc = res.loc[res["model"] == "Taban (Dummy)", "test_roc_auc"].iloc[0]
    best_roc = res.loc[res["model"] != "Taban (Dummy)", "test_roc_auc"].max()
    assert best_roc > dummy_roc + 0.05
