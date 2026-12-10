"""Load a sales CSV (columns: date, sales) or generate a synthetic daily series for demos.

Any daily sales data works, e.g. Kaggle 'Store Item Demand Forecasting Challenge' (train.csv) after
aggregating:  df.groupby('date', as_index=False)['sales'].sum()
"""
import numpy as np
import pandas as pd


def load_csv(path, date_col="date", sales_col="sales") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[date_col])
    df = df.rename(columns={date_col: "date", sales_col: "sales"})[["date", "sales"]]
    df = df.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    return df.set_index("date").asfreq("D").rename_axis("date").reset_index()


def make_synthetic(days=3 * 365, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.date_range("2021-01-01", periods=days, freq="D")
    t = np.arange(days)
    trend = 200 + 0.15 * t
    weekly = 25 * np.sin(2 * np.pi * (d.dayofweek.values - 1) / 7) + 15 * (d.dayofweek.values >= 5)
    yearly = 40 * np.sin(2 * np.pi * (d.dayofyear.values - 80) / 365.25)
    sales = trend + weekly + yearly + rng.normal(0, 8, days)
    spikes = rng.choice(days, 6, replace=False)       # injected anomalies (known ground truth)
    sales[spikes] *= rng.choice([0.4, 1.8], 6)
    return pd.DataFrame({"date": d, "sales": sales.round(1)})
