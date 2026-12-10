import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 28)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar + lag/rolling features. Every lag/rolling term uses only past values (shifted)."""
    df = df.copy()
    d = df["date"]
    df["dow"], df["month"], df["dayofyear"] = d.dt.dayofweek, d.dt.month, d.dt.dayofyear
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["sin_year"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["cos_year"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["t"] = np.arange(len(df))
    for k in LAGS:
        df[f"lag_{k}"] = df["sales"].shift(k)
    df["roll_mean_7"] = df["sales"].shift(1).rolling(7).mean()
    df["roll_mean_28"] = df["sales"].shift(1).rolling(28).mean()
    return df


FEATURES = ["dow", "month", "is_weekend", "sin_year", "cos_year", "t",
            *[f"lag_{k}" for k in LAGS], "roll_mean_7", "roll_mean_28"]
