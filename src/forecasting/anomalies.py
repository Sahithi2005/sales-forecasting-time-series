import pandas as pd


def detect_anomalies(df: pd.DataFrame, window=28, z=3.5) -> pd.DataFrame:
    """Flag days whose deviation from a centred rolling median is large vs the robust (MAD) spread.
    Weekly seasonality is removed first by subtracting each weekday's median residual."""
    s = df.set_index("date")["sales"]
    trend = s.rolling(window, center=True, min_periods=window // 2).median()
    resid = s - trend
    resid = resid - resid.groupby(resid.index.dayofweek).transform("median")
    mad = (resid - resid.median()).abs().median() * 1.4826
    score = (resid - resid.median()) / mad
    out = pd.DataFrame({"sales": s, "trend": trend, "robust_z": score.round(2)})
    return out[out["robust_z"].abs() > z].reset_index()
