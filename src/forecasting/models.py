import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecasting.features import FEATURES, add_features


def mape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = y != 0
    return float(np.mean(np.abs((y[m] - yhat[m]) / y[m])) * 100)


def metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return {"MAE": round(float(np.mean(np.abs(y - yhat))), 3),
            "RMSE": round(float(np.sqrt(np.mean((y - yhat) ** 2))), 3),
            "MAPE_%": round(mape(y, yhat), 3)}


def seasonal_naive(train: pd.DataFrame, horizon: int, season=7) -> np.ndarray:
    """Baseline: repeat the last observed week."""
    last = train["sales"].values[-season:]
    return np.tile(last, horizon // season + 1)[:horizon]


def recursive_forecast(model, history: pd.DataFrame, horizon: int) -> np.ndarray:
    """Multi-step forecast: predict one day, append it, rebuild features, repeat (no future leakage)."""
    hist = history[["date", "sales"]].copy()
    preds = []
    for _ in range(horizon):
        nxt = pd.DataFrame({"date": [hist["date"].iloc[-1] + pd.Timedelta(days=1)], "sales": [np.nan]})
        frame = add_features(pd.concat([hist, nxt], ignore_index=True))
        yhat = float(model.predict(frame[FEATURES].iloc[[-1]])[0])
        preds.append(yhat)
        hist = pd.concat([hist, nxt.assign(sales=yhat)], ignore_index=True)
    return np.array(preds)


def candidate_models(seed=0):
    return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "gradient_boosting": GradientBoostingRegressor(random_state=seed)}
