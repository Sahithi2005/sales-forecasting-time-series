"""python -m forecasting.run [--csv path] [--horizon 28]   (no --csv => synthetic demo data)"""
import argparse, json
from pathlib import Path

import pandas as pd

from forecasting import data
from forecasting.anomalies import detect_anomalies
from forecasting.features import FEATURES, add_features
from forecasting.models import candidate_models, metrics, recursive_forecast, seasonal_naive

ROOT = Path(__file__).resolve().parents[2]


def evaluate(df, horizon=28, seed=0):
    train, test = df.iloc[:-horizon], df.iloc[-horizon:]
    results = {"seasonal_naive": metrics(test["sales"], seasonal_naive(train, horizon))}
    feat = add_features(train).dropna(subset=FEATURES)
    forecasts = {}
    for name, model in candidate_models(seed).items():
        model.fit(feat[FEATURES], feat["sales"])
        forecasts[name] = recursive_forecast(model, train, horizon)
        results[name] = metrics(test["sales"], forecasts[name])
    return results, test, forecasts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--horizon", type=int, default=28)
    a = ap.parse_args()
    df = data.load_csv(a.csv) if a.csv else data.make_synthetic()
    res, test, fc = evaluate(df, a.horizon)
    out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"date": test["date"].values, "actual": test["sales"].values, **fc}).to_csv(out / "forecast.csv", index=False)
    anomalies = detect_anomalies(df); anomalies.to_csv(out / "anomalies.csv", index=False)
    print(json.dumps(res, indent=2)); print(f"{len(anomalies)} anomalous days -> outputs/anomalies.csv")


if __name__ == "__main__":
    main()
