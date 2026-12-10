# Sales Forecasting with Time Series

Trend, seasonality and anomaly analysis plus multi-step sales forecasting for planning.

## What it does
- **Features:** calendar (day of week, month, yearly sine/cosine), lags (1, 7, 14, 28) and rolling means - all built
  from *past* values only (tested for leakage).
- **Models:** seasonal-naive baseline vs Ridge vs Gradient Boosting, forecast **recursively** over a 28-day holdout.
- **Metrics:** MAE, RMSE, MAPE.
- **Anomalies:** robust z-score of residuals vs a rolling median after removing weekday seasonality.

## Run
```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -m forecasting.run                         # synthetic demo series
python -m forecasting.run --csv data/sales.csv    # needs columns: date, sales  (daily; multiple rows per day are summed)
python -m unittest discover -s tests -v
```
With no `--csv` it uses a **synthetic** series (trend + weekly + yearly seasonality + 6 injected anomalies), so demo
metrics describe the generator, not real sales. A good real dataset: Kaggle *Store Item Demand Forecasting Challenge*
(aggregate `sales` by `date` first). Note that on the synthetic data Ridge beats the baseline while Gradient Boosting
does not - model choice should be validated on your own data.

## Dataset
Source, size and download steps: [`data/README.md`](data/README.md).
