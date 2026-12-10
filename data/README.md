# Data

**Dataset:** Store Item Demand Forecasting Challenge (Kaggle), 5 years of daily sales for 50 items in 10 stores.
**Source:** https://www.kaggle.com/competitions/demand-forecasting-kernels-only

Not bundled in this repo. Download `train.csv` (accept the competition rules on Kaggle first), then aggregate it to one
row per day with columns `date, sales` (the pipeline also sums duplicate dates for you):

```bash
pip install kaggle
kaggle competitions download -c demand-forecasting-kernels-only -p data && cd data && unzip -o demand-forecasting-kernels-only.zip
python -m forecasting.run --csv data/train.csv
```
Without a CSV the pipeline runs on a clearly labelled synthetic series.
