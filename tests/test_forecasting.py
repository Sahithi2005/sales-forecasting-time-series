import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forecasting import data, models  # noqa: E402
from forecasting.anomalies import detect_anomalies  # noqa: E402
from forecasting.features import FEATURES, add_features  # noqa: E402
from forecasting.run import evaluate  # noqa: E402


class ForecastTest(unittest.TestCase):
    def test_lag_features_use_only_the_past(self):
        df = add_features(data.make_synthetic(120))
        self.assertTrue(np.isnan(df.loc[0, "lag_1"]))
        self.assertEqual(df.loc[10, "lag_7"], df.loc[3, "sales"])
        self.assertAlmostEqual(df.loc[40, "roll_mean_7"], df.loc[33:39, "sales"].mean())

    def test_mape(self):
        self.assertAlmostEqual(models.mape([100, 200], [110, 180]), 10.0)

    def test_ml_models_beat_seasonal_naive(self):
        res, _, _ = evaluate(data.make_synthetic(), horizon=28)
        best = min(res["ridge"]["MAPE_%"], res["gradient_boosting"]["MAPE_%"])
        self.assertLess(best, res["seasonal_naive"]["MAPE_%"])

    def test_anomaly_detector_finds_injected_spikes(self):
        df = data.make_synthetic()
        found = detect_anomalies(df)
        self.assertGreaterEqual(len(found), 3)
        self.assertLessEqual(len(found), 25)


if __name__ == "__main__":
    unittest.main()
