import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m5_forecasting.experiment import score, training_data
from m5_forecasting.features import Panel
from m5_forecasting.forecast import daily_table, forecast_window


class ForecastTest(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp("2016-05-23")
        self.items = pd.DataFrame({
            "store_id": ["CA_1", "CA_1", "TX_1"], "item_id": ["B", "A", "A"],
            "dept_id": ["FOODS_1"] * 3, "state_id": ["CA", "CA", "TX"],
        })
        self.values = np.arange(84, dtype=float).reshape(3, 28)

    def test_export_preserves_row_order_and_dates(self):
        result = daily_table(self.items, self.start, self.values)
        self.assertEqual(result.loc[("CA_1", "B"), "2016-05-23"], 0)
        self.assertEqual(result.loc[("CA_1", "A"), "2016-06-19"], 55)
        self.assertEqual(result.loc[("TX_1", "A"), "2016-06-19"], 83)

    def test_bad_exports_fail(self):
        for bad in (self.values[:, :-1], -self.values, self.values * np.nan):
            with self.assertRaises(ValueError):
                daily_table(self.items, self.start, bad)
        with self.assertRaises(ValueError):
            daily_table(self.items.iloc[[0, 0, 1]], self.start, self.values)

    def test_store_mae_sums_before_absolute_value(self):
        actual = np.ones_like(self.values)
        estimates = actual + np.array([[1], [-1], [2]])
        metrics = score(self.items, actual, {"model": estimates})
        self.assertAlmostEqual(metrics.loc["model", "Item MAE"], 4 / 3)
        self.assertEqual(metrics.loc["model", "Store MAE"], 1)

    def test_training_targets_end_before_forecast(self):
        dates = pd.date_range(end=self.start, periods=470)
        calendar = pd.DataFrame({
            "event_name_1": None, "snap_CA": 0, "snap_TX": 1, "snap_WI": 0,
        }, index=dates)
        units = np.ones((3, len(dates)))
        units[:, -1] = 999
        panel = Panel(self.items, dates, units, np.ones_like(units), calendar)
        X, y = training_data(panel, self.start, context=False)
        self.assertEqual(len(X), 52 * 3)
        np.testing.assert_array_equal(y, np.ones(52 * 3))
        with self.assertRaisesRegex(ValueError, "one day before"):
            forecast_window(panel, self.start, Path("models"))
