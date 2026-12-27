"""Small synthetic histories keep these checks independent of the M5 download."""

import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m5_forecasting.features import Panel, features
from m5_forecasting.experiment import context_features


class ForecastFeaturesTest(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2016-01-04", periods=112)
        calendar = pd.DataFrame({
            "event_name_1": None, "snap_CA": 0, "snap_TX": 1, "snap_WI": 0,
        }, index=dates)
        items = pd.DataFrame({
            "store_id": ["TX_1", "CA_1"], "dept_id": ["FOODS_1", "FOODS_1"],
            "state_id": ["TX", "CA"], "item_id": ["A", "B"],
        })
        units = np.zeros((2, len(dates)), dtype="int16")
        units[0] = np.arange(1, len(dates) + 1)
        prices = np.ones_like(units, dtype="float32")
        self.panel = Panel(items, dates, units, prices, calendar)
        self.start = dates[84]
        self.offsets = np.tile(np.arange(28), (2, 1))

    def test_forecast_cannot_use_future_sales_or_prices(self):
        before = features(self.panel, self.start, self.offsets)
        self.panel.units[:, 84:] = 999
        self.panel.prices[:, 84:] = 500
        after = features(self.panel, self.start, self.offsets)
        pd.testing.assert_frame_equal(before, after)

    def test_all_leads_share_cutoff_and_use_correct_weekday(self):
        x = features(self.panel, self.start, self.offsets)
        np.testing.assert_allclose(x.mean_28[:28], np.mean(np.arange(57, 85)))
        np.testing.assert_array_equal(x.last_same_weekday[:28], np.tile(np.arange(78, 85), 4))
        self.assertEqual(x.weekday_mean_4w.iloc[0], np.mean([57, 64, 71, 78]))
        self.assertEqual(x.weekday_mean_12w.iloc[27], np.mean(np.arange(7, 85, 7)))
        self.assertEqual(x.lead.iloc[27], 28)
        self.assertEqual(x.zero_share_84.iloc[28], 1)
        self.assertEqual(x.days_since_sale_capped.iloc[28], 85)
        self.assertEqual(x.days_since_sale_capped.iloc[0], 1)

    def test_item_order_and_calendar(self):
        self.panel.calendar.loc[self.start, "event_name_1"] = "Festival"
        offsets = np.array([[0], [27]])
        x = features(self.panel, self.start, offsets)
        self.assertEqual(x.snap.tolist(), [1, 0])
        self.assertEqual(x.event.tolist(), [1, 0])
        self.assertEqual(x.weekday.tolist(), [0, 6])
        self.assertEqual(self.panel.actuals(self.start)[0, 0], 85)

    def test_missing_history_or_invalid_lead_is_rejected(self):
        with self.assertRaises(ValueError):
            features(self.panel, self.start - pd.Timedelta(days=1), self.offsets)
        with self.assertRaises(ValueError):
            features(self.panel, self.start, np.array([[-1], [28]]))

    def test_other_store_features_exclude_this_store_and_future(self):
        self.panel.items["item_id"] = "A"
        x = context_features(self.panel, self.start, self.offsets)
        self.assertEqual(x.other_stores_28.iloc[0], 0)
        self.assertEqual(x.other_stores_28.iloc[-1], 70.5)
        self.panel.units[:, 84:] = 123
        self.panel.prices[:, 84:] = 456
        changed = context_features(self.panel, self.start, self.offsets)
        pd.testing.assert_frame_equal(x, changed)


if __name__ == "__main__":
    unittest.main()
