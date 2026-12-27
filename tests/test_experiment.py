import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m5_forecasting.experiment import BASE, MEAN, METHODS, select_method, store_adjustment
from m5_forecasting.metrics import scales, wrmsse_levels


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.items = pd.DataFrame({
            "state_id": ["CA", "CA"], "store_id": ["CA_1", "CA_1"],
            "dept_id": ["FOODS_1", "FOODS_1"], "item_id": ["A", "B"],
        })

    def test_price_weighted_hierarchy(self):
        history = np.tile([1, 2], (2, 14))
        prices = np.ones((2, 28))
        prices[1] = 3
        predicted = history + np.array([[1], [3]])
        scores = wrmsse_levels(self.items, history, prices, history, {"test": predicted})
        self.assertAlmostEqual(scores.loc["Item / store", "test"], 2.5)
        self.assertAlmostEqual(scores.loc["Total", "test"], 2.0)

    def test_scale_excludes_transition_into_first_sale(self):
        self.assertAlmostEqual(scales([[0, 0, 9, 6, 7]])[0], 5)

    def test_store_adjustment_preserves_shares(self):
        estimate = np.repeat([[2.0], [6.0]], 28, axis=1)
        adjusted = store_adjustment(self.items, estimate, np.ones_like(estimate) * 6)
        np.testing.assert_allclose(adjusted.sum(axis=0), 10)
        np.testing.assert_allclose(adjusted[1] / adjusted[0], 3)

    def test_store_guardrail_and_fallback(self):
        scores = pd.DataFrame({
            "Method": METHODS, "Item MAE": [2, 3, 1.5, 1, 1, 1],
            "Store MAE": [15, 10, 9, 11, 12, 13], "Item MSE": [9] * 6,
        }).set_index("Method")
        self.assertEqual(select_method(scores)[0], BASE)
        scores.loc[BASE, "Store MAE"] = 11
        self.assertEqual(select_method(scores)[0], MEAN)
