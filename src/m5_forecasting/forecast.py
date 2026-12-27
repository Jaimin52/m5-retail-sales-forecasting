"""Apply the specification selected in notebook 05 at a fixed forecast date."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .experiment import (
    BLEND, LONG, MEAN, WEEK, all_days, context_features, fit, predict, store_adjustment,
)
from .features import HORIZON, KEYS


def forecast_window(panel, start, model_dir):
    """Fit on past labels only. Keep the trees and inputs for contribution analysis."""
    if panel.dates.max() != start - pd.Timedelta(days=1):
        raise ValueError("The panel must end one day before the forecast starts")
    model = fit(panel, start, context=True, rounds=220)
    X = context_features(panel, start, all_days(panel))
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"m5_{start.date()}.txt"
    model.save_model(str(path))
    model = lgb.Booster(model_file=str(path))
    if X.columns.tolist() != model.feature_name():
        raise ValueError("Model and prediction features differ")

    forecasts = {
        MEAN: X["mean_28"].to_numpy().reshape(-1, HORIZON),
        WEEK: X["weekday_mean_4w"].to_numpy().reshape(-1, HORIZON),
        LONG: predict(model, X, 220),
    }
    forecasts[BLEND] = store_adjustment(panel.items, forecasts[LONG], forecasts[WEEK])
    return forecasts, model, X


def daily_table(items, start, predictions):
    """One row per item and store, with an ISO date for each forecast column."""
    if items.duplicated(KEYS).any() or items[KEYS].isna().any().any():
        raise ValueError("Missing or duplicate item-store keys")
    if predictions.shape != (len(items), HORIZON):
        raise ValueError("Expected 28 daily forecasts per item-store pair")
    if not np.isfinite(predictions).all() or (predictions < 0).any():
        raise ValueError("Invalid sales predictions")
    days = pd.date_range(start, periods=HORIZON).strftime("%Y-%m-%d")
    return pd.DataFrame(predictions, index=pd.MultiIndex.from_frame(items[KEYS]), columns=days)
