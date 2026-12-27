"""Shared training and scoring rules for the validation and final test notebooks."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import HORIZON, LOOKBACK, features, load_panel

TEST_START = pd.Timestamp("2016-04-25")
STARTS = pd.date_range("2016-02-01", periods=3, freq="28D")
BASE = "Original 110"
MEAN = "28-day mean"
WEEK = "Weekday mean"
SHORT = "Context 110"
LONG = "Context 220"
BLEND = "Context 220 + store"
METHODS = [MEAN, WEEK, BASE, SHORT, LONG, BLEND]
PARAMS = dict(
    objective="poisson", learning_rate=0.09, num_leaves=31, min_data_in_leaf=250,
    max_bin=127, num_threads=4, seed=42, deterministic=True, force_col_wise=True,
    verbosity=-1,
)


def panel_for(root, first_start, end_exclusive):
    first = first_start - pd.Timedelta(days=LOOKBACK + HORIZON, weeks=51)
    panel = load_panel(root, first, end_exclusive)
    if len(panel.items) != 30490 or panel.dates.max() >= end_exclusive:
        raise ValueError("Unexpected M5 series count or history cutoff")
    return panel


def context_features(panel, start, offsets):
    """Use sales strictly before start. Pool across stores and within departments."""
    X = features(panel, start, offsets)
    units = panel.history(start)[0].astype("float32")
    item = pd.factorize(panel.items.item_id)[0]
    count = np.bincount(item)[item] - 1
    if count.min() <= 0:
        raise ValueError("Cross-store features require another store for each item")

    def other_stores(values):
        return (np.bincount(item, weights=values)[item] - values) / count

    repeats = offsets.shape[1]
    for length in (7, 28, 84):
        mean = units[:, -length:].mean(axis=1)
        X[f"other_stores_{length}"] = np.repeat(other_stores(mean), repeats).astype("float32")

    # A low-volume product has few sales on any one weekday. Pool its department.
    group = panel.items.groupby(["store_id", "dept_id"]).ngroup().to_numpy()
    weekdays = units.reshape(len(units), -1, 7).mean(axis=1)
    totals = np.zeros((group.max() + 1, 7))
    np.add.at(totals, group, weekdays)
    average = totals.mean(axis=1, keepdims=True)
    profile = np.divide(totals, average, out=np.ones_like(totals), where=average > 0)
    X["dept_weekday_ratio"] = profile[group[:, None], offsets % 7].ravel().astype("float32")
    X["expected_weekday"] = X["mean_28"] * X["dept_weekday_ratio"]
    return X


def training_data(panel, start, *, context):
    """Sample one lead per series at each of 52 weekly cutoffs."""
    build = context_features if context else features
    origins = pd.date_range(end=start - pd.Timedelta(days=HORIZON), periods=52, freq="7D")
    blocks, targets = [], []
    n = len(panel.items)
    for origin in origins:
        if origin + pd.Timedelta(days=HORIZON) > start:
            raise ValueError("Training labels cross the forecast boundary")
        rng = np.random.default_rng(origin.toordinal())
        offsets = rng.integers(0, HORIZON, size=(n, 1))
        blocks.append(build(panel, origin, offsets))
        targets.append(panel.actuals(origin)[np.arange(n), offsets[:, 0]])
    return pd.concat(blocks, ignore_index=True), np.concatenate(targets)


def train_trees(X, y, rounds):
    dataset = lgb.Dataset(X, label=y,
                          categorical_feature=["store_id", "dept_id", "weekday"])
    return lgb.train(PARAMS, dataset, num_boost_round=rounds)


def fit(panel, start, *, context, rounds):
    X, y = training_data(panel, start, context=context)
    return train_trees(X, y, rounds)


def all_days(panel):
    return np.broadcast_to(np.arange(HORIZON), (len(panel.items), HORIZON))


def predict(model, X, rounds):
    y = model.predict(X, num_iteration=rounds, num_threads=4).reshape(-1, HORIZON)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid count forecast")
    return y


def store_adjustment(items, forecast, weekday):
    """Move each daily store total halfway to the weekday forecast, keeping shares."""
    codes = pd.factorize(items.store_id)[0]
    totals = np.zeros((codes.max() + 1, HORIZON))
    reference = np.zeros_like(totals)
    np.add.at(totals, codes, forecast)
    np.add.at(reference, codes, weekday)
    if (totals <= 0).any():
        raise ValueError("Store scaling needs positive predicted totals")
    return forecast * (0.5 + 0.5 * reference / totals)[codes]


def score(items, actual, estimates):
    """Errors are in units. Sum signed errors within a store before taking magnitudes."""
    records = []
    for name, pred in estimates.items():
        if pred.shape != actual.shape or not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError(f"Invalid predictions for {name}")
        error = pred.astype("float64") - actual
        store = pd.DataFrame(error).groupby(items.store_id.to_numpy()).sum().to_numpy()
        records.append({
            "Method": name, "Item MAE": np.abs(error).mean(), "Item MSE": np.square(error).mean(),
            "Store MAE": np.abs(store).mean(), "Store bias": store.mean(),
        })
    return pd.DataFrame(records).set_index("Method")


def select_method(scores):
    """Choose by item MAE on equal folds. Fall back to the 28-day mean."""
    summary = scores.groupby("Method").mean(numeric_only=True)
    summary["Item RMSE"] = np.sqrt(summary.pop("Item MSE"))
    candidates = summary.loc[[BASE, SHORT, LONG, BLEND]]
    eligible = candidates[
        (candidates["Item MAE"] <= summary.loc[MEAN, "Item MAE"])
        & (candidates["Store MAE"] <= summary.loc[WEEK, "Store MAE"])
    ]
    winner = eligible["Item MAE"].idxmin() if len(eligible) else MEAN
    return winner, summary.loc[METHODS]
