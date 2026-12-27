"""Revenue-weighted, scaled errors across the M5 sales hierarchy."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .features import HORIZON


LEVELS = {
    "Total": [],
    "State": ["state_id"],
    "Store": ["store_id"],
    "Category": ["cat_id"],
    "Department": ["dept_id"],
    "State / category": ["state_id", "cat_id"],
    "State / department": ["state_id", "dept_id"],
    "Store / category": ["store_id", "cat_id"],
    "Store / department": ["store_id", "dept_id"],
    "Item": ["item_id"],
    "Item / state": ["item_id", "state_id"],
    "Item / store": ["item_id", "store_id"],
}


def scales(history):
    """Mean squared daily changes starting at each series' first positive sale."""
    history = np.asarray(history, dtype=np.float64)
    first = (history > 0).argmax(axis=1)
    diffs = np.diff(history, axis=1)
    diffs[np.arange(diffs.shape[1]) < first[:, None]] = 0
    return np.square(diffs).sum(axis=1) / np.maximum(1, diffs.shape[1] - first)


def wrmsse_levels(items, history, prices, actual, estimates):
    """Each level sums to one in revenue weights. Average the 12 scores for WRMSSE."""
    if len(items) != len(history) or actual.shape != (len(items), HORIZON):
        raise ValueError("Check series alignment and forecast horizon")
    if prices.shape != actual.shape or history.shape[1] < HORIZON:
        raise ValueError("Use the last 28 observed prices and at least 28 sales days")
    history = np.asarray(history, dtype="float64", order="C")
    recent = history[:, -HORIZON:]
    if np.any((recent > 0) & ~np.isfinite(prices)):
        raise ValueError("A positive sale is missing its price")
    dollars = (recent * np.nan_to_num(prices.astype("float64"))).sum(axis=1)
    if dollars.sum() <= 0:
        raise ValueError("Cannot set revenue weights without sales")
    keys = items.assign(cat_id=items.dept_id.str.rsplit("_", n=1).str[0])
    results = {}
    for label, cols in LEVELS.items():
        codes = keys.groupby(cols).ngroup().to_numpy() if cols else np.zeros(len(items), int)
        # One nonzero per input series. Score in blocks to bound peak memory.
        rollup = csr_matrix((np.ones(len(keys)), (codes, np.arange(len(keys)))))
        weights = (rollup @ dollars) / dollars.sum()
        scale = np.concatenate([
            scales(rollup[i:i + 1024] @ history) for i in range(0, len(weights), 1024)
        ])
        positive = weights > 0
        if (scale[positive] <= 0).any():
            raise ValueError(f"Undefined scale with positive revenue at {label}")
        metrics = {"Series": len(weights)}
        for name, pred in estimates.items():
            delta = rollup @ (pred.astype("float64") - actual)
            mse = np.square(delta).mean(axis=1)
            metrics[name] = weights[positive] @ np.sqrt(mse[positive] / scale[positive])
        results[label] = metrics
    return pd.DataFrame.from_dict(results, orient="index")
