"""Build direct forecasts from data available before the first forecast day."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


HORIZON = 28
LOOKBACK = 84
KEYS = ["store_id", "item_id"]
IDS = KEYS + ["dept_id", "state_id"]


@dataclass
class Panel:
    """Rows are item-store pairs. Columns follow the daily date index."""

    items: pd.DataFrame
    dates: pd.DatetimeIndex
    units: np.ndarray
    prices: np.ndarray
    calendar: pd.DataFrame

    def history(self, start):
        end = self.dates.searchsorted(start)
        if end < LOOKBACK or self.dates[end - 1] != start - pd.Timedelta(days=1):
            raise ValueError(f"Need {LOOKBACK} consecutive days before {start}")
        return self.units[:, end - LOOKBACK:end], self.prices[:, end - LOOKBACK:end]

    def actuals(self, start):
        i = self.dates.get_loc(start)
        if i + HORIZON > len(self.dates):
            raise ValueError("Incomplete target window")
        return self.units[:, i:i + HORIZON]


def load_panel(root: Path, first_day, end_exclusive) -> Panel:
    """Read one store at a time. Never load sales on or after end_exclusive."""
    dates = pd.date_range(first_day, end_exclusive, inclusive="left")
    calendar = pd.read_csv(root / "data/raw/calendar.csv", parse_dates=["date"])
    calendar = calendar.set_index("date").sort_index()
    if not calendar.index.is_unique:
        raise ValueError("Duplicate dates in calendar")
    stores, quantities, prices = [], [], []
    for path in sorted((root / "data/processed/daily").glob("*.parquet")):
        frame = pd.read_parquet(
            path, columns=IDS + ["date", "units", "sell_price"],
            filters=[("date", ">=", first_day), ("date", "<", end_exclusive)],
        )
        keys = frame[IDS].iloc[::len(dates)].astype(str).reset_index(drop=True)
        n = len(keys)
        if n == 0 or len(frame) != n * len(dates) or not keys.store_id.eq(path.stem).all():
            raise ValueError(f"Incomplete store file: {path.name}")
        if not (frame.date.to_numpy().reshape(n, -1) == dates.to_numpy()).all():
            raise ValueError(f"Unexpected date order in {path.name}")
        item_codes = frame.item_id.cat.codes.to_numpy().reshape(n, -1)
        if not (item_codes == item_codes[:, :1]).all():
            raise ValueError(f"Unexpected item order in {path.name}")
        stores.append(keys)
        quantities.append(frame.units.to_numpy().reshape(n, -1))
        prices.append(frame.sell_price.to_numpy(dtype="float32").reshape(n, -1))

    if not stores:
        raise FileNotFoundError("Run notebook 02 to build the daily store files.")
    items = pd.concat(stores, ignore_index=True)
    if items.duplicated(KEYS).any():
        raise ValueError("Repeated item-store pairs")
    return Panel(items, dates, np.vstack(quantities), np.vstack(prices), calendar)


def features(panel, start, offsets):
    """One or more target offsets (0 to 27) per series, in row-major order."""
    units, prices = panel.history(start)
    units = units.astype("float32")
    n = len(units)
    offsets = np.asarray(offsets)
    if offsets.ndim != 2 or offsets.shape[0] != n or not np.issubdtype(offsets.dtype, np.integer):
        raise ValueError("Supply a matrix of integer day offsets, one row per series")
    if not offsets.size or offsets.min() < 0 or offsets.max() >= HORIZON:
        raise ValueError("Day offsets must be between 0 and 27")

    # Every lookback ends the day before the forecast starts, even for day 28.
    by_week = units.reshape(n, -1, 7)
    columns = {}
    for length in (7, 28, 84):
        recent = units[:, -length:]
        columns[f"mean_{length}"] = recent.mean(axis=1)
        columns[f"zero_share_{length}"] = (recent == 0).mean(axis=1)
    columns["sd_28"] = units[:, -28:].std(axis=1)
    columns["max_28"] = units[:, -28:].max(axis=1)
    columns["prior_28_mean"] = units[:, -56:-28].mean(axis=1)
    columns["days_since_sale_capped"] = np.where(
        units.any(axis=1), (units[:, ::-1] > 0).argmax(axis=1) + 1, LOOKBACK + 1
    )
    columns["last_price"] = prices[:, -1]
    columns["price_ratio_4w"] = prices[:, -1] / prices[:, -29]
    for col in ("store_id", "dept_id"):
        columns[col] = pd.Categorical(panel.items[col]).codes

    row = np.repeat(np.arange(n), offsets.shape[1])
    day = offsets.ravel()
    slot = day % 7
    result = {k: v[row] for k, v in columns.items()}
    result["weekday_mean_4w"] = by_week[:, -4:].mean(axis=1)[row, slot]
    result["weekday_mean_12w"] = by_week.mean(axis=1)[row, slot]
    result["last_same_weekday"] = by_week[row, -1, slot]

    # Scheduled calendar information only. The target week's price is excluded.
    cal = panel.calendar.loc[pd.date_range(start, periods=HORIZON)]
    result["lead"] = day + 1
    result["weekday"] = cal.index.day_of_week.to_numpy()[day]
    result["month_day"] = cal.index.day.to_numpy()[day]
    result["event"] = cal.event_name_1.notna().to_numpy()[day]
    snap = cal[["snap_CA", "snap_TX", "snap_WI"]].to_numpy()
    state = pd.Categorical(panel.items.state_id, categories=["CA", "TX", "WI"]).codes
    if (state < 0).any():
        raise ValueError("Missing state mapping for SNAP")
    result["snap"] = snap[day, state[row]]
    return pd.DataFrame(result, dtype="float32")
