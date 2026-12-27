# Walmart M5 · 28-day sales forecasting

How much does a model improve on four weeks of recent sales? I tested that
question on 3,049 products across 10 Walmart stores. A single LightGBM model
predicted daily units for all 30,490 item-store pairs.

## Results

On April 25 to May 22, 2016, the model reduced daily item error in all ten stores.
The improvement varied by category, from 0.29% for Hobbies to 4.12% for Foods.

| Historical test metric | Simple forecast | Selected model | Error reduction |
| --- | ---: | ---: | ---: |
| Item-store MAE, units/day | 1.0657 (28-day mean) | 1.0315 | 3.21% |
| Store MAE, units/day | 383.64 (weekday mean) | 324.48 | 15.42% |
| WRMSSE, all 12 levels | 0.7524 (weekday mean) | 0.6484 | 13.83% |

MAE measures the average size of a miss in units. WRMSSE scales errors by the
historical variability of each series and weights them by recent revenue.
The score covers 42,840 series across the M5 hierarchy and was calculated
locally on one historical window.

![Daily unit sales across ten stores compared with the selected model and weekday average. The largest shortfall was on May 15.](reports/test_daily.png)

**Where it missed.** The model forecast 1,178,933 units against 1,231,764 sold,
a 4.29% shortfall. On May 15 alone it missed about 7,185 units across the ten
stores. Using these forecasts directly as order quantities would risk
understocking on peak days. The dataset records sales and lacks stock levels,
so it cannot tell us how much demand went unfilled.

[Scores](reports/test_scores.csv) · [Errors by category, week and store](reports/test_segments.csv) · [All 12 levels](reports/test_by_level.csv)

## How the model was chosen

- **Baselines.** Weekend sales averaged 30.4% above weekday sales in the year
  before validation. Repeating that pattern helped store totals. Individual
  items were often too sparse, so the flat 28-day mean won at item level.
- **Training.** At each of 52 weekly cutoffs, sample one forecast day per
  item-store pair to keep training to 1,585,480 rows. All 28 leads share
  the same sales and price cutoff. Scheduled events and SNAP dates are
  available in advance. Every evaluation covers all 853,720 predictions.
- **Validation.** Forecast 28 days starting February 1, February 29 and
  March 28, 2016. Select the lowest average item MAE among models that
  matched or beat both baseline MAEs at their respective levels.
- **Decision.** The selected 220-tree model uses the same item's sales at
  other stores and local department weekday patterns. Each day's store total
  moves halfway toward its weekday average, preserving item shares. This
  reduced validation store MAE from 339.62 to 318.98. On the historical test
  it raised store MAE from 304.31 to 324.48. The reported results keep the
  choice made before looking at test errors.

A later check on the same validation windows explains why the store criterion
matters. A linear model fitted to five sales averages had lower item MAE than
the selected model (1.0182 vs 1.0236), yet its store MAE was 544.36 units.
It underpredicted store sales in all three windows.

[Validation scores](reports/validation_scores.csv) · [Selection](reports/selection.json) · [Linear comparison](reports/linear_comparison.csv) · [Feature contributions](reports/feature_effects.csv)

## Next 28 days

After scoring, the same specification was refit using sales through May 22.
The [daily forecast by store](reports/forecast_by_store.csv) totals **1,229,280
expected units** across ten stores from May 23 to June 19, 2016. Individual
predictions can be fractional. The input files contain no actual sales for
these dates, so the error metrics above apply only to the historical test.

## Reproduce the analysis

Use Python 3.12. Extract the five [M5 Forecasting Accuracy CSVs](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
directly into `data/raw/`. The files are `calendar.csv`, `sell_prices.csv`,
`sales_train_validation.csv`, `sales_train_evaluation.csv` and `sample_submission.csv`.
The two sales files overlap. The validation file supplies the history for scaling
the M5 score.

From the repository root in Windows PowerShell, set up a fresh environment and run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_pipeline.py
```

The tests use small synthetic examples. The [runner](run_pipeline.py) executes
the six notebooks in separate Python processes, rebuilding outputs without
changing the notebook files. Training uses four CPU threads. For interactive
use, select the same environment as the notebook kernel and run in order.

| Notebook | What to look for |
| --- | --- |
| [01 · Sales data](notebooks/01_data_understanding.ipynb) | How sales days map to weekly prices |
| [02 · Data quality](notebooks/02_data_quality.ipynb) | Which zero sales predate the first listed price |
| [03 · Baselines](notebooks/03_weekly_patterns_and_baselines.ipynb) | Why the strongest baseline changes with aggregation |
| [04 · Backtesting](notebooks/04_lightgbm_backtest.ipynb) | Where the first LightGBM model struggled and how a linear model compared |
| [05 · Selection](notebooks/05_model_selection.ipynb) | How cross-store features and the store adjustment affected validation |
| [06 · Evaluation and forecast](notebooks/06_final_evaluation.ipynb) | Test errors, feature contributions and the next 28 days |

The full item forecasts are saved locally in `data/processed/final/`.
`forecasts.parquet` contains the historical test predictions.
`next_28_days.csv` contains one row per item-store pair and 28 dated columns.
The two tree models in `models/` require the [store adjustment](src/m5_forecasting/forecast.py)
after prediction. Raw data, models and full prediction files stay out of Git.
