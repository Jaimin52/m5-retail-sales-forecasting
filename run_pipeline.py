"""Rebuild the M5 analysis from the five raw CSV files."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


ROOT = Path(__file__).resolve().parent
INPUTS = (
    "calendar.csv", "sales_train_evaluation.csv", "sales_train_validation.csv",
    "sell_prices.csv", "sample_submission.csv",
)
NOTEBOOKS = (
    "01_data_understanding.ipynb",
    "02_data_quality.ipynb",
    "03_weekly_patterns_and_baselines.ipynb",
    "04_lightgbm_backtest.ipynb",
    "05_model_selection.ipynb",
    "06_final_evaluation.ipynb",
)


def run_notebook(path):
    # These notebooks contain plain Python. A fresh interpreter per notebook
    # releases the large sales tables and prevents variables leaking between runs.
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    # Interactive notebooks call plt.show(). The command-line run saves figures to disk.
    subprocess.run(
        [sys.executable, "-u", "-W", "ignore:FigureCanvasAgg is non-interactive:UserWarning", "-"],
        cwd=ROOT, input=code, encoding="utf-8", check=True,
        env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUTF8": "1", "PYTHONOPTIMIZE": "0"},
    )


def main():
    missing = [name for name in INPUTS if not (ROOT / "data/raw" / name).is_file()]
    if missing:
        sys.exit("Missing files in data/raw/: " + ", ".join(missing))
    started = monotonic()
    for i, name in enumerate(NOTEBOOKS, 1):
        print(f"\n[{i}/{len(NOTEBOOKS)}] {name}", flush=True)
        run_notebook(ROOT / "notebooks" / name)
    print(f"\nFinished in {monotonic() - started:.0f} seconds. See reports/ and data/processed/final/.")


if __name__ == "__main__":
    main()
