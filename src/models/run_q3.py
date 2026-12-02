"""Run the whole Q3 pipeline, in order, from the repo root:   python -m src.models.run_q3

  1. monthly dataset        src/features/monthly.py
  2. baselines              src/models/forecast.py       (random walk, expanding mean, linear)
  3. neural network         src/models/nn_forecast.py
  4. RBF network            src/models/rbf_forecast.py
  5. robustness checks      src/models/robustness.py     (add --skip-robustness to save ~35 s)
  6. figures and tables     src/reports/q3_figures.py

Needs data/processed/ from the data pipeline (it is committed in the repo). Takes about 1.5 minutes.
"""
import argparse
import time

from src.features import monthly
from src.models import forecast, nn_forecast, rbf_forecast, robustness
from src.reports import q3_figures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-robustness", action="store_true")
    args = ap.parse_args()
    steps = [("1/6 monthly dataset", monthly.run), ("2/6 baselines", forecast.run),
             ("3/6 neural network", nn_forecast.run), ("4/6 RBF network", rbf_forecast.run)]
    if not args.skip_robustness:
        steps.append(("5/6 robustness", robustness.run))
    steps.append(("6/6 figures and tables", q3_figures.run))
    for name, fn in steps:
        t = time.time()
        print(f"\n=== {name} ===")
        fn()
        print(f"--- done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
