"""Q3 · Forecasting the next-month change in the 3:2:1 crack (baselines).

Models here: random walk, expanding mean, linear regression (with / without the
calendar-spread feature). The neural network (step 3) plugs into the same
walk_forward() / evaluate() functions.

Run:  python -m src.models.forecast
Out:  data/processed/results/q3_baseline_metrics.csv
      data/processed/results/q3_baseline_predictions.parquet

Walk-forward scheme (proposal §8, docs/03):
  * Test rows are scored in calendar-year blocks (target month in 2021, 2022, 2023, 2024).
  * Before each block the model is refit on ALL rows whose target month ended before
    that block starts (expanding window). So nothing from the scored year is used.
  * Features are standardised with the training window only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.transform.panels import PROCESSED

RESULTS = PROCESSED.parents[1] / "results" / "q3"
TARGET = "target_dcrack"
MONTHS = [f"m{m:02d}" for m in range(2, 13)]

FEATURE_SETS = {
    "all":    ["crack_level", "cal_c1_c4"] + MONTHS,    # proposal core features
    "no_cal": ["crack_level"] + MONTHS,                 # ablation: calendar spread removed
    "cal_only": ["cal_c1_c4"],                          # calendar spread alone
}


# ------------------------------------------------------------------ data
def load() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "monthly_forecast.parquet")
    return df[df["split"] != "no_target"].copy()


# ------------------------------------------------------------------ models
def make_linear() -> object:
    return make_pipeline(StandardScaler(), LinearRegression())


class RandomWalk:
    """Crack follows a random walk -> expected change is 0."""
    def fit(self, X, y): return self
    def predict(self, X): return np.zeros(len(X))


class ExpandingMean:
    """Predict the average change seen in the training window (drift)."""
    def fit(self, X, y): self.mu_ = float(np.mean(y)); return self
    def predict(self, X): return np.full(len(X), self.mu_)


# ------------------------------------------------------------------ walk-forward
def walk_forward(df: pd.DataFrame, features: list[str],
                 make_model: Callable[[], object], target: str = TARGET) -> pd.Series:
    """Out-of-sample predictions for every test row, yearly refit, expanding window."""
    test = df[df["split"] == "test"]
    preds = pd.Series(np.nan, index=test.index, name="pred")
    for year, block in test.groupby(test["target_month_end"].dt.year):
        block_start = pd.Timestamp(f"{year}-01-01")
        train = df[df["target_month_end"] < block_start]          # targets fully in the past
        train = train.dropna(subset=features + [target])           # e.g. stock gaps start in 2011
        model = make_model().fit(train[features].to_numpy(), train[target].to_numpy())
        preds.loc[block.index] = model.predict(block[features].to_numpy())
    return preds


# ------------------------------------------------------------------ metrics
def diebold_mariano(e_model: np.ndarray, e_bench: np.ndarray) -> tuple[float, float]:
    """DM test on squared-error loss, one-step horizon, with Harvey-Leybourne-Newbold
    small-sample correction. H0: equal accuracy. Negative stat => model beats benchmark.
    Returns (statistic, two-sided p-value)."""
    d = e_model**2 - e_bench**2
    n = len(d)
    var = d.var(ddof=1) / n
    if var <= 0:
        return np.nan, np.nan
    dm = d.mean() / np.sqrt(var)
    dm *= np.sqrt((n - 1) / n)                                    # HLN correction for h = 1
    return float(dm), float(2 * stats.t.sf(abs(dm), df=n - 1))


def evaluate(y: pd.Series, pred: pd.Series, bench: pd.Series) -> dict:
    e, eb = (y - pred).to_numpy(), (y - bench).to_numpy()
    dm, p = diebold_mariano(e, eb)
    nonzero = pred.abs() > 1e-12                                  # RW predicts 0 -> no direction
    dir_acc = float((np.sign(pred[nonzero]) == np.sign(y[nonzero])).mean()) if nonzero.any() else np.nan
    return {
        "n": len(y),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "MAE": float(np.mean(np.abs(e))),
        "dir_acc": dir_acc,
        "RMSE_vs_RW_%": 100 * (np.sqrt(np.mean(e**2)) / np.sqrt(np.mean(eb**2)) - 1),
        "DM_stat_vs_RW": dm,
        "DM_p_vs_RW": p,
    }


# ------------------------------------------------------------------ run
def run() -> pd.DataFrame:
    df = load()
    test = df[df["split"] == "test"]
    y = test[TARGET]
    preds = {"random_walk": walk_forward(df, ["crack_level"], RandomWalk),
             "expanding_mean": walk_forward(df, ["crack_level"], ExpandingMean)}
    for name, feats in FEATURE_SETS.items():
        preds[f"linear_{name}"] = walk_forward(df, feats, make_linear)

    rows = {k: evaluate(y, p, preds["random_walk"]) for k, p in preds.items()}
    # reference points for direction (RW has none)
    rows["random_walk"]["dir_acc"] = np.nan
    metrics = pd.DataFrame(rows).T
    always_up = float((y > 0).mean())

    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(RESULTS / "q3_baseline_metrics.csv")
    out = pd.DataFrame(preds).assign(actual=y)
    out.to_parquet(RESULTS / "q3_baseline_predictions.parquet")

    pd.set_option("display.width", 200)
    print(f"Test rows: {len(y)}  ({y.index.min().date()} -> {y.index.max().date()} feature dates)")
    print(f"Share of test months with a positive crack change (always-up benchmark): {always_up:.1%}\n")
    print(metrics.round(3).to_string())
    return metrics


if __name__ == "__main__":
    run()
