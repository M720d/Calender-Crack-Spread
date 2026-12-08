"""Q3 · Live-demo entry point: forecast the next-month crack change for a chosen valuation date.

This is what the dashboard's Forecasting page calls. Every argument below is something the
audience can change live; the function refits and returns a fresh forecast.

    from src.models.q3_live import forecast_for
    forecast_for("2026-11-23")                              # live valuation date, neural net, with calendar spread
    forecast_for("2022-05-31", model="linear", use_cal_spread=False)
    forecast_for("2021-06-30", model="rbf", hidden=(8,), alpha=1e-3)

Rules
  * History date (<= the last month-end with a known target): the model is fitted ONLY on months
    whose target month ended before the valuation date's target month starts, so it never sees
    the future. The forecast is compared with what actually happened.
  * Live date (after the data ends in 2024): the model is fitted on all history and applied to the
    live feature row built from the Yahoo curve (data/processed/monthly_live.parquet).
    The crack and curve slope today are above anything in the 2007-2020 training data, so the
    result is flagged as an extrapolation.

Run a quick check:  python -m src.models.q3_live
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.hedge import LEGS, physical_weights
from src.models.forecast import FEATURE_SETS, TARGET, ExpandingMean, RandomWalk, load, make_linear
from src.models.nn_forecast import SeedEnsemble
from src.models.rbf_forecast import RBFEnsemble
from src.transform.panels import PROCESSED

MODELS = ("random_walk", "mean", "linear", "nn", "rbf")


def _make(model: str, hidden: tuple, alpha: float):
    if model == "random_walk": return RandomWalk()
    if model == "mean": return ExpandingMean()
    if model == "linear": return make_linear()
    if model == "nn": return SeedEnsemble(hidden, alpha)
    if model == "rbf": return RBFEnsemble(5, 0.5, 10.0)
    raise ValueError(f"model must be one of {MODELS}")


def forecast_for(valuation_date: str, model: str = "nn", use_cal_spread: bool = True,
                 hidden: tuple = (16, 8), alpha: float = 1e-3, ratio: str = "3:2:1") -> dict:
    feats = FEATURE_SETS["all" if use_cal_spread else "no_cal"]
    df = load()
    live = pd.read_parquet(PROCESSED / "monthly_live.parquet")
    vdate = pd.Timestamp(valuation_date)
    if ratio != "3:2:1":
        # Keep the published evaluation fixed. Rebuild the level and target for the
        # interactive, alternative-yield forecast on exactly the same complete months.
        weights = physical_weights(ratio)
        legs = pd.read_parquet(PROCESSED / "legs_daily.parquet")
        levels = legs[[f"{p}_held" for p in LEGS]].set_axis(LEGS, axis=1) @ weights
        moves = legs[[f"d_{p}_held" for p in LEGS]].set_axis(LEGS, axis=1) @ weights
        monthly = moves.groupby(moves.index.to_period("M")).sum(min_count=1)
        df["crack_level"] = levels.reindex(df.index)
        df[TARGET] = monthly.reindex(df.index.to_period("M") + 1).to_numpy()
        state = pd.read_parquet(PROCESSED / "live_state.parquet").iloc[0]
        live["crack_level"] = sum(weights[p] * state[f"{p}_held"] for p in LEGS)
    last_known = df.index.max()

    if last_known < vdate < live.index[0]:
        raise ValueError("Choose a completed historical feature month or the archived valuation date.")
    if vdate >= live.index[0]:
        train, x, mode = df, live[feats].to_numpy(), "live"
        actual, row_date = np.nan, live.index[0]
    else:                                                           # historical: refit on the past only
        row = df[df.index <= vdate].tail(1)
        if row.empty:
            raise ValueError("valuation date is before the data starts (2007-01)")
        row_date = row.index[0]
        target_start = row["target_month_end"].iloc[0].to_period("M").to_timestamp()
        train = df[df["target_month_end"] < target_start]
        x, mode, actual = row[feats].to_numpy(), "historical", float(row[TARGET].iloc[0])
    train = train.dropna(subset=feats + [TARGET])
    m = _make(model, hidden, alpha).fit(train[feats].to_numpy(), train[TARGET].to_numpy())
    pred = float(m.predict(x)[0])

    # how far outside the training range are today's inputs?
    lo, hi = train[feats[:2]].min(), train[feats[:2]].max()
    xin = pd.DataFrame(x[:, :2] if x.shape[1] >= 2 else x, columns=feats[:2]).iloc[0]
    outside = [c for c in feats[:2] if xin[c] > hi[c] or xin[c] < lo[c]]
    return {"mode": mode, "model": model, "calendar_spread": use_cal_spread, "feature_date": str(row_date.date()),
            "n_train_months": int(len(train)), "forecast_dcrack": pred, "actual_dcrack": actual,
            "inputs_outside_training_range": outside}


if __name__ == "__main__":
    for kw in [dict(valuation_date="2026-11-23"),
               dict(valuation_date="2026-11-23", use_cal_spread=False),
               dict(valuation_date="2022-05-31", model="linear"),
               dict(valuation_date="2021-06-30", model="rbf")]:
        print(kw, "->", forecast_for(**kw))
