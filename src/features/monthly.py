"""Monthly modelling dataset for Q3 (forecasting the 3:2:1 crack).

One row per month-end t. Features are known at the close of t; the target is what
happens to the crack over the NEXT calendar month (t+1).

Run:  python -m src.features.monthly
Out:  data/processed/monthly_forecast.parquet   (history, 2007 -> 2024-04)
      data/processed/monthly_live.parquet       (one row: valuation date, no target)

Design choices (see docs/03_course_plan.md, Q3):
  * target_dcrack      = sum of daily same-contract crack changes (d_crack_321) over month t+1.
                         This is the repo's "stitched" change: P&L on a rolled position, no roll jumps.
  * target_dcrack_alt  = change in held-contract crack level between month-ends (includes roll jump).
                         Kept only for a robustness check.
  * crack_level        = crack_321_held at month-end. (Do NOT use crack_321_stitched as a level:
                         it is anchored to the last day and sits near -130 in 2007.)
  * Stocks come from fundamentals_daily, which is already lagged to publication (+5 days),
    so reading it "as of" month-end uses only data that was public by then.
  * *_vs_5y = month-end stock minus the average of the same calendar month in the previous
    5 years (past data only), so it is NaN before 2012.
  * Split: a row is TRAIN only if its whole target month ends on/before 2020-12-31, TEST if the
    target month is in 2021 or later. No target window straddles the split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.transform.panels import PROCESSED

TRAIN_END = pd.Timestamp("2020-12-31")
TEST_START = pd.Timestamp("2021-01-01")
STOCK_COLS = ["STK_CUSHING", "STK_DISTILLATE", "STK_GASOLINE", "STK_CRUDE_US", "REFINERY_UTIL"]


def _vs_5y(series: pd.Series) -> pd.Series:
    """Value minus mean of the same calendar month over the previous 5 years (past only)."""
    out = pd.Series(np.nan, index=series.index)
    for i, (dt, val) in enumerate(series.items()):
        prior = series[(series.index.month == dt.month)
                       & (series.index < dt)
                       & (series.index >= dt - pd.DateOffset(years=5, days=15))]
        if len(prior) >= 4:                      # need at least 4 of the 5 prior years
            out.iloc[i] = val - prior.mean()
    return out


def _month_features(spreads_row: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=spreads_row.index)
    f["crack_level"] = spreads_row["crack_321_held"]
    f["cal_c1_c4"] = spreads_row["cal_CL_c1_c4"]
    f["cal_c1_c2"] = spreads_row["cal_CL_c1_c2"]
    f["conv_yield"] = spreads_row["conv_yield_c1_c4"]
    f["regime_backwardation"] = (spreads_row["regime"] == "backwardation").astype(int)
    for m in range(2, 13):                       # month dummies of the month the features are observed in
        f[f"m{m:02d}"] = (spreads_row.index.month == m).astype(int)
    return f


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_parquet(PROCESSED / "spreads_daily.parquet")
    fund = pd.read_parquet(PROCESSED / "fundamentals_daily.parquet")

    # ---- month-end rows (last trading day in each month)
    month_end = s.groupby(s.index.to_period("M")).tail(1)
    month_end.index.name = "date"
    feat = _month_features(month_end, fund)

    # stocks as of month-end (asof = last published value on/before that date)
    fund_asof = fund.reindex(fund.index.union(month_end.index)).ffill().loc[month_end.index]
    for c in ["STK_CUSHING", "STK_DISTILLATE", "STK_GASOLINE"]:
        feat[f"{c.lower()}_vs_5y"] = _vs_5y(fund_asof[c])

    # ---- targets: next calendar month
    per = s.index.to_period("M")
    d_sum = s["d_crack_321"].groupby(per).sum(min_count=1)
    n_days = s["d_crack_321"].groupby(per).count()
    last_day = s.index.to_series().groupby(per).max()
    month_period = month_end.index.to_period("M")

    feat["target_month"] = (month_period + 1).astype(str)
    nxt = month_period + 1
    feat["target_dcrack"] = d_sum.reindex(nxt).to_numpy()
    feat["target_n_days"] = n_days.reindex(nxt).to_numpy()
    feat["target_month_end"] = last_day.reindex(nxt).to_numpy()
    feat["target_dcrack_alt"] = (month_end["crack_321_held"].shift(-1)
                                 - month_end["crack_321_held"]).to_numpy()

    # drop the target when next month is incomplete (data ends 2024-04-05)
    last_data = s.index.max()
    incomplete = (nxt.to_timestamp(how="end").normalize() - last_data) > pd.Timedelta(days=4)
    incomplete = incomplete | (feat["target_month_end"].isna())
    partial = nxt == last_data.to_period("M")                 # Apr 2024: only 4 trading days
    for c in ["target_dcrack", "target_dcrack_alt", "target_month_end"]:
        feat.loc[partial | incomplete, c] = np.nan
    feat["rw_forecast"] = 0.0                                  # random walk: expected change = 0

    # ---- split label
    feat["split"] = np.where(feat["target_month_end"].isna(), "no_target",
                    np.where(feat["target_month_end"] <= TRAIN_END, "train", "test"))
    hist = feat.copy()

    # ---- live row (valuation date)
    live = pd.read_parquet(PROCESSED / "live_state.parquet").iloc[0]
    asof = pd.Timestamp(live["asof"])
    lrow = {"crack_level": live["crack_321_held"], "cal_c1_c4": live["cal_CL_c1_c4"],
            "cal_c1_c2": live["cal_CL_c1_c2"], "conv_yield": live["conv_yield_c1_c4"],
            "regime_backwardation": int(live["cal_CL_c1_c4"] > 0)}
    for m in range(2, 13):
        lrow[f"m{m:02d}"] = int(asof.month == m)
    # 5y-seasonal stock gaps for the valuation date, same rule as history
    fa = fund.copy()
    for c in ["STK_CUSHING", "STK_DISTILLATE", "STK_GASOLINE"]:
        prior = fa[c][(fa.index.month == asof.month) & (fa.index < asof - pd.Timedelta(days=20))
                      & (fa.index >= asof - pd.DateOffset(years=5, days=15))]
        month_ends = prior.groupby(prior.index.to_period("M")).tail(1)
        lrow[f"{c.lower()}_vs_5y"] = fa[c].asof(asof) - month_ends.mean() if len(month_ends) >= 4 else np.nan
    live_df = pd.DataFrame([lrow], index=pd.DatetimeIndex([asof], name="date"))
    return hist, live_df


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    hist, live = build()
    hist.to_parquet(PROCESSED / "monthly_forecast.parquet")
    live.to_parquet(PROCESSED / "monthly_live.parquet")
    print(f"  monthly_forecast  {hist.shape[0]:4d} rows x {hist.shape[1]:2d} cols")
    print(f"  monthly_live      {live.shape[0]:4d} rows x {live.shape[1]:2d} cols")
    print(hist["split"].value_counts().to_string())
    return hist, live


if __name__ == "__main__":
    run()
