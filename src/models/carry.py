"""Carry and roll differentials. Prices use dollars per barrel."""

import numpy as np
import pandas as pd

from src.models.hedge import LEGS, physical_weights
from src.transform.panels import PROCESSED


def curve_on(date):
    history = pd.read_parquet(PROCESSED / "curve_history.parquet")
    # Flags in the archive describe the latest snapshot, so compare expiry with the chosen date.
    day = pd.Timestamp(date)
    return history[(history.date == day) & (history.expiry >= day)].copy()


def delivery_strip(curve, ratio="3:2:1"):
    prices = curve.pivot(index="delivery", columns="product", values="settle_usd_bbl")
    prices = prices.reindex(columns=LEGS).dropna()
    prices["crack"] = prices[LEGS] @ physical_weights(ratio)
    return prices


def net_yield(f1, f2, days, annual_rate):
    if min(f1, f2, days) <= 0:
        return np.nan
    return annual_rate - np.log(f2 / f1) / (days / 365)


def roll_history(ratio="3:2:1"):
    legs = pd.read_parquet(PROCESSED / "legs_daily.parquet")
    states = pd.read_parquet(PROCESSED / "spreads_daily.parquet")
    # The change on a roll day belongs to the outgoing contract until that day's close.
    old_minus_new = {
        p: legs[f"{p}_held"].shift() + legs[f"d_{p}_held"] - legs[f"{p}_held"]
        for p in LEGS
    }
    rolls = pd.DataFrame(old_minus_new).loc[states.is_roll_day].dropna()
    rolls["hedge"] = -(rolls[LEGS] @ physical_weights(ratio))
    rolls["regime"] = states.regime
    return rolls


def stack_scenario(strip, throughput, gap):
    """Compare a fixed strip to stacking at the first crack, conditional on a constant
    signed hedge roll gap per month. A positive gap improves the rolling hedge."""
    month = pd.PeriodIndex(strip.index, freq="M")
    rolls = month.asi8 - month.asi8[0]
    out = strip[["crack"]].rename(columns={"crack": "strip_usd_bbl"})
    out["rolls"] = rolls
    out["stack_usd_bbl"] = strip.crack.iloc[0] + rolls * gap
    out["stack_less_strip_usd"] = (
        (out.stack_usd_bbl - out.strip_usd_bbl) * month.days_in_month * throughput
    )
    return out
