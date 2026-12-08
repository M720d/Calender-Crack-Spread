"""Physical margin, hedge effectiveness and signed futures tickets."""

import numpy as np
import pandas as pd

from src.transform.panels import PROCESSED

LEGS = ["CL", "RB", "HO"]
RATIOS = {"3:2:1": (3, 2, 1), "5:3:2": (5, 3, 2), "2:1:1": (2, 1, 1)}


def physical_weights(ratio="3:2:1"):
    crude, gas, distillate = RATIOS[ratio]
    return pd.Series([-1.0, gas / crude, distillate / crude], index=LEGS)


def exposures(ratio="3:2:1"):
    legs = pd.read_parquet(PROCESSED / "legs_daily.parquet")
    spot = pd.read_parquet(PROCESSED / "spot_daily.parquet").reindex(legs.index)
    spot = spot[["SPOT_WTI", "SPOT_GAS_NYH", "SPOT_ULSD_NYH"]].set_axis(LEGS, axis=1)
    d = legs[[f"d_{p}_held" for p in LEGS]].set_axis(LEGS, axis=1)
    d["calendar"] = legs.d_CL_held - legs.d_CL_far
    d["margin"] = (spot @ physical_weights(ratio)).diff()
    return d.dropna()


def fit(sample, factors=LEGS):
    if len(sample) <= len(factors):
        raise ValueError("Choose a longer estimation window.")
    x = sample[factors]
    beta = np.linalg.lstsq(
        x - x.mean(), sample.margin - sample.margin.mean(), rcond=None
    )[0]
    return pd.Series(beta, index=factors)


def backtest(ratio="3:2:1", start="2007-01-01", end="2020-12-31", through=None):
    daily = exposures(ratio).loc[start:through]
    train = daily.loc[:end]
    test = daily.loc[daily.index > pd.Timestamp(end)]
    factors = LEGS + ["calendar"]
    weights = {
        "Unhedged": 0 * physical_weights(ratio),
        "Fixed ratio": physical_weights(ratio),
        "Static OLS": fit(train),
        "OLS + calendar": fit(train, factors),
    }
    residuals = pd.DataFrame(
        {k: daily.margin - daily[b.index] @ b for k, b in weights.items()}
    )
    # Lag by construction. Today's hedge only sees the previous 250 complete sessions.
    rolling = pd.DataFrame(index=daily.index, columns=LEGS, dtype=float)
    futures = daily[LEGS].to_numpy()
    margin = daily.margin.to_numpy()
    for i in range(250, len(daily)):
        x = futures[i - 250 : i]
        y = margin[i - 250 : i]
        rolling.iloc[i] = np.linalg.lstsq(x - x.mean(axis=0), y - y.mean(), rcond=None)[
            0
        ]
    residuals["Rolling 250"] = daily.margin - (daily[LEGS] * rolling).sum(
        axis=1, min_count=3
    )
    rows = []
    for period, sample in [("Train", train), ("Test", test)]:
        for strategy, pnl in residuals.loc[sample.index].items():
            obs = pnl.dropna()
            variance = obs.var()
            rows.append(
                [
                    period,
                    strategy,
                    len(obs),
                    variance,
                    obs.std(),
                    1 - variance / daily.margin.loc[obs.index].var(),
                ]
            )
    metrics = pd.DataFrame(
        rows,
        columns=[
            "period",
            "strategy",
            "sessions",
            "variance",
            "risk_usd_bbl",
            "effectiveness",
        ],
    )
    return metrics, pd.DataFrame(weights).T, rolling, residuals


def ticket(months, throughput, beta):
    periods = pd.PeriodIndex(months, freq="M")
    volume = pd.Series(periods.days_in_month * throughput, index=months, name="barrels")
    # Positive = buy. Each future represents 1,000 bbl or 42,000 gallons.
    contracts = pd.DataFrame(
        {p: (-beta[p] * volume / 1000).round().astype(int) for p in LEGS}
    )
    return contracts.join(volume)


def shock(ratio, beta, futures_moves, spot_basis=0.0):
    moves = pd.Series(futures_moves, index=LEGS, dtype=float)
    physical = float(physical_weights(ratio) @ moves + spot_basis)
    return pd.Series(
        {
            "unhedged": physical,
            "fixed": physical - physical_weights(ratio) @ moves,
            "static_ols": physical - beta[LEGS] @ moves,
        }
    )
