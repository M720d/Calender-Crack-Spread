"""Run python -m src.reports.hedge_carry to refresh the frozen-date exhibits."""

import pandas as pd
from src.models import hedge, carry
from src.transform.panels import PROCESSED

OUT = PROCESSED.parents[1] / "results" / "hedge_carry"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics, weights, _, _ = hedge.backtest()
    metrics.to_csv(OUT / "hedge_effectiveness.csv", index=False)
    weights.to_csv(OUT / "physical_betas.csv", index_label="strategy")
    data = hedge.exposures()
    train, test = data.loc[:"2020"], data.loc["2021":]
    normal = train.drop(train.loc["2020-04-20":"2020-04-22"].index)
    b = hedge.fit(normal)
    resid = test.margin - test[hedge.LEGS] @ b
    pd.Series(
        {
            "sessions_removed": len(train) - len(normal),
            "test_effectiveness": 1 - resid.var() / test.margin.var(),
            **b.to_dict(),
        }
    ).to_csv(OUT / "negative_oil_sensitivity.csv", header=["value"])
    rolls = carry.roll_history()
    rolls.to_csv(OUT / "rolls.csv", index_label="date")
    rolls.groupby("regime")[["CL", "hedge"]].agg(
        ["count", "mean", "std", "sum"]
    ).to_csv(OUT / "roll_summary.csv")
    curve = carry.curve_on("2026-11-23")
    strip = carry.delivery_strip(curve).loc["2027-01":"2027-06"]
    beta = weights.loc["Static OLS", hedge.LEGS]
    for label, vector in [("fixed", hedge.physical_weights()), ("ols", beta)]:
        t = hedge.ticket(strip.index, 100000, vector)
        strip = strip.join(t[hedge.LEGS].add_prefix(label + "_"))
    strip["barrels"] = t.barrels
    strip.to_csv(OUT / "production_strip.csv")
    curves = []
    for label, group in rolls.groupby("regime"):
        curves.append(
            carry.stack_scenario(strip, 100000, group.hedge.mean()).assign(regime=label)
        )
    pd.concat(curves).to_csv(OUT / "stack_scenarios.csv")
    rows = []
    for name, shift, basis in [
        ("Product collapse", -10, 0),
        ("Product rally", 10, 0),
        ("Collapse and basis loss", -10, -2),
    ]:
        delta = hedge.shock("3:2:1", beta, [0, shift, shift], basis)
        for month, volume in t.barrels.items():
            rows.append(
                {
                    "scenario": name,
                    "month": month,
                    **delta.add_suffix("_usd_bbl").to_dict(),
                    **(delta * volume).add_suffix("_usd").to_dict(),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "margin_scenarios.csv", index=False)
    print(metrics.to_string(index=False))
    print(pd.concat(curves).groupby("regime").stack_less_strip_usd.sum())


if __name__ == "__main__":
    main()
