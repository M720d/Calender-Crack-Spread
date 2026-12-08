"""Regression checks for trade signs, roll-day identity and model timing."""

import unittest
import numpy as np
import pandas as pd

from src.models import carry, hedge
from src.models.q3_live import forecast_for
from src.transform.panels import PROCESSED


class RefineryTests(unittest.TestCase):
    def test_calendar_day_ticket_and_local_basis(self):
        w = hedge.physical_weights()
        ticket = hedge.ticket(["2027-01", "2027-02"], 100_000, w)
        self.assertEqual(
            ticket.loc["2027-01", hedge.LEGS].tolist(), [3100, -2067, -1033]
        )
        self.assertEqual(ticket.loc["2027-02", "barrels"], 2_800_000)
        stress = hedge.shock("3:2:1", w, [0, -10, -10], -2)
        self.assertAlmostEqual(stress.unhedged, -12)
        self.assertAlmostEqual(stress.fixed, -2)

    def test_rolls_use_outgoing_contract_not_next_sessions_price(self):
        rolls = carry.roll_history()
        futures = pd.read_parquet(PROCESSED / "futures_daily.parquet")
        slots = pd.read_parquet(PROCESSED / "held_contracts.parquet")
        for product in hedge.LEGS:
            slot = slots.loc[rolls.index, f"{product}_slot"].to_numpy()
            self.assertTrue(np.all(slot >= 2))
            prices = futures.loc[
                rolls.index, [f"{product}_C{i}" for i in range(1, 5)]
            ].to_numpy()
            row = np.arange(len(slot))
            np.testing.assert_allclose(
                rolls[product], prices[row, slot - 2] - prices[row, slot - 1]
            )
        np.testing.assert_allclose(
            rolls.hedge, -(rolls[hedge.LEGS] @ hedge.physical_weights())
        )

    def test_rolling_hedge_uses_only_prior_sessions(self):
        metrics, _, rolling, _ = hedge.backtest()
        data = hedge.exposures()
        date = data.loc["2021":].index[0]
        np.testing.assert_allclose(
            rolling.loc[date], hedge.fit(data[data.index < date].tail(250))
        )
        test = metrics[metrics.period.eq("Test")].set_index("strategy")
        self.assertTrue((test.sessions == 810).all())
        self.assertAlmostEqual(test.at["Fixed ratio", "effectiveness"], 0.4061300722)

    def test_curve_scenario_and_gap(self):
        curve = carry.curve_on("2026-11-23")
        strip = carry.delivery_strip(curve).loc["2027-01":"2027-06"]
        self.assertEqual(len(strip), 6)
        self.assertAlmostEqual(strip.iloc[0].crack, 37.8198, places=4)
        stack = carry.stack_scenario(strip, 100_000, -0.5)
        self.assertAlmostEqual(stack.iloc[-1].stack_usd_bbl, strip.iloc[0].crack - 2.5)
        with self.assertRaises(ValueError):
            forecast_for("2025-01-31", model="linear")

    def test_alternative_yields_change_live_forecast(self):
        base = forecast_for("2026-11-23", model="linear")
        other = forecast_for("2026-11-23", model="linear", ratio="2:1:1")
        self.assertNotEqual(base["forecast_dcrack"], other["forecast_dcrack"])
        self.assertEqual(other["n_train_months"], 206)
