import pandas as pd
import streamlit as st
from dashboard.state import controls, panel, rolls
from src.models import carry, hedge

date, ratio, qty, curve, strip = controls()
st.title("Term structure and carry")
st.line_chart(strip[hedge.LEGS], y_label="USD/bbl")
crude = curve[curve["product"] == "CL"].sort_values("expiry").iloc[[0, 3]]
fred = panel("spot_daily").RATE_3M.dropna()
# Prefer the frozen FRED observation in live_state at its exact valuation date.
live = panel("live_state").iloc[0]
rate = live.rate_3m if date == live["asof"] else fred.asof(date)
front, far = crude.iloc[0], crude.iloc[-1]
cy = carry.net_yield(
    front.settle_usd_bbl, far.settle_usd_bbl, (far.expiry - front.expiry).days, rate
)
st.metric("Net convenience yield, first to fourth quoted CL maturity", f"{cy:.1%}")
st.caption(
    f"{front.contract} less {far.contract} = ${front.settle_usd_bbl - far.settle_usd_bbl:.2f}/bbl. Annual Treasury rate {rate:.2%}."
)
s = panel("spreads_daily")
st.subheader("Historical implied yield by WTI curve regime")
st.line_chart(
    s.pivot_table(index=s.index, columns="regime", values="conv_yield_c1_c4") * 100,
    y_label="Annual percent",
)
summary = rolls(ratio).groupby("regime")[["CL", "hedge"]].mean()
st.subheader("Average signed roll differential")
st.bar_chart(summary, y_label="USD/bbl per roll")
st.caption(
    "CL is a long crude position. The full hedge adds short gasoline and distillate. The differential is the price basis at the roll."
)
st.subheader("Strip or stack and roll")
mode = st.selectbox("Assumed future roll regime", list(summary.index))
gap = st.number_input(
    "Assumed full-hedge differential (USD/bbl per month)",
    value=float(summary.loc[mode, "hedge"]),
    key=f"{ratio}_{mode}",
)
st.dataframe(
    carry.stack_scenario(strip, qty, gap).style.format(precision=2),
    use_container_width=True,
)
st.caption(
    "Stack at the first selected month's crack and apply the assumed differential at every roll. Actual future roll prices remain uncertain."
)
