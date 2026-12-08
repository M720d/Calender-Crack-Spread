import pandas as pd
import streamlit as st
from dashboard.state import controls, results
from src.models import hedge

date, ratio, qty, curve, strip = controls()
st.title("Hedging lab")
start = st.sidebar.selectbox("First estimation year", range(2007, 2019))
end = st.sidebar.selectbox("Last estimation year", range(2018, 2021), index=2)
metrics, weights, rolling, pnl = results(
    ratio, str(start) + "-01-01", str(end) + "-12-31", date
)
st.subheader("Variance reduction")
st.bar_chart(
    100 * metrics.pivot(index="strategy", columns="period", values="effectiveness"),
    y_label="Percent",
)
st.dataframe(
    metrics.style.format(
        {"variance": "{:.3f}", "risk_usd_bbl": "{:.2f}", "effectiveness": "{:.1%}"}
    )
)
st.subheader("Futures positions per barrel of crude")
st.dataframe((-weights).style.format("{:+.3f}", na_rep=""))
st.line_chart(-rolling.dropna(), y_label="Rolling 250-session futures position")
st.subheader("Cumulative changes in physical and hedged margin")
test = pnl.loc[str(end + 1) :]
st.line_chart(test.cumsum(), y_label="USD/bbl")
risk = test["Fixed ratio"].value_counts(bins=24, sort=False)
risk.index = [round(b.mid, 2) for b in risk.index]
st.bar_chart(risk.rename("Sessions"), x_label="Fixed-hedge residual, USD/bbl")
st.subheader("Production hedge ticket")
strategy = st.radio(
    "Sizing method", ["Fixed ratio", "Static OLS", "Rolling 250"], horizontal=True
)
# For a historical archived quote date, only use information known on that date.
if strategy == "Rolling 250":
    latest = hedge.exposures(ratio).loc[:date].tail(250)
    beta = hedge.fit(latest)
else:
    beta = weights.loc[strategy, hedge.LEGS]
st.dataframe(hedge.ticket(strip.index, qty, beta))
st.caption(
    "Positive contracts are purchases. Negative contracts are sales. The historical futures panel ends April 5, 2024."
)
st.subheader("Stress the first selected production month")
columns = st.columns(3)
shocks = [c.slider(f"{p} move (%)", -30, 30, 0) for c, p in zip(columns, hedge.LEGS)]
basis = st.slider("Physical-only margin move (USD/bbl)", -10.0, 10.0, 0.0, 0.25)
move = strip.iloc[0][hedge.LEGS] * pd.Series(shocks, index=hedge.LEGS) / 100
stress = hedge.shock(ratio, weights.loc["Static OLS"], move, basis).to_frame(
    "Change ($/bbl)"
)
stress["Change ($/month)"] = (
    stress.iloc[:, 0] * pd.Period(strip.index[0], freq="M").days_in_month * qty
)
st.dataframe(stress.style.format("{:,.2f}"))
