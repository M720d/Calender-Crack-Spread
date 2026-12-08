"""Widgets shared by the curve and hedge pages."""

import pandas as pd
import streamlit as st
from src.models import carry, hedge
from src.transform.panels import PROCESSED


@st.cache_data
def panel(name):
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


@st.cache_data
def results(ratio, start, end, asof):
    return hedge.backtest(ratio, start, end, through=asof)


@st.cache_data
def rolls(ratio):
    return carry.roll_history(ratio)


def controls():
    history = panel("curve_history")
    # Only offer dates with a complete, observable six-month production strip.
    production = history[
        history.delivery.between("2027-01", "2027-06")
        & (history.expiry >= history.date)
    ]
    dates = production.groupby("date").contract.nunique()
    dates = dates[dates == 18].index
    if not len(dates):
        st.error("The archive has no complete January–June 2027 curve.")
        st.stop()
    date = st.sidebar.selectbox(
        "Archived curve date",
        dates,
        index=len(dates) - 1,
        format_func=lambda d: d.strftime("%d %b %Y"),
    )
    ratio = st.sidebar.selectbox("Crack ratio", list(hedge.RATIOS))
    qty = st.sidebar.number_input("Throughput (bbl/day)", 1, 1000000, 100000)
    curve = history[(history.date == date) & (history.expiry >= date)]
    strip = carry.delivery_strip(curve, ratio).loc["2027-01":"2027-06"]
    first, last = st.sidebar.select_slider(
        "Production months", list(strip.index), value=(strip.index[0], strip.index[-1])
    )
    return date, ratio, qty, curve, strip.loc[first:last]
