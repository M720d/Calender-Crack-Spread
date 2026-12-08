import streamlit as st
from dashboard.state import controls, panel
from src.models.hedge import LEGS, physical_weights

date, ratio, qty, curve, strip = controls()
st.title("Refinery margin hedging")
st.write(
    f"A {qty:,} bbl/day refiner buying WTI and selling gasoline and distillate. All prices are USD per barrel."
)
st.subheader("Production-month futures")
st.dataframe(strip.style.format("{:.2f}"), use_container_width=True)
legs = panel("legs_daily")
prices = legs[[f"{p}_held" for p in LEGS]].set_axis(LEGS, axis=1)
crack = prices @ physical_weights(ratio)
st.subheader(f"Historical {ratio} futures crack")
st.line_chart(crack.rename("Held crack ($/bbl)"))
st.caption(
    "Hurricane Harvey (August 2017), the oil-price collapse (April 2020) and the invasion of Ukraine (February 2022) fall within this sample."
)
st.subheader("Average crack by calendar month")
st.bar_chart(crack.groupby(crack.index.month).mean().rename("USD/bbl"))
rank = (crack <= strip.crack.iloc[0]).mean()
st.caption(
    f"The first selected production month's crack is above {rank:.1%} of daily held-crack observations, 2007–April 2024."
)
