"""Dashboard page 4 · Forecasting (Q3).

Question: does the CL calendar spread (C1-C4) improve out-of-sample forecasts of the next-month
change in the 3:2:1 crack spread, compared with a random walk?

Run on its own (works before app.py exists):
    streamlit run dashboard/pages/4_Forecasting.py
Inside the full app it is picked up automatically from dashboard/pages/.

It reads the Q3 result files written by `python -m src.models.run_q3` and calls
`src.models.q3_live.forecast_for` for the live forecast card.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repo root, so `import src...` works from anywhere
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models.forecast import RESULTS, load
from src.models.hedge import RATIOS
from src.transform.panels import PROCESSED
from src.models.q3_live import forecast_for

try:
    st.set_page_config(page_title="Forecasting (Q3)", layout="wide")
except st.errors.StreamlitAPIException:               # already set by app.py
    pass

COLOR = {"Random walk": "#8a8a8a", "Linear": "#257de0", "Neural net": "#f47230", "RBF net": "#00b894"}
FAMILY_KEY = {"Linear": "linear", "Neural net": "nn", "RBF net": "rbf"}
LABEL = {"random_walk": "Random walk", "linear_all": "Linear", "linear_no_cal": "Linear",
         "nn_all": "Neural net", "nn_no_cal": "Neural net", "rbf_all": "RBF net", "rbf_no_cal": "RBF net"}
NICE = {"random_walk": "Random walk",
        "linear_all": "Linear, with spread", "linear_no_cal": "Linear, no spread",
        "nn_all": "Neural net, with spread", "nn_no_cal": "Neural net, no spread",
        "rbf_all": "RBF net, with spread", "rbf_no_cal": "RBF net, no spread"}
LIVE_DATE = pd.read_parquet(PROCESSED / "monthly_live.parquet").index[0]


# ----------------------------------------------------------------------------- loaders
@st.cache_data
def load_predictions() -> pd.DataFrame:
    base = pd.read_parquet(RESULTS / "q3_baseline_predictions.parquet")[["random_walk", "linear_all", "linear_no_cal", "actual"]]
    nn = pd.read_parquet(RESULTS / "q3_nn_predictions.parquet")[["nn_all", "nn_no_cal"]]
    rbf = pd.read_parquet(RESULTS / "q3_rbf_predictions.parquet")[["rbf_all", "rbf_no_cal"]]
    out = pd.concat([base, nn, rbf], axis=1)
    # the index is the month-end the features were read; the forecast is for the NEXT month
    out["target_month"] = (out.index.to_period("M") + 1).to_timestamp("M")
    return out


@st.cache_data
def load_metrics() -> pd.DataFrame:
    nn = pd.read_csv(RESULTS / "q3_nn_metrics.csv", index_col=0)
    rbf = pd.read_csv(RESULTS / "q3_rbf_metrics.csv", index_col=0).drop(index="random_walk")
    m = pd.concat([nn, rbf]).loc[list(NICE)]
    return m


@st.cache_data(show_spinner="Refitting the model...")
def cached_forecast(date: str, model: str, use_spread: bool, ratio: str) -> dict:
    return forecast_for(date, model=model, use_cal_spread=use_spread, ratio=ratio)


try:
    preds, metrics = load_predictions(), load_metrics()
except FileNotFoundError:
    st.error("Q3 result files not found. Run `python -m src.models.run_q3` from the repo root first.")
    st.stop()

# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Forecasting controls")
valuation_dates = list(load().loc["2009":].index) + [LIVE_DATE]
valuation = st.sidebar.selectbox("Forecast feature date", valuation_dates, index=len(valuation_dates)-1,
                                 format_func=lambda d: d.strftime("%d %b %Y"))
forecast_ratio = st.sidebar.selectbox("Yield ratio for forecast card", list(RATIOS))
families = st.sidebar.multiselect("Models on the chart", ["Linear", "Neural net", "RBF net"],
                                  default=["Linear", "Neural net"])
spread = st.sidebar.radio("Calendar spread feature (C1−C4)", ["With", "Without"], horizontal=True,
                          help="Toggle to see how each forecast changes when the spread is removed from the inputs.")
use_spread = spread == "With"
suffix = "_all" if use_spread else "_no_cal"

# ----------------------------------------------------------------------------- header
st.title("Forecasting the crack spread (Q3)")
st.markdown("**Does the CL calendar spread help forecast next month's 3:2:1 crack change? "
            "Not by a statistically significant margin.** No model beats the random walk "
            "on the 39 test months (Jan 2021 – Mar 2024).")

rw = metrics.loc["random_walk"]
best = metrics.drop(index="random_walk")["RMSE"].idxmin()
c1, c2, c3 = st.columns(3)
c1.metric("Random walk RMSE", f"{rw['RMSE']:.2f} $/bbl")
c2.metric("Best model RMSE", f"{metrics.loc[best, 'RMSE']:.2f} $/bbl", help=f"{NICE[best]}; Diebold–Mariano p = {metrics.loc[best, 'DM_p_vs_RW']:.2f} vs random walk")
n_better = int(((metrics["DM_p_vs_RW"] < 0.05) & (metrics["RMSE"] < rw["RMSE"])).sum())
c3.metric("Models significantly better than random walk", f"{n_better} of {len(metrics) - 1}",
          help="Diebold–Mariano test, 5% level")

# ----------------------------------------------------------------------------- chart 1
st.subheader("Predicted vs actual next-month crack change")
fig = go.Figure()
fig.add_trace(go.Scatter(x=preds["target_month"], y=preds["actual"], name="Actual", mode="lines",
                         line=dict(color="#191919", width=2.5)))
fig.add_trace(go.Scatter(x=preds["target_month"], y=[0] * len(preds), name="Random walk (0)", mode="lines",
                         line=dict(color=COLOR["Random walk"], width=1.5, dash="dash")))
for fam in families:
    col = FAMILY_KEY[fam] + suffix
    fig.add_trace(go.Scatter(x=preds["target_month"], y=preds[col], name=f"{fam}, {spread.lower()} spread",
                             mode="lines", line=dict(color=COLOR[fam], width=2)))
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Change in 3:2:1 crack, $/bbl",
                  xaxis_title="Target month", legend=dict(orientation="h", y=-0.2), hovermode="x unified",
                  plot_bgcolor="white")
fig.update_yaxes(gridcolor="#e6e6e6", zerolinecolor="#999999")
st.plotly_chart(fig)
st.caption("Forecasts are refit each year on an expanding window; every point is a true out-of-sample forecast.")

# ----------------------------------------------------------------------------- metrics + ablation
left, right = st.columns(2)
with left:
    st.subheader("Test metrics")
    tbl = metrics.copy()
    tbl.index = [NICE[i] for i in tbl.index]
    tbl = tbl.rename(columns={"RMSE": "RMSE ($/bbl)", "MAE": "MAE ($/bbl)", "dir_acc": "Direction hit rate",
                              "RMSE_vs_RW_%": "RMSE vs random walk (%)", "DM_p_vs_RW": "DM p-value"})
    st.dataframe(tbl[["RMSE ($/bbl)", "MAE ($/bbl)", "Direction hit rate", "RMSE vs random walk (%)", "DM p-value"]]
                 .style.format({"RMSE ($/bbl)": "{:.2f}", "MAE ($/bbl)": "{:.2f}", "Direction hit rate": "{:.0%}",
                                "RMSE vs random walk (%)": "{:+.1f}", "DM p-value": "{:.2f}"}, na_rep="–"))
    st.caption("A DM p-value below 0.05 means the model's squared errors differ significantly from the random walk's. "
               "Always predicting an increase hits the direction 66.7% of the time.")

with right:
    st.subheader("Ablation: with vs without the calendar spread")
    fams = ["Linear", "Neural net", "RBF net"]
    withv = [metrics.loc[FAMILY_KEY[f] + "_all", "RMSE"] for f in fams]
    woutv = [metrics.loc[FAMILY_KEY[f] + "_no_cal", "RMSE"] for f in fams]
    ab = go.Figure()
    ab.add_trace(go.Bar(x=fams, y=withv, name="With spread", marker_color="#257de0", text=[f"{v:.2f}" for v in withv], textposition="outside"))
    ab.add_trace(go.Bar(x=fams, y=woutv, name="Without spread", marker_color="#9ec5f2", text=[f"{v:.2f}" for v in woutv], textposition="outside"))
    ab.add_hline(y=rw["RMSE"], line_dash="dash", line_color="#8a8a8a", annotation_text=f"Random walk {rw['RMSE']:.2f}",
                 annotation_position="top left")
    ab.update_layout(barmode="group", height=330, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Test RMSE, $/bbl",
                     yaxis_range=[0, 7], legend=dict(orientation="h", y=-0.2), plot_bgcolor="white")
    ab.update_yaxes(gridcolor="#e6e6e6")
    st.plotly_chart(ab)
    st.caption("Removing the spread does not make forecasts worse; for the linear model it makes them better (p = 0.02).")

# ----------------------------------------------------------------------------- forecast card
st.subheader(f"Next-month {forecast_ratio} forecast for {valuation:%d %b %Y}")
if forecast_ratio != "3:2:1":
    st.caption("Exploratory refit for the selected yields. The validation metrics above apply to 3:2:1.")
vdate = pd.Timestamp(valuation).strftime("%Y-%m-%d")
rows = []
for model, label in [("random_walk", "Random walk"), ("linear", "Linear"), ("nn", "Neural net"), ("rbf", "RBF net")]:
    res = cached_forecast(vdate, model, use_spread, forecast_ratio)
    rows.append((label, res))
mode = rows[0][1]["mode"]
cols = st.columns(len(rows))
for col, (label, res) in zip(cols, rows):
    col.metric(label, f"{res['forecast_dcrack']:+.2f} $/bbl")
info = rows[0][1]
if mode == "historical":
    st.markdown(f"Valuation read at the month-end **{info['feature_date']}**, models fitted on {info['n_train_months']} earlier months only. "
                f"**What actually happened: {info['actual_dcrack']:+.2f} $/bbl.**")
else:
    st.markdown(f"Live forecast from the latest curve (**{info['feature_date']}**), models fitted on {info['n_train_months']} months of history.")
    outside = [r[1]["inputs_outside_training_range"] for r in rows if r[1]["inputs_outside_training_range"]]
    st.warning("The models disagree and none has shown skill over the random walk, so treat this as an illustration of the "
               "method, not a trading signal. Today's inputs are also near the top of the historical range"
               + (f" (outside it for: {', '.join(sorted({c for o in outside for c in o}))})." if outside else "."))
st.caption("Toggle the calendar spread in the sidebar to see how much each forecast moves.")
