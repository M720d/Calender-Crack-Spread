import json
import streamlit as st
from dashboard.state import panel
from src.transform.panels import PROCESSED

st.title("Data health")
health = json.loads((PROCESSED / "data_health.json").read_text())
for name, info in health.items():
    with st.expander(name.replace("_", " ").capitalize(), expanded=name == "coverage"):
        st.json(info)
st.subheader("Last observation in the saved panels")
for name, col in [
    ("futures_daily", None),
    ("spot_daily", None),
    ("curve_snapshot", "asof"),
]:
    frame = panel(name)
    st.write(name, str((frame[col] if col else frame.index).max().date()))
if st.button("Reload saved files"):
    st.cache_data.clear()
    st.rerun()
st.caption(
    "To refresh upstream feeds, run python -m src.build_all from the repository root, then regenerate the model outputs."
)
