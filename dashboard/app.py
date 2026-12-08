from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
st.set_page_config(page_title="Refinery margin hedging", layout="wide")
page = st.navigation(
    [
        st.Page("pages/1_Market_Overview.py", title="Market overview", default=True),
        st.Page("pages/2_Term_Structure.py", title="Term structure and carry"),
        st.Page("pages/3_Hedging_Lab.py", title="Hedging lab"),
        st.Page("pages/4_Forecasting.py", title="Forecasting"),
        st.Page("pages/5_Data_Health.py", title="Data health"),
    ]
)
page.run()
