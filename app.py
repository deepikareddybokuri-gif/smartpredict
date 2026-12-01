"""
app.py - interactive Streamlit dashboard.

Run:  streamlit run app.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data import FEATURES
from src.predict import load_model, predict_failure

st.set_page_config(page_title="SmartPredict", page_icon="🛠️", layout="wide")
st.title("🛠️ SmartPredict - Predictive Maintenance")
st.write("Enter live sensor readings to estimate the probability that the machine fails.")

bundle = load_model()

with st.sidebar:
    st.header("Sensor readings")
    reading = {
        "Type": st.selectbox("Product quality", ["L", "M", "H"]),
        "Air temperature [K]": st.slider("Air temperature [K]", 295.0, 305.0, 300.0, 0.1),
        "Process temperature [K]": st.slider("Process temperature [K]", 305.0, 315.0, 310.0, 0.1),
        "Rotational speed [rpm]": st.slider("Rotational speed [rpm]", 1150, 2900, 1500),
        "Torque [Nm]": st.slider("Torque [Nm]", 3.0, 80.0, 40.0, 0.5),
        "Tool wear [min]": st.slider("Tool wear [min]", 0, 260, 100),
    }

result = predict_failure(reading)
col1, col2 = st.columns(2)
col1.metric("Failure probability", f"{result['failure_probability']:.1%}")
col2.metric("Risk level", result["risk"].split(" - ")[0])
st.info(result["risk"])

st.subheader("Score a whole CSV file")
upload = st.file_uploader("CSV with the columns: " + ", ".join(FEATURES), type="csv")
if upload:
    df = pd.read_csv(upload)
    scores = [predict_failure(row) for row in df[FEATURES].to_dict("records")]
    df["failure_probability"] = [s["failure_probability"] for s in scores]
    df["risk"] = [s["risk"] for s in scores]
    st.dataframe(df.sort_values("failure_probability", ascending=False), use_container_width=True)

metrics_file = Path(__file__).parent / "reports" / "metrics.json"
if metrics_file.exists():
    st.subheader(f"Model performance ({bundle['name']})")
    st.json(json.loads(metrics_file.read_text()))
