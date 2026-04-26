import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Stock Bot Dashboard", layout="wide")

st.title("📈 AI Stock Bot Dashboard")

def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

alerts = load_csv("alerts_log.csv")
signals = load_csv("signals_log.csv")
trades = load_csv("trades_log.csv")
model = load_csv("model_report.csv")

st.subheader("Latest Alerts")
st.dataframe(alerts.tail(50), use_container_width=True)

st.subheader("Latest Signals")
st.dataframe(signals.tail(50), use_container_width=True)

st.subheader("Latest Trades")
st.dataframe(trades.tail(50), use_container_width=True)

st.subheader("Model Report")
st.dataframe(model.tail(20), use_container_width=True)