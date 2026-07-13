import streamlit as st
import pandas as pd
import time
import requests
import os
import sys
import altair as alt

# Add root directory to sys.path to import data stream simulator
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.stream_sim import generate_synthetic_stream

# Page Config
st.set_page_config(page_title="Real-Time Anomaly Detection", layout="wide")
st.title("Real-Time Anomaly Detection Dashboard")

API_URL = "http://localhost:8000/predict"
MAX_POINTS = 200

# Initialize Session State
if "data" not in st.session_state:
    st.session_state.data = pd.DataFrame(columns=["timestamp", "value", "is_anomaly", "ensemble_score", "threshold"])
if "alerts" not in st.session_state:
    st.session_state.alerts = []
if "stream" not in st.session_state:
    st.session_state.stream = generate_synthetic_stream(num_points=10000, seed=42)
if "running" not in st.session_state:
    st.session_state.running = False
if "latest_model_scores" not in st.session_state:
    st.session_state.latest_model_scores = {"isolation_forest": 0.0, "prophet": 0.0, "lstm_ae": 0.0}
if "latest_latency" not in st.session_state:
    st.session_state.latest_latency = 0.0

# Layout Setup
col_main, col_sidebar = st.columns([3, 1])

with col_main:
    st.subheader("Live Time-Series Stream")
    chart_placeholder = st.empty()
    
    st.subheader("Alert History")
    alert_placeholder = st.empty()

with col_sidebar:
    start_btn = st.button("Start / Stop Stream")
    if start_btn:
        st.session_state.running = not st.session_state.running
        
    st.subheader("Current Status")
    latency_placeholder = st.empty()
    gauge_placeholder = st.empty()
    
    st.subheader("Model Breakdown")
    bars_placeholder = st.empty()

def update_ui():
    df = st.session_state.data
    
    # 1. Main Chart (Line + Red Scatter Anomalies)
    if not df.empty:
        # Base line chart
        line = alt.Chart(df).mark_line(color='#1f77b4').encode(
            x=alt.X('timestamp:T', title='Time'),
            y=alt.Y('value:Q', title='Value', scale=alt.Scale(zero=False))
        )
        
        # Overlay anomalies in red
        anomalies = df[df['is_anomaly'] == True]
        if not anomalies.empty:
            scatter = alt.Chart(anomalies).mark_circle(color='red', size=60).encode(
                x='timestamp:T',
                y='value:Q',
                tooltip=['timestamp', 'value', 'ensemble_score']
            )
            chart = alt.layer(line, scatter).properties(height=400)
        else:
            chart = line.properties(height=400)
            
        chart_placeholder.altair_chart(chart, use_container_width=True)
    
    # 2. Alert History Table
    if st.session_state.alerts:
        alert_df = pd.DataFrame(st.session_state.alerts)
        # Sort descending by timestamp
        alert_df = alert_df.sort_values(by="timestamp", ascending=False)
        alert_placeholder.dataframe(alert_df, use_container_width=True, hide_index=True)
    else:
        alert_placeholder.info("No anomalies detected yet.")
        
    # 3. Ensemble Score Gauge
    if not df.empty:
        last_row = df.iloc[-1]
        score = last_row["ensemble_score"]
        threshold = last_row["threshold"]
        gauge_placeholder.metric(
            label="Ensemble Score", 
            value=f"{score:.3f}", 
            delta=f"Threshold: {threshold:.3f}",
            delta_color="off" if score < threshold else "inverse"
        )
        
        latency_placeholder.metric(label="API Latency", value=f"{st.session_state.latest_latency:.3f} ms")
        
    # 4. Model Breakdown Bars
    model_scores = st.session_state.latest_model_scores
    if model_scores:
        scores_df = pd.DataFrame({
            "Model": list(model_scores.keys()),
            "Score": [round(v, 3) for v in model_scores.values()]
        })
        bars = alt.Chart(scores_df).mark_bar().encode(
            x=alt.X('Score:Q', title='Raw Anomaly Score'),
            y=alt.Y('Model:N', sort='-x', title=''),
            tooltip=['Model', 'Score']
        ).properties(height=200)
        bars_placeholder.altair_chart(bars, use_container_width=True)


if st.session_state.running:
    try:
        # Fetch next point
        point = next(st.session_state.stream)
        
        # Ping API
        payload = {"timestamp": point["timestamp"], "value": float(point["value"])}
        
        start_time = time.perf_counter()
        resp = requests.post(API_URL, json=payload, timeout=2.0)
        latency = (time.perf_counter() - start_time) * 1000
        
        if resp.status_code == 200:
            res = resp.json()
            
            # Store latency and model scores
            st.session_state.latest_latency = latency
            st.session_state.latest_model_scores = res["model_scores"]
            
            # Parse responses
            is_anom = res["is_anomaly"]
            ens_score = res["ensemble_score"]
            threshold = res["threshold"]
            
            # Update dataframe
            new_row = pd.DataFrame([{
                "timestamp": pd.to_datetime(point["timestamp"]),
                "value": point["value"],
                "is_anomaly": is_anom,
                "ensemble_score": ens_score,
                "threshold": threshold
            }])
            
            st.session_state.data = pd.concat([st.session_state.data, new_row], ignore_index=True)
            
            # Maintain sliding window of MAX_POINTS (200)
            if len(st.session_state.data) > MAX_POINTS:
                st.session_state.data = st.session_state.data.tail(MAX_POINTS)
                
            # Log alert if anomalous
            if is_anom:
                st.session_state.alerts.append({
                    "timestamp": point["timestamp"],
                    "value": round(point["value"], 3),
                    "ensemble_score": round(ens_score, 3),
                    "threshold": round(threshold, 3)
                })
                # Keep last 50 alerts
                if len(st.session_state.alerts) > 50:
                    st.session_state.alerts = st.session_state.alerts[-50:]
                    
    except StopIteration:
        st.session_state.running = False
        st.sidebar.info("Stream ended.")
    except requests.exceptions.RequestException as e:
        st.sidebar.error(f"API Connection Failed: {e}")
        st.session_state.running = False

    # Force UI update and rerun
    update_ui()
    time.sleep(0.1)  # Throttling to prevent 100% CPU lock
    st.rerun()
else:
    update_ui()
