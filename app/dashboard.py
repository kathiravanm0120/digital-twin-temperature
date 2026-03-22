import sys
import os
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# Fix path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.predict import predict
from src.models.lstm_predict import predict_lstm


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Digital Twin Dashboard",
    layout="wide"
)

st.title("Digital Twin Temperature System")
st.caption("Interactive Model Monitoring Dashboard")

st.divider()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("Configuration")

show_linear = st.sidebar.checkbox("Linear Regression", True)
show_lstm = st.sidebar.checkbox("LSTM Model", True)

st.sidebar.subheader("Anomaly Settings")
threshold = st.sidebar.slider("Error Threshold", 0.1, 5.0, 2.0, 0.1)

if not show_linear and not show_lstm:
    st.warning("Please select at least one model.")
    st.stop()

# -----------------------------
# LOAD DATA (FIXED HERE)
# -----------------------------
with st.spinner("Loading models..."):
    y_test_lr, pred_lr = predict()
    y_test_lstm, pred_lstm, error, anomalies = predict_lstm(threshold)

# -----------------------------
# FUNCTIONS
# -----------------------------
def mse(y, pred):
    return np.mean((y - pred.flatten()) ** 2)

def detect_anomalies(y_true, y_pred, threshold):
    errors = np.abs(y_true - y_pred.flatten())
    return errors > threshold

# -----------------------------
# METRICS
# -----------------------------
linear_anomalies = detect_anomalies(y_test_lr, pred_lr, threshold)

linear_count = int(np.sum(linear_anomalies))
lstm_count = int(np.sum(anomalies))

total_points = len(y_test_lr)

linear_percent = (linear_count / total_points) * 100
lstm_percent = (lstm_count / total_points) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Linear MSE", f"{mse(y_test_lr, pred_lr):.4f}")
col2.metric("LSTM MSE", f"{mse(y_test_lstm, pred_lstm):.4f}")

col3.metric(
    "Linear Anomalies",
    linear_count,
    delta=f"{linear_percent:.2f}%"
)

col4.metric(
    "LSTM Anomalies",
    lstm_count,
    delta=f"{lstm_percent:.2f}%"
)

# -----------------------------
# SYSTEM STATUS
# -----------------------------
st.divider()

if lstm_percent > 10:
    st.error("System Status: High anomaly rate detected")
else:
    st.success("System Status: Operating within normal range")

# -----------------------------
# PLOT FUNCTION
# -----------------------------
def create_plot(title, y_real, y_pred=None, label="Prediction"):
    fig = go.Figure()

    # Actual line
    fig.add_trace(go.Scatter(
        y=y_real,
        mode='lines',
        name='Actual'
    ))

    if y_pred is not None:
        y_pred = y_pred.flatten()

        # Prediction line
        fig.add_trace(go.Scatter(
            y=y_pred,
            mode='lines',
            name=label
        ))

        # Anomaly points
        anomalies_local = detect_anomalies(y_real, y_pred, threshold)

        fig.add_trace(go.Scatter(
            x=np.where(anomalies_local)[0],
            y=y_real[anomalies_local],
            mode='markers',
            name='Anomaly',
            marker=dict(color='red', size=8)
        ))

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Temperature",
        template="plotly_white",
        hovermode="x unified"
    )

    return fig

# -----------------------------
# MODEL VISUALIZATION
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    if show_linear:
        st.subheader("Linear Regression")
        st.plotly_chart(
            create_plot("Linear Model", y_test_lr, pred_lr, "Linear"),
            use_container_width=True
        )

with col2:
    if show_lstm:
        st.subheader("LSTM Model")
        st.plotly_chart(
            create_plot("LSTM Model", y_test_lstm, pred_lstm, "LSTM"),
            use_container_width=True
        )

# -----------------------------
# COMPARISON
# -----------------------------
st.divider()
st.subheader("Model Comparison")

fig = go.Figure()

fig.add_trace(go.Scatter(
    y=y_test_lr,
    mode='lines',
    name='Actual'
))

if show_linear:
    fig.add_trace(go.Scatter(
        y=pred_lr.flatten(),
        mode='lines',
        name='Linear'
    ))

if show_lstm:
    fig.add_trace(go.Scatter(
        y=pred_lstm.flatten(),
        mode='lines',
        name='LSTM'
    ))

fig.update_layout(
    title="Prediction Comparison",
    xaxis_title="Time",
    yaxis_title="Temperature",
    template="plotly_white",
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("Digital Twin System | Intelligent Monitoring Dashboard")