"""
Part B + C — Live BTC Prediction Dashboard (Streamlit)

Part B: Real-time 95% confidence range for next hour
Part C: Persistent history of all predictions made (saved to predictions_log.jsonl)

Deploy to Streamlit Community Cloud:
    1. Push this repo to GitHub
    2. Go to share.streamlit.io → New app → point to app.py
    3. That's it — free public URL

Run locally:
    streamlit run app.py
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gbm_model import fetch_btc_klines, predict_range_gbm, evaluate

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
HISTORY_BARS = 500     # bars fed to the model
DISPLAY_BARS = 50      # bars shown in the chart
VOL_WINDOW = 20
N_SIMS = 10_000
# NU is now fitted from residuals inside predict_range_gbm()
VOL_MULTIPLIER = 1.23
CONFIDENCE = 0.95
LOG_FILE = Path("predictions_log.jsonl")
BACKTEST_FILE = Path("backtest_results.jsonl")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_prediction_log() -> list[dict]:
    if not LOG_FILE.exists():
        return []
    records = []
    with open(LOG_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def append_prediction_log(record: dict):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")


def rewrite_prediction_log(log: list[dict]):
    tmp_path = LOG_FILE.with_suffix(LOG_FILE.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        for rec in log:
            f.write(json.dumps(rec) + "\n")
    tmp_path.replace(LOG_FILE)


def to_utc_iso(ts) -> str | None:
    if ts is None:
        return None
    timestamp = pd.Timestamp(ts)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.isoformat()


def load_backtest_metrics() -> dict | None:
    if not BACKTEST_FILE.exists():
        return None
    records = []
    with open(BACKTEST_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not records:
        return None
    return evaluate(records)


def fill_actuals(log: list[dict], df: pd.DataFrame) -> list[dict]:
    """
    For log entries that don't have 'actual' filled in yet,
    look up the real close price from the dataframe.
    """
    close_by_time = {
        to_utc_iso(row["open_time"]): row["close"]
        for _, row in df.iterrows()
    }
    updated = False
    for rec in log:
        if rec.get("actual") is None:
            # The prediction was for next_bar_time; look that up
            actual = close_by_time.get(to_utc_iso(rec.get("next_bar_time")))
            if actual is not None:
                rec["actual"] = float(actual)
                updated = True
    if updated:
        # Rewrite through a temp file so new predictions remain append-only.
        rewrite_prediction_log(log)
    return log


# ---------------------------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="BTC/USDT Next-Hour Predictor",
    page_icon="₿",
    layout="wide",
)

st.title("₿ BTC/USDT Next-Hour Range Predictor")
st.caption("GBM + Student-t · EWMA vol · Two-window max · Shortest-interval 95% CI · Updates on each visit")

# --- Load backtest metrics at top ---
bt_metrics = load_backtest_metrics()
if bt_metrics:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Backtest Coverage", f"{bt_metrics['coverage_95']:.3f}",
              delta=f"{bt_metrics['coverage_95'] - 0.95:+.3f} vs 0.95 target")
    c2.metric("Avg Range Width", f"${bt_metrics['avg_width']:,.0f}")
    c3.metric("Mean Winkler", f"{bt_metrics['mean_winkler_95']:,.0f}", delta_color="inverse")
    c4.metric("Backtest Bars", str(bt_metrics['n_predictions']))
    st.divider()
else:
    st.info("ℹ️ Run `python backtest.py` once to populate backtest metrics here.", icon="ℹ️")
    st.divider()

# --- Fetch live data ---
with st.spinner("Fetching latest BTC/USDT data from Binance..."):
    try:
        df = fetch_btc_klines(n_bars=HISTORY_BARS)
        fetch_ok = True
    except Exception as e:
        st.error(f"Failed to fetch data: {e}")
        fetch_ok = False

if not fetch_ok:
    st.stop()

# Drop the last bar if it's still open (close_time in the future)
now_utc = pd.Timestamp.now(tz="UTC")
if df["close_time"].iloc[-1] > now_utc:
    df = df.iloc[:-1]

latest_bar = df.iloc[-1]
current_price = latest_bar["close"]
current_bar_time = latest_bar["open_time"]

# --- Compute prediction ---
closes = df["close"].values
pred = predict_range_gbm(
    prices=closes,
    confidence=CONFIDENCE,
    n_sims=N_SIMS,
    vol_window=VOL_WINDOW,
    vol_multiplier=VOL_MULTIPLIER,
)

if pred is None:
    st.error("Not enough data for prediction.")
    st.stop()

lower, upper = pred["lower"], pred["upper"]
next_bar_time = current_bar_time + pd.Timedelta(hours=1)
current_bar_time_key = to_utc_iso(current_bar_time)
next_bar_time_key = to_utc_iso(next_bar_time)

# --- Part C: log this prediction ---
log = load_prediction_log()
log = fill_actuals(log, df)  # fill in actuals for past predictions

# Only log if this bar hasn't been logged yet
already_logged = any(to_utc_iso(r.get("bar_time")) == current_bar_time_key for r in log)
if not already_logged:
    new_record = {
        "bar_time": current_bar_time_key,
        "next_bar_time": next_bar_time_key,
        "current_price": float(current_price),
        "lower": float(lower),
        "upper": float(upper),
        "actual": None,   # will be filled on the next visit
        "sigma": float(pred["sigma"]),
        "logged_at": datetime.now(timezone.utc).isoformat(),
    }
    append_prediction_log(new_record)
    log.append(new_record)

# --- Current prediction display ---
st.subheader("Live Prediction")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current BTC Price", f"${current_price:,.2f}")
col2.metric("Predicted Lower (95%)", f"${lower:,.2f}")
col3.metric("Predicted Upper (95%)", f"${upper:,.2f}")
col4.metric("Range Width", f"${upper - lower:,.2f}")

st.info(
    f"**95% confidence:** BTC will close between **${lower:,.2f}** and **${upper:,.2f}** "
    f"at {next_bar_time.strftime('%Y-%m-%d %H:%M UTC')}  |  "
    f"Hourly σ = {pred['sigma']*100:.3f}%",
    icon="📊"
)

# --- Chart: last DISPLAY_BARS with prediction ribbon ---
st.subheader(f"Price Chart (last {DISPLAY_BARS} bars) + Next-Hour Prediction")

chart_df = df.tail(DISPLAY_BARS).copy()

fig = go.Figure()

# Candlestick
fig.add_trace(go.Candlestick(
    x=chart_df["open_time"],
    open=chart_df["open"],
    high=chart_df["high"],
    low=chart_df["low"],
    close=chart_df["close"],
    name="BTC/USDT",
    increasing_line_color="#26a69a",
    decreasing_line_color="#ef5350",
))

# Prediction ribbon for next bar
fig.add_trace(go.Scatter(
    x=[next_bar_time, next_bar_time],
    y=[lower, upper],
    mode="lines",
    line=dict(width=0),
    showlegend=False,
))
fig.add_shape(
    type="rect",
    x0=current_bar_time,
    x1=next_bar_time + pd.Timedelta(minutes=30),
    y0=lower,
    y1=upper,
    fillcolor="rgba(255, 165, 0, 0.2)",
    line=dict(color="orange", width=1, dash="dash"),
    layer="below",
)
fig.add_annotation(
    x=next_bar_time,
    y=upper,
    text=f"  95% range<br>  ${lower:,.0f}–${upper:,.0f}",
    showarrow=False,
    font=dict(color="orange", size=11),
    align="left",
    xanchor="left",
)

# Current price line
fig.add_hline(
    y=current_price,
    line_dash="dot",
    line_color="white",
    opacity=0.5,
    annotation_text=f"  Now: ${current_price:,.2f}",
    annotation_position="right",
)

fig.update_layout(
    xaxis_title="Time (UTC)",
    yaxis_title="Price (USDT)",
    xaxis_rangeslider_visible=False,
    template="plotly_dark",
    height=500,
    margin=dict(l=0, r=0, t=30, b=0),
)
st.plotly_chart(fig, use_container_width=True)

# --- Part C: Prediction history ---
st.subheader("Prediction History (Part C)")

if not log:
    st.write("No history yet — visit again after the next bar closes!")
else:
    history_df = pd.DataFrame(log)
    history_df = history_df.sort_values("bar_time", ascending=False).reset_index(drop=True)

    # Compute hit/miss where actual is known
    def hit_miss(row):
        if row["actual"] is None:
            return "⏳ pending"
        if row["lower"] <= row["actual"] <= row["upper"]:
            return "✅ hit"
        return "❌ miss"

    history_df["result"] = history_df.apply(hit_miss, axis=1)
    history_df["width"] = history_df["upper"] - history_df["lower"]

    # Display columns
    display_cols = ["bar_time", "current_price", "lower", "upper", "actual", "width", "result"]
    display_df = history_df[display_cols].copy()
    for col in ["current_price", "lower", "upper", "actual", "width"]:
        display_df[col] = display_df[col].apply(
            lambda x: f"${x:,.2f}" if x is not None else "—"
        )

    display_df.columns = ["Bar Time", "Price", "Lower", "Upper", "Actual", "Width", "Result"]
    st.dataframe(display_df, use_container_width=True, height=300)

    # Live metrics from history
    resolved = [r for r in log if r.get("actual") is not None]
    if resolved:
        live_metrics = evaluate(resolved)
        lc1, lc2, lc3 = st.columns(3)
        lc1.metric("Live Coverage", f"{live_metrics['coverage_95']:.3f}")
        lc2.metric("Live Avg Width", f"${live_metrics['avg_width']:,.0f}")
        lc3.metric("Live Winkler", f"{live_metrics['mean_winkler_95']:,.0f}")

    # History chart
    if len(resolved) >= 3:
        hist_chart_df = pd.DataFrame(resolved).sort_values("bar_time")
        fig2 = go.Figure()

        # Shaded band
        fig2.add_trace(go.Scatter(
            x=list(hist_chart_df["bar_time"]) + list(hist_chart_df["bar_time"])[::-1],
            y=list(hist_chart_df["upper"]) + list(hist_chart_df["lower"])[::-1],
            fill="toself",
            fillcolor="rgba(255,165,0,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Range",
        ))
        # Actual prices
        fig2.add_trace(go.Scatter(
            x=hist_chart_df["bar_time"],
            y=hist_chart_df["actual"],
            mode="lines+markers",
            line=dict(color="#26a69a", width=2),
            marker=dict(size=5),
            name="Actual Close",
        ))
        fig2.update_layout(
            xaxis_title="Time",
            yaxis_title="BTC Price (USDT)",
            template="plotly_dark",
            height=350,
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig2, use_container_width=True)

# Footer
st.divider()
st.caption(
    "Model: GBM · Student-t (ν fitted 3–15) · EWMA vol · Two-window max (20/10) · Zero drift · "
    "Shortest-interval search · "
    f"10,000 Monte Carlo paths · Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
)
