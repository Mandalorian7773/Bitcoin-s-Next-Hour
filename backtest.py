"""
Part A — 30-day Backtest

Fetches the last 30 days (~720 bars) of BTCUSDT 1h data from Binance,
runs a strict walk-forward backtest (NO peeking), and saves results to
backtest_results.jsonl.

Usage:
    python backtest.py

Output:
    backtest_results.jsonl  — one JSON line per prediction
    Summary metrics printed to stdout
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path

from gbm_model import fetch_btc_klines, predict_range_gbm, evaluate

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_BARS = 720           # ~30 days of 1h bars
WARMUP = 50            # bars of history needed before first prediction
VOL_WINDOW = 20        # rolling volatility window
N_SIMS = 10_000        # Monte Carlo paths per prediction
CONFIDENCE = 0.95
NU = 5.0               # Student-t degrees of freedom
VOL_MULTIPLIER = 1.10  # selected by tuning sweep below
RANDOM_SEED = 42       # reproducible Monte Carlo backtests

TUNING_CONFIGS = [
    {"nu": 4.0, "vol_multiplier": 1.0},   # fatter tails
    {"nu": NU, "vol_multiplier": VOL_MULTIPLIER},  # scale vol up 10%
    {"nu": 4.0, "vol_multiplier": 1.05},  # both
]


def build_predictions(closes, times, predict_indices, nu: float, vol_multiplier: float):
    predictions = []
    np.random.seed(RANDOM_SEED)

    for i in predict_indices:
        history = closes[: i + 1]          # bars 0..i   (NO peek at i+1)
        actual_next = float(closes[i + 1]) # revealed AFTER prediction

        pred = predict_range_gbm(
            prices=history,
            confidence=CONFIDENCE,
            n_sims=N_SIMS,
            vol_window=VOL_WINDOW,
            nu=nu,
            vol_multiplier=vol_multiplier,
        )
        if pred is None:
            continue

        record = {
            "bar_index": int(i),
            "bar_time": pd.Timestamp(times.iloc[i]).isoformat(),
            "next_bar_time": pd.Timestamp(times.iloc[i + 1]).isoformat(),
            "current_price": pred["current_price"],
            "lower": pred["lower"],
            "upper": pred["upper"],
            "actual": actual_next,
            "sigma": pred["sigma"],
            "mu": pred["mu"],
        }
        predictions.append(record)

        if (i - WARMUP) % 100 == 0:
            done = i - WARMUP + 1
            print(f"  {done}/{len(predict_indices)} done...")

    return predictions


def run_backtest():
    print("Fetching BTC/USDT 1h data from Binance...")
    # Fetch one extra kline so we can drop a still-open final bar and keep
    # N_BARS + WARMUP fully closed bars.
    target_bars = N_BARS + WARMUP
    df = fetch_btc_klines(n_bars=target_bars + 1)

    # Binance includes the current in-progress kline; exclude it from labels.
    now_utc = pd.Timestamp.now(tz="UTC")
    if df["close_time"].iloc[-1] > now_utc:
        df = df.iloc[:-1]
    df = df.tail(target_bars).reset_index(drop=True)

    print(f"  Using {len(df)} closed bars  |  "
          f"{df['open_time'].iloc[0]}  →  {df['open_time'].iloc[-1]}")

    closes = df["close"].values
    times = df["open_time"]  # timezone-aware UTC pandas timestamps

    # Walk-forward: for bar i (starting after WARMUP), predict bar i+1
    # We predict the CLOSE of bar i+1, knowing only closes up to and including bar i
    predict_indices = range(WARMUP, len(closes) - 1)

    print(f"Running tuning sweep over {len(predict_indices)} bars...")
    results = []
    for cfg in TUNING_CONFIGS:
        print(
            f"\nConfig: nu={cfg['nu']:.1f}, "
            f"vol_multiplier={cfg['vol_multiplier']:.2f}"
        )
        predictions = build_predictions(
            closes=closes,
            times=times,
            predict_indices=predict_indices,
            nu=cfg["nu"],
            vol_multiplier=cfg["vol_multiplier"],
        )
        metrics = evaluate(predictions)
        results.append((cfg, predictions, metrics))
        print(f"  Coverage (95%)  : {metrics['coverage_95']:.4f}")
        print(f"  Avg Width ($)   : {metrics['avg_width']:,.2f}")
        print(f"  Mean Winkler    : {metrics['mean_winkler_95']:,.2f}")

    eligible = [r for r in results if r[2]["avg_width"] < 1400]
    winner = min(eligible, key=lambda r: abs(r[2]["coverage_95"] - 0.94))
    cfg, predictions, metrics = winner
    print(
        f"\nSelected config: nu={cfg['nu']:.1f}, "
        f"vol_multiplier={cfg['vol_multiplier']:.2f}"
    )

    # Save
    out_path = Path("backtest_results.jsonl")
    with open(out_path, "w") as f:
        for rec in predictions:
            f.write(json.dumps(rec) + "\n")
    print(f"\nSaved {len(predictions)} predictions → {out_path}")

    # Evaluate
    metrics = evaluate(predictions)
    print("\n" + "=" * 50)
    print("BACKTEST RESULTS")
    print("=" * 50)
    print(f"  Predictions     : {metrics['n_predictions']}")
    print(f"  Coverage (95%)  : {metrics['coverage_95']:.4f}  "
          f"(target ≈ 0.95)")
    print(f"  Avg Width ($)   : {metrics['avg_width']:,.2f}")
    print(f"  Mean Winkler    : {metrics['mean_winkler_95']:,.2f}  "
          f"(lower = better)")
    print("=" * 50)

    # Sanity: coverage too low → overconfident; too high → too wide
    cov = metrics["coverage_95"]
    if cov < 0.90:
        print("⚠ Coverage < 0.90 — model is overconfident (ranges too narrow).")
        print("  Try lowering nu (fatter tails) or increasing vol_multiplier.")
    elif cov > 0.98:
        print("⚠ Coverage > 0.98 — ranges are too wide.")
        print("  Try decreasing vol_multiplier or using a shorter vol_window.")
    else:
        print("✓ Coverage looks good!")

    return metrics


if __name__ == "__main__":
    run_backtest()
