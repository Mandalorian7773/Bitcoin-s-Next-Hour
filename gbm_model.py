"""
GBM (Geometric Brownian Motion) model for BTC/USDT 1-hour price range prediction.

Key concepts implemented:
1. No-peeking: predictions only use data up to bar N-1
2. Volatility clustering: EWMA vol with two-window max (long + short)
3. Fat tails: Student-t distribution for return sampling
4. Zero drift: hourly drift is negligible, set mu = 0
5. Shortest-interval search: tightest 95% band instead of symmetric percentile
"""

import numpy as np
import pandas as pd
import requests
from scipy import stats


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_btc_klines(n_bars: int = 720, interval: str = "1h") -> pd.DataFrame:
    """
    Fetch BTCUSDT klines from Binance public API (no key required).
    Uses the geo-unblocked mirror as primary, falls back to main API.
    """
    endpoints = [
        "https://data-api.binance.vision/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    ]
    params = {"symbol": "BTCUSDT", "interval": interval, "limit": min(n_bars, 1000)}

    last_err = None
    for url in endpoints:
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            raw = resp.json()
            break
        except Exception as e:
            last_err = e
    else:
        raise RuntimeError(f"All Binance endpoints failed. Last error: {last_err}")

    # If we need more than 1000 bars, paginate
    if n_bars > 1000:
        all_raw = list(raw)
        while len(all_raw) < n_bars:
            oldest_ts = all_raw[0][0]  # open_time of oldest bar
            params_page = {
                "symbol": "BTCUSDT",
                "interval": interval,
                "limit": 1000,
                "endTime": oldest_ts - 1,
            }
            try:
                resp = requests.get(endpoints[0], params=params_page, timeout=15)
                resp.raise_for_status()
                page = resp.json()
            except Exception:
                resp = requests.get(endpoints[1], params=params_page, timeout=15)
                resp.raise_for_status()
                page = resp.json()
            if not page:
                break
            all_raw = page + all_raw
        raw = all_raw[-n_bars:]

    cols = [
        "open_time", "open", "high", "low", "close",
        "volume", "close_time", "quote_vol", "num_trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("open_time").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# GBM prediction
# ---------------------------------------------------------------------------

def compute_log_returns(prices: np.ndarray) -> np.ndarray:
    """Compute log returns from a price series."""
    return np.log(prices[1:] / prices[:-1])


def ewma_sigma(arr: np.ndarray) -> float:
    """Exponentially weighted standard deviation (weights decay from exp(-1) to 1)."""
    w = np.exp(np.linspace(-1, 0, len(arr)))
    w /= w.sum()
    m = float(np.sum(w * arr))
    return float(np.sqrt(np.sum(w * (arr - m) ** 2)))


def predict_range_gbm(
    prices: np.ndarray,
    confidence: float = 0.95,
    n_sims: int = 10_000,
    vol_window: int = 20,
    min_vol_window: int = 5,
    vol_multiplier: float = 1.23,
) -> dict:
    """
    Predict the 95% price range for the NEXT bar using GBM with Student-t innovations.

    Parameters
    ----------
    prices      : array of CLOSE prices up to (and including) the current bar
    confidence  : prediction interval width (default 0.95)
    n_sims      : number of Monte Carlo paths
    vol_window  : lookback for volatility estimation (recent bars)
    min_vol_window : minimum bars needed; returns None if not enough data
    vol_multiplier : scale volatility up/down (useful for tuning)

    Returns
    -------
    dict with keys: lower, upper, current_price, sigma, mu
    """
    if len(prices) < min_vol_window + 1:
        return None

    log_rets = compute_log_returns(np.asarray(prices, dtype=float))

    # --- Change 1+2: EWMA volatility with two-window max ---
    recent_long = log_rets[-vol_window:] if len(log_rets) >= vol_window else log_rets
    recent_short = log_rets[-10:] if len(log_rets) >= 10 else log_rets
    sigma = max(ewma_sigma(recent_long), ewma_sigma(recent_short)) * vol_multiplier

    # Protect against zero volatility
    if sigma < 1e-8:
        sigma = 1e-8

    # --- Change 3: Zero drift ---
    mu = 0.0

    # --- Fit nu (Student-t df) from recent residuals ---
    try:
        nu_fitted, _, _ = stats.t.fit(recent_long, floc=0, fscale=1)
        nu = float(np.clip(nu_fitted, 3.0, 15.0))
    except Exception:
        nu = 5.0  # fallback

    current_price = float(prices[-1])

    # --- Monte Carlo simulation with Student-t innovations ---
    # Student-t with nu df: scale by sqrt((nu-2)/nu) so variance matches sigma^2
    # scipy's standard t variance is nu/(nu-2) when nu>2
    scale = sigma * np.sqrt((nu - 2) / nu) if nu > 2 else sigma

    # Sample 1-step log returns
    t_samples = stats.t.rvs(df=nu, loc=mu, scale=scale, size=n_sims)

    # Next prices
    next_prices = current_price * np.exp(t_samples)

    # --- Change 4: Shortest-interval search ---
    sorted_prices = np.sort(next_prices)
    n = len(sorted_prices)
    window = int(np.floor(confidence * n))
    widths = sorted_prices[window:] - sorted_prices[:n - window]
    best = int(np.argmin(widths))
    lower = float(sorted_prices[best])
    upper = float(sorted_prices[best + window])

    return {
        "lower": lower,
        "upper": upper,
        "current_price": current_price,
        "sigma": sigma,
        "mu": mu,
    }


# ---------------------------------------------------------------------------
# Backtest evaluation (matches the Colab's evaluate() signature)
# ---------------------------------------------------------------------------

def evaluate(predictions: list[dict]) -> dict:
    """
    Compute coverage, average width, and mean Winkler score.

    Each prediction dict must have:
        lower, upper, actual   (all floats)
    confidence level assumed 0.95 (alpha = 0.05).

    Winkler score for interval [l, u] at level 1-alpha:
        width                          if l <= actual <= u
        width + (2/alpha)*|actual - l| if actual < l
        width + (2/alpha)*|actual - u| if actual > u
    Lower Winkler = better.
    """
    alpha = 0.05
    widths, covered, winklers = [], [], []

    for p in predictions:
        l, u, a = p["lower"], p["upper"], p["actual"]
        w = u - l
        widths.append(w)
        hit = l <= a <= u
        covered.append(hit)
        if hit:
            winkler = w
        elif a < l:
            winkler = w + (2 / alpha) * (l - a)
        else:
            winkler = w + (2 / alpha) * (a - u)
        winklers.append(winkler)

    return {
        "coverage_95": float(np.mean(covered)),
        "avg_width": float(np.mean(widths)),
        "mean_winkler_95": float(np.mean(winklers)),
        "n_predictions": len(predictions),
    }
