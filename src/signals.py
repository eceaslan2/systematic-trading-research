"""
Pre-registered signals.

Hypothesis (written before looking at backtest results):
Markets exhibit persistent trends over some horizons, but the usefulness of
trend signals may depend on volatility and market regime.

We stick to a small set of standard constructions — no fishing across
twenty indicators and keeping the winners.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def trend_ma(prices: pd.Series | pd.DataFrame, window: int = 200) -> pd.DataFrame | pd.Series:
    """Signal_t = 1(P_t > MA_window)."""
    ma = prices.rolling(window).mean()
    signal = (prices > ma).astype(float)
    return signal


def momentum(prices: pd.Series | pd.DataFrame, lookback: int = 60) -> pd.DataFrame | pd.Series:
    """Momentum_t = P_t / P_{t-lookback} - 1."""
    return prices / prices.shift(lookback) - 1.0


def momentum_signal(
    prices: pd.Series | pd.DataFrame,
    lookback: int = 60,
    long_only: bool = False,
) -> pd.DataFrame | pd.Series:
    """Signed momentum: +1 if positive, -1 if negative (optional long-only)."""
    mom = momentum(prices, lookback=lookback)
    if long_only:
        return (mom > 0).astype(float)
    return np.sign(mom).replace(0.0, np.nan).fillna(0.0)


def ema_crossover(
    prices: pd.Series | pd.DataFrame,
    fast: int = 50,
    slow: int = 200,
) -> pd.DataFrame | pd.Series:
    """
    Signal_t =  1 if EMA_fast > EMA_slow
              -1 if EMA_fast < EMA_slow
    """
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    signal = np.sign(ema_fast - ema_slow)
    return signal.replace(0.0, np.nan).fillna(0.0)


def combine_signals(*signals: pd.DataFrame, weights: list[float] | None = None) -> pd.DataFrame:
    """Equal-weight average of aligned signal panels (extend later)."""
    if not signals:
        raise ValueError("Need at least one signal")
    aligned = [s.astype(float) for s in signals]
    if weights is None:
        weights = [1.0 / len(aligned)] * len(aligned)
    out = sum(w * s for w, s in zip(weights, aligned))
    return out
