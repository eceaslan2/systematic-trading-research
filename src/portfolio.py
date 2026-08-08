"""Position sizing helpers (volatility targeting, leverage caps)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def realized_volatility(returns: pd.Series | pd.DataFrame, window: int = 60, ann_factor: int = 252) -> pd.DataFrame | pd.Series:
    return returns.rolling(window).std() * np.sqrt(ann_factor)


def vol_target_weights(
    returns: pd.DataFrame,
    target_vol: float = 0.10,
    vol_window: int = 60,
    max_leverage: float = 2.0,
) -> pd.DataFrame:
    """
    PositionSize_t = min(TargetVol / RealizedVol_t, max_leverage)
    Applied per asset; cross-sectional scaling happens in the backtest.
    """
    vol = realized_volatility(returns, window=vol_window)
    raw = target_vol / vol.replace(0.0, np.nan)
    sized = raw.clip(upper=max_leverage).fillna(0.0)
    return sized


def equal_weight_signal(signal: pd.DataFrame) -> pd.DataFrame:
    """Map raw signals to equal-risk-ish portfolio weights (long/flat/short)."""
    active = signal.replace(0.0, np.nan)
    n = active.notna().sum(axis=1).replace(0, np.nan)
    weights = active.div(n, axis=0).fillna(0.0)
    return weights
