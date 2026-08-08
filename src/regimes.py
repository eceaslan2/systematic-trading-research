"""Market regime labels for conditional performance."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_vol(returns: pd.Series, window: int = 60, ann: int = 252) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(ann)


def vol_regime(returns: pd.Series, window: int = 60, quantile: float = 0.5) -> pd.Series:
    """High vs low vol relative to the expanding/rolling median of realized vol."""
    vol = rolling_vol(returns, window=window)
    # rolling median of vol so the split adapts slowly
    thr = vol.rolling(252 * 2, min_periods=window).median()
    label = pd.Series(index=returns.index, dtype="object")
    label[vol >= thr] = "high_vol"
    label[vol < thr] = "low_vol"
    return label


def trend_regime(prices: pd.Series, ma_window: int = 200, band: float = 0.02) -> pd.Series:
    """
    Trending if |price/MA - 1| > band, else sideways.
    Crude but readable — not claiming this is the true latent state.
    """
    ma = prices.rolling(ma_window).mean()
    dist = prices / ma - 1.0
    label = pd.Series(index=prices.index, dtype="object")
    label[dist.abs() > band] = "trending"
    label[dist.abs() <= band] = "sideways"
    return label


def performance_by_regime(returns: pd.Series, regimes: pd.Series) -> pd.DataFrame:
    from src.metrics import sharpe_ratio, annualized_return, annualized_vol, max_drawdown

    rows = []
    for name, idx in regimes.groupby(regimes).groups.items():
        r = returns.loc[idx].dropna()
        if len(r) < 20:
            continue
        rows.append(
            {
                "regime": name,
                "n_days": len(r),
                "return": annualized_return(r),
                "vol": annualized_vol(r),
                "sharpe": sharpe_ratio(r),
                "max_dd": max_drawdown(r),
            }
        )
    return pd.DataFrame(rows).set_index("regime")
