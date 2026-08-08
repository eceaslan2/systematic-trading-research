"""
Simple vectorized backtest engine.

Pipeline:
  market data → signals → position sizing → execution → costs → portfolio returns

Look-ahead control: positions are the lagged signal (trade on t using signal from t-1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.Series
    gross_returns: pd.Series
    positions: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series


def run_backtest(
    asset_returns: pd.DataFrame,
    signal: pd.DataFrame,
    position_size: pd.DataFrame | None = None,
    cost_bps: float = 5.0,
    lag: int = 1,
) -> BacktestResult:
    """
    Vectorized multi-asset backtest.

    NetReturn_t = GrossReturn_t - Turnover_t * Cost
    Cost is expressed in bps of notional turned over.
    """
    signal = signal.reindex_like(asset_returns).fillna(0.0)
    if position_size is None:
        position_size = pd.DataFrame(1.0, index=asset_returns.index, columns=asset_returns.columns)

    # Combine directional signal with sizing, then lag for execution
    raw_pos = (signal * position_size).fillna(0.0)
    # Cross-sectional normalize so gross exposure ~ 1 when fully invested
    gross = raw_pos.abs().sum(axis=1).replace(0.0, np.nan)
    positions = raw_pos.div(gross, axis=0).fillna(0.0)
    positions = positions.shift(lag).fillna(0.0)

    gross_ret = (positions * asset_returns.fillna(0.0)).sum(axis=1)
    turnover = positions.diff().abs().sum(axis=1).fillna(0.0)
    cost = turnover * (cost_bps / 10_000.0)
    net = gross_ret - cost

    return BacktestResult(
        returns=net.rename("net"),
        gross_returns=gross_ret.rename("gross"),
        positions=positions,
        turnover=turnover.rename("turnover"),
        costs=cost.rename("costs"),
    )


def buy_and_hold(asset_returns: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """Static benchmark. Default: equal weight across available assets."""
    cols = asset_returns.columns
    if weights is None:
        w = pd.Series(1.0 / len(cols), index=cols)
    else:
        w = pd.Series(weights, dtype=float)
        w = w.reindex(cols).fillna(0.0)
        w = w / w.sum()
    return asset_returns.fillna(0.0).mul(w, axis=1).sum(axis=1).rename("buy_hold")
