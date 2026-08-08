"""Parameter grids, bootstrap paths, walk-forward helpers."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.metrics import sharpe_ratio, max_drawdown
from src.signals import ema_crossover


def ema_sensitivity_grid(
    prices: pd.DataFrame,
    asset_returns: pd.DataFrame,
    position_size: pd.DataFrame | None = None,
    fast_grid: list[int] | None = None,
    slow_grid: list[int] | None = None,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Sharpe heatmap over EMA fast/slow pairs (slow > fast only)."""
    fast_grid = fast_grid or [20, 40, 60, 80]
    slow_grid = slow_grid or [120, 160, 200, 240]
    rows = []
    for fast in fast_grid:
        for slow in slow_grid:
            if slow <= fast:
                continue
            sig = ema_crossover(prices, fast=fast, slow=slow)
            bt = run_backtest(asset_returns, sig, position_size=position_size, cost_bps=cost_bps)
            rows.append(
                {
                    "fast": fast,
                    "slow": slow,
                    "sharpe": sharpe_ratio(bt.returns),
                    "max_dd": max_drawdown(bt.returns),
                }
            )
    return pd.DataFrame(rows)


def pivot_sharpe(grid: pd.DataFrame) -> pd.DataFrame:
    return grid.pivot(index="fast", columns="slow", values="sharpe")


def bootstrap_paths(
    returns: pd.Series,
    n_paths: int = 1000,
    block: int = 21,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Block bootstrap of the return series → alternative equity paths.
    Block length ~1 month to keep some serial dependence.
    """
    r = returns.dropna().values
    n = len(r)
    if n < block * 2:
        raise ValueError("Not enough returns for block bootstrap")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    paths = np.empty((n_paths, n))
    for i in range(n_paths):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        chunks = [r[s : s + block] for s in starts]
        path = np.concatenate(chunks)[:n]
        paths[i] = path
    return pd.DataFrame(paths)


def bootstrap_metric_dist(
    returns: pd.Series,
    metric_fn: Callable[[pd.Series], float] = sharpe_ratio,
    n_paths: int = 1000,
    block: int = 21,
    seed: int = 42,
) -> np.ndarray:
    paths = bootstrap_paths(returns, n_paths=n_paths, block=block, seed=seed)
    out = np.empty(len(paths))
    for i, row in paths.iterrows():
        out[i] = metric_fn(pd.Series(row.values))
    return out


def time_split(index: pd.DatetimeIndex, train_end: str = "2020-12-31"):
    train = index <= pd.Timestamp(train_end)
    test = index > pd.Timestamp(train_end)
    return train, test
