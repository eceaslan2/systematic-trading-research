"""Extra tests for look-ahead lag, costs, regimes."""

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.robustness import time_split
from src.signals import ema_crossover, trend_ma


def _panel(n=300, n_assets=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    cols = [f"A{i}" for i in range(n_assets)]
    rets = pd.DataFrame(rng.normal(0.0002, 0.01, size=(n, n_assets)), index=idx, columns=cols)
    prices = (1 + rets).cumprod() * 100
    return prices, rets


def test_positions_are_lagged():
    prices, rets = _panel()
    sig = trend_ma(prices, window=20)
    bt = run_backtest(rets, sig, cost_bps=0.0, lag=1)
    # first day after lag should be zero-ish exposure start
    assert bt.positions.iloc[0].abs().sum() == 0.0


def test_higher_costs_lower_net():
    prices, rets = _panel()
    sig = ema_crossover(prices, fast=10, slow=40)
    cheap = run_backtest(rets, sig, cost_bps=0.0)
    pricey = run_backtest(rets, sig, cost_bps=25.0)
    assert pricey.returns.sum() <= cheap.returns.sum() + 1e-12


def test_time_split_no_overlap():
    idx = pd.date_range("2010-01-01", periods=4000, freq="B")
    train, test = time_split(idx, "2020-12-31")
    assert not (train & test).any()
    assert train.sum() + test.sum() == len(idx)
