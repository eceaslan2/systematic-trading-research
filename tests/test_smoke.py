"""Smoke tests for data helpers and metrics."""

import numpy as np
import pandas as pd

from src.metrics import max_drawdown, sharpe_ratio, summarize
from src.signals import ema_crossover, momentum, trend_ma


def _fake_prices(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.01, size=n)
    px = 100 * np.cumprod(1 + rets)
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    return pd.Series(px, index=idx, name="SPY")


def test_trend_ma_shape():
    px = _fake_prices()
    sig = trend_ma(px, window=50)
    assert len(sig) == len(px)
    assert set(sig.dropna().unique()).issubset({0.0, 1.0})


def test_momentum_positive_on_uptrend():
    idx = pd.date_range("2015-01-01", periods=100, freq="B")
    px = pd.Series(np.linspace(100, 150, 100), index=idx)
    mom = momentum(px, lookback=20)
    assert mom.iloc[-1] > 0


def test_ema_crossover_values():
    px = _fake_prices()
    sig = ema_crossover(px, fast=10, slow=30)
    assert set(np.unique(sig.dropna())).issubset({-1.0, 0.0, 1.0})


def test_max_drawdown_negative():
    r = pd.Series([0.01, -0.05, -0.02, 0.03])
    assert max_drawdown(r) < 0


def test_summarize_keys():
    r = pd.Series(np.random.default_rng(1).normal(0.0004, 0.01, 500))
    s = summarize(r, name="toy")
    for key in ["return", "vol", "sharpe", "max_dd"]:
        assert key in s.index
