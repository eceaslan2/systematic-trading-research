"""Performance and risk metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ann_factor(freq: int = 252) -> int:
    return freq


def annualized_return(returns: pd.Series, freq: int = 252) -> float:
    r = returns.dropna()
    if r.empty:
        return np.nan
    total = (1.0 + r).prod()
    years = len(r) / freq
    if years <= 0:
        return np.nan
    return float(total ** (1.0 / years) - 1.0)


def annualized_vol(returns: pd.Series, freq: int = 252) -> float:
    r = returns.dropna()
    if r.empty:
        return np.nan
    return float(r.std() * np.sqrt(freq))


def sharpe_ratio(returns: pd.Series, freq: int = 252, rf: float = 0.0) -> float:
    vol = annualized_vol(returns, freq=freq)
    if vol == 0 or np.isnan(vol):
        return np.nan
    excess = annualized_return(returns, freq=freq) - rf
    return float(excess / vol)


def sortino_ratio(returns: pd.Series, freq: int = 252, rf: float = 0.0) -> float:
    r = returns.dropna()
    downside = r[r < 0]
    if downside.empty:
        return np.nan
    dd_vol = float(downside.std() * np.sqrt(freq))
    if dd_vol == 0:
        return np.nan
    return float((annualized_return(r, freq=freq) - rf) / dd_vol)


def max_drawdown(returns: pd.Series) -> float:
    r = returns.dropna()
    equity = (1.0 + r).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min()) if len(dd) else np.nan


def calmar_ratio(returns: pd.Series, freq: int = 252) -> float:
    mdd = abs(max_drawdown(returns))
    if mdd == 0 or np.isnan(mdd):
        return np.nan
    return float(annualized_return(returns, freq=freq) / mdd)


def hit_rate(returns: pd.Series) -> float:
    r = returns.dropna()
    if r.empty:
        return np.nan
    return float((r > 0).mean())


def turnover_mean(turnover: pd.Series, freq: int = 252) -> float:
    """Average annualized turnover (one-way)."""
    t = turnover.dropna()
    if t.empty:
        return np.nan
    return float(t.mean() * freq)


def summarize(
    returns: pd.Series,
    turnover: pd.Series | None = None,
    freq: int = 252,
    name: str = "strategy",
) -> pd.Series:
    out = {
        "return": annualized_return(returns, freq=freq),
        "vol": annualized_vol(returns, freq=freq),
        "sharpe": sharpe_ratio(returns, freq=freq),
        "sortino": sortino_ratio(returns, freq=freq),
        "max_dd": max_drawdown(returns),
        "calmar": calmar_ratio(returns, freq=freq),
        "hit_rate": hit_rate(returns),
    }
    if turnover is not None:
        out["turnover"] = turnover_mean(turnover, freq=freq)
    return pd.Series(out, name=name)


def compare_strategies(results: dict[str, pd.Series], turnovers: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    rows = []
    for name, rets in results.items():
        tov = None if turnovers is None else turnovers.get(name)
        rows.append(summarize(rets, turnover=tov, name=name))
    return pd.DataFrame(rows)
