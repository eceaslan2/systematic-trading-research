"""
Market data download and cleaning.

Universe is deliberately small and liquid: equity, rates, commodities, FX.
We use ETF proxies so we get clean daily OHLCV with long histories.
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Project roots
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# First-pass universe: different asset classes, daily liquidity
UNIVERSE = {
    "SPY": "US large-cap equities",
    "EFA": "Developed markets ex-US equities",
    "IEF": "US intermediate Treasuries",
    "GLD": "Gold",
    "USO": "WTI crude oil",
    "FXE": "Euro vs USD",
    "HYG": "US high-yield credit",
    "VNQ": "US REITs",
}

DEFAULT_START = "2010-01-01"
DEFAULT_END = None  # through latest available

# Some Windows / corporate SSL setups break yfinance's curl backend.
_SSL_CTX = ssl._create_unverified_context()


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _to_unix(date_str: str | None, default: int) -> int:
    if date_str is None:
        return default
    return int(pd.Timestamp(date_str).timestamp())


def _yahoo_chart(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    """Direct Yahoo chart API download (OHLCV)."""
    period1 = _to_unix(start, 1262304000)
    period2 = _to_unix(end, int(time.time()))
    params = urllib.parse.urlencode(
        {
            "period1": period1,
            "period2": period2,
            "interval": "1d",
            "events": "history",
            "includeAdjustedClose": "true",
        }
    )
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}?{params}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, context=_SSL_CTX, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = payload.get("chart", {}).get("result")
    if not result:
        raise RuntimeError(f"No chart data for {ticker}: {payload.get('chart', {}).get('error')}")

    block = result[0]
    ts = block.get("timestamp") or []
    quote = (block.get("indicators", {}).get("quote") or [{}])[0]
    adj = (block.get("indicators", {}).get("adjclose") or [{}])[0]

    if not ts:
        raise RuntimeError(f"Empty timestamp series for {ticker}")

    df = pd.DataFrame(
        {
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Adj Close": adj.get("adjclose", quote.get("close")),
            "Volume": quote.get("volume"),
        },
        index=pd.to_datetime(ts, unit="s").tz_localize("UTC").tz_convert(None).normalize(),
    )
    df.index.name = "Date"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["Close"], how="any")
    return df


def download_universe(
    tickers: Iterable[str] | None = None,
    start: str = DEFAULT_START,
    end: str | None = DEFAULT_END,
    force: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Download OHLCV for each ticker and cache to data/raw/{ticker}.csv.
    Returns a dict of DataFrames keyed by ticker.
    """
    ensure_dirs()
    tickers = list(tickers) if tickers is not None else list(UNIVERSE.keys())
    out: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        path = RAW_DIR / f"{ticker}.csv"
        if path.exists() and not force:
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            out[ticker] = df
            continue

        df = _yahoo_chart(ticker, start=start, end=end)
        if df.empty:
            raise RuntimeError(f"No data returned for {ticker}")

        df.to_csv(path)
        out[ticker] = df
        time.sleep(0.35)  # be polite to Yahoo

    return out


def load_prices(
    tickers: Iterable[str] | None = None,
    field: str = "Adj Close",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """
    Load a wide price panel (one column per ticker).
    Prefers Adj Close so splits/dividends don't distort returns.
    """
    data = download_universe(tickers=tickers)
    series = {}
    for ticker, df in data.items():
        col = field if field in df.columns else "Close"
        series[ticker] = df[col]
    prices = pd.DataFrame(series).sort_index()
    if start is not None:
        prices = prices.loc[prices.index >= pd.Timestamp(start)]
    if end is not None:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]
    return prices


def clean_prices(prices: pd.DataFrame, max_missing_frac: float = 0.05) -> pd.DataFrame:
    """
    Light cleaning for research use:
    - drop columns with too many gaps
    - forward-fill short gaps (e.g. holiday quirks), then drop remaining NaNs
    """
    missing_frac = prices.isna().mean()
    keep = missing_frac[missing_frac <= max_missing_frac].index.tolist()
    dropped = [c for c in prices.columns if c not in keep]
    if dropped:
        print(f"Dropping high-missing columns: {dropped}")

    cleaned = prices[keep].copy()
    cleaned = cleaned.ffill(limit=5)
    cleaned = cleaned.dropna(how="any")
    return cleaned


def compute_returns(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    if method == "log":
        return np.log(prices / prices.shift(1))
    return prices.pct_change()


def save_processed_panel(prices: pd.DataFrame, name: str = "prices.csv") -> Path:
    ensure_dirs()
    path = PROCESSED_DIR / name
    if path.suffix == ".parquet":
        try:
            prices.to_parquet(path)
            return path
        except Exception:
            path = PROCESSED_DIR / (path.stem + ".csv")
    prices.to_csv(path)
    return path


def missing_data_report(prices: pd.DataFrame) -> pd.DataFrame:
    """Summary of gaps per asset — useful for the exploration notebook."""
    rows = []
    for col in prices.columns:
        s = prices[col]
        rows.append(
            {
                "ticker": col,
                "n_obs": int(s.notna().sum()),
                "n_missing": int(s.isna().sum()),
                "missing_pct": float(s.isna().mean() * 100),
                "first_valid": s.first_valid_index(),
                "last_valid": s.last_valid_index(),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")
