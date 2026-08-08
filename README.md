# Systematic Multi-Asset Trading Research

Can trend and momentum signals generate robust risk-adjusted returns across
different assets and market regimes after transaction costs?

The emphasis is on **robust** — not on posting a spectacular headline return.
This repo is a research notebook + a small from-scratch backtesting engine.
The goal is to write a hypothesis first, measure risk properly, and be honest
when something fails out-of-sample.

## Research question

> Can simple trend and momentum signals generate robust risk-adjusted returns
> across asset classes after accounting for transaction costs and changing
> market regimes?

Working hypothesis (written before looking at backtest results):

> Markets exhibit persistent trends over some horizons, but the usefulness of
> trend signals may depend on volatility and market regime.

## Methodology

```
Data → Signal → Position sizing → Execution → Costs → Portfolio → Evaluation
```

Signals are pre-registered (trend / momentum / EMA crossover). We do **not**
try twenty indicators and keep the three that worked — that is data snooping.

### Backtesting safeguards

- No look-ahead bias
- Signals lagged before execution (`position = signal.shift(1)`)
- Transaction costs included (0 / 5 / 10 bps scenarios)
- Train / test periods separated (in-sample vs out-of-sample)
- Parameter sensitivity and regime splits before claiming robustness

## Asset universe (v1)

Liquid ETF proxies, daily OHLCV, history from ~2010:

| Ticker | Role |
|--------|------|
| SPY | US large-cap equities |
| EFA | Developed ex-US equities |
| IEF | Intermediate Treasuries |
| GLD | Gold |
| USO | Crude oil |
| FXE | EUR/USD |
| HYG | High-yield credit |
| VNQ | US REITs |

## Repo layout

```
systematic-trading-research/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/            # downloaded OHLCV (gitignored)
│   └── processed/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_signal_research.ipynb      (next)
│   ├── 03_backtesting.ipynb
│   ├── 04_regime_analysis.ipynb
│   └── 05_robustness.ipynb
├── src/
│   ├── data.py
│   ├── signals.py
│   ├── portfolio.py
│   ├── backtest.py
│   └── metrics.py
├── tests/
└── results/
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Download / refresh the universe (also happens automatically from the notebook):

```bash
python -c "from src.data import download_universe; download_universe()"
```

Run the first notebook:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

Tests:

```bash
pytest -q
```

## Status

| Step | Status |
|------|--------|
| Asset universe + data exploration | done (`01_data_exploration.ipynb`) |
| Signal research | planned |
| Backtest engine + costs | code in `src/`, notebook pending |
| Vol targeting / risk metrics | scaffolded in `src/` |
| Out-of-sample / sensitivity / regimes | planned |
| Bootstrap + small ML regime extension | later |

## Key results

*(fill after running notebooks — include equity curve, cost sensitivity, and OOS)*

## What didn't work

*(favorite section — document failed ideas instead of hiding them)*

Example of the tone we want later:

> Short-horizon momentum looked fine in-sample but deteriorated substantially
> after transaction costs.

## Disclaimer

Research / educational project only. Not investment advice. Past simulated
performance is not indicative of future results.
