# Systematic Multi-Asset Trading Research

**Research recorded since:** August 2026 · **Public repository created:** 8 August 2026 · **Status:** Research portfolio

Can trend and momentum signals generate robust risk-adjusted returns across
different assets and market regimes after transaction costs?

Emphasis on **robust** — not on a flashy headline return. Hypothesis first,
proper backtest hygiene, risk metrics, and honest reporting when things fail.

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

Pre-registered signals (no indicator fishing):

- Trend: `1(P > MA_200)`
- Momentum: 60-day return, signed
- EMA crossover: 50 / 200

### Backtesting safeguards

- No look-ahead bias
- Signals lagged before execution (`position = signal.shift(1)`)
- Transaction costs included (0 / 5 / 10 bps)
- Vol targeting with leverage cap
- Train / test periods separated (2010–2020 vs 2021–2026)
- Parameter sensitivity + regime splits + block bootstrap

## Asset universe (v1)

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

Sample after cleaning: **2010-01 → 2026-08** (daily).

## Key results

Full sample, vol-targeted, **5 bps** costs:

| Strategy | Return | Vol | Sharpe | Max DD | Turnover |
|----------|--------|-----|--------|--------|----------|
| Buy & Hold | 6.0% | 10.5% | **0.57** | -25% | 0 |
| Trend | 2.1% | 8.9% | 0.23 | -37% | 25 |
| Momentum | 0.6% | 6.2% | 0.10 | -16% | 28 |
| EMA | 1.4% | 5.7% | 0.24 | -14% | 5 |
| Combined | 2.9% | 8.6% | 0.34 | -36% | 20 |

![Equity curves](results/equity_curve.png)

### Cost sensitivity (Combined)

| Costs | Sharpe |
|-------|--------|
| 0 bps | 0.46 |
| 5 bps | 0.34 |
| 10 bps | 0.22 |

Profitability decays quickly once frictions are realistic.

### Out-of-sample

| | In-sample (≤2020) Sharpe | Out-of-sample (2021–) Sharpe |
|--|--------------------------|------------------------------|
| Combined | 0.61 | **0.10** |
| Buy & Hold | 0.35 | **1.09** |

Performance deteriorated materially out-of-sample. Part of the apparent
historical edge looks period-specific / fragile — especially vs a boring
equal-weight buy & hold through 2021–2026.

### Regimes (Combined @ 5 bps)

| Regime | Sharpe |
|--------|--------|
| Low vol | 0.67 |
| High vol | 0.18 |
| Trending | 0.45 |
| Sideways | **-1.00** |

Fits the hypothesis: usefulness depends on regime. Sideways markets hurt.

### Robustness extras

- EMA fast/slow heatmap: nearby params don't show a magical isolated peak at one cell — see `results/parameter_sensitivity.png`
- Bootstrap Sharpe 5–95% band ≈ **[-0.06, 0.80]** (observed ~0.34). Edge could reasonably be noise.
- ML gate (walk-forward logistic on SPY trend): classifier AUC ~0.64, but gating **did not** beat plain trend (Sharpe 0.89 → 0.67)

![Drawdown](results/drawdown.png)

![Parameter sensitivity](results/parameter_sensitivity.png)

![Bootstrap](results/bootstrap_distributions.png)

## What didn't work

Favorite section.

> Short-horizon / signed momentum looked busy in-sample but was the weakest
> full-sample Sharpe after costs, with the highest turnover.

> Combined multi-asset trend overlay underperformed equal-weight buy & hold
> on the full sample and basically collapsed out-of-sample (Sharpe 0.61 → 0.10)
> while buy & hold strengthened.

> Logistic/RF regime gating on SPY trend reduced drawdown a bit but also
> reduced Sharpe — not a free lunch.

> Trying to be "always in the market with a clever signal" was worse than
> accepting that simple diversification already does a lot of the job.

## Repo layout

```
systematic-trading-research/
├── README.md
├── requirements.txt
├── scripts/run_pipeline.py   # regenerates results/
├── data/                     # raw OHLCV cached locally (gitignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_signal_research.ipynb
│   ├── 03_backtesting.ipynb
│   ├── 04_regime_analysis.ipynb
│   └── 05_robustness.ipynb
├── src/
│   ├── data.py
│   ├── signals.py
│   ├── portfolio.py
│   ├── backtest.py
│   ├── metrics.py
│   ├── regimes.py
│   ├── robustness.py
│   └── ml_regimes.py
├── tests/
└── results/                  # tables + figures
```

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python scripts/run_pipeline.py
pytest -q
jupyter notebook notebooks/01_data_exploration.ipynb
```

## Disclaimer

Research / educational project only. Not investment advice. Past simulated
performance is not indicative of future results.
