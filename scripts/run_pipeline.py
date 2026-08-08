"""
Run the full research stack end-to-end and write figures/tables under results/.

Usage (from repo root, venv active):
    python scripts/run_pipeline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest import buy_and_hold, run_backtest
from src.data import clean_prices, compute_returns, load_prices, download_universe
from src.metrics import compare_strategies, max_drawdown, sharpe_ratio, summarize
from src.ml_regimes import label_good_trend_days, make_features, walk_forward_classify
from src.portfolio import vol_target_weights
from src.regimes import performance_by_regime, trend_regime, vol_regime
from src.robustness import (
    bootstrap_metric_dist,
    ema_sensitivity_grid,
    pivot_sharpe,
    time_split,
)
from src.signals import combine_signals, ema_crossover, momentum_signal, trend_ma

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def equity_curve(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def save_summary_table(df: pd.DataFrame, name: str) -> None:
    path = RESULTS / f"{name}.csv"
    df.to_csv(path)
    print(f"wrote {path}")


def main() -> dict:
    print("loading prices...")
    download_universe()
    prices = clean_prices(load_prices())
    rets = compute_returns(prices).dropna(how="all")
    # align
    prices = prices.loc[rets.index]

    # --- signals (pre-registered) ---
    trend = trend_ma(prices, 200)  # long/flat
    mom = momentum_signal(prices, 60, long_only=False)
    ema = ema_crossover(prices, 50, 200)
    # map trend 0/1 into same scale-ish for combine: stay 0/1
    combined = combine_signals(trend, (mom + 1) / 2, (ema + 1) / 2)

    sizing = vol_target_weights(rets, target_vol=0.10, max_leverage=2.0)

    strategies = {
        "Buy & Hold": None,
        "Trend": trend,
        "Momentum": mom,
        "EMA": ema,
        "Combined": combined,
    }

    # full sample @ 5 bps with vol targeting
    full_rets = {}
    full_tov = {}
    for name, sig in strategies.items():
        if name == "Buy & Hold":
            r = buy_and_hold(rets)
            full_rets[name] = r
            full_tov[name] = pd.Series(0.0, index=r.index)
        else:
            bt = run_backtest(rets, sig, position_size=sizing, cost_bps=5.0)
            full_rets[name] = bt.returns
            full_tov[name] = bt.turnover

    table = compare_strategies(full_rets, full_tov)
    save_summary_table(table, "summary_full_5bps")
    print("\nFull sample @ 5bps + vol target")
    print(table.round(3).to_string())

    # cost sensitivity on Combined
    cost_rows = []
    for bps in [0, 5, 10]:
        bt = run_backtest(rets, combined, position_size=sizing, cost_bps=bps)
        s = summarize(bt.returns, turnover=bt.turnover, name=f"{bps}bps")
        cost_rows.append(s)
    cost_df = pd.DataFrame(cost_rows)
    save_summary_table(cost_df, "cost_sensitivity_combined")
    print("\nCost sensitivity (Combined)")
    print(cost_df.round(3).to_string())

    # equity + drawdown plots
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, r in full_rets.items():
        equity_curve(r).plot(ax=ax, label=name, lw=1.2)
    ax.set_title("Equity curves (vol-targeted, 5 bps)")
    ax.set_ylabel("growth of $1")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "equity_curve.png", dpi=140)
    plt.close(fig)

    dd = equity_curve(full_rets["Combined"])
    dd = dd / dd.cummax() - 1.0
    fig, ax = plt.subplots(figsize=(10, 3.5))
    dd.plot(ax=ax, color="#8B3A3A", lw=1.0)
    ax.set_title("Combined strategy drawdown")
    ax.set_ylabel("drawdown")
    fig.tight_layout()
    fig.savefig(RESULTS / "drawdown.png", dpi=140)
    plt.close(fig)

    # --- regimes (use SPY as market proxy for labels) ---
    spy_rets = rets["SPY"]
    vreg = vol_regime(spy_rets)
    treg = trend_regime(prices["SPY"])
    strat = full_rets["Combined"]
    vol_perf = performance_by_regime(strat, vreg)
    trend_perf = performance_by_regime(strat, treg)
    regime_tbl = pd.concat([vol_perf, trend_perf])
    save_summary_table(regime_tbl, "regime_performance")
    print("\nRegime performance (Combined)")
    print(regime_tbl.round(3).to_string())

    # --- OOS split ---
    train_mask, test_mask = time_split(rets.index, "2020-12-31")
    oos_rows = []
    for label, mask in [("in_sample", train_mask), ("out_of_sample", test_mask)]:
        r_sub = rets.loc[mask]
        p_sub = prices.loc[mask]
        sig = combine_signals(
            trend_ma(p_sub, 200),
            (momentum_signal(p_sub, 60) + 1) / 2,
            (ema_crossover(p_sub, 50, 200) + 1) / 2,
        )
        size = vol_target_weights(r_sub)
        bt = run_backtest(r_sub, sig, position_size=size, cost_bps=5.0)
        bh = buy_and_hold(r_sub)
        oos_rows.append(summarize(bt.returns, bt.turnover, name=f"Combined_{label}"))
        oos_rows.append(summarize(bh, name=f"BuyHold_{label}"))
    oos_df = pd.DataFrame(oos_rows)
    save_summary_table(oos_df, "oos_split")
    print("\nIn-sample vs out-of-sample")
    print(oos_df.round(3).to_string())

    # --- EMA sensitivity ---
    print("\nEMA sensitivity grid (this takes a bit)...")
    grid = ema_sensitivity_grid(prices, rets, position_size=sizing, cost_bps=5.0)
    save_summary_table(grid, "ema_sensitivity_grid")
    heat = pivot_sharpe(grid)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("EMA crossover Sharpe (fast × slow), 5 bps")
    fig.tight_layout()
    fig.savefig(RESULTS / "parameter_sensitivity.png", dpi=140)
    plt.close(fig)

    # --- bootstrap ---
    print("bootstrap...")
    sharpe_boot = bootstrap_metric_dist(full_rets["Combined"], sharpe_ratio, n_paths=1000)
    mdd_boot = bootstrap_metric_dist(full_rets["Combined"], max_drawdown, n_paths=1000, seed=7)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].hist(sharpe_boot, bins=40, color="#4c6a86", alpha=0.85)
    axes[0].axvline(sharpe_ratio(full_rets["Combined"]), color="black", lw=1.2)
    axes[0].set_title("Bootstrap Sharpe")
    axes[1].hist(mdd_boot, bins=40, color="#8B3A3A", alpha=0.85)
    axes[1].axvline(max_drawdown(full_rets["Combined"]), color="black", lw=1.2)
    axes[1].set_title("Bootstrap max DD")
    fig.tight_layout()
    fig.savefig(RESULTS / "bootstrap_distributions.png", dpi=140)
    plt.close(fig)

    boot_stats = {
        "obs_sharpe": float(sharpe_ratio(full_rets["Combined"])),
        "boot_sharpe_mean": float(np.nanmean(sharpe_boot)),
        "boot_sharpe_p05": float(np.nanpercentile(sharpe_boot, 5)),
        "boot_sharpe_p95": float(np.nanpercentile(sharpe_boot, 95)),
        "obs_max_dd": float(max_drawdown(full_rets["Combined"])),
        "boot_mdd_mean": float(np.nanmean(mdd_boot)),
    }

    # --- ML extension on SPY ---
    print("ML walk-forward (SPY)...")
    # volume from raw if available
    spy_raw = pd.read_csv(ROOT / "data" / "raw" / "SPY.csv", parse_dates=["Date"], index_col="Date")
    vol = spy_raw["Volume"].reindex(prices.index)
    feats = make_features(prices["SPY"], volume=vol)
    labels = label_good_trend_days(prices["SPY"])
    logit = walk_forward_classify(feats, labels, model="logit")
    rf = walk_forward_classify(feats, labels, model="rf")

    # overlay: trade trend only when P(good)>0.5
    base_sig = trend_ma(prices[["SPY"]], 200)
    proba = logit["proba"].reindex(prices.index)
    gated = base_sig.mul((proba.fillna(0) >= 0.5).astype(float), axis=0)
    # single asset backtest panel
    spy_panel = rets[["SPY"]]
    size_spy = vol_target_weights(spy_panel)
    bt_base = run_backtest(spy_panel, base_sig, position_size=size_spy, cost_bps=5.0)
    bt_gate = run_backtest(spy_panel, gated.fillna(0.0), position_size=size_spy, cost_bps=5.0)
    ml_tbl = pd.DataFrame(
        [
            summarize(bt_base.returns, bt_base.turnover, name="trend_only"),
            summarize(bt_gate.returns, bt_gate.turnover, name="trend_logit_gate"),
        ]
    )
    save_summary_table(ml_tbl, "ml_overlay")
    ml_meta = {
        "logit_acc": logit["accuracy"],
        "logit_auc": logit["auc"],
        "rf_acc": rf["accuracy"],
        "rf_auc": rf["auc"],
    }
    print("ML meta", ml_meta)
    print(ml_tbl.round(3).to_string())

    # pack key findings for README
    findings = {
        "sample_start": str(prices.index.min().date()),
        "sample_end": str(prices.index.max().date()),
        "summary_full": table.round(4).to_dict(orient="index"),
        "cost_sensitivity": cost_df.round(4).to_dict(orient="index"),
        "oos": oos_df.round(4).to_dict(orient="index"),
        "regimes": regime_tbl.round(4).to_dict(orient="index"),
        "bootstrap": boot_stats,
        "ml": {**ml_meta, "overlay": ml_tbl.round(4).to_dict(orient="index")},
        "ema_50_200_sharpe": float(
            grid[(grid.fast == 50) & (grid.slow == 200)]["sharpe"].values[0]
        )
        if len(grid[(grid.fast == 50) & (grid.slow == 200)])
        else None,
    }
    with open(RESULTS / "findings.json", "w", encoding="utf-8") as f:
        json.dump(findings, f, indent=2, default=float)
    print(f"\nall done -> {RESULTS}")
    return findings


if __name__ == "__main__":
    main()
