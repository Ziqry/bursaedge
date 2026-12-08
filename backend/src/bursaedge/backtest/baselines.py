"""Baselines every report must show: do nothing, buy-and-hold FBM KLCI, random entry (MC)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from bursaedge.backtest.engine import BacktestConfig, Strategy, run_backtest
from bursaedge.backtest.fast import entry_outcomes, sample_random_runs
from bursaedge.backtest.metrics import summarize
from bursaedge.backtest.strategies import DoNothing


def buy_and_hold(index_daily: pd.DataFrame, capital: float) -> dict[str, Any]:
    """Buy-and-hold the index from first open to last close (no costs: an index isn't tradeable;
    this is a benchmark for 'did trading beat just holding the market')."""
    if index_daily.empty:
        return {"strategy": "buy_hold_klci", "return_pct": None, "net_pnl": None}
    d = index_daily.sort_values("ts")
    ret = float(d["close"].iloc[-1] / d["open"].iloc[0] - 1)
    return {"strategy": "buy_hold_klci", "return_pct": ret, "net_pnl": ret * capital}


def random_entry_mc(
    bars: pd.DataFrame,
    cfg: BacktestConfig,
    target_trades: int,
    runs: int = 1000,
    stop_pct: float = 0.01,
    target_pct: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    """Net P&L of ``runs`` random-entry strategies with the same fill, sizing, stop/target,
    flat-by and cost rules, each taking as many trades as the strategy did.

    Uses the precomputed outcomes in ``fast`` (milliseconds per run instead of seconds). Known
    simplification: overlapping random trades are not limited by max positions or cash.
    """
    outcomes = entry_outcomes(bars, cfg, stop_pct, target_pct)
    return sample_random_runs(outcomes, max(target_trades, 1), runs, seed)


def compare(
    bars: pd.DataFrame,
    strategy: Strategy,
    cfg: BacktestConfig,
    index_daily: pd.DataFrame | None = None,
    runs: int = 1000,
    stop_pct: float = 0.01,
    target_pct: float = 0.02,
) -> dict[str, Any]:
    """Strategy vs do-nothing, buy-and-hold KLCI and random entry. p = share of random runs
    that did at least as well (one-sided)."""
    main = summarize(run_backtest(bars, strategy, cfg))
    nothing = summarize(run_backtest(bars, DoNothing(), cfg))
    mc = random_entry_mc(bars, cfg, main["trades"], runs, stop_pct, target_pct)
    pct = float((mc < main["net_pnl"]).mean() * 100)
    p = float(((mc >= main["net_pnl"]).sum() + 1) / (len(mc) + 1))
    return {
        "strategy": main,
        "do_nothing": nothing,
        "buy_hold_klci": buy_and_hold(
            index_daily if index_daily is not None else pd.DataFrame(), cfg.capital
        ),
        "random_entry": {
            "runs": runs,
            "median_net_pnl": float(np.median(mc)),
            "p5": float(np.percentile(mc, 5)),
            "p95": float(np.percentile(mc, 95)),
            "strategy_percentile": pct,
            "p_value": p,
        },
        "verdict": verdict(main, p),
    }


def verdict(main: dict[str, Any], p: float) -> str:
    if main["trades"] == 0:
        return "NO TRADES: nothing passed. Nothing to evaluate."
    if main["net_pnl"] <= 0:
        return "NO EDGE: net P&L after costs is not positive."
    if p >= 0.05:
        return f"NO EDGE: not distinguishable from random entry (p={p:.2f})."
    return f"POSSIBLE EDGE: beats random entry (p={p:.3f}). Needs out-of-sample confirmation."


def capital_sweep(
    bars: pd.DataFrame, strategy_factory: Any, cfg: BacktestConfig, capitals: list[float]
) -> list[dict[str, Any]]:
    """Same strategy at several capital levels, to show how minimum fees change the outcome."""
    rows = []
    for c in capitals:
        s = summarize(run_backtest(bars, strategy_factory(), replace(cfg, capital=c)))
        rows.append(s)
    return rows
