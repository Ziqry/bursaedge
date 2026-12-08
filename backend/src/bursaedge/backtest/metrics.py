"""Performance metrics. Everything is net of Bursa costs unless named gross."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from bursaedge.backtest.engine import BacktestResult

TRADING_DAYS = 245  # approx. Bursa trading days per year


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough fall, as a fraction of the peak (0.1 = 10%)."""
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    return float(((peak - equity) / peak).max())


def summarize(res: BacktestResult) -> dict[str, Any]:
    t = res.trades
    cap = res.config.capital
    net = np.array([x.net_pnl for x in t]) if t else np.array([])
    gross = sum(x.gross_pnl for x in t)
    fees = sum(x.fees for x in t)
    wins, losses = net[net > 0], net[net <= 0]
    eq = pd.concat([pd.Series([cap]), res.equity.reset_index(drop=True)], ignore_index=True)
    daily = eq.pct_change().dropna()
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    down = daily[daily < 0]
    dsd = float(np.sqrt((down**2).mean())) if len(down) else 0.0
    # time with at least one position open, in 5-minute slots, excluding the lunch break;
    # overlapping positions count once, so this can never exceed 1.0
    slots: set[pd.Timestamp] = set()
    for x in t:
        rng = pd.date_range(x.entry_ts, x.exit_ts, freq="5min", inclusive="left")
        hhmm = rng.hour * 100 + rng.minute
        slots.update(rng[(hhmm < 1230) | (hhmm >= 1430)])
    exposure_min = 5 * len(slots)
    session_min = 5.75 * 60 * max(len(res.equity), 1)  # 09:00-12:30 + 14:30-16:45
    turnover = sum(x.shares * (x.entry_px + x.exit_px) for x in t)
    return {
        "strategy": res.strategy,
        "capital": cap,
        "trades": len(t),
        "net_pnl": float(net.sum()) if t else 0.0,
        "gross_pnl": float(gross),
        "costs": float(fees),
        "cost_pct_of_gross": (float(fees) / abs(gross)) if gross else (math.inf if fees else 0.0),
        "return_pct": float(net.sum()) / cap if t else 0.0,
        "max_drawdown": max_drawdown(eq),
        "win_rate": float(len(wins) / len(t)) if t else 0.0,
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum())
        if len(losses) and losses.sum() < 0
        else (math.inf if len(wins) else 0.0),
        "expectancy": float(net.mean()) if t else 0.0,
        "sharpe": float(daily.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else 0.0,
        "sortino": float(daily.mean() / dsd * math.sqrt(TRADING_DAYS)) if dsd > 0 else 0.0,
        "exposure_time": min(exposure_min / session_min, 1.0) if t else 0.0,
        "turnover_rm": float(turnover),
        "days": len(res.equity),
        "rejected": dict(res.rejected),
    }
