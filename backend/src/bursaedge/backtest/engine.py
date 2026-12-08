"""Bar-by-bar event-driven backtester (long only).

Timing rules (no lookahead by construction):
- A strategy sees bar t only after it has closed, and only bars of earlier or equal start time.
- Orders it returns are executed at the NEXT bar's open of that symbol (never the bar it saw).
- Stops/targets are checked from the bar after entry. If a bar touches both, the stop is assumed
  to have hit first (conservative).
- Every position is closed by the BursaEdge flat-by time (16:45) at the last bar ending at or
  before it. Nothing is held overnight or into the closing auction.

Fill model (bars have no bid/ask):
- Buy at open + ``spread_ticks`` ticks + slippage; sell at price - the same number of ticks.
  With spread_ticks=1 this assumes the trade crosses a one-tick spread both ways.
- A stop fills at the worse of the stop price and the bar open (gaps through stops hurt).
- Optional partial fills: quantity capped at ``max_volume_pct`` of the entry bar's volume.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Protocol

import pandas as pd

from bursaedge.data.schema import INTERVALS, validate_bars
from bursaedge.market.calendar import KL, flat_by
from bursaedge.market.costs import round_trip_cost, side_cost
from bursaedge.market.ticks import floor_to_lots, round_to_tick, tick_size


@dataclass(frozen=True)
class EntryOrder:
    symbol: str
    stop: float  # absolute price
    target: float  # absolute price
    reason: str = ""


@dataclass
class Position:
    symbol: str
    shares: int
    entry_ts: pd.Timestamp
    entry_px: float
    stop: float
    target: float
    entry_fees: float
    reason: str


@dataclass(frozen=True)
class Trade:
    symbol: str
    shares: int
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    entry_px: float
    exit_px: float
    exit_reason: str  # stop | target | time
    gross_pnl: float
    fees: float
    reason: str
    stop: float = float("nan")
    target: float = float("nan")

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.fees


class Strategy(Protocol):
    name: str

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        """``history`` holds every bar with ts <= current ts (all symbols). Return entries."""
        ...


Sizer = Callable[[float, float, float], int]  # (capital, entry_px, stop) -> shares


@dataclass(frozen=True)
class BacktestConfig:
    capital: float = 8000.0
    risk_pct: float = 0.005
    max_positions: int = 2
    spread_ticks: int = 1
    slippage_ticks: int = 0
    max_volume_pct: float | None = None  # e.g. 0.1 = at most 10% of the entry bar's volume
    brokerage_profile: str | None = None
    one_trade_per_symbol_per_day: bool = True


def risk_size(capital: float, entry: float, stop: float, cfg: BacktestConfig, cash: float) -> int:
    """Shares so that (entry - stop + est. costs per share) * shares <= capital * risk_pct.

    Rounded DOWN to board lots and capped by available cash. Phase 3's risk engine will replace
    this with the full rule set; the formula here is the one from the brief.
    """
    per_share_risk = entry - stop
    if per_share_risk <= 0:
        return 0
    budget = capital * cfg.risk_pct
    shares = floor_to_lots(int(budget / per_share_risk))
    # include round-trip fees in the risk; shrink until it fits
    while shares > 0:
        fees = float(
            round_trip_cost(
                shares, Decimal(str(entry)), Decimal(str(stop)), profile=cfg.brokerage_profile
            ).fees
        )
        if shares * per_share_risk + fees <= budget and shares * entry <= cash:
            break
        shares -= 100
    return max(shares, 0)


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series  # by day, end-of-day equity
    config: BacktestConfig
    strategy: str
    bars_seen: int
    rejected: dict[str, int] = field(default_factory=dict)


def _px(price: float, ticks: int, up: bool) -> float:
    p = Decimal(str(price))
    for _ in range(ticks):
        t = tick_size(p)
        p = p + t if up else p - t
    return float(round_to_tick(p, "up" if up else "down"))


def _fees(shares: int, px: float, profile: str | None) -> float:
    return float(side_cost(Decimal(shares) * Decimal(str(px)), profile=profile).total)


def run_backtest(bars: pd.DataFrame, strategy: Strategy, cfg: BacktestConfig) -> BacktestResult:
    validate_bars(bars)
    if bars.empty:
        return BacktestResult([], pd.Series(dtype=float), cfg, strategy.name, 0)
    interval = bars["interval"].iloc[0]
    step = INTERVALS[interval]
    df = bars.sort_values(["ts", "symbol"]).reset_index(drop=True)
    df["ts"] = df["ts"].dt.tz_convert(KL)
    times = df["ts"].drop_duplicates().tolist()
    by_ts = {t: g for t, g in df.groupby("ts")}

    cash = cfg.capital
    open_pos: dict[str, Position] = {}
    pending: list[EntryOrder] = []
    trades: list[Trade] = []
    traded_today: set[tuple[str, date]] = set()
    rejected: dict[str, int] = {}
    equity: dict[date, float] = {}

    def reject(why: str) -> None:
        rejected[why] = rejected.get(why, 0) + 1

    def close(pos: Position, ts: pd.Timestamp, px: float, why: str) -> None:
        nonlocal cash
        exit_fees = _fees(pos.shares, px, cfg.brokerage_profile)
        cash += pos.shares * px - exit_fees
        trades.append(
            Trade(
                pos.symbol,
                pos.shares,
                pos.entry_ts,
                ts,
                pos.entry_px,
                px,
                why,
                (px - pos.entry_px) * pos.shares,
                pos.entry_fees + exit_fees,
                pos.reason,
                pos.stop,
                pos.target,
            )
        )
        del open_pos[pos.symbol]

    hist_end = 0
    for t in times:
        now_bars = by_ts[t]
        cutoff = flat_by(t.date())
        # 1) execute pending entries at this bar's open
        for o in pending:
            row = now_bars[now_bars["symbol"] == o.symbol]
            if row.empty:
                reject("no_next_bar")
                continue
            r = row.iloc[0]
            if t + step >= cutoff:
                reject("too_late_in_day")
                continue
            if o.symbol in open_pos or len(open_pos) >= cfg.max_positions:
                reject("position_limit")
                continue
            entry = _px(float(r["open"]), cfg.spread_ticks + cfg.slippage_ticks, up=True)
            if o.stop >= entry:
                reject("stop_above_entry")
                continue
            shares = risk_size(cfg.capital, entry, o.stop, cfg, cash)
            if cfg.max_volume_pct is not None:
                shares = min(shares, floor_to_lots(int(float(r["volume"]) * cfg.max_volume_pct)))
            if shares <= 0:
                reject("size_below_one_lot")
                continue
            fees = _fees(shares, entry, cfg.brokerage_profile)
            if shares * entry + fees > cash:
                reject("cash")
                continue
            cash -= shares * entry + fees
            open_pos[o.symbol] = Position(
                o.symbol, shares, t, entry, o.stop, o.target, fees, o.reason
            )
            traded_today.add((o.symbol, t.date()))
        pending = []

        # 2) manage open positions on this bar (skip the entry bar's own stop check? no:
        #    entry happened at this bar's open, so the rest of this bar is live risk)
        for sym in list(open_pos):
            pos = open_pos[sym]
            row = now_bars[now_bars["symbol"] == sym]
            if row.empty:
                continue
            r = row.iloc[0]
            o_, h, lo = float(r["open"]), float(r["high"]), float(r["low"])
            sell_ticks = cfg.spread_ticks + cfg.slippage_ticks
            if lo <= pos.stop:
                base = min(pos.stop, o_) if pos.entry_ts != t else pos.stop
                close(pos, t, _px(base, sell_ticks, up=False), "stop")
            elif h >= pos.target:
                base = max(pos.target, o_) if pos.entry_ts != t else pos.target
                close(pos, t, _px(base, sell_ticks, up=False) if sell_ticks else base, "target")
            elif t + step >= cutoff:
                close(pos, t, _px(float(r["close"]), sell_ticks, up=False), "time")

        # 3) strategy sees history up to and including this (closed) bar
        while hist_end < len(df) and df.at[hist_end, "ts"] <= t:
            hist_end += 1
        history = df.iloc[:hist_end]
        if t + step < cutoff:
            for o in strategy.on_bar(t, history):
                if cfg.one_trade_per_symbol_per_day and (o.symbol, t.date()) in traded_today:
                    reject("already_traded_today")
                    continue
                pending.append(o)

        # 4) mark-to-market equity at end of each bar (last bar of day wins)
        mtm = cash
        for sym, pos in open_pos.items():
            row = now_bars[now_bars["symbol"] == sym]
            last = float(row.iloc[0]["close"]) if not row.empty else pos.entry_px
            mtm += pos.shares * last
        equity[t.date()] = mtm

    # safety: anything still open (data ended) is closed at its last seen close
    for sym in list(open_pos):
        last_row = df[df["symbol"] == sym].iloc[-1]
        close(open_pos[sym], last_row["ts"], float(last_row["close"]), "data_end")
    if trades and equity:
        equity[max(equity)] = cash
    eq = pd.Series(equity).sort_index()
    return BacktestResult(trades, eq, cfg, strategy.name, len(times), rejected)
