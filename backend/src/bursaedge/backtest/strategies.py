"""Simple strategies used as baselines and demos. Phase 3 adds the real rule-based baseline."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bursaedge.backtest.engine import EntryOrder


@dataclass
class DoNothing:
    name: str = "do_nothing"

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        return []


@dataclass
class FixedTimeEntry:
    """Buy every symbol at a fixed time of day with % stop/target. A deliberately dumb demo."""

    at: str = "10:00"
    stop_pct: float = 0.01
    target_pct: float = 0.02
    name: str = "fixed_time_entry"

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        if ts.strftime("%H:%M") != self.at:
            return []
        now = history[history["ts"] == ts]
        return [
            EntryOrder(
                str(sym),
                stop=float(c) * (1 - self.stop_pct),
                target=float(c) * (1 + self.target_pct),
                reason=f"time {self.at}",
            )
            for sym, c in zip(now["symbol"], now["close"], strict=True)
        ]


@dataclass
class RandomEntry:
    """Random entries with the same stop/target geometry, for the Monte Carlo baseline.

    ``prob`` is the chance per symbol per bar of signalling; calibrate it so the random
    strategy trades about as often as the strategy being tested.
    """

    prob: float
    stop_pct: float = 0.01
    target_pct: float = 0.02
    seed: int = 0
    name: str = "random_entry"
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        now = history[history["ts"] == ts]
        picks = now[self._rng.random(len(now)) < self.prob]
        return [
            EntryOrder(
                str(sym),
                stop=float(c) * (1 - self.stop_pct),
                target=float(c) * (1 + self.target_pct),
                reason="random",
            )
            for sym, c in zip(picks["symbol"], picks["close"], strict=True)
        ]


@dataclass
class OpeningRangeBreakout:
    """Rule-based baseline (PLAN §4): long breakout of the opening range with a VWAP filter.

    - Opening range (OR) = the first ``or_minutes`` of the morning session.
    - Signal on a closed bar when: close > OR high, close > session VWAP, the bar's value traded
      >= ``value_mult`` x the average OR bar's value, and the time is before ``last_entry``.
    - Stop = OR midpoint (the breakout has failed if price falls back into the lower half).
    - Target = entry reference + ``reward_r`` x risk.
    - The OR must be at least ``min_range_pct`` of price, so the target move is big enough to
      clear Bursa costs (at RM8k a round trip costs ~0.5% of a typical position).
    - At most one signal per stock per day.
    """

    or_minutes: int = 30
    value_mult: float = 1.5
    reward_r: float = 2.0
    min_range_pct: float = 0.01
    last_entry: str = "15:30"
    name: str = "orb_vwap"
    _fired: set[tuple[str, object]] = field(default_factory=set, init=False, repr=False)

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> Iterable[EntryOrder]:
        if ts.strftime("%H:%M") > self.last_entry:
            return []
        day = ts.date()
        start = ts.normalize() + pd.Timedelta(hours=9)
        or_end = start + pd.Timedelta(minutes=self.or_minutes)
        if ts < or_end:
            return []
        today = history[(history["ts"] >= start) & (history["ts"] <= ts)]
        out: list[EntryOrder] = []
        for sym, g in today.groupby("symbol", sort=False):
            key = (str(sym), day)
            if key in self._fired or g["ts"].iloc[-1] != ts:
                continue
            orb = g[g["ts"] < or_end]
            if len(orb) < 2:
                continue
            hi, lo = float(orb["high"].max()), float(orb["low"].min())
            close = float(g["close"].iloc[-1])
            if hi <= 0 or (hi - lo) / hi < self.min_range_pct:
                continue
            typical = (g["high"] + g["low"] + g["close"]) / 3
            vol = g["volume"].astype(float)
            vwap = float((typical * vol).sum() / vol.sum()) if vol.sum() > 0 else close
            or_value = float((orb["close"] * orb["volume"]).mean())
            bar_value = close * float(g["volume"].iloc[-1])
            if close > hi and close > vwap and bar_value >= self.value_mult * or_value:
                stop = (hi + lo) / 2
                self._fired.add(key)
                out.append(
                    EntryOrder(
                        str(sym),
                        stop=stop,
                        target=close + self.reward_r * (close - stop),
                        reason=f"broke OR high {hi:.3f} above VWAP {vwap:.3f}, value x"
                        f"{bar_value / or_value:.1f}"
                        if or_value > 0
                        else "breakout",
                    )
                )
        return out
